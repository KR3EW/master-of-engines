//! The draft panel for the drafts of several conversations in one step.
//!
//! The packed rows of the frequent tokens are read once for all rows of the step. Behind them
//! every conversation has a place with the tokens of its own list that are not among them; a row
//! scores only the place of its conversation, so no draft sees the tokens of another one. The
//! panel of a single conversation puts such tokens over its least frequent ones instead, so the
//! two can propose different tokens where one of those would be the best. Both are proposals.
use super::*;

/// Rows of a place: as many tokens as the engine keeps of a conversation beside the frequent
/// ones. A text in a script the panel hardly knows needs most of them.
const OWN: usize = 2 * TILE as usize;
/// Places: as many conversations as draft together.
const PLACES: usize = 4;
/// In the word of a row that names its token: no token here.
const EMPTY: u32 = u32::MAX;
/// Rows of the widest step.
const ROWS: usize = 4;

/// Device memory next to a panel of `n` rows.
pub(crate) fn bytes(n: u32) -> u64 {
    let n = n as usize;
    ((words(n) + scores(n) + reduced(n)) * 4) as u64
}

/// Scores of one row of the step. The selection divides its keys among 256 lanes, so the tiles
/// of a row are a multiple of four; those behind the place stay zero, the lowest key.
fn all(n: usize) -> usize {
    (n + OWN).next_multiple_of(4 * TILE as usize)
}

fn scores(n: usize) -> usize {
    ROWS * all(n)
}

fn reduced(n: usize) -> usize {
    scores(n) / TILE as usize * TOP as usize * 2
}

fn table(n: usize) -> usize {
    (n + PLACES * OWN) * PITCH
}

fn words(n: usize) -> usize {
    table(n) + ROWS
}

#[derive(Debug)]
struct Place {
    conversation: Option<u64>,
    /// Token of every row, or [`EMPTY`].
    ids: Vec<u32>,
    /// The list the rows were made for.
    list: Vec<u32>,
    used: u64,
}

#[derive(Debug)]
pub(super) struct Shared {
    words: BufferId,
    scores: BufferId,
    reduced: BufferId,
    n: usize,
    places: Vec<Place>,
    clock: u64,
}

impl Shared {
    pub(super) fn new(gpu: &mut Gpu, n: usize) -> Result<Shared> {
        let mut made = Vec::new();
        for size in [words(n), scores(n), reduced(n)] {
            match gpu.create_buffer(size as u64 * 4) {
                Ok(b) => made.push(b),
                Err(e) => {
                    for b in made {
                        gpu.destroy_buffer(b);
                    }
                    return Err(e);
                }
            }
        }
        let shared = Shared {
            words: made[0],
            scores: made[1],
            reduced: made[2],
            n,
            places: (0..PLACES)
                .map(|_| Place {
                    conversation: None,
                    ids: vec![EMPTY; OWN],
                    list: Vec::new(),
                    used: 0,
                })
                .collect(),
            clock: 0,
        };
        for row in n..n + PLACES * OWN {
            if let Err(e) = gpu.write_u32(shared.words, (row * PITCH + 409) as u64, &[EMPTY]) {
                shared.free(gpu);
                return Err(e);
            }
        }
        Ok(shared)
    }

    pub(super) fn free(self, gpu: &mut Gpu) {
        for b in [self.words, self.scores, self.reduced] {
            gpu.destroy_buffer(b);
        }
    }

    /// Puts the packed row of a frequent token at its place.
    pub(super) fn base(&self, gpu: &mut Gpu, slot: usize, row: &[u32]) -> Result<()> {
        gpu.write_u32(self.words, (slot * PITCH) as u64, row)
    }
}

/// Rows to clear, and tokens with the rows they go to.
type Changes = (Vec<usize>, Vec<(usize, u32)>);

/// What has to change so that `ids` holds exactly `own`. `None`: there are more tokens than rows.
fn changes(ids: &[u32], own: &[u32]) -> Option<Changes> {
    if own.len() > ids.len() {
        return None;
    }
    let stay = |id: &u32| own.binary_search(id).is_ok();
    let gone: Vec<usize> = (0..ids.len())
        .filter(|&i| ids[i] != EMPTY && !stay(&ids[i]))
        .collect();
    let held: BTreeSet<u32> = ids.iter().copied().filter(stay).collect();
    let mut free = (0..ids.len()).filter(|&i| !stay(&ids[i]));
    let new = own.iter().filter(|id| !held.contains(id));
    let put: Option<Vec<(usize, u32)>> = new.map(|&id| Some((free.next()?, id))).collect();
    let put = put?;
    let taken: BTreeSet<usize> = put.iter().map(|p| p.0).collect();
    let clear = gone.into_iter().filter(|i| !taken.contains(i)).collect();
    Some((clear, put))
}

impl Panel {
    /// Makes the places of these conversations hold the tokens of their lists, and tells the
    /// kernels whose place each row reads. `false`: a list has more tokens of its own than a
    /// place has rows, and nothing may be drafted together.
    fn share(&mut self, gpu: &mut Gpu, sources: &[Stage], lists: &[(u64, &[u32])]) -> Result<bool> {
        let Some(mut s) = self.shared.take() else {
            return Ok(false);
        };
        let done = self.fill_places(&mut s, gpu, sources, lists);
        self.shared = Some(s);
        done
    }

    fn fill_places(
        &mut self,
        s: &mut Shared,
        gpu: &mut Gpu,
        sources: &[Stage],
        lists: &[(u64, &[u32])],
    ) -> Result<bool> {
        if lists.len() > ROWS || lists.len() > PLACES {
            return Ok(false);
        }
        s.clock += 1;
        let mut of_row = [0u32; ROWS];
        // Those who have a place keep it before anybody else takes one.
        for (c, _) in lists {
            if let Some(p) = s.places.iter_mut().find(|p| p.conversation == Some(*c)) {
                p.used = s.clock;
            }
        }
        for (row, (c, list)) in lists.iter().enumerate() {
            if !list.windows(2).all(|a| a[0] < a[1])
                || list.last().is_none_or(|&id| id as usize >= self.rank.len())
            {
                return Err(Error::Range("draft panel: invalid list".into()));
            }
            let at = (s.places.iter().position(|p| p.conversation == Some(*c)))
                .or_else(|| (0..PLACES).min_by_key(|&i| s.places[i].used))
                .ok_or_else(|| Error::Plan("draft panel: no place".into()))?;
            of_row[row] = at as u32;
            let first = s.n + at * OWN;
            let place = &mut s.places[at];
            place.used = s.clock;
            place.conversation = Some(*c);
            if place.list == *list {
                continue;
            }
            let own: Vec<u32> = (list.iter().copied())
                .filter(|&id| self.rank[id as usize] == u32::MAX)
                .collect();
            let Some((clear, put)) = changes(&place.ids, &own) else {
                return Ok(false);
            };
            // If a write fails, the rows written so far are known and the list is not.
            place.list.clear();
            for i in clear {
                gpu.write_u32(s.words, ((first + i) * PITCH + 409) as u64, &[EMPTY])?;
                place.ids[i] = EMPTY;
            }
            for (i, id) in put {
                let packed = self.packed(gpu, sources, id)?;
                gpu.write_u32(s.words, ((first + i) * PITCH) as u64, &packed)?;
                place.ids[i] = id;
            }
            place.list.extend_from_slice(list);
        }
        gpu.write_u32(s.words, table(s.n) as u64, &of_row)?;
        Ok(true)
    }
}

impl Head {
    /// Prepares a step that draws one token for every conversation from its own list: the lists,
    /// and the parameters of the draws. `false`: these cannot be drawn together.
    pub(crate) fn shared_lists(
        &mut self,
        gpu: &mut Gpu,
        panel: Option<&mut Panel>,
        lists: &[(u64, &[u32])],
        draws: &[SampleSpec],
    ) -> Result<bool> {
        let l = self.layout;
        self.check_live(lists.len() as u32)?;
        if draws.len() != lists.len() {
            return Err(Error::Range("head: one draw per list".into()));
        }
        for (_, list) in lists {
            self.check_shortlist(list)?;
        }
        let top = panel.is_some();
        if let Some(p) = panel
            && !p.share(gpu, &self.short_stages, lists)?
        {
            return Ok(false);
        }
        let mut words = vec![0u32; draws.len() * RP_WORDS as usize];
        for ((w, draw), (_, list)) in (words.chunks_mut(RP_WORDS as usize).zip(draws)).zip(lists) {
            let limit = if top { TOP } else { list.len() as u32 };
            if !self.params(draw, limit, w) {
                return Ok(false);
            }
        }
        gpu.write_u32(self.tab, u64::from(l.rp()), &words)?;
        if !top {
            for (r, (_, list)) in (0u32..).zip(lists) {
                let len = [list.len() as u32, 0];
                gpu.write_u32(self.fl, u64::from(l.cnt() + r * 2), &len)?;
                gpu.write_u32(self.fl, u64::from(l.cl() + r * l.cap), list)?;
            }
        }
        Ok(true)
    }

    /// The stages of the draw behind the block, for all rows of this head. With a panel its
    /// scan and selection come first; their counts are one unit each. The others follow the
    /// live rows (source 0).
    pub(crate) fn shared_stages(
        &self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        panel: Option<&Panel>,
    ) -> Result<(Vec<Stage>, usize)> {
        let (mut draw, _) = self.short_pass_stages();
        let Some(p) = panel else {
            return Ok((draw, 0));
        };
        let s = (p.shared.as_ref())
            .ok_or_else(|| Error::Plan("draft panel: not made for several".into()))?;
        let rows = self.layout.stage;
        if !(2..=ROWS as u32).contains(&rows) || self.layout.dim != 3072 || self.layout.cap != 4096
        {
            return Err(Error::Plan("draft panel: unsupported shared step".into()));
        }
        for st in &mut draw {
            if let Stage::Work(w) = st
                && w.label == "head-logits list"
            {
                w.x_groups = TOP / (HEAD_LS / HEAD_LPR);
            }
        }
        let n = s.n as u32;
        let tiles = all(s.n) as u32 / TILE;
        let mut pre = Vec::new();
        for (kind, groups, buffers) in [
            (
                Kind::Scan,
                (n + rows * OWN as u32) / 2,
                [s.words, self.spec.x, s.scores, s.scores, s.scores],
            ),
            (
                Kind::Tile,
                rows * tiles,
                [s.scores, s.words, s.reduced, s.reduced, s.reduced],
            ),
            (
                Kind::Last,
                rows,
                [s.reduced, s.words, self.fl, self.fl, self.fl],
            ),
        ] {
            let (name, shader) = source(kind, n, rows)?;
            let mut pc = [0; PC_WORDS];
            pc[1] = self.spec.x_base;
            pc[2] = self.layout.cnt();
            pc[3] = self.layout.cl();
            pre.push(Stage::Work(Work {
                pipeline: build(gpu, kernels, &name, &shader)?,
                label: name,
                buffers,
                pc,
                x_groups: groups,
                max_units: 1,
                seconds_per_unit: 0.0004,
                weight_bytes_per_unit: 0,
                barrier_before: true,
                count_source: 0,
            }));
        }
        let front = pre.len();
        draw.splice(..0, pre);
        Ok((draw, front))
    }

    /// Whether `id` can be the draw of `conversation`: on its list, or a frequent token.
    pub(crate) fn shared_valid(&self, panel: Option<&Panel>, id: u32, list: &[u32]) -> bool {
        list.binary_search(&id).is_ok()
            || panel.is_some_and(|p| p.rank.get(id as usize).is_some_and(|&r| r != u32::MAX))
    }

    /// Bytes of weights the draws of `lists` read together.
    pub(crate) fn shared_bytes(&self, panel: Option<&Panel>, lists: &[usize]) -> u64 {
        panel.map_or_else(
            || lists.iter().map(|n| self.list_bytes(*n)).sum(),
            |p| {
                (p.base.len() * PITCH * 4) as u64
                    + lists.len() as u64 * self.list_bytes(TOP as usize)
            },
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// Scores of the frequent tokens for all rows, and of every place for its row.
    Scan,
    /// The best of every tile.
    Tile,
    /// The best of those, as token numbers in the list of the row.
    Last,
}

fn source(kind: Kind, n: u32, rows: u32) -> Result<(String, String)> {
    let what = match kind {
        Kind::Scan => "i4",
        Kind::Tile => "tile",
        Kind::Last => "final",
    };
    let name = format!("draft-panel-shared-v1/{what}/n{n}/r{rows}/d3072-c4096");
    let own = OWN as u32;
    let lanes = if kind == Kind::Scan { 64 } else { 256 };
    let mut shader = header(lanes, true, &name);
    for (key, value) in [
        ("NROWS", n),
        ("PITCH", PITCH as u32),
        ("OWN", own),
        ("ALL", all(n as usize) as u32),
        ("TABLE", table(n as usize) as u32),
        ("CAP", 4096),
        ("QUARTER", 3072 / 4),
        (
            "WIDTH",
            match kind {
                Kind::Last => all(n as usize) as u32 / TILE * TOP,
                _ => TILE,
            },
        ),
        ("FINAL", u32::from(kind == Kind::Last)),
    ] {
        def(&mut shader, key, value);
    }
    match kind {
        Kind::Scan => shader.push_str(&scan(rows)),
        Kind::Tile => shader.push_str(RADIX),
        Kind::Last => shader.push_str(&last()?),
    }
    Ok((name, shader))
}

/// The scan of one row ([`SCAN`]) with a sum per row of the step beside every load of codes: the
/// same sums in the same order. In a place only the row of its conversation has work, with the
/// names of row 0.
fn scan(rows: u32) -> String {
    let each = |line: &dyn Fn(u32) -> String| (0..rows).map(line).collect::<String>();
    let others = |line: &dyn Fn(u32) -> String| (1..rows).map(line).collect::<String>();
    let zero = each(&|r| format!("float acc{r}=0.0;"));
    let zero_block = each(&|r| format!("float val{r}=0.0;"));
    let more =
        others(&|r| format!("val{r}+=dot(lo,X.x[x+{r}u*QUARTER])+dot(hi,X.x[x+{r}u*QUARTER+1u]);"));
    let scale = each(&|r| format!("acc{r}+=scale*val{r};"));
    let keep = each(&|r| format!("sum[{r}u*64u+l]=acc{r};"));
    let fold = each(&|r| format!("sum[{r}u*64u+l]+=sum[{r}u*64u+l+s];"));
    let write = others(&|r| format!("Y.key[{r}u*ALL+to]=order(sum[{r}u*64u+l]);"));
    format!(
        "
layout(std430,binding=1) readonly buffer B1 {{ uint w[]; }} W;
layout(std430,binding=2) readonly buffer B2 {{ vec4 x[]; }} X;
layout(std430,binding=3) writeonly buffer B3 {{ uint key[]; }} Y;
shared float sum[{rows}u*64u];
vec4 unpack4(uint v){{return vec4((ivec4(int(v))<<ivec4(28,24,20,16))>>28);}}
uint order(float f){{uint v=floatBitsToUint(f);return isnan(f)?0u:v^((v>>31u)==0u?0x80000000u:0xffffffffu);}}
void main(){{
 uint l=gl_LocalInvocationID.x, q=l%32u, at=gl_WorkGroupID.x*2u+l/32u;
 bool all=at<NROWS;uint first=0u,to=at,row=at;
 if(!all){{uint e=at-NROWS;first=e/OWN;to=NROWS+e%OWN;row=NROWS+W.w[TABLE+first]*OWN+e%OWN;}}
 uint o=row*PITCH;bool here=all||W.w[o+409u]!=0xffffffffu;
 {zero}
 if(here)for(uint k=q;k<96u;k+=32u){{
  uint b=(W.w[o+385u+k/4u]>>((k%4u)*8u))&255u;
  float scale=uintBitsToFloat(((W.w[o+384u]+(b>>4u))<<23u)|((b&15u)<<19u));
  {zero_block}
  for(uint j=0u;j<4u;j++){{
   uint m=W.w[o+4u*k+j],x=(pc.p[1]>>2u)+first*QUARTER+8u*k+2u*j;
   vec4 lo=unpack4(m),hi=unpack4(m>>16u);
   val0+=dot(lo,X.x[x])+dot(hi,X.x[x+1u]);
   if(all){{{more}}}
  }}
  {scale}
 }}
 {keep}barrier();
 for(uint s=16u;s>0u;s>>=1u){{if(q<s){{{fold}}}barrier();}}
 if(q==0u){{
  Y.key[first*ALL+to]=here?order(sum[l]):0u;
  if(all){{{write}}}
 }}
}}
"
    )
}

/// [`RADIX`] over the reduced tiles of every row, one workgroup each.
fn last() -> Result<String> {
    let mut out = RADIX.to_string();
    for (old, new) in [
        (
            "B.d[pc.p[3]+dst]=W.w[min(A.d[j*2u+1u],NROWS-1u)*PITCH+409u];",
            "{uint p=min(A.d[(tile*WIDTH+j)*2u+1u]-tile*ALL,NROWS+OWN-1u);if(p>=NROWS)p+=W.w[TABLE+tile]*OWN;B.d[pc.p[3]+tile*CAP+dst]=W.w[p*PITCH+409u];}",
        ),
        (
            "if(FINAL==1u && l==0u){B.d[pc.p[2]]=64u;B.d[pc.p[2]+1u]=0u;}",
            "if(l==0u){B.d[pc.p[2]+tile*2u]=64u;B.d[pc.p[2]+tile*2u+1u]=0u;}",
        ),
    ] {
        if out.matches(old).count() != 1 {
            return Err(Error::Plan("draft panel: unexpected selection".into()));
        }
        out = out.replace(old, new);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_place_changes_only_what_differs() {
        let mut ids = vec![EMPTY; 6];
        let mut seed = 5u64;
        for step in 0..400 {
            let mut own: Vec<u32> = (0..step % 8)
                .map(|_| {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (seed >> 33) as u32 % 12
                })
                .collect();
            own.sort_unstable();
            own.dedup();
            let Some((clear, put)) = changes(&ids, &own) else {
                assert!(own.len() > ids.len());
                continue;
            };
            let before: BTreeSet<u32> = ids.iter().copied().collect();
            for i in clear {
                assert_ne!(ids[i], EMPTY);
                ids[i] = EMPTY;
            }
            for (i, id) in put {
                assert!(!before.contains(&id), "written though it was there");
                ids[i] = id;
            }
            let mut now: Vec<u32> = ids.iter().copied().filter(|&i| i != EMPTY).collect();
            now.sort_unstable();
            assert_eq!(now, own, "nobody else's token stays");
        }
    }

    #[test]
    fn sources_are_generated() {
        for rows in [2, 4] {
            for kind in [Kind::Scan, Kind::Tile, Kind::Last] {
                let (name, text) = source(kind, 32768, rows).unwrap();
                assert!(name.contains(&format!("/r{rows}/")) && text.contains("void main"));
            }
        }
    }

    /// Writes the sources for the comparison on the host; no device.
    #[test]
    #[ignore = "writes the shader sources to MOE_SHARED_PANEL_DIR"]
    fn write_sources() {
        let dir = std::path::PathBuf::from(std::env::var_os("MOE_SHARED_PANEL_DIR").unwrap());
        for rows in [2, 4] {
            for (file, kind) in [
                ("i4", Kind::Scan),
                ("tile", Kind::Tile),
                ("final", Kind::Last),
            ] {
                let (_, text) = source(kind, 16384, rows).unwrap();
                std::fs::write(dir.join(format!("{file}-r{rows}.glsl")), text).unwrap();
            }
        }
        for (kind, src) in [("i4", SCAN), ("tile", RADIX), ("final", RADIX)] {
            let (_, text) = super::super::source(kind, 16384, src);
            std::fs::write(dir.join(format!("{kind}-r1.glsl")), text).unwrap();
        }
    }
}
