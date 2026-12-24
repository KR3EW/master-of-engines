//! Packed, approximate draft proposals. Never used for target logits or verification.
use super::*;
use std::collections::HashMap;

#[path = "dlist_shared.rs"]
mod shared;
pub(crate) use shared::bytes as shared_panel_bytes;

/// How the drafts of several conversations use the panel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DraftGroup {
    /// One after the other, packing the rows of a list again at every change of conversation.
    #[default]
    Apart,
    /// The same, but the host keeps rows it packed once ([`KEPT`]).
    Kept,
    /// The drafts of up to four conversations in one step.
    Together,
}

/// Packed rows the host keeps, 1.6 KB each.
const KEPT: usize = 4096;
const PITCH: usize = 412;
const TOP: u32 = 64;
const TILE: u32 = 1024;
/// The panel sizes there are kernels for; the kernel catalogue offers these.
pub(crate) const PANEL_SIZES: [usize; 2] = [16384, 32768];

// E4M4 block scale times four, nearest signed nibble with saturation.
// A row is 384 words of codes, one exponent and 24 packed scale words.
fn pack(src: &[u32], dst: &mut [u32]) {
    for (i, w) in dst[..384].iter_mut().enumerate() {
        let j = i * 48;
        let a = (u64::from(src[j / 32]) | (u64::from(src[j / 32 + 1]) << 32)) >> (j % 32);
        let mut packed = 0;
        for k in 0..8 {
            let signed = ((a >> (k * 6)) as i32) << 26 >> 26;
            let code = ((signed + signed.signum() * 2) / 4).clamp(-8, 7);
            packed |= ((code as u32) & 15) << (k * 4);
        }
        *w = packed;
    }
    dst[384] = src[576].saturating_add(2);
    dst[385..409].copy_from_slice(&src[577..601]);
}

#[derive(Debug)]
pub(crate) struct Panel {
    words: BufferId,
    scores: BufferId,
    reduced: BufferId,
    base: Vec<u32>,
    rank: Vec<u32>,
    live: Vec<u32>,
    end: usize,
    previous: Vec<u32>,
    group: DraftGroup,
    /// Rows by token. To pack one the host reads the output matrix, which lies in memory it
    /// reads slowly; conversations that draft in turn need the same few rows every time.
    kept: HashMap<u32, Vec<u32>>,
    shared: Option<shared::Shared>,
}
impl Panel {
    pub(super) fn free(self, gpu: &mut Gpu) {
        if let Some(s) = self.shared {
            s.free(gpu);
        }
        for b in [self.words, self.scores, self.reduced] {
            gpu.destroy_buffer(b);
        }
    }
    fn row(&mut self, gpu: &mut Gpu, sources: &[Stage], slot: usize, id: u32) -> Result<()> {
        let row = self.packed(gpu, sources, id)?;
        gpu.write_u32(self.words, (slot * PITCH) as u64, &row)
    }
    fn packed(&mut self, gpu: &Gpu, sources: &[Stage], id: u32) -> Result<Vec<u32>> {
        if let Some(row) = self.kept.get(&id) {
            return Ok(row.clone());
        }
        let row = Self::pack_row(gpu, sources, id)?;
        if self.group != DraftGroup::Apart {
            if self.kept.len() >= KEPT {
                self.kept.clear();
            }
            self.kept.insert(id, row.clone());
        }
        Ok(row)
    }
    fn pack_row(gpu: &Gpu, sources: &[Stage], id: u32) -> Result<Vec<u32>> {
        for stage in sources {
            if let Stage::Work(w) = stage
                && w.label == "head-logits list"
                && id >= w.pc[8]
                && id - w.pc[8] < w.pc[1]
            {
                let offset = u64::from(w.pc[2]) + u64::from(id - w.pc[8]) * 601;
                let src = gpu.read_u32(w.buffers[0], offset, 601)?;
                let mut dst = vec![0; PITCH];
                pack(&src, &mut dst);
                dst[409] = id;
                return Ok(dst);
            }
        }
        Err(Error::Range("draft panel: missing original row".into()))
    }
    fn refresh(&mut self, gpu: &mut Gpu, sources: &[Stage], list: &[u32]) -> Result<()> {
        if !list.is_empty() && list == self.previous {
            return Ok(());
        }
        if !list.windows(2).all(|a| a[0] < a[1])
            || list.len() > self.base.len()
            || list.iter().any(|&id| id as usize >= self.rank.len())
        {
            return Err(Error::Range(
                "draft panel: invalid conversation list".into(),
            ));
        }
        let n = self.base.len();
        // Keep every conversation token. Replace the lowest ranked eligible
        // slots in order. The stable prefix is already packed.
        let mut end = n;
        let mut needed = vec![true; list.len()];
        let mut holes = Vec::new();
        for &id in list {
            if (self.rank[id as usize] as usize) < n {
                continue;
            }
            while end > 0 && list.binary_search(&self.base[end - 1]).is_ok() {
                end -= 1;
            }
            end = end
                .checked_sub(1)
                .ok_or_else(|| Error::Plan("draft panel capacity".into()))?;
            // Avoid re-packing all later rows when one new ID sorts early.
            let old = self.live[end];
            if self.rank[old as usize] == u32::MAX
                && let Ok(i) = list.binary_search(&old)
            {
                needed[i] = false;
            } else {
                holes.push(end);
            }
        }
        // Refresh only newly vacated slots. On error invalidate the list cache;
        // each completed row still has its correct ID in `live`.
        self.previous.clear();
        let start = end.min(self.end);
        self.end = start;
        for i in start..n {
            if self.live[i] != self.base[i]
                && (i < end || list.binary_search(&self.base[i]).is_ok())
            {
                self.row(gpu, sources, i, self.base[i])?;
                self.live[i] = self.base[i];
            }
        }
        for (&id, missing) in list.iter().zip(needed) {
            if missing && self.rank[id as usize] == u32::MAX {
                let i = holes
                    .pop()
                    .ok_or_else(|| Error::Plan("draft panel slots".into()))?;
                self.row(gpu, sources, i, id)?;
                self.live[i] = id;
            }
        }
        self.end = end;
        self.previous.extend_from_slice(list);
        Ok(())
    }
}
// The first 19,872 rows continue the mixed frequency ranking of the project
// sources (moe-engine/examples/frequent_tokens, --keep 40960), mostly code.
// The rest are the most frequent other tokens of German and English chats
// (OASST2, Apache-2.0), EU documents (CC BY 4.0) and the evaluation corpus
// (CC0), both languages with the same weight. How to build it again:
// moe-engine/examples/draft_words.rs; the sources with their hashes:
// moe-vk/data/draft-words-sources.json. Only the ranking of token numbers is
// kept. No answers of the model are inputs.
fn order(n: usize, vocab: u32) -> Result<Vec<u32>> {
    if vocab != 262144 || !PANEL_SIZES.contains(&n) {
        return Err(Error::Plan(
            "draft panel: unsupported vocabulary or size".into(),
        ));
    }
    let mut seen = vec![false; vocab as usize];
    let mut ids = Vec::with_capacity(n);
    for word in include_str!("draft_frequency.txt").split_ascii_whitespace() {
        let t = word
            .parse::<u32>()
            .map_err(|_| Error::Plan("draft frequency ID".into()))?;
        if t >= vocab || seen[t as usize] {
            return Err(Error::Plan("invalid draft frequency table".into()));
        }
        seen[t as usize] = true;
        ids.push(t);
        if ids.len() == n {
            return Ok(ids);
        }
    }
    for t in 1256..vocab {
        if !seen[t as usize] {
            ids.push(t);
            if ids.len() == n {
                break;
            }
        }
    }
    Ok(ids)
}
/// Device memory of a draft panel of `n` rows.
pub(crate) fn panel_bytes(n: u32) -> u64 {
    let n = u64::from(n);
    n * PITCH as u64 * 4 + n * 4 + n / u64::from(TILE) * u64::from(TOP) * 8
}
impl Head {
    pub(crate) fn dlist_init(&mut self, gpu: &mut Gpu, n: usize, group: DraftGroup) -> Result<()> {
        // Recorded chains are dropped with every change of the tuning, so a panel of
        // another size can go here.
        if let Some(p) = &mut self.panel
            && p.base.len() == n
            && p.shared.is_some() == (group == DraftGroup::Together)
        {
            p.group = group;
            if group == DraftGroup::Apart {
                p.kept.clear();
            }
            return Ok(());
        }
        if let Some(old) = self.panel.take() {
            old.free(gpu);
        }
        if n == 0 {
            return Ok(());
        }
        let base = order(n, self.layout.vocab)?;
        self.dlist_install(gpu, base, group)
    }
    fn dlist_install(&mut self, gpu: &mut Gpu, base: Vec<u32>, group: DraftGroup) -> Result<()> {
        let n = base.len();
        let l = self.layout;
        let caps = gpu.caps();
        if caps.max_work_group_size[0] < 256
            || caps.max_work_group_invocations < 256
            || caps.max_shared_memory_size < 4 * (2560 + 256 + 2)
        {
            return Err(Error::Plan("draft panel: unsupported workgroup".into()));
        }
        if self.panel.is_some()
            || !PANEL_SIZES.contains(&n)
            || l.dim != 3072
            || l.stage != 1
            || l.cap != 4096
            || self.spec.exact.format != WeightFormat::int_e4m4(6)
        {
            return Err(Error::Plan("draft panel: incompatible shape/format".into()));
        }
        let mut rank = vec![u32::MAX; l.vocab as usize];
        for (i, &id) in base.iter().enumerate() {
            if id >= l.vocab || rank[id as usize] != u32::MAX {
                return Err(Error::Range("draft panel ID or duplicate".into()));
            }
            rank[id as usize] = i as u32;
        }
        let mut buffers = Vec::new();
        for bytes in [n * PITCH * 4, n * 4, n / TILE as usize * TOP as usize * 8] {
            match gpu.create_buffer(bytes as u64) {
                Ok(b) => buffers.push(b),
                Err(e) => {
                    for b in buffers {
                        gpu.destroy_buffer(b);
                    }
                    return Err(e);
                }
            }
        }
        let shared = match group {
            DraftGroup::Together => match shared::Shared::new(gpu, n) {
                Ok(s) => Some(s),
                Err(e) => {
                    for b in buffers {
                        gpu.destroy_buffer(b);
                    }
                    return Err(e);
                }
            },
            _ => None,
        };
        let panel = Panel {
            words: buffers[0],
            scores: buffers[1],
            reduced: buffers[2],
            live: base.clone(),
            end: n,
            base,
            rank,
            previous: vec![],
            group,
            kept: HashMap::new(),
            shared,
        };
        for (i, &id) in panel.base.iter().enumerate() {
            let put = Panel::pack_row(gpu, &self.short_stages, id).and_then(|row| {
                if let Some(s) = &panel.shared {
                    s.base(gpu, i, &row)?;
                }
                gpu.write_u32(panel.words, (i * PITCH) as u64, &row)
            });
            if let Err(e) = put {
                panel.free(gpu);
                return Err(e);
            }
        }
        self.panel = Some(panel);
        Ok(())
    }
    pub(crate) fn dlist_refresh(&mut self, gpu: &mut Gpu, list: &[u32]) -> Result<u32> {
        if let Some(p) = &mut self.panel {
            p.refresh(gpu, &self.short_stages, list)?;
            Ok(TOP)
        } else {
            Ok(list.len() as u32)
        }
    }
    pub(crate) fn dlist_valid(&self, id: u32, list: &[u32]) -> bool {
        list.binary_search(&id).is_ok()
            || self.panel.as_ref().is_some_and(|p| {
                p.rank
                    .get(id as usize)
                    .is_some_and(|&rank| p.live.get(rank as usize) == Some(&id))
            })
    }
    pub(crate) fn dlist_bytes(&self, n: usize) -> u64 {
        self.panel.as_ref().map_or_else(
            || self.list_bytes(n),
            |p| (p.base.len() * PITCH * 4) as u64 + self.list_bytes(TOP as usize),
        )
    }
    pub(crate) fn dlist_stages(
        &self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        draw: &mut Vec<Stage>,
    ) -> Result<()> {
        let Some(p) = &self.panel else {
            return Ok(());
        };
        let n = p.base.len() as u32;
        for s in draw.iter_mut() {
            if let Stage::Work(w) = s
                && w.label == "head-logits list"
            {
                w.x_groups = TOP / (HEAD_LS / HEAD_LPR);
            }
        }
        let mut pre = vec![];
        for (kind, groups, src, buffers) in [
            (
                "i4",
                n / 2,
                SCAN,
                [p.words, self.spec.x, p.scores, p.scores, p.scores],
            ),
            (
                "tile",
                n / TILE,
                RADIX,
                [p.scores, p.words, p.reduced, p.reduced, p.reduced],
            ),
            (
                "final",
                1,
                RADIX,
                [p.reduced, p.words, self.fl, self.fl, self.fl],
            ),
        ] {
            let (name, shader) = source(kind, n, src);
            let pipeline = build(gpu, kernels, &name, &shader)?;
            let mut pc = [0; PC_WORDS];
            pc[1] = self.spec.x_base;
            pc[2] = self.layout.cnt();
            pc[3] = self.layout.cl();
            pre.push(Stage::Work(Work {
                pipeline,
                label: name,
                buffers,
                pc,
                x_groups: groups,
                max_units: 1,
                seconds_per_unit: 0.0004,
                weight_bytes_per_unit: if kind == "i4" {
                    u64::from(n) * PITCH as u64 * 4
                } else {
                    0
                },
                barrier_before: true,
                count_source: 0,
            }));
        }
        draw.splice(..0, pre);
        Ok(())
    }
}

fn source(kind: &str, n: u32, src: &str) -> (String, String) {
    let name = format!("draft-panel-v1/{kind}/n{n}/d3072-c4096");
    let mut shader = header(if kind == "i4" { 64 } else { 256 }, true, &name);
    def(&mut shader, "NROWS", n);
    def(&mut shader, "PITCH", PITCH as u32);
    def(
        &mut shader,
        "WIDTH",
        if kind == "final" {
            n / TILE * TOP
        } else {
            TILE
        },
    );
    def(&mut shader, "FINAL", u32::from(kind == "final"));
    shader.push_str(src);
    (name, shader)
}
const SCAN: &str = r#"
layout(std430,binding=1) readonly buffer B1 { uint w[]; } W;
layout(std430,binding=2) readonly buffer B2 { vec4 x[]; } X;
layout(std430,binding=3) writeonly buffer B3 { uint key[]; } Y;
shared float sum[64];
vec4 unpack4(uint v){return vec4((ivec4(int(v))<<ivec4(28,24,20,16))>>28);}
void main(){
 uint l=gl_LocalInvocationID.x, q=l%32u, row=gl_WorkGroupID.x*2u+l/32u;
 uint o=row*PITCH;float acc=0.0;
 for(uint k=q;k<96u;k+=32u){
  uint b=(W.w[o+385u+k/4u]>>((k%4u)*8u))&255u;
  float scale=uintBitsToFloat(((W.w[o+384u]+(b>>4u))<<23u)|((b&15u)<<19u));
  float val=0.0;
  for(uint j=0u;j<4u;j++){
   uint m=W.w[o+4u*k+j],x=(pc.p[1]>>2u)+8u*k+2u*j;
   val+=dot(unpack4(m),X.x[x])+dot(unpack4(m>>16u),X.x[x+1u]);
  }
  acc+=scale*val;
 }
 sum[l]=acc;barrier();
 for(uint s=16u;s>0u;s>>=1u){if(q<s)sum[l]+=sum[l+s];barrier();}
 if(q==0u){uint v=floatBitsToUint(sum[l]);Y.key[row]=isnan(sum[l])?0u:v^((v>>31u)==0u?0x80000000u:0xffffffffu);}
}
"#;
// Exact top-64 over ordered float keys. Equal keys break by original slot.
const RADIX: &str = r#"
layout(std430,binding=1) readonly buffer B1 { uint d[]; } A;
layout(std430,binding=2) readonly buffer B2 { uint w[]; } W;
layout(std430,binding=3) writeonly buffer B3 { uint d[]; } B;
shared uint keys[WIDTH],bins[256],cut,need;
void scan(uint l){
 barrier();
 for(uint s=1u;s<256u;s*=2u){uint t=l>=s?bins[l-s]:0u;barrier();bins[l]+=t;barrier();}
}
void main(){
 uint l=gl_LocalInvocationID.x, tile=gl_WorkGroupID.x;
 for(uint j=l;j<WIDTH;j+=LS)keys[j]=A.d[(tile*WIDTH+j)*(1u+FINAL)];
 if(l==0u){cut=0u;need=64u;}barrier();
 uint mask=0u;
 for(int s=24;s>=0;s-=8){
  uint target=need,prior=cut;bins[l]=0u;barrier();
  for(uint j=l;j<WIDTH;j+=LS){uint k=keys[j];if((k&mask)==prior)atomicAdd(bins[255u-((k>>s)&255u)],1u);}
  scan(l);uint before=l==0u?0u:bins[l-1u];
  if(before<target && target<=bins[l]){cut=prior|((255u-l)<<s);need=target-before;}
  mask|=255u<<s;barrier();
 }
 uint n=WIDTH/LS,c=0u;
 for(uint j=l*n;j<(l+1u)*n;j++){uint k=keys[j];c+=k>cut?65536u:uint(k==cut);}
 bins[l]=c;scan(l);
 uint off=bins[l]-c,gt=off>>16u,eq=(bins[255]>>16u)+(off&65535u);
 for(uint j=l*n;j<(l+1u)*n;j++){
  uint k=keys[j];if(k<cut)continue;uint dst=k>cut?gt++:eq++;if(dst>=64u)continue;
  if(FINAL==1u)B.d[pc.p[3]+dst]=W.w[min(A.d[j*2u+1u],NROWS-1u)*PITCH+409u];
  else{uint pos=(tile*64u+dst)*2u;B.d[pos]=k;B.d[pos+1u]=tile*WIDTH+j;}
 }
 if(FINAL==1u && l==0u){B.d[pc.p[2]]=64u;B.d[pc.p[2]+1u]=0u;}
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn frequency_order() {
        let all = order(32768, 262144).unwrap();
        assert_eq!(all.len(), 32768);
        assert_eq!(all.iter().collect::<BTreeSet<_>>().len(), 32768);
        assert_eq!(order(16384, 262144).unwrap(), all[..16384]);
        assert!(order(32768, 1024).is_err());
        assert!(order(4096, 262144).is_err());
    }
    #[test]
    #[ignore = "offline shader pack; requires glslc and MOE_VK_CACHE_DIR, no device"]
    fn compile_panels() {
        let dir = std::env::var_os("MOE_VK_CACHE_DIR").unwrap();
        let mut c = crate::compile::Compiler::new(Some(dir.into()));
        for n in PANEL_SIZES.map(|n| n as u32) {
            for (kind, src) in [("i4", SCAN), ("tile", RADIX), ("final", RADIX)] {
                let (name, shader) = source(kind, n, src);
                let code = c.spirv(&shader).unwrap();
                println!("{name} {}", code.len());
            }
        }
    }
    #[test]
    fn packed_signed_codes() {
        let mut row = [0u32; 601];
        for k in 0..3072 {
            let v = (k % 64) as u32;
            let b = k * 6;
            row[b / 32] |= v << (b % 32);
            if b % 32 > 26 {
                row[b / 32 + 1] |= v >> (32 - b % 32);
            }
        }
        row[576] = 112;
        row[600] = 77;
        let mut target = [0; 412];
        pack(&row, &mut target);
        for i in 0..3072 {
            let q = ((target[i / 8] >> ((i % 8) * 4)) & 15) as i32;
            let q = (q << 28) >> 28;
            let original = (((i as i32 % 64) << 26) >> 26) as f32;
            assert_eq!(q, (original / 4.).round().clamp(-8., 7.) as i32);
        }
        assert_eq!((target[384], target[408]), (114, 77));
    }
}
