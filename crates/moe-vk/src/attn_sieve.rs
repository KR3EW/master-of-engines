//! Sieve in front of the exact indexer scores of a write pass, for long contexts.
//!
//! Today every row of a pass reads the keys of all positions, 512 bytes each. With the sieve it
//! reads a copy of 136 bytes ([`crate::kvstore::coarse`]) and scores exactly only what can be
//! among the best `topk`. The bound holds for every row and is no measurement: see
//! [`moe_twin::index_sieve`].
//!
//! ```text
//! idx-score           pages without a copy and the pending slots, exactly, as without the sieve
//! idx-sieve-pack      copies of pages that are full now, for the next passes
//! idx-sieve-range     per row: norm of the queries, width of the bins
//! idx-sieve-coarse    per page with a copy: the upper end of every score in the place of the
//!                     score, and a histogram of the lower ends
//! idx-sieve-threshold per row: a score that at least `topk` positions reach
//! idx-sieve-fine      per page: the exact score where the upper end reaches the threshold, else
//!                     a number below every score
//! idx-hist ...        the selection, unchanged
//! ```
//!
//! What it asks of a driver beyond the rules of Vulkan is what the exact path asks as well: that two
//! kernels with the same `precise` operations give the same bits. The exact scores come from the
//! operations of `idx-score`, in their order. Vulkan does not promise the same bits, so each row
//! stage compares both kernels on the device before it uses the sieve ([`same_bits`]).
//!
//! Where one lane reads a word of a buffer and another one writes it later in the same dispatch,
//! `barrier()` is not enough: it orders shared memory only. By the memory model of Vulkan both the
//! release in front of it and the acquire behind it have to name buffers: `SYNC` in the sources.

use super::{AttnLayout, AttnShape, IDX_LS, LEVEL};
use crate::device::{Gpu, PC_WORDS, RunMode};
use crate::error::Result;
use crate::kernelgen::header;
use crate::kernels::Kernels;
use crate::kvstore::{KvStore, coarse::COARSE_WORDS};
use crate::seq::{Program, Stage, Work};
use moe_twin::index_sieve::{BINS, FLUSHED, KEY_MOST, SUMS, TINY, UP, WEIGHT_MOST};
use std::collections::BTreeMap;

/// Contexts from which a row uses the sieve. Below, the reading it saves is hardly more than what
/// its stages cost.
pub const FROM: u32 = 65_536;

/// Pages of a pool buffer that a pass makes copies of at most.
pub const PACK_CAP: u32 = 128;

/// Bytes of the copies of a page.
pub fn copy_bytes(l: &AttnLayout) -> u64 {
    u64::from(l.page * COARSE_WORDS) * 4
}

/// Whether the kernels serve a layout.
pub fn fits(l: &AttnLayout) -> bool {
    let s = AttnShape::NANO;
    (l.shape.idx_heads, l.shape.idx_dim) == (s.idx_heads, s.idx_dim)
        && l.page == 256
        && !l.store.packed()
}

/// The kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SieveKernel {
    /// Copies of pages.
    Pack,
    /// Range of a row.
    Range,
    /// Ends of the scores.
    Coarse,
    /// Threshold of a row.
    Threshold,
    /// Exact scores of what is left.
    Fine,
}

impl SieveKernel {
    /// Cache key and source; `rows` is the row stage of the pass.
    pub fn source(self, l: &AttnLayout, rows: u32, strict: bool) -> (String, String) {
        let (name, body) = match self {
            SieveKernel::Pack => ("pack", PACK.to_string()),
            SieveKernel::Range => ("range", RANGE.to_string()),
            SieveKernel::Coarse => ("coarse", COARSE.to_string()),
            SieveKernel::Threshold => ("threshold", crate::indexer::with_scan(THRESHOLD)),
            SieveKernel::Fine => ("fine", FINE.to_string()),
        };
        let by_rows = matches!(self, SieveKernel::Coarse | SieveKernel::Fine);
        let stage = if by_rows {
            format!("-r{rows}")
        } else {
            String::new()
        };
        let mode = if strict { "strict" } else { "fast" };
        let id = format!("idx-sieve-{name}{stage}/{}/{mode}", l.name());
        let mut s = header(IDX_LS, strict, &id);
        s.push_str(&l.defines());
        s.push_str(crate::indexer::SKEY);
        s.push_str(&format!(
            "#define LEVEL {LEVEL}u\n#define BINS {BINS}u\n\
             #define GROUP {}u\n#define TAIL {}u\n#define UP {UP:?}\n#define SUMS {SUMS:?}\n\
             #define TINY {TINY:?}\n#define FLUSHED {FLUSHED:?}\n#define WMOST {WEIGHT_MOST:?}\n\
             #define KMOST {KEY_MOST:?}\n#define NOTHING (-3.4e38)\n\
             #define SYNC groupMemoryBarrier(); barrier(); groupMemoryBarrier();\n",
            IDX_LS * COARSE_WORDS / 4,
            IDX_LS * 8,
        ));
        if by_rows {
            s.push_str(&format!("#define ROWS {rows}u\n"));
        }
        s.push_str(&body);
        (id, s)
    }
}

// The copy of a page: four groups of 64 keys. A group has eight pieces of 16 codes for every key,
// piece by piece, so that a wave reads 1 KiB at one place; then scale and bound of every key.
// Code `16 c + 4 b + i` of a key is byte `b` of word `i` of piece `c`.

/// Unit = one page, `x` = one group. p1 = list of pages.
const PACK: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { vec4 k[]; } KEYS;
layout(std430, set = 0, binding = 2) writeonly buffer B2 { uint c[]; } CO;
layout(std430, set = 0, binding = 3) buffer B3 { uint m[]; } MOST;
layout(std430, set = 0, binding = 4) readonly buffer B4 { uint t[]; } T;
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint slot = T.t[pc.p[1] + FIRST + gl_WorkGroupID.y];
    uint g = gl_WorkGroupID.x;
    uint kb = (slot * PAGE + g * LS + lane) * (DI / 4u);
    uint cb = (slot * (PAGE / LS) + g) * GROUP * 4u;
    vec4 key[DI / 4u];
    float most = 0.0;
    for (uint j = 0u; j < DI / 4u; j++) {
        key[j] = KEYS.k[kb + j];
        vec4 a = abs(key[j]);
        most = max(most, max(max(a.x, a.y), max(a.z, a.w)));
    }
    float scale = most / 127.0;
    if (!(scale > 1e-30)) scale = 1.0;
    float inv = 1.0 / scale;
    PREC vec4 lost = vec4(0.0);
    PREC vec4 all = vec4(0.0);
    for (uint c = 0u; c < DI / 16u; c++) {
        uvec4 w = uvec4(0u);
        for (uint b = 0u; b < 4u; b++) {
            vec4 k = key[c * 4u + b];
            ivec4 v = ivec4(clamp(roundEven(k * inv), vec4(-127.0), vec4(127.0)));
            w |= (uvec4(v) & 255u) << (8u * b);
            PREC vec4 back = vec4(v) * scale;
            PREC vec4 d = k - back;
            lost += d * d;
            all += k * k;
        }
        for (uint i = 0u; i < 4u; i++) CO.c[cb + (c * LS + lane) * 4u + i] = w[i];
    }
    PREC float l2 = (lost.x + lost.y) + (lost.z + lost.w);
    PREC float n2 = (all.x + all.y) + (all.z + all.w);
    PREC float n = sqrt(n2) * UP + TINY;
    PREC float e = sqrt(l2) * UP + TINY;
    PREC float eps = (e + SUMS * n) * UP;
    CO.c[cb + TAIL * 4u + lane * 2u] = floatBitsToUint(scale);
    CO.c[cb + TAIL * 4u + lane * 2u + 1u] = floatBitsToUint(eps);
    atomicMax(MOST.m[0], floatBitsToUint(n));
}
"#;

/// Unit = one row. Leaves `Q` and, in one word, the exponent of the bin width, the bin that begins
/// at zero and whether the numbers allow a bound.
const RANGE: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { vec4 a[]; } A;
layout(std430, set = 0, binding = 2) buffer B2 { uint h[]; } H;
layout(std430, set = 0, binding = 3) readonly buffer B3 { uint m[]; } MOST;
shared float norm[IH];
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint r = FIRST + gl_WorkGroupID.y;
    if (lane < IH) {
        PREC vec4 t = vec4(0.0);
        for (uint j = 0u; j < DI / 4u; j++) {
            vec4 q = A.a[(QI >> 2u) + (r * IH + lane) * (DI / 4u) + j];
            t += q * q;
        }
        PREC float n2 = (t.x + t.y) + (t.z + t.w);
        PREC float n = sqrt(n2) * UP + TINY;
        norm[lane] = n;
    }
    barrier();
    if (lane == 0u) {
        PREC float sum = 0.0;
        float pos = 0.0;
        float neg = 0.0;
        bool fine = true;
        for (uint h = 0u; h < IH; h++) {
            float w = uintBitsToFloat(H.h[OMH + r * 8u + h]);
            sum += abs(w) * norm[h];
            pos += max(w, 0.0) * norm[h];
            neg += max(-w, 0.0) * norm[h];
            fine = fine && abs(w) < WMOST;
        }
        float most = uintBitsToFloat(MOST.m[0]);
        float all = (pos + neg) * most;
        fine = fine && most < KMOST && all > 1e-20 && all < 1e20;
        uint width = fine ? (floatBitsToUint(all * (1.0 / 2046.0)) >> 23u) + 1u : 127u;
        float inv = uintBitsToFloat((254u - width) << 23u);
        uint zero = fine ? min(uint(ceil(neg * most * inv)), BINS - 1u) : 0u;
        PREC float q = sum * UP;
        H.h[TH + r * 8u + 6u] = floatBitsToUint(q);
        H.h[TH + r * 8u + 7u] = width | (zero << 8u) | (fine ? 0x80000000u : 0u);
    }
}
"#;

/// Unit = one page with a copy, `x` = one group of keys. p1 = tiles. Rows in fours: the sums of
/// four rows with four heads each are what a wave holds.
const COARSE: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uvec4 c[]; } CO;
layout(std430, set = 0, binding = 2) readonly buffer B2 { vec4 a[]; } A;
layout(std430, set = 0, binding = 3) writeonly buffer B3 { float s[]; } SC;
layout(std430, set = 0, binding = 4) buffer B4 { uint h[]; } H;
layout(std430, set = 0, binding = 5) readonly buffer B5 { uint t[]; } T;
#define FOUR (ROWS < 4u ? ROWS : 4u)
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint tb = pc.p[1] + (FIRST + gl_WorkGroupID.y) * 4u;
    uint g = gl_WorkGroupID.x;
    uint s = T.t[tb + 2u] + g * LS + lane;
    uint mask = T.t[tb + 3u];
    if (s >= SCS) return;
    uint cb = (T.t[tb] * (PAGE / LS) + g) * GROUP;
    uvec4 ends = CO.c[cb + TAIL + (lane >> 1u)];
    vec2 se = uintBitsToFloat((lane & 1u) == 0u ? ends.xy : ends.zw);
    for (uint r0 = 0u; r0 < ROWS; r0 += FOUR) {
        if (((mask >> r0) & 15u) == 0u) continue;
        vec4 sums[FOUR * IH];
        for (uint a = 0u; a < FOUR * IH; a++) sums[a] = vec4(0.0);
        for (uint c = 0u; c < DI / 16u; c++) {
            ivec4 w = ivec4(CO.c[cb + c * LS + lane]);
            for (uint b = 0u; b < 4u; b++) {
                vec4 v = vec4(bitfieldExtract(w, int(8u * b), 8));
                for (uint a = 0u; a < FOUR * IH; a++)
                    sums[a] += v * A.a[(QI >> 2u) + (r0 * IH + a) * (DI / 4u) + c * 4u + b];
            }
        }
        for (uint i = 0u; i < FOUR; i++) {
            uint r = r0 + i;
            if (((mask >> r) & 1u) == 0u) continue;
            float score = 0.0;
            for (uint h = 0u; h < IH; h++) {
                vec4 t = sums[i * IH + h];
                float d = ((t.x + t.y) + (t.z + t.w)) * se.x;
                score += uintBitsToFloat(H.h[OMH + r * 8u + h]) * max(d, 0.0);
            }
            PREC float wide = uintBitsToFloat(H.h[TH + r * 8u + 6u]) * se.y;
            PREC float e = wide + FLUSHED;
            PREC float high = score + e;
            PREC float low = score - e;
            SC.s[r * SCS + s] = high;
            uint how = H.h[TH + r * 8u + 7u];
            float inv = uintBitsToFloat((254u - (how & 255u)) << 23u);
            int at = int(floor(clamp(low * inv, -4096.0, 4096.0))) + int((how >> 8u) & 4095u);
            // The first bin says nothing: it also has what lies below the range.
            if (at > 0) atomicAdd(H.h[r * HS + LEVEL + min(uint(at), BINS - 1u)], 1u);
        }
    }
}
"#;

/// Unit = one row. The histogram had the place of the second level of the selection, which finds
/// it empty again. Without a threshold it is minus infinity: no upper end lies below, also not one
/// that overflowed.
const THRESHOLD: &str = r#"
layout(std430, set = 0, binding = 1) buffer B1 { uint h[]; } H;
__SCAN__
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint r = FIRST + gl_WorkGroupID.y;
    uint hb = r * HS + LEVEL;
    SCAN(hb, TOPK)
    SYNC
    for (uint q = 0u; q < LEVEL / LS; q++) H.h[hb + lane * (LEVEL / LS) + q] = 0u;
    if (lane == 0u) {
        uint how = H.h[TH + r * 8u + 7u];
        float width = uintBitsToFloat((how & 255u) << 23u);
        PREC float edge = float(int(g_digit) - int((how >> 8u) & 4095u)) * width;
        PREC float t = edge - FLUSHED;
        bool none = g_digit == 0u || (how & 0x80000000u) == 0u;
        H.h[TH + r * 8u + 6u] = none ? 0xff800000u : floatBitsToUint(t);
    }
}
"#;

/// Unit = one page with a copy. p1 = tiles. The lanes list what is left of a page and share it.
const FINE: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { vec4 k[]; } KEYS;
layout(std430, set = 0, binding = 2) readonly buffer B2 { vec4 a[]; } A;
layout(std430, set = 0, binding = 3) buffer B3 { float s[]; } SC;
layout(std430, set = 0, binding = 4) buffer B4 { uint h[]; } H;
layout(std430, set = 0, binding = 5) readonly buffer B5 { uint t[]; } T;
shared uint left[PAGE];
shared uint many;
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint tb = pc.p[1] + (FIRST + gl_WorkGroupID.y) * 4u;
    uint slot = T.t[tb];
    uint first = T.t[tb + 2u];
    uint mask = T.t[tb + 3u];
    for (uint r = 0u; r < ROWS; r++) {
        if (((mask >> r) & 1u) == 0u) continue;
        if (lane == 0u) many = 0u;
        barrier();
        float t = uintBitsToFloat(H.h[TH + r * 8u + 6u]);
        for (uint i = lane; i < PAGE; i += LS) {
            uint at = r * SCS + first + i;
            if (SC.s[at] < t) SC.s[at] = NOTHING;
            else left[atomicAdd(many, 1u)] = i;
        }
        SYNC
        for (uint n = lane; n < many; n += LS) {
            uint i = left[n];
            uint kb = (slot * PAGE + i) * (DI / 4u);
            vec4 key[DI / 4u];
            for (uint j = 0u; j < DI / 4u; j++) key[j] = KEYS.k[kb + j];
            PREC float score = 0.0;
            for (uint h = 0u; h < IH; h++) {
                uint qb = (QI >> 2u) + (r * IH + h) * (DI / 4u);
                PREC vec4 t4 = vec4(0.0);
                for (uint j = 0u; j < DI / 4u; j++) {
                    PREC vec4 p = A.a[qb + j] * key[j];
                    t4 += p;
                }
                PREC float s01 = t4.x + t4.y;
                PREC float s23 = t4.z + t4.w;
                PREC float d = s01 + s23;
                float relu = max(d, 0.0);
                PREC float term = uintBitsToFloat(H.h[OMH + r * 8u + h]) * relu;
                score += term;
            }
            if (floatBitsToUint(score) == 0x80000000u) score = 0.0;
            SC.s[r * SCS + first + i] = score;
            atomicAdd(H.h[r * HS + (skey(score) >> 21u)], 1u);
        }
        if (lane == 0u) atomicAdd(H.h[STAT + 1u], many);
        barrier();
    }
}
"#;

/// Whether the exact scores of the sieve have the bits of `idx-score` on this device, for a row
/// stage: both kernels score the same 256 keys for every row, once with every score left to do.
/// Kept in `kernels`, so that it runs once. A driver that computes nothing has nothing to compare.
pub(super) fn same_bits(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    l: &AttnLayout,
    rows: u32,
    strict: bool,
) -> Result<bool> {
    let (id, fine) = SieveKernel::Fine.source(l, rows, strict);
    if let Some(same) = kernels.sieve_checked.get(&id) {
        return Ok(*same);
    }
    let today = crate::indexer::stream::source(&AttnLayout { stage: rows, ..*l }, strict, false);
    let pipes = [
        super::build(gpu, kernels, &today.0, &today.1)?,
        super::build(gpu, kernels, &id, &fine)?,
    ];
    let (page, heads, dim) = (l.page, l.shape.idx_heads, l.shape.idx_dim);
    // Behind the table of the rows, which `idx-score` reads for every row of its mask.
    let tiles = super::RMAX * 16;
    let sizes = [
        page * dim,
        l.qi() + rows * heads * dim,
        rows * l.scs(),
        l.hist_words(),
        tiles + 4,
    ];
    let mut buffers = Vec::new();
    for words in sizes {
        buffers.push(gpu.create_buffer_uninit(u64::from(words) * 4)?);
    }
    let [keys, act, sc, hist, tab] = buffers[..] else {
        unreachable!("five sizes")
    };
    // Keys of very different size, so that another order of the sums changes the last bits.
    let mut key = crate::synth::random_vec((page * dim) as usize, 1.0, 71);
    for (i, v) in key.iter_mut().enumerate() {
        *v *= [1.0, 0.03, 7.0, 0.4, 1.3][(i * 7 + i / 128) % 5];
    }
    gpu.write_f32(keys, 0, &key)?;
    let query = crate::synth::random_vec((rows * heads * dim) as usize, 3.0, 72);
    gpu.write_f32(act, u64::from(l.qi()), &query)?;
    let weights = crate::synth::random_vec((rows * 8) as usize, 0.5, 73);
    gpu.write_f32(hist, u64::from(l.omh()), &weights)?;
    for r in 0..rows {
        let minus = [f32::NEG_INFINITY.to_bits()];
        gpu.write_u32(hist, u64::from(l.th() + r * 8 + 6), &minus)?;
    }
    gpu.write_u32(hist, u64::from(l.stat()), &[0; 4])?;
    gpu.write_u32(tab, 0, &vec![0; tiles as usize])?;
    // The two kernels name a page by words and by number; this is page zero for both.
    gpu.write_u32(tab, u64::from(tiles), &[0, page, 0, (1 << rows) - 1])?;
    const BEFORE: u32 = 0x7f00_0123;
    let mut seen: Vec<Vec<u32>> = Vec::new();
    for (pipeline, x_groups) in pipes.into_iter().zip([page / IDX_LS, 1]) {
        for r in 0..rows {
            gpu.write_u32(sc, u64::from(r * l.scs()), &vec![BEFORE; page as usize])?;
        }
        let mut pc = [0u32; PC_WORDS];
        pc[1] = tiles;
        let stage = Stage::Work(Work {
            label: "idx-sieve check".into(),
            pipeline,
            buffers: [keys, act, sc, hist, tab],
            pc,
            x_groups,
            max_units: 1,
            seconds_per_unit: 0.0,
            weight_bytes_per_unit: 0,
            barrier_before: true,
            count_source: 0,
        });
        let program = Program::build(gpu, &[stage], 0.0)?;
        let ran = program.run(gpu, &[1], rows, RunMode::Measured);
        program.free(gpu);
        ran?;
        let mut scores = Vec::new();
        for r in 0..rows {
            scores.extend(gpu.read_u32(sc, u64::from(r * l.scs()), page as usize)?);
        }
        seen.push(scores);
    }
    for b in buffers {
        gpu.destroy_buffer(b);
    }
    let nothing_ran = gpu.cache_walk().is_some() || crate::null_driver::enabled();
    let same = nothing_ran || (seen[0] == seen[1] && !seen[0].contains(&BEFORE));
    if !same {
        let event = serde_json::json!({"event": "index_sieve_off", "rows": rows,
            "reason": "its exact scores have other bits than those of the full path"});
        eprintln!("{event}");
    }
    kernels.sieve_checked.insert(id, same);
    Ok(same)
}

/// Count sources and places of the stages of the sieve.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SieveSources {
    /// First word of the tiles in the table buffer; the lists of pages to copy follow.
    pub(super) table: u32,
    pub(super) src_rows: usize,
    /// Per pool buffer: pages to copy, pages to sieve.
    pub(super) src_pack: Vec<usize>,
    pub(super) src_tiles: Vec<usize>,
}

/// Words the sieve needs in the table buffer.
pub(super) fn table_words(buffers: u32, tiles: u32) -> u32 {
    buffers * (tiles * 4 + PACK_CAP)
}

/// Rows of a pass per page and first position of the page in its rows.
type Tiles = BTreeMap<(u32, u32), u32>;

/// The part of a pass that goes through the sieve.
#[derive(Debug)]
pub(super) struct Sieved {
    from: Option<u32>,
    tiles: Vec<Tiles>,
    pack: Vec<Vec<u32>>,
    /// Keys read as copies.
    pub(super) keys: u64,
}

impl Sieved {
    pub(super) fn new(on: bool, store: &mut KvStore, buffers: usize) -> Sieved {
        // Also without the sieve: a pass that failed must not leave its copies as made.
        let from = store.coarse_begin();
        Sieved {
            from: from.filter(|_| on),
            tiles: vec![Tiles::new(); buffers],
            pack: vec![Vec::new(); buffers],
            keys: 0,
        }
    }

    /// Whether the rows of a conversation use the sieve: long enough, and most of its full pages
    /// have a copy that at least `topk` positions belong to.
    pub(super) fn takes(&self, store: &KvStore, pages: &[u32], tokens: u32, topk: u32) -> bool {
        let page = store.shape().page_tokens;
        let full = &pages[..pages.len().min((tokens / page) as usize)];
        let ready = full.iter().filter(|p| store.coarse_ready(**p)).count();
        self.from.is_some_and(|from| tokens >= from)
            && ready as u64 * u64::from(page) >= u64::from(topk)
            && ready * 4 >= full.len() * 3
    }

    /// Takes a full page of rows that use the sieve; `false` if it has no copy.
    pub(super) fn tile(&mut self, store: &KvStore, page: u32, first: u32, mask: u32) -> bool {
        if !store.coarse_ready(page) {
            return false;
        }
        let (buf, slot) = store.locate(page);
        let new = !self.tiles[buf as usize].contains_key(&(slot, first));
        *self.tiles[buf as usize].entry((slot, first)).or_insert(0) |= mask;
        if new {
            self.keys += u64::from(store.shape().page_tokens);
        }
        true
    }

    /// Has a copy made of a full page of a conversation that is long enough.
    pub(super) fn want(&mut self, store: &mut KvStore, page: u32, tokens: u32) {
        let (buf, slot) = store.locate(page);
        let list = &mut self.pack[buf as usize];
        if self.from.is_some_and(|from| tokens >= from)
            && !store.coarse_ready(page)
            && list.len() < PACK_CAP as usize
            && !list.contains(&slot)
        {
            list.push(slot);
            store.coarse_making(page);
        }
    }

    /// Most pages of a pool buffer that go through the sieve.
    pub(super) fn most_tiles(&self) -> usize {
        self.tiles.iter().map(Tiles::len).max().unwrap_or(0)
    }

    /// Writes the counts; returns the words for the table buffer.
    pub(super) fn finish(
        self,
        src: &SieveSources,
        tile_cap: u32,
        rows: u32,
        counts: &mut [u32],
    ) -> Vec<(u32, Vec<u32>)> {
        let mut parts = Vec::new();
        let buffers = self.tiles.len() as u32;
        let mut any = false;
        for (b, (tiles, pack)) in self.tiles.into_iter().zip(self.pack).enumerate() {
            any |= !tiles.is_empty();
            counts[src.src_tiles[b]] = tiles.len() as u32;
            counts[src.src_pack[b]] = pack.len() as u32;
            let words = tiles
                .iter()
                .flat_map(|((slot, first), mask)| [*slot, 0, *first, *mask]);
            parts.push((src.table + b as u32 * tile_cap * 4, words.collect()));
            let lists = src.table + buffers * tile_cap * 4;
            parts.push((lists + b as u32 * PACK_CAP, pack));
        }
        counts[src.src_rows] = if any { rows } else { 0 };
        parts
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kvstore::StorePrecision;

    fn layout(store: StorePrecision, page: u32) -> AttnLayout {
        AttnLayout {
            shape: AttnShape::NANO,
            page,
            max_pages: 515,
            stage: 4,
            store,
        }
    }

    #[test]
    fn only_the_kernels_with_row_loops_depend_on_the_row_stage() {
        let l = layout(StorePrecision::F32, 256);
        assert!(fits(&l));
        assert!(
            !fits(&layout(StorePrecision::F16, 256)) && !fits(&layout(StorePrecision::F32, 64))
        );
        use SieveKernel::{Coarse, Fine, Pack, Range, Threshold};
        for (kernel, by_rows) in [
            (Pack, false),
            (Range, false),
            (Coarse, true),
            (Threshold, false),
            (Fine, true),
        ] {
            let [one, four] = [1, 4].map(|r| kernel.source(&l, r, true));
            assert_eq!(one != four, by_rows, "{kernel:?}");
        }
    }

    /// Between reading a word of a buffer and the write of another lane stands a barrier that
    /// names buffers on both sides, and without a threshold nothing is out.
    #[test]
    fn buffers_are_ordered_where_another_lane_writes() {
        let l = layout(StorePrecision::F32, 256);
        let source = |k: SieveKernel| k.source(&l, 4, true).1;
        let (threshold, fine) = (source(SieveKernel::Threshold), source(SieveKernel::Fine));
        for s in [&threshold, &fine] {
            let sync = "#define SYNC groupMemoryBarrier(); barrier(); groupMemoryBarrier();";
            assert!(s.contains(sync));
        }
        let order = |s: &str, parts: [&str; 3]| {
            let at = parts.map(|p| s.rfind(p).unwrap_or_else(|| panic!("{p}")));
            assert!(at.is_sorted(), "{parts:?} at {at:?}");
        };
        let clears = "H.h[hb + lane * (LEVEL / LS) + q] = 0u";
        order(&threshold, ["    SCAN(hb, TOPK)\n", "    SYNC\n", clears]);
        let reads = "if (SC.s[at] < t) SC.s[at] = NOTHING;";
        let writes = "SC.s[r * SCS + first + i] = score;";
        order(&fine, [reads, "        SYNC\n", writes]);
        assert!(threshold.contains("none ? 0xff800000u : floatBitsToUint(t)"));
    }

    /// The exact score of what the sieve leaves is worded as that of `idx-score`.
    #[test]
    fn the_exact_scores_are_one_text() {
        let plain = |s: &str| -> String {
            let s: String = s.chars().filter(|c| !c.is_whitespace()).collect();
            s.replace("t4", "t")
        };
        let l = layout(StorePrecision::F32, 256);
        let (_, today) = crate::indexer::stream::source(&l, true, false);
        let (today, fine) = (plain(&today), plain(FINE));
        let begin = "PRECfloatscore=0.0;";
        let end = "score=0.0;SC.s[";
        let part = |s: &str| -> String {
            let from = s.find(begin).unwrap();
            let to = from + s[from..].find(end).unwrap();
            s[from..to].to_string()
        };
        assert_eq!(part(&today), part(&fine));
        assert!(part(&fine).len() > 300);
    }
}
