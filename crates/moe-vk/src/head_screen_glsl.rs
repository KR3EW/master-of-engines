//! Kernels and stages of the screened head; see the parent module.
use super::*;
use std::fmt::Write as _;

/// Partial sums of `B x`: eight columns per load, a quarter of the columns per workgroup.
const ROTATE: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uvec4 b[]; } M;
layout(std430, set = 0, binding = 2) readonly buffer B2 { vec4 x[]; } X;
layout(std430, set = 0, binding = 5) writeonly buffer B5 { float y[]; } Y;
void main() {
    uint i = (gl_WorkGroupID.x % 48u) * 64u + gl_LocalInvocationID.x;
    uint part = gl_WorkGroupID.x / 48u;
    uint last = max(LIVE, 1u) - 1u;
    float acc[R];
    for (uint r = 0u; r < R; r++) acc[r] = 0.0;
    for (uint c = part * 96u; c < part * 96u + 96u; c += 4u) {
        uvec4 a[4];
        for (uint k = 0u; k < 4u; k++) a[k] = M.b[(c + k) * 3072u + i];
        for (uint k = 0u; k < 4u; k++) {
            vec4 lo = vec4(unpackHalf2x16(a[k].x), unpackHalf2x16(a[k].y));
            vec4 hi = vec4(unpackHalf2x16(a[k].z), unpackHalf2x16(a[k].w));
            for (uint r = 0u; r < R; r++) {
                uint at = ((pc.p[4] + min(r, last) * pc.p[5]) >> 2u) + 2u * (c + k);
                acc[r] += dot(lo, X.x[at]) + dot(hi, X.x[at + 1u]);
            }
        }
    }
    for (uint r = 0u; r < R; r++) Y.y[(r * 4u + part) * 3072u + i] = acc[r];
}
"#;

/// Unit = one row: the rotated state in bytes (one scale per lane and precision), the norms of
/// the bands, the constants of the row.
const QUANTIZE: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { float y[]; } Y;
layout(std430, set = 0, binding = 2) readonly buffer B2 { float f[]; } K;
layout(std430, set = 0, binding = 3) readonly buffer B3 { float x[]; } X;
layout(std430, set = 0, binding = 5) writeonly buffer B5 { uint q[]; } Q;
void main() {
    uint l = gl_LocalInvocationID.x;
    uint row = FIRST + gl_WorkGroupID.y;
    float z[48];
    float m4 = 0.0, m2 = 0.0, n4 = 0.0, n2 = 0.0;
    for (uint k = 0u; k < 48u; k++) {
        uint i = k < 24u ? 24u * l + k : 1536u + 24u * l + k - 24u;
        uint at = row * 12288u + i;
        z[k] = (Y.y[at] + Y.y[at + 3072u]) + (Y.y[at + 6144u] + Y.y[at + 9216u]);
        float w = z[k] * K.f[i];
        if (k < 24u) { m4 = max(m4, abs(z[k])); n4 += w * w; }
        else { m2 = max(m2, abs(z[k])); n2 += w * w; }
    }
    float s4 = max(m4, 1e-20) / 127.0, s2 = max(m2, 1e-20) / 127.0;
    int t4 = 0, t2 = 0;
    float e = 0.0;
    uint o = row * 1024u + l * 16u;
    for (uint j = 0u; j < 12u; j++) {
        uint w = 0u;
        float s = j < 6u ? s4 : s2;
        for (uint b = 0u; b < 4u; b++) {
            float v = z[j * 4u + b];
            int q = clamp(int(roundEven(v / s)), -127, 127);
            float d = v - float(q) * s;
            e += d * d;
            if (j < 6u) t4 += q; else t2 += q;
            w |= (uint(q) & 255u) << (8u * b);
        }
        Q.q[o + j] = w;
    }
    float nx = 0.0, mean = 0.0;
    for (uint j = l; j < 3072u; j += 64u) {
        float v = X.x[pc.p[4] + row * pc.p[5] + j];
        nx += v * v;
        mean += v * K.f[3072u + j];
    }
    uint b4 = l < 4u ? 0u : l < 8u ? 1u : l < 16u ? 2u : l < 32u ? 3u : l < 48u ? 4u : 5u;
    uint b2 = l < 16u ? 6u : l < 32u ? 7u : 8u;
    float xi = 0.0;
    for (uint b = 0u; b < 6u; b++) { float s = sqrt(subgroupAdd(b4 == b ? n4 : 0.0)); if (l == b) xi = s; }
    for (uint b = 6u; b < 9u; b++) { float s = sqrt(subgroupAdd(b2 == b ? n2 : 0.0)); if (l == b) xi = s; }
    float input_error = sqrt(subgroupAdd(e)) * K.f[6144];
    // The little more covers what a driver loses that flushes subnormal numbers.
    float size = (sqrt(subgroupAdd(nx)) + 1e-12) * K.f[6145];
    if (l == 9u) xi = input_error;
    if (l == 10u) xi = size;
    float f4 = s4 * S4, f2 = s2 * S2 * 4.0;
    Q.q[o + 12u] = floatBitsToUint(f4);
    Q.q[o + 13u] = floatBitsToUint(f2);
    Q.q[o + 14u] = floatBitsToUint(-(7.5 * f4 * float(t4) + 1.5 * f2 * float(t2)));
    Q.q[o + 15u] = floatBitsToUint(xi);
    float shift = subgroupAdd(-1.5 * 0.25 * (f2 * float(t2) + f4 * float(t4)));
    mean = subgroupAdd(mean);
    uint a = AUX + row * 32u;
    if (l == 0u) {
        Q.q[a + 3u] = floatBitsToUint(shift);
        Q.q[a + 4u] = floatBitsToUint(mean);
        Q.q[a + 5u] = 0u;
    }
    if (l < 12u) Q.q[a + 16u + l] = floatBitsToUint(K.f[6148u + l]);
}
"#;

/// Upper bounds of all tokens. Every lane holds its part of the rows' states and works on the
/// same 48 directions of one token after the other; 64 sums are folded together by recursive
/// halving, which leaves one finished bound in every lane.
const FIRST_STEP: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint w[]; } W;
layout(std430, set = 0, binding = 2) readonly buffer B2 { uvec4 n[]; } N;
layout(std430, set = 0, binding = 3) readonly buffer B3 { uvec4 q[]; } Q;
layout(std430, set = 0, binding = 5) writeonly buffer B5 { float u[]; } O;
#define T (64u / RS)
#define DP(A, B) dotPacked4x8EXT(int(A), int(B))
#define FOLD(S) for (uint i = 0u; i < S; i++) { bool h = (l & S) != 0u; v[i] = (h ? v[i + S] : v[i]) + subgroupShuffleXor(h ? v[i] : v[i + S], S); }
void main() {
    uint l = gl_SubgroupInvocationID;
    uint g = ((FIRST + gl_WorkGroupID.y) * 16u + gl_WorkGroupID.x) * WAVE;
    uvec4 a[R], b[R], c[R];
    vec4 f[R];
    for (uint r = 0u; r < R; r++) {
        uint at = r * 256u + l * 4u;
        a[r] = Q.q[at];
        b[r] = Q.q[at + 1u];
        c[r] = Q.q[at + 2u];
        f[r] = uintBitsToFloat(Q.q[at + 3u]);
    }
    for (uint t = g; t < g + WAVE; t += T) {
        float v[64];
        for (uint k0 = 0u; k0 < T; k0 += 4u) {
            uint e[18];
            for (uint k = 0u; k < 2u; k++) {
                uint at = ((t + k0) / 2u + k) * 576u + l * 9u;
                for (uint j = 0u; j < 9u; j++) e[k * 9u + j] = W.w[at + j];
            }
            for (uint k = 0u; k < 4u; k++) {
                uvec4 h = N.n[t + k0 + k];
                float rho = l < 12u ? float((h[1u + (l >> 2u)] >> ((l & 3u) * 8u)) & 255u) : 0.0;
                uint z = (k >> 1u) * 9u, odd = k & 1u, y = z + odd * 3u;
                uvec3 p = uvec3(e[y], e[y + 1u], e[y + 2u]) & 0x0f0f0f0fu;
                uvec3 p2 = (uvec3(e[y], e[y + 1u], e[y + 2u]) >> 4u) & 0x0f0f0f0fu;
                uint s0 = e[z + 6u + odd], s1 = e[z + 8u] >> (4u * odd);
                uvec4 q = uvec4(s0, s0 >> 2u, s0 >> 4u, s0 >> 6u) & 0x03030303u;
                uvec2 s = uvec2(s1, s1 >> 2u) & 0x03030303u;
                for (uint r = 0u; r < RS; r++) {
                    if (r >= R) { v[(k0 + k) * RS + r] = 0.0; continue; }
                    int i4 = DP(p.x, a[r].x) + DP(p2.x, a[r].y) + DP(p.y, a[r].z) + DP(p2.y, a[r].w) + DP(p.z, b[r].x) + DP(p2.z, b[r].y);
                    int i2 = DP(q.x, b[r].z) + DP(q.y, b[r].w) + DP(q.z, c[r].x) + DP(q.w, c[r].y) + DP(s.x, c[r].z) + DP(s.y, c[r].w);
                    v[(k0 + k) * RS + r] = float(i4) * f[r].x + float(i2) * f[r].y + (f[r].z + rho * f[r].w);
                }
            }
        }
        FOLD(32u) FOLD(16u) FOLD(8u) FOLD(4u) FOLD(2u) FOLD(1u)
        uint r = l % RS, tok = t + l / RS;
        if (r < R) O.u[r * VOCAB + tok] = v[0] * uintBitsToFloat(N.n[tok].x) + uintBitsToFloat(Q.q[(AUX + r * 32u) / 4u + 1u].x);
    }
}
"#;

/// Declarations and the test of a token shared by the kernels below: the rules of
/// `moe-sample::bound` with an upper bound `up` of the logit, the floor `F` of the largest
/// logit and the floor `S` of the winning score.
const RULES: &str = r#"
layout(std430, set = 0, binding = 3) readonly buffer B3 { uint t[]; } TAB;
layout(std430, set = 0, binding = 4) buffer B4 { uint f[]; } FL;
bool greedy, minp;
float inv_t, lnm, F, S;
uvec2 ck, fk;
void row_rules(uint r) {
    uint rp = RP + r * 32u;
    uint flags = TAB.t[rp];
    greedy = (flags & 1u) != 0u;
    minp = (flags & 4u) != 0u;
    inv_t = uintBitsToFloat(TAB.t[rp + 2u]);
    lnm = uintBitsToFloat(TAB.t[rp + 3u]);
    ck = uvec2(TAB.t[rp + 8u], TAB.t[rp + 9u]);
    fk = uvec2(TAB.t[rp + 10u], TAB.t[rp + 11u]);
}
bool can_win(float up, uint t) {
    if (up >= F) return true;
    if (greedy || !(up > -3.0e38)) return false;
    PREC float zu = up * inv_t;
    if (minp) {
        PREC float zf = F * inv_t;
        PREC float lo = (zf + lnm) - (abs(zf) + abs(lnm)) * SLACK;
        PREC float zm = zu + abs(zu) * SLACK;
        if (!(zm >= lo)) return false;
    }
    float gh = uintBitsToFloat(TAB.t[KEYS + gumbel_key(noise_bits_hi(ck, fk, t))]);
    PREC float s0 = zu + gh;
    PREC float s1 = s0 + (abs(zu) + abs(gh)) * SLACK;
    return s1 >= S;
}
"#;

/// Unit = one row, one workgroup per block: the tokens with the largest bound and (when
/// drawing) the largest noisy bound go on the list; their exact logits give the floors.
const SEED: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { float u[]; } U;
void main() {
    uint l = gl_LocalInvocationID.x, g = gl_WorkGroupID.x, r = FIRST + gl_WorkGroupID.y;
    row_rules(r);
    float a = NEG_INF, b = NEG_INF;
    uint ia = g * BLOCK, ib = ia;
    for (uint t = g * BLOCK + l; t < (g + 1u) * BLOCK; t += 64u) {
        float up = U.u[r * VOCAB + t];
        if (up > a) { a = up; ia = t; }
        if (!greedy) {
            float s = up * inv_t + uintBitsToFloat(TAB.t[gumbel_key(noise_bits_hi(ck, fk, t))]);
            if (s > b) { b = s; ib = t; }
        }
    }
    float ma = subgroupMax(a), mb = subgroupMax(b);
    uint ta = subgroupMin(a == ma ? ia : NONE), tb = subgroupMin(b == mb ? ib : NONE);
    if (l == 0u) {
        uint blocks = VOCAB / BLOCK;
        FL.f[CL + r * CAP + g] = min(ta, VOCAB - 1u);
        if (!greedy) FL.f[CL + r * CAP + blocks + g] = min(tb, VOCAB - 1u);
        if (g == 0u) FL.f[CNT + r * 2u] = greedy ? blocks : 2u * blocks;
    }
}
"#;

/// Unit = one row, one workgroup per 4096 tokens: floors from the exact logits of the seeds,
/// then the tokens the first step cannot rule out, with their bounds.
const FILTER: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { float u[]; } U;
layout(std430, set = 0, binding = 2) buffer B2 { uint q[]; } Q;
layout(std430, set = 0, binding = 5) writeonly buffer B5 { uint l[]; } L;
void main() {
    uint l = gl_LocalInvocationID.x, g = gl_WorkGroupID.x, r = FIRST + gl_WorkGroupID.y;
    row_rules(r);
    uint n = (greedy ? 1u : 2u) * (VOCAB / BLOCK);
    float top = NEG_INF;
    for (uint j = l; j < n; j += 64u) top = max(top, uintBitsToFloat(FL.f[EX + r * CAP + j]));
    F = subgroupMax(top);
    PREC float zf = F * inv_t;
    PREC float hi = (zf + lnm) + (abs(zf) + abs(lnm)) * SLACK;
    float best = NEG_INF, own = NEG_INF;
    if (!greedy) {
        for (uint j = l; j < n; j += 64u) {
            float e = uintBitsToFloat(FL.f[EX + r * CAP + j]);
            if (!(e > -3.0e38)) continue;
            PREC float z = e * inv_t;
            PREC float low = z - abs(z) * SLACK;
            if (minp && !(low >= hi)) continue;
            float gl = uintBitsToFloat(TAB.t[gumbel_key(noise_bits_hi(ck, fk, FL.f[CL + r * CAP + j]))]);
            PREC float s0 = z + gl;
            PREC float s1 = s0 - (abs(z) + abs(gl)) * SLACK;
            if (s1 > best) { best = s1; own = e; }
        }
    }
    S = subgroupMax(best);
    float se = subgroupMin(best == S ? own : 3.0e38);
    uint a = AUX + r * 32u;
    if (g == 0u && l == 0u) {
        Q.q[a] = floatBitsToUint(F);
        Q.q[a + 1u] = floatBitsToUint(S);
        Q.q[a + 2u] = floatBitsToUint(se);
        FL.f[CNT + r * 2u] = 0u;
        atomicMax(Q.q[ARGS + 1u], r + 1u);
        atomicMax(Q.q[ARGS + 2u], 1u);
    }
    for (uint i = 0u; i < 64u; i++) {
        uint t = g * 4096u + l * 64u + i;
        float up = U.u[r * VOCAB + t];
        uint c = can_win(up, t) ? 1u : 0u;
        uint sum = subgroupAdd(c);
        if (sum == 0u) continue;
        uint base = 0u;
        if (l == 0u) {
            base = atomicAdd(Q.q[a + 5u], sum);
            atomicMax(Q.q[ARGS], (base + sum + 63u) / 64u);
        }
        base = subgroupBroadcastFirst(base) + subgroupExclusiveAdd(c);
        if (c != 0u && base < VOCAB) {
            L.l[(r * VOCAB + base) * 2u] = t;
            L.l[(r * VOCAB + base) * 2u + 1u] = floatBitsToUint(up);
        }
    }
}
"#;

/// Unit = one row, one workgroup per 64 tokens left: two more bits for every direction. As in the
/// first step a lane keeps its part of the state and 64 sums are folded together.
const SECOND_STEP: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint w[]; } W;
layout(std430, set = 0, binding = 2) readonly buffer B2 { uint q[]; } Q;
layout(std430, set = 0, binding = 5) readonly buffer B5 { uint l[]; } L;
#define DP(A, B) dotPacked4x8EXT(int(A), int(B))
#define FOLD(S) for (uint i = 0u; i < S; i++) { bool h = (l & S) != 0u; v[i] = (h ? v[i + S] : v[i]) + subgroupShuffleXor(h ? v[i] : v[i + S], S); }
void main() {
    uint l = gl_SubgroupInvocationID, r = gl_WorkGroupID.y, a = AUX + r * 32u;
    uint from = gl_WorkGroupID.x * 64u, count = min(Q.q[a + 5u], VOCAB);
    if (from >= count) return;
    uint n = min(count - from, 64u), list = (r * VOCAB + from) * 2u;
    uint rec = r * 1024u + l * 16u;
    uint x[12];
    for (uint j = 0u; j < 12u; j++) x[j] = Q.q[rec + j];
    float f4 = 0.25 * uintBitsToFloat(Q.q[rec + 12u]), f2 = 0.25 * uintBitsToFloat(Q.q[rec + 13u]);
    float xi = l < 11u ? uintBitsToFloat(Q.q[rec + 15u]) : 0.0;
    float two = l < 11u ? xi * uintBitsToFloat(Q.q[a + 16u + min(l, 10u)]) : 0.0;
    uint part = min(l >> 2u, 2u), shift = 8u * (l & 3u);
    float v[64];
    for (uint i = 0u; i < 64u; i += 4u) {
        uint t[4];
        for (uint k = 0u; k < 4u; k++) t[k] = L.l[list + 2u * min(i + k, n - 1u)] * REFINE;
        uvec3 w[4];
        for (uint k = 0u; k < 4u; k++) {
            uint at = t[k] + l * 3u;
            w[k] = i + k < n ? uvec3(W.w[at], W.w[at + 1u], W.w[at + 2u]) : uvec3(0u);
        }
        for (uint k = 0u; k < 4u; k++) {
            uvec3 h1 = uvec3(W.w[t[k] + 193u], W.w[t[k] + 194u], W.w[t[k] + 195u]);
            uvec3 h2 = uvec3(W.w[t[k] + 196u], W.w[t[k] + 197u], W.w[t[k] + 198u]);
            uint o1 = part == 0u ? h1.x : part == 1u ? h1.y : h1.z, o2 = part == 0u ? h2.x : part == 1u ? h2.y : h2.z;
            float rho = float((o2 >> shift) & 255u) * two - float((o1 >> shift) & 255u) * xi;
            uvec4 p = uvec4(w[k].x, w[k].x >> 2u, w[k].x >> 4u, w[k].x >> 6u) & 0x03030303u;
            uvec4 q = uvec4(w[k].y, w[k].y >> 2u, w[k].y >> 4u, w[k].y >> 6u) & 0x03030303u;
            uvec4 s = uvec4(w[k].z, w[k].z >> 2u, w[k].z >> 4u, w[k].z >> 6u) & 0x03030303u;
            int fine = DP(p.x, x[0]) + DP(p.y, x[1]) + DP(p.z, x[2]) + DP(p.w, x[3]) + DP(q.x, x[4]) + DP(q.y, x[5]);
            int coarse = DP(q.z, x[6]) + DP(q.w, x[7]) + DP(s.x, x[8]) + DP(s.y, x[9]) + DP(s.z, x[10]) + DP(s.w, x[11]);
            v[i + k] = float(fine) * f4 + float(coarse) * f2 + rho;
        }
    }
    FOLD(32u) FOLD(16u) FOLD(8u) FOLD(4u) FOLD(2u) FOLD(1u)
    if (l >= n) return;
    row_rules(r);
    F = uintBitsToFloat(Q.q[a]);
    S = uintBitsToFloat(Q.q[a + 1u]);
    uint tok = L.l[list + 2u * l];
    float up = uintBitsToFloat(L.l[list + 2u * l + 1u]);
    up += uintBitsToFloat(W.w[tok * REFINE + 192u]) * (v[0] + uintBitsToFloat(Q.q[a + 3u]));
    if (can_win(up, tok)) {
        uint at = atomicAdd(FL.f[CNT + r * 2u], 1u);
        if (at < CAP) FL.f[CL + r * CAP + at] = tok;
    }
}
"#;

/// Unit = one row, after the draw. With `min_p` the score floor may come from a seed that the
/// true threshold removes. Tokens were dropped only if their score is below the floor or if they
/// miss a threshold that is too low rather than too high, so the draw stands if its own score
/// reaches the floor; otherwise the row goes to the full method.
const CONFIRM: &str = r#"
layout(std430, set = 0, binding = 2) readonly buffer B2 { uint q[]; } Q;
void main() {
    if (gl_LocalInvocationID.x != 0u) return;
    uint r = FIRST + gl_WorkGroupID.y, o = RES + r * 8u;
    row_rules(r);
    if (greedy || FL.f[o + 1u] != 0u) return;
    // The binary64 score, cut to binary32.
    uint lo = FL.f[o + 5u], hi = FL.f[o + 6u];
    int e = int((hi >> 20u) & 2047u) - 896;
    float score = e <= 0 ? 0.0 : uintBitsToFloat((hi & 0x80000000u) | (uint(min(e, 254)) << 23u) | ((hi & 0xfffffu) << 3u) | (lo >> 29u));
    PREC float low = score - abs(score) * SLACK;
    if (!(low >= uintBitsToFloat(Q.q[AUX + r * 32u + 1u]))) {
        FL.f[o] = NONE;
        FL.f[o + 1u] = 1u;
    }
}
"#;

/// Unit = one row, after the check: gets the second round ready for a row with `top_k` or `top_p`
/// (flag 16), which was drawn without them. The logit of its token becomes the floor of the
/// round, and no score does. Nothing passes the floor of a row without them, or without a draw.
const RANK_READY: &str = r#"
layout(std430, set = 0, binding = 2) buffer B2 { uint q[]; } Q;
void main() {
    uint l = gl_LocalInvocationID.x, r = FIRST + gl_WorkGroupID.y, o = RES + r * 8u;
    uint n = min(FL.f[o + 2u], CAP), tok = FL.f[o];
    float own = NEG_INF;
    for (uint j = l; j < n; j += 64u) {
        if (FL.f[CL + r * CAP + j] == tok) own = uintBitsToFloat(FL.f[EX + r * CAP + j]);
    }
    own = subgroupMax(own);
    bool on = (TAB.t[RP + r * 32u] & 16u) != 0u && FL.f[o + 1u] == 0u && own > -3.0e38;
    if (l == 0u) {
        uint a = AUX + r * 32u;
        Q.q[a] = on ? floatBitsToUint(own) : 0x7f800000u;
        Q.q[a + 1u] = 0x7f800000u;
        Q.q[a + 5u] = 0u;
        FL.f[CNT + r * 2u] = 0u;
        atomicMax(Q.q[ARGS + 5u], r + 1u);
        atomicMax(Q.q[ARGS + 6u], 1u);
    }
}
"#;

/// Unit = one row, one workgroup per 4096 tokens: every token whose bound of the first step
/// reaches the logit of the drawn one. The second step and the exact kernel follow as before.
const RANK_LIST: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { float u[]; } U;
layout(std430, set = 0, binding = 2) buffer B2 { uint q[]; } Q;
layout(std430, set = 0, binding = 5) writeonly buffer B5 { uint l[]; } L;
void main() {
    uint l = gl_LocalInvocationID.x, g = gl_WorkGroupID.x, r = FIRST + gl_WorkGroupID.y;
    uint a = AUX + r * 32u;
    float own = uintBitsToFloat(Q.q[a]);
    if (!(own < 3.0e38)) return;
    for (uint i = 0u; i < 64u; i++) {
        uint t = g * 4096u + l * 64u + i;
        float up = U.u[r * VOCAB + t];
        uint c = up >= own ? 1u : 0u;
        uint sum = subgroupAdd(c);
        if (sum == 0u) continue;
        uint base = 0u;
        if (l == 0u) {
            base = atomicAdd(Q.q[a + 5u], sum);
            atomicMax(Q.q[ARGS + 4u], (base + sum + 63u) / 64u);
        }
        base = subgroupBroadcastFirst(base) + subgroupExclusiveAdd(c);
        if (c != 0u && base < VOCAB) {
            L.l[(r * VOCAB + base) * 2u] = t;
            L.l[(r * VOCAB + base) * 2u + 1u] = floatBitsToUint(up);
        }
    }
}
"#;

/// Unit = one row: the draw without `top_k` and `top_p` stands if its token is among the first `k`
/// and inside the nucleus, by the rules of `moe_sample::steps::free_draw_stands`. The list holds
/// every token from its logit up, so its rank and the weight before it are complete, and the
/// weight of the whole row is at least that of the list. Any other row goes to the full method.
///
/// `MARGIN` covers what binary32 loses, without chance and with every step rounded to either
/// neighbour: a sum of at most 4096 terms in 64 lanes passes 70 additions (`8.4e-6`), an exponent
/// off by three roundings of a value of at most 88 changes its weight by `3.2e-5`, what lies below
/// that weighs less than `4096 e^-87` together, and the exponential itself is good to `2e-6`; both
/// sides of the comparison have it.
const RANK_PLACE: &str = r#"
layout(std430, set = 0, binding = 2) readonly buffer B2 { uint q[]; } Q;
void main() {
    uint l = gl_LocalInvocationID.x, r = FIRST + gl_WorkGroupID.y;
    uint rp = RP + r * 32u, o = RES + r * 8u;
    if ((TAB.t[rp] & 16u) == 0u || FL.f[o + 1u] != 0u) return;
    row_rules(r);
    uint total = FL.f[CNT + r * 2u], n = min(total, CAP), tok = FL.f[o];
    float own = uintBitsToFloat(Q.q[AUX + r * 32u]), top = uintBitsToFloat(FL.f[o + 7u]);
    uint found = 0u, rank = 0u, above = 0u;
    float before = 0.0, known = 0.0, high = 0.0;
    for (uint j = l; j < n; j += 64u) {
        float e = uintBitsToFloat(FL.f[EX + r * CAP + j]);
        uint t = FL.f[CL + r * CAP + j];
        if (!(e > -3.0e38)) continue;
        PREC float z = (e - top) * inv_t;
        float m = det_exp(z);
        known += m;
        if (t == tok) found = 1u;
        if (e >= own) { above++; high += m; }
        if (e > own || (e == own && t < tok)) { rank++; before += m; }
    }
    found = subgroupAdd(found);
    rank = subgroupAdd(rank);
    above = subgroupAdd(above);
    before = subgroupAdd(before);
    known = subgroupAdd(known);
    high = subgroupAdd(high);
    uint k = TAB.t[rp + 1u];
    float p = uintBitsToFloat(TAB.t[rp + 12u]);
    PREC float last = (own - top) * inv_t;
    float kept = k == NONE ? known : above <= k ? high : before + det_exp(last);
    bool inside = p >= 1.0 || before * (1.0 + MARGIN) < p * kept * (1.0 - MARGIN);
    // Every lane has read the two words lane 0 writes below. The group is one subgroup.
    subgroupBarrier();
    if (l == 0u && !(total <= CAP && found == 1u && rank < k && inside)) {
        FL.f[o] = NONE;
        FL.f[o + 1u] = 1u;
    }
}
"#;

/// Local count sources of the screened stages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Sources {
    /// One unit.
    pub one: usize,
    /// Units of the first step.
    pub first: usize,
    /// Live rows.
    pub rows: usize,
    /// Live rows of a pass in which one has `top_k` or `top_p`, if the second round is there.
    pub ranked: Option<usize>,
}

/// Buffers of one head: hidden rows (with base word), scan buffer, tables, partial sums, state,
/// bounds, list.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Own {
    pub x: (BufferId, u32),
    pub fl: BufferId,
    pub tab: BufferId,
    pub y: BufferId,
    pub state: BufferId,
    pub bounds: BufferId,
    pub list: BufferId,
}

fn source(l: &HeadLayout, strict: bool, name: &str, rules: bool, body: &str) -> (String, String) {
    let id = format!(
        "head-screen-{name}/{}/{}@w64",
        l.name(),
        if strict { "strict" } else { "fast" }
    );
    let ext = "#version 450\n#extension GL_KHR_shader_subgroup_basic : require\n#extension GL_KHR_shader_subgroup_ballot : require\n#extension GL_KHR_shader_subgroup_arithmetic : require\n#extension GL_KHR_shader_subgroup_shuffle : require\n#extension GL_EXT_integer_dot_product : require\n";
    let mut s = header(64, strict, &id).replacen("#version 450\n", ext, 1);
    s.push_str(&l.defines());
    for (k, v) in [
        ("R", l.stage),
        ("RS", l.stage.next_power_of_two()),
        ("AUX", AUX),
        ("ARGS", ARGS),
        ("BLOCK", BLOCK),
        ("WAVE", WAVE),
        ("REFINE", REF as u32),
    ] {
        def(&mut s, k, v);
    }
    let _ = writeln!(s, "#define S4 {:?}\n#define S2 {:?}", S4 as f32, S2 as f32);
    if rules {
        s.push_str(&mathfn::glsl());
        s.push_str(&glsl_noise());
        s.push_str(RULES);
    }
    s.push_str(body);
    (id, s)
}

/// Kernel sources of a layout (`(key, GLSL)`), all for 64 lanes per subgroup.
pub(crate) fn sources(l: &HeadLayout, strict: bool) -> Vec<(String, String)> {
    [
        ("rotate", false, ROTATE),
        ("quantize", false, QUANTIZE),
        ("first", false, FIRST_STEP),
        ("seed", true, SEED),
        ("filter", true, FILTER),
        ("second", true, SECOND_STEP),
        ("confirm", true, CONFIRM),
    ]
    .into_iter()
    .map(|(n, rules, b)| source(l, strict, n, rules, b))
    .collect()
}

/// Kernels of the second round, for rows with `top_k` or `top_p`.
pub(crate) fn rank_sources(l: &HeadLayout, strict: bool) -> Vec<(String, String)> {
    [
        ("rank-ready", RANK_READY),
        ("rank-list", RANK_LIST),
        ("rank-place", RANK_PLACE),
    ]
    .into_iter()
    .map(|(n, b)| {
        let (id, s) = source(l, strict, n, true, b);
        (
            id,
            s.replacen("#define S4", "#define MARGIN 1e-4\n#define S4", 1),
        )
    })
    .collect()
}

/// The stages of the screened method, with `rank` those of the second round too. `listed` are the stages that compute the exact logits of
/// the candidate list, `resolve` the draw; both keep their own count source for the full method
/// and get the one of the screened method here.
#[allow(clippy::too_many_arguments)]
pub(crate) fn stages(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    l: &HeadLayout,
    strict: bool,
    w: &ScreenBuffers,
    own: &Own,
    listed: &[Stage],
    resolve: Stage,
    rank: bool,
    cost: &CostModel,
    sources_used: &mut u32,
) -> Result<(Vec<Stage>, Sources)> {
    if l.dim as usize != DIM || w.vocab != l.vocab || l.cap < 2 * l.vocab / BLOCK {
        return Err(Error::Plan(
            "screen: the head does not match its screen".into(),
        ));
    }
    let at = *sources_used as usize;
    let src = Sources {
        one: at,
        first: at + 1,
        rows: at + 2,
        ranked: rank.then_some(at + 3),
    };
    *sources_used += 3 + u32::from(rank);
    let mut pipes = Vec::new();
    let mut all = sources(l, strict);
    if rank {
        all.extend(rank_sources(l, strict));
    }
    for (id, glsl) in all {
        let spirv = kernels.compiler.spirv(&glsl)?;
        pipes.push(gpu.pipeline_with_subgroup_size(&id, &spirv, 64)?);
    }
    let mut pc = [0u32; PC_WORDS];
    pc[4] = own.x.1;
    pc[5] = l.dim;
    let work =
        |i: usize, label: &str, buffers, x_groups, max_units, bytes: u64, count_source| Work {
            label: label.into(),
            pipeline: pipes[i],
            buffers,
            pc,
            x_groups,
            max_units,
            seconds_per_unit: cost.seconds(bytes),
            weight_bytes_per_unit: 0,
            barrier_before: true,
            count_source,
        };
    let v = u64::from(l.vocab);
    let rows = l.stage;
    let units = l.vocab / (16 * WAVE);
    let mut out = vec![
        Stage::Fill {
            buffer: own.state,
            offset: u64::from(ARGS) * 4,
            bytes: if rank { 32 } else { 16 },
            value: 0,
        },
        Stage::Work(work(
            0,
            "head-screen rotate",
            [w.rotate, own.x.0, own.y, own.y, own.y],
            192,
            1,
            19 << 20,
            src.one,
        )),
        Stage::Work(work(
            1,
            "head-screen quantize",
            [own.y, w.fixed, own.x.0, own.state, own.state],
            1,
            rows,
            1 << 16,
            src.rows,
        )),
        Stage::Work(work(
            2,
            "head-screen first",
            [w.codes, w.norms, own.state, own.bounds, own.bounds],
            16,
            units,
            u64::from(16 * WAVE) * 1168,
            src.first,
        )),
        Stage::Work(work(
            3,
            "head-screen seed",
            [own.bounds, own.fl, own.tab, own.fl, own.fl],
            l.vocab / BLOCK,
            rows,
            v * 4,
            src.rows,
        )),
    ];
    let relist = |out: &mut Vec<Stage>, source: usize| {
        for (i, s) in listed.iter().enumerate() {
            let mut s = s.clone();
            if let Stage::Work(k) = &mut s {
                k.count_source = source;
                k.barrier_before = i == 0;
            }
            out.push(s);
        }
    };
    relist(&mut out, src.rows);
    out.push(Stage::Work(work(
        4,
        "head-screen filter",
        [own.bounds, own.state, own.tab, own.fl, own.list],
        l.vocab / 4096,
        rows,
        v * 4,
        src.rows,
    )));
    out.push(Stage::Indirect {
        work: work(
            5,
            "head-screen second",
            [w.refine, own.state, own.tab, own.fl, own.list],
            1,
            1,
            v / 8 * REF as u64,
            src.one,
        ),
        args: own.state,
        args_offset: u64::from(ARGS) * 4,
    });
    relist(&mut out, src.rows);
    let mut last = resolve;
    if let Stage::Work(k) = &mut last {
        k.count_source = src.rows;
    }
    out.push(last);
    out.push(Stage::Work(work(
        6,
        "head-screen confirm",
        [own.state, own.state, own.tab, own.fl, own.fl],
        1,
        rows,
        1 << 14,
        src.rows,
    )));
    let Some(ranked) = src.ranked else {
        return Ok((out, src));
    };
    out.push(Stage::Work(work(
        7,
        "head-screen rank ready",
        [own.state, own.state, own.tab, own.fl, own.fl],
        1,
        rows,
        1 << 14,
        ranked,
    )));
    out.push(Stage::Work(work(
        8,
        "head-screen rank list",
        [own.bounds, own.state, own.tab, own.fl, own.list],
        l.vocab / 4096,
        rows,
        v * 4,
        ranked,
    )));
    out.push(Stage::Indirect {
        work: work(
            5,
            "head-screen rank second",
            [w.refine, own.state, own.tab, own.fl, own.list],
            1,
            1,
            v / 8 * REF as u64,
            ranked,
        ),
        args: own.state,
        args_offset: u64::from(ARGS + 4) * 4,
    });
    relist(&mut out, ranked);
    out.push(Stage::Work(work(
        9,
        "head-screen rank place",
        [own.state, own.state, own.tab, own.fl, own.fl],
        1,
        rows,
        1 << 14,
        ranked,
    )));
    Ok((out, src))
}
