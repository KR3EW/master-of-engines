//! What a kernel variant needs from the device, as data.
//!
//! Every kernel that is not the plain standard one states what it relies on:
//! the smallest subgroup it computes correctly with, the subgroup operations
//! it calls, the workgroup memory it takes. The kernel choice checks these
//! against the device when a model is loaded ([`Limits`] from
//! [`crate::device::Capabilities::limits`]): a choice the device cannot
//! honour is refused when it was asked for, and falls back to the standard
//! kernels (with a note) when it came from a built-in profile. Kernels that
//! are on by default on every device fall back to the standard kernel of the
//! same bits on a device that lacks what they need.
//!
//! [`scan_glsl`] reads the needs back from the source of a kernel; the tests
//! hold every declaration against it, so a kernel cannot start to rely on
//! something it does not declare.

use std::fmt;

/// Subgroup operation classes (the bits of `VkSubgroupFeatureFlags`).
pub mod ops {
    /// `subgroupElect`, `subgroupBarrier`, `gl_SubgroupID`.
    pub const BASIC: u32 = 0x1;
    /// `subgroupAll`, `subgroupAny`.
    pub const VOTE: u32 = 0x2;
    /// `subgroupAdd`, `subgroupExclusiveAdd`, `subgroupMax`, ...
    pub const ARITHMETIC: u32 = 0x4;
    /// `subgroupBallot`, `subgroupBroadcast`.
    pub const BALLOT: u32 = 0x8;
    /// `subgroupShuffle`, `subgroupShuffleXor`.
    pub const SHUFFLE: u32 = 0x10;
    /// `subgroupShuffleUp`, `subgroupShuffleDown`.
    pub const SHUFFLE_RELATIVE: u32 = 0x20;
    /// `subgroupClustered*`.
    pub const CLUSTERED: u32 = 0x40;
    /// `subgroupQuad*`.
    pub const QUAD: u32 = 0x80;

    /// Names of the classes, for messages.
    pub const NAMES: [(u32, &str); 8] = [
        (BASIC, "basic"),
        (VOTE, "vote"),
        (ARITHMETIC, "arithmetic"),
        (BALLOT, "ballot"),
        (SHUFFLE, "shuffle"),
        (SHUFFLE_RELATIVE, "shuffle-relative"),
        (CLUSTERED, "clustered"),
        (QUAD, "quad"),
    ];
}

/// What the device offers to compute kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// The subgroup size compute kernels run with.
    pub subgroup_size: u32,
    /// The subgroup operation classes compute kernels may use ([`ops`]).
    pub subgroup_ops: u32,
    /// Workgroup memory in bytes.
    pub shared_bytes: u32,
}

impl Limits {
    /// A device with every subgroup operation, `subgroup` lanes and 32 KiB
    /// of workgroup memory (for tests).
    pub fn with_subgroup(subgroup: u32) -> Limits {
        Limits {
            subgroup_size: subgroup,
            subgroup_ops: 0xff,
            shared_bytes: 32 << 10,
        }
    }
}

/// What a kernel needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Requires {
    /// The smallest subgroup size the kernel computes correctly with (`0`:
    /// any).
    pub min_subgroup: u32,
    /// The subgroup operation classes it calls ([`ops`]).
    pub subgroup_ops: u32,
    /// The workgroup memory it takes, in bytes.
    pub shared_bytes: u32,
}

impl Requires {
    /// Nothing beyond what every Vulkan compute device offers.
    pub const NONE: Requires = Requires {
        min_subgroup: 0,
        subgroup_ops: 0,
        shared_bytes: 0,
    };

    /// Both needs together.
    pub fn and(self, o: Requires) -> Requires {
        Requires {
            min_subgroup: self.min_subgroup.max(o.min_subgroup),
            subgroup_ops: self.subgroup_ops | o.subgroup_ops,
            shared_bytes: self.shared_bytes.max(o.shared_bytes),
        }
    }

    /// Whether `self` asks for no more than `declared`.
    pub fn within(self, declared: Requires) -> bool {
        self.min_subgroup <= declared.min_subgroup
            && self.subgroup_ops & !declared.subgroup_ops == 0
            && self.shared_bytes <= declared.shared_bytes
    }

    /// What the device lacks, if anything.
    pub fn unmet(self, d: &Limits) -> Option<Unmet> {
        let mut what = Vec::new();
        if self.min_subgroup > d.subgroup_size {
            what.push(format!(
                "subgroups of at least {} lanes (the device has {})",
                self.min_subgroup, d.subgroup_size
            ));
        }
        let missing = self.subgroup_ops & !d.subgroup_ops;
        if missing != 0 {
            let names: Vec<&str> = ops::NAMES
                .iter()
                .filter(|(b, _)| missing & b != 0)
                .map(|(_, n)| *n)
                .collect();
            what.push(format!("subgroup operations {}", names.join(", ")));
        }
        if self.shared_bytes > d.shared_bytes {
            what.push(format!(
                "{} bytes of workgroup memory (the device has {})",
                self.shared_bytes, d.shared_bytes
            ));
        }
        (!what.is_empty()).then_some(Unmet(what))
    }
}

/// What a device lacks for a kernel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unmet(pub Vec<String>);

impl fmt::Display for Unmet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0.join("; "))
    }
}

/// The needs read back from the GLSL of a kernel: the subgroup operation
/// classes of the functions it calls, and the smallest subgroup for shuffles
/// by a fixed distance that no `gl_SubgroupSize` test guards (a loop
/// `for (uint s = Nu; ...)` around a shuffle by `s` reaches lane `s` and so
/// needs `2N` lanes). Workgroup memory is read back by [`scan_shared_bytes`].
pub fn scan_glsl(glsl: &str) -> Requires {
    let active = active_lines(glsl);
    let glsl = active.join("\n");
    scan_active(&glsl)
}

/// The workgroup memory a kernel takes, read back from its source: the sum
/// of its `shared` declarations, with the array lengths evaluated from the
/// integer `#define`s and `const uint`s of the source. `None` where a length
/// or a type cannot be evaluated (a test that holds a declaration against
/// the source then fails instead of passing on a guess). Vectors of three
/// count as four components.
pub fn scan_shared_bytes(glsl: &str) -> Option<u32> {
    use std::collections::HashMap;
    let mut defs: HashMap<String, u64> = HashMap::new();
    let mut total = 0u64;
    for line in active_lines(glsl) {
        let t = line.trim();
        let named = |rest: &str| -> Option<(String, String)> {
            let (name, value) = rest.trim().split_once(char::is_whitespace)?;
            let plain = !name.is_empty() && name.chars().all(|c| c.is_alphanumeric() || c == '_');
            plain.then(|| (name.to_string(), value.to_string()))
        };
        if let Some(rest) = t.strip_prefix("#define ") {
            if let Some((name, value)) = named(rest)
                && let Some(v) = eval_uint(&value, &defs)
            {
                defs.insert(name, v);
            }
            continue;
        }
        if let Some(rest) = t.strip_prefix("const uint ") {
            if let Some((name, value)) = rest.split_once('=')
                && let Some(v) = eval_uint(value.trim().trim_end_matches(';'), &defs)
            {
                defs.insert(name.trim().to_string(), v);
            }
            continue;
        }
        let Some(rest) = t.strip_prefix("shared ") else {
            continue;
        };
        let (ty, decl) = rest.trim().split_once(char::is_whitespace)?;
        let element = match ty {
            "float" | "int" | "uint" | "bool" => 4,
            "vec2" | "ivec2" | "uvec2" => 8,
            "vec3" | "ivec3" | "uvec3" | "vec4" | "ivec4" | "uvec4" => 16,
            "float16_t" | "int16_t" | "uint16_t" => 2,
            "f16vec2" => 4,
            "f16vec3" | "f16vec4" => 8,
            _ => return None,
        };
        let decl = decl.trim().strip_suffix(';')?;
        let count = match decl.split_once('[') {
            None => 1,
            Some((_, len)) => eval_uint(len.strip_suffix(']')?, &defs)?,
        };
        total = total.checked_add(count.checked_mul(element)?)?;
    }
    u32::try_from(total).ok()
}

/// Value of an unsigned integer expression of a kernel source: literals
/// (with or without `u`), names from `defs`, parentheses, `* / %`, `+ -`,
/// `<< >>` in the precedence of GLSL. `None` for anything else.
fn eval_uint(expr: &str, defs: &std::collections::HashMap<String, u64>) -> Option<u64> {
    struct Parser<'a> {
        tokens: Vec<&'a str>,
        at: usize,
        defs: &'a std::collections::HashMap<String, u64>,
    }
    impl<'a> Parser<'a> {
        fn peek(&self) -> Option<&'a str> {
            self.tokens.get(self.at).copied()
        }
        fn primary(&mut self) -> Option<u64> {
            let t = self.peek()?;
            self.at += 1;
            if t == "(" {
                let v = self.shift()?;
                (self.peek()? == ")").then(|| self.at += 1)?;
                return Some(v);
            }
            if t.starts_with(|c: char| c.is_ascii_digit()) {
                return t.trim_end_matches(['u', 'U']).parse().ok();
            }
            self.defs.get(t).copied()
        }
        fn product(&mut self) -> Option<u64> {
            let mut v = self.primary()?;
            while let Some(op) = self.peek().filter(|t| matches!(*t, "*" | "/" | "%")) {
                self.at += 1;
                let r = self.primary()?;
                v = match op {
                    "*" => v.checked_mul(r)?,
                    "/" => v.checked_div(r)?,
                    _ => v.checked_rem(r)?,
                };
            }
            Some(v)
        }
        fn sum(&mut self) -> Option<u64> {
            let mut v = self.product()?;
            while let Some(op) = self.peek().filter(|t| matches!(*t, "+" | "-")) {
                let plus = op == "+";
                self.at += 1;
                let r = self.product()?;
                v = if plus {
                    v.checked_add(r)?
                } else {
                    v.checked_sub(r)?
                };
            }
            Some(v)
        }
        fn shift(&mut self) -> Option<u64> {
            let mut v = self.sum()?;
            while let Some(op) = self.peek().filter(|t| matches!(*t, "<<" | ">>")) {
                let left = op == "<<";
                self.at += 1;
                let r = u32::try_from(self.sum()?).ok()?;
                v = if left {
                    v.checked_shl(r)?
                } else {
                    v.checked_shr(r)?
                };
            }
            Some(v)
        }
    }
    // Tokens: names and numbers, the two shifts, single characters.
    let mut tokens = Vec::new();
    let mut rest = expr.trim();
    while !rest.is_empty() {
        let len = if rest.starts_with("<<") || rest.starts_with(">>") {
            2
        } else if rest.starts_with(|c: char| c.is_alphanumeric() || c == '_') {
            rest.find(|c: char| !(c.is_alphanumeric() || c == '_'))
                .unwrap_or(rest.len())
        } else if rest.starts_with(['(', ')', '*', '/', '%', '+', '-']) {
            1
        } else {
            return None;
        };
        tokens.push(&rest[..len]);
        rest = rest[len..].trim_start();
    }
    let mut parser = Parser {
        tokens,
        at: 0,
        defs,
    };
    let v = parser.shift()?;
    (parser.at == parser.tokens.len()).then_some(v)
}

/// The lines of `glsl` the preprocessor keeps, for the conditions it can
/// decide from integer `#define`s (`#if A == 1`, `#if A < B`, `#if A`);
/// lines under a condition it cannot decide count as kept.
fn active_lines(glsl: &str) -> Vec<&str> {
    use std::collections::HashMap;
    let mut defs: HashMap<String, i64> = HashMap::new();
    let value = |defs: &HashMap<String, i64>, t: &str| -> Option<i64> {
        let t = t.trim().trim_end_matches('u');
        t.parse::<i64>().ok().or_else(|| defs.get(t).copied())
    };
    let decide = |defs: &HashMap<String, i64>, c: &str| -> Option<bool> {
        for (op, f) in [
            ("==", (|a, b| a == b) as fn(i64, i64) -> bool),
            ("!=", |a, b| a != b),
            ("<=", |a, b| a <= b),
            (">=", |a, b| a >= b),
            ("<", |a, b| a < b),
            (">", |a, b| a > b),
        ] {
            if let Some((a, b)) = c.split_once(op) {
                return Some(f(value(defs, a)?, value(defs, b)?));
            }
        }
        value(defs, c).map(|v| v != 0)
    };
    // Per open `#if`: (the enclosing level is kept, this branch is kept,
    // some branch was taken).
    let mut stack: Vec<(bool, bool, bool)> = Vec::new();
    let mut out = Vec::new();
    for line in glsl.lines() {
        let t = line.trim_start();
        let kept = stack.last().is_none_or(|s| s.0 && s.1);
        if let Some(c) = t.strip_prefix("#if ") {
            let d = decide(&defs, c);
            let take = d.unwrap_or(true);
            stack.push((kept, take, take || d.is_none()));
            continue;
        }
        if let Some(c) = t.strip_prefix("#elif ") {
            if let Some(top) = stack.last_mut() {
                let d = decide(&defs, c);
                let take = !top.2 && d.unwrap_or(true);
                top.1 = take;
                top.2 |= take || d.is_none();
            }
            continue;
        }
        if t.starts_with("#else") {
            if let Some(top) = stack.last_mut() {
                top.1 = !top.2;
                top.2 = true;
            }
            continue;
        }
        if t.starts_with("#endif") {
            stack.pop();
            continue;
        }
        if !kept {
            continue;
        }
        if let Some(d) = t.strip_prefix("#define ") {
            let mut it = d.split_whitespace();
            if let (Some(n), Some(v)) = (it.next(), it.next())
                && let Some(v) = value(&defs, v)
            {
                defs.insert(n.to_string(), v);
            }
        }
        out.push(line);
    }
    out
}

fn scan_active(glsl: &str) -> Requires {
    const CALLS: [(&str, u32); 24] = [
        ("subgroupElect(", ops::BASIC),
        ("subgroupBarrier(", ops::BASIC),
        ("subgroupMemoryBarrier", ops::BASIC),
        ("gl_SubgroupID", ops::BASIC),
        ("gl_NumSubgroups", ops::BASIC),
        ("gl_SubgroupSize", ops::BASIC),
        ("gl_SubgroupInvocationID", ops::BASIC),
        ("subgroupAll(", ops::VOTE),
        ("subgroupAny(", ops::VOTE),
        ("subgroupAdd(", ops::ARITHMETIC),
        ("subgroupMul(", ops::ARITHMETIC),
        ("subgroupMin(", ops::ARITHMETIC),
        ("subgroupMax(", ops::ARITHMETIC),
        ("subgroupExclusive", ops::ARITHMETIC),
        ("subgroupInclusive", ops::ARITHMETIC),
        ("subgroupBallot", ops::BALLOT),
        ("subgroupBroadcast", ops::BALLOT),
        ("subgroupShuffle(", ops::SHUFFLE),
        ("subgroupShuffleXor(", ops::SHUFFLE),
        ("subgroupShuffleUp(", ops::SHUFFLE_RELATIVE),
        ("subgroupShuffleDown(", ops::SHUFFLE_RELATIVE),
        ("subgroupClustered", ops::CLUSTERED),
        ("subgroupQuad", ops::QUAD),
        ("subgroupInverseBallot", ops::BALLOT),
    ];
    let mut r = Requires::NONE;
    for (call, bit) in CALLS {
        if glsl.contains(call) {
            r.subgroup_ops |= bit;
        }
    }
    // Shuffles by a fixed distance: a loop start `for (uint s = Nu;` whose
    // body shuffles by `s` without testing `gl_SubgroupSize` first.
    let lines: Vec<&str> = glsl.lines().collect();
    for (i, line) in lines.iter().enumerate() {
        let t = line.trim_start();
        let Some(rest) = t.strip_prefix("for (uint ") else {
            continue;
        };
        let Some((var, rest)) = rest.split_once(" = ") else {
            continue;
        };
        let Some(start) = rest
            .split_once('u')
            .and_then(|(n, _)| n.trim().parse::<u32>().ok())
        else {
            continue;
        };
        if !rest.contains(">>=") {
            continue;
        }
        let body: Vec<&str> = lines[i + 1..(i + 8).min(lines.len())].to_vec();
        let guarded =
            body.iter().any(|l| l.contains("gl_SubgroupSize")) || line.contains("gl_SubgroupSize");
        let shuffles = body
            .iter()
            .any(|l| l.contains("subgroupShuffle") && l.contains(&format!(", {var})")));
        if shuffles && !guarded {
            r.min_subgroup = r.min_subgroup.max(2 * start);
        }
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fixed_shuffle_ladder_needs_twice_its_first_step() {
        let src = "    for (uint s = 16u; s > 0u; s >>= 1u) {\n        for (uint e = 0u; e < GR; e++) {\n            float o = subgroupShuffleDown(v[e], s);\n";
        let r = scan_glsl(src);
        assert_eq!(r.min_subgroup, 32);
        assert_eq!(r.subgroup_ops, ops::SHUFFLE_RELATIVE);
        let guarded = "    for (uint s = 16u; s > 0u; s >>= 1u) {\n        if (s < gl_SubgroupSize) {\n            float o = subgroupShuffleDown(v[e], s);\n";
        assert_eq!(scan_glsl(guarded).min_subgroup, 0);
        let off = format!("#define SHUFFLE 0\n#if SHUFFLE == 1\n{src}#else\n    x = 1;\n#endif\n");
        assert_eq!(scan_glsl(&off), Requires::NONE);
        let on = off.replace("SHUFFLE 0", "SHUFFLE 1");
        assert_eq!(scan_glsl(&on).min_subgroup, 32);
    }

    #[test]
    fn the_fast_trunk_kernels_declare_what_their_sources_need() {
        use crate::trunk::fast_trunk_requires;
        use crate::trunkgen::TrunkKey;
        use crate::trunkgen::{GdpStateKey, RouterKey};
        use crate::variant3::gdp::{ReadV, StateV, read_kernel, state_kernel};
        use crate::variant4::small::{Small, SmallShape, kernel};
        let shape = SmallShape {
            d: 3072,
            streams: 3,
            latent: 768,
            experts: 512,
            top_k: 10,
            eps: 1e-5,
        };
        let gdp = moe_twin::trunk::GdpShape {
            heads: 24,
            key_dim: 128,
            value_dim: 64,
            steps: 3,
            taps: 4,
        };
        let router = TrunkKey::Router(RouterKey {
            experts: 512,
            top_k: 10,
            down_z: 1,
        });
        let state = |rows| {
            TrunkKey::GdpState(GdpStateKey {
                heads: 24,
                key_dim: 128,
                value_dim: 64,
                steps: 3,
                eps_bits: 1e-5f32.to_bits(),
                rows,
            })
        };
        let mut cases = vec![(router, kernel(Small::Router, true, &shape).unwrap().glsl)];
        for rows in [1, 2, 3, 4, 8] {
            for v in [
                StateV::Gen {
                    lds: false,
                    shuffle: true,
                },
                StateV::Gen {
                    lds: true,
                    shuffle: false,
                },
            ] {
                if let Ok(k) = state_kernel(v, &gdp, 1e-5, rows) {
                    cases.push((state(rows), k.glsl));
                }
            }
        }
        let none = TrunkKey::ReadPair {
            d: 3072,
            streams: 3,
            eps_bits: 0,
        };
        cases.push((
            none,
            read_kernel(ReadV::Pre { shuffle: false }, 3072, 3, 1e-5)
                .unwrap()
                .glsl,
        ));
        cases.push((none, kernel(Small::ReadPair, true, &shape).unwrap().glsl));
        cases.push((none, kernel(Small::MixNorm, true, &shape).unwrap().glsl));
        for (key, glsl) in cases {
            let found = scan_glsl(&glsl);
            let declared = fast_trunk_requires(&key);
            let found = Requires {
                subgroup_ops: found.subgroup_ops & !(declared.subgroup_ops | ops::BASIC),
                ..found
            };
            assert_eq!(found.min_subgroup, 0, "{key:?}: a fixed subgroup width");
            assert_eq!(
                found.subgroup_ops, 0,
                "{key:?}: undeclared subgroup operations"
            );
        }
    }

    #[test]
    fn workgroup_memory_is_read_back_from_the_declarations() {
        let src = "#define R 8u\n#define LS 64\n#define STRIDE (LS + 1u)\nconst uint HALF = LS >> 1u;\n\
                   shared uint tile[LS * STRIDE];\nshared vec4 xs[R * (HALF - 2u)];\nshared float one;\n\
                   #if R == 4\nshared float never[1000];\n#endif\n";
        assert_eq!(scan_shared_bytes(src), Some(64 * 65 * 4 + 8 * 30 * 16 + 4));
        assert_eq!(scan_shared_bytes("void main() {}\n"), Some(0));
        // A length that cannot be evaluated is no guess.
        assert_eq!(scan_shared_bytes("shared float a[N];\n"), None);
        assert_eq!(scan_shared_bytes("shared mat4 m[2];\n"), None);
        let defs = std::collections::HashMap::from([("A".to_string(), 6u64)]);
        assert_eq!(eval_uint("(A + 31u) >> 5u", &defs), Some(1));
        assert_eq!(eval_uint("2 + A * 3 - 4 / 2", &defs), Some(18));
        assert_eq!(eval_uint("A +", &defs), None);
        assert_eq!(eval_uint("A ? 1 : 2", &defs), None);
        assert_eq!(eval_uint("1 - 2", &defs), None);
    }

    #[test]
    fn unmet_needs_are_named() {
        let r = Requires {
            min_subgroup: 32,
            subgroup_ops: ops::QUAD | ops::SHUFFLE,
            shared_bytes: 40 << 10,
        };
        let d = Limits {
            subgroup_size: 8,
            subgroup_ops: ops::BASIC | ops::SHUFFLE,
            shared_bytes: 32 << 10,
        };
        let u = r.unmet(&d).unwrap().to_string();
        assert!(u.contains("at least 32 lanes"), "{u}");
        assert!(u.contains("quad"), "{u}");
        assert!(!u.contains("shuffle,"), "{u}");
        assert!(u.contains("workgroup memory"), "{u}");
        assert!(r.unmet(&Limits::with_subgroup(64)).is_some());
        assert!(
            Requires {
                shared_bytes: 0,
                ..r
            }
            .unmet(&Limits::with_subgroup(64))
            .is_none()
        );
    }
}
