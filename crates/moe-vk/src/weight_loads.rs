//! Weights of the write path loaded past the caches (`weight_loads = stream` in a kernel tuning,
//! [`crate::variant8::FastChoice::weight_stream`]).
//!
//! A pass reads most of its weights once. What they push out of the caches of the GPU is what the
//! pass needs again: activations, the recurrent state, the tables. SPIR-V has a hint for memory
//! that is not read again soon, `Nontemporal`, and the driver of the Radeon 8060S turns it into a
//! bit of the load instruction. No value depends on it, so every kernel gives the same bits.
//!
//! `glslc` drops the hint unless a kernel uses the Vulkan memory model. So the source stays as it
//! is, but for its name and one comment that lists the bindings with weights ([`streamed`]); the
//! module is translated as ever, and then [`hint`] sets the bit at the loads from these bindings.
//! `kernel_cache.py` does the same step from the same comment.
//!
//! The hint can also cost time: where a pass reads the same weights in several dispatches, the
//! second one finds less of them.

use crate::error::{Error, Result};
use std::collections::{HashMap, HashSet};

/// At the end of the name of a kernel this changed.
pub const MARK: &str = "/stream";

/// Beginning of the comment that lists the bindings.
const COMMENT: &str = "// weights loaded with Nontemporal, bindings: ";

/// First line of what a generated kernel says about itself.
const NAME: &str = "// generated kernel: ";

/// First parts of the names of the kernels it covers, and where their weights are bound.
const FAMILIES: [(&str, &[u32]); 20] = [
    ("trunk-prod/", &[1]),
    ("trunk-dual/", &[1, 5]),
    ("dense/", &[1]),
    // The second one only where the product of the shortcut is joined ([`weights`]).
    ("mixer-input/", &[1, 2]),
    ("joined-input/", &[1, 2]),
    ("expert-up/", &[1]),
    ("expert-down/", &[1]),
    ("expert-pair/", &[1]),
    ("variant2/up-", &[1]),
    ("variant2/down-", &[1]),
    ("variant2/fused-", &[1]),
    ("variant/expert-up-lane/", &[1]),
    ("variant/expert-down-cols/", &[1]),
    ("variant/expert-fused64/", &[1]),
    ("variant3/dense/", &[1]),
    ("head-logits/", &[1]),
    ("variant5/head-logits/", &[1]),
    ("head-screen-first/", &[1, 2]),
    ("draft-panel-v1/i4/", &[1]),
    ("draft-panel-shared-v1/i4/", &[1]),
];

/// Part of the names of kernels that read a few rows another kernel of the pass has just read.
const AGAIN: &str = "/list/";

fn name(glsl: &str) -> Option<&str> {
    glsl.lines().find_map(|l| l.strip_prefix(NAME))
}

/// The bindings with weights of the kernel of this name; `None` if it is not covered.
pub fn weights(name: &str) -> Option<&'static [u32]> {
    let (family, bindings) = FAMILIES.iter().find(|(f, _)| name.starts_with(f))?;
    let alone = *family == "mixer-input/" && !name.contains("-joined/");
    let bindings = if alone { &bindings[..1] } else { bindings };
    (!name.contains(AGAIN)).then_some(bindings)
}

/// The source of the kernel that loads its weights past the caches; `None` for a kernel it does
/// not cover. Only comments differ.
pub fn streamed(glsl: &str) -> Option<String> {
    let id = name(glsl)?;
    let bindings: Vec<String> = weights(id)?.iter().map(u32::to_string).collect();
    let line = format!("{NAME}{id}\n");
    let new = format!("{NAME}{id}{MARK}\n{COMMENT}{}\n", bindings.join(" "));
    glsl.contains(&line).then(|| glsl.replacen(&line, &new, 1))
}

/// The bindings the comment of [`streamed`] lists.
pub(crate) fn listed(glsl: &str) -> Option<Vec<u32>> {
    let list = glsl.lines().find_map(|l| l.strip_prefix(COMMENT))?;
    list.split(' ').map(|b| b.parse().ok()).collect()
}

const LOAD: u32 = 61;
const VARIABLE: u32 = 59;
const ACCESS_CHAINS: [u32; 2] = [65, 66];
const DECORATE: u32 = 71;
const BINDING: u32 = 33;
const NONTEMPORAL: u32 = 4;

/// Sets the hint at every plain load from these bindings and returns how many there are. Loads of
/// matrices stay: the driver drops it there.
///
/// # Errors
/// A binding without such a load, or whose pointer goes somewhere this does not follow.
pub fn hint(spirv: &mut Vec<u32>, bindings: &[u32]) -> Result<usize> {
    let bad = |what: &str| Error::Compile(format!("weight loads: {what}"));
    if spirv.len() < 5 {
        return Err(bad("no SPIR-V"));
    }
    let mut bound: HashMap<u32, u32> = HashMap::new();
    let mut from: HashMap<u32, u32> = HashMap::new();
    let mut found = HashSet::new();
    let mut out = spirv[..5].to_vec();
    let (mut rest, mut n) = (&spirv[5..], 0);
    while let Some(first) = rest.first() {
        let count = (first >> 16) as usize;
        if count == 0 || count > rest.len() {
            return Err(bad("an instruction of a wrong length"));
        }
        let (code, more) = rest.split_at(count);
        rest = more;
        let at = out.len();
        out.extend_from_slice(code);
        match (first & 0xffff, &code[1..]) {
            (DECORATE, [id, BINDING, binding]) if bindings.contains(binding) => {
                bound.insert(*id, *binding);
            }
            (VARIABLE, [_, id, ..]) => {
                if let Some(b) = bound.get(id) {
                    from.insert(*id, *b);
                }
            }
            (op, [_, id, base, ..]) if ACCESS_CHAINS.contains(&op) => {
                if let Some(b) = from.get(base).copied() {
                    from.insert(*id, b);
                }
            }
            (LOAD, [_, _, pointer, operands @ ..]) => {
                let Some(b) = from.get(pointer) else { continue };
                if operands.is_empty() {
                    out.push(NONTEMPORAL);
                    out[at] = (count as u32 + 1) << 16 | LOAD;
                } else {
                    // It has no operand of its own, so those of other bits stay in place.
                    out[at + 4] |= NONTEMPORAL;
                }
                found.insert(*b);
                n += 1;
            }
            // Copies of a pointer, calls and choices between two.
            (57 | 67 | 83 | 169 | 245, ids) if ids.iter().any(|i| from.contains_key(i)) => {
                return Err(bad("a pointer to weights that is not followed"));
            }
            _ => {}
        }
    }
    if let Some(b) = bindings.iter().find(|b| !found.contains(*b)) {
        return Err(bad(&format!("nothing is loaded from binding {b}")));
    }
    *spirv = out;
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op(code: u32, words: &[u32]) -> Vec<u32> {
        let mut v = vec![(words.len() as u32 + 1) << 16 | code];
        v.extend(words);
        v
    }

    /// Two buffers and a variable of the function, each loaded through a chain.
    fn module(more: &[Vec<u32>]) -> Vec<u32> {
        let mut v = vec![0x0723_0203, 0x0001_0300, 0, 100, 0];
        for code in [
            op(DECORATE, &[10, BINDING, 1]),
            op(DECORATE, &[11, BINDING, 2]),
            op(VARIABLE, &[1, 10, 12]),
            op(VARIABLE, &[1, 11, 12]),
            op(VARIABLE, &[1, 12, 7]),
            op(65, &[2, 20, 10, 5, 6]),
            op(65, &[2, 21, 11, 5, 6]),
            op(LOAD, &[3, 30, 20]),
            op(LOAD, &[3, 31, 21]),
            op(LOAD, &[3, 32, 12]),
            // With an alignment.
            op(LOAD, &[3, 33, 20, 2, 16]),
        ]
        .iter()
        .chain(more)
        {
            v.extend(code);
        }
        v
    }

    fn loads(spirv: &[u32]) -> Vec<Vec<u32>> {
        let mut out = Vec::new();
        let mut rest = &spirv[5..];
        while let Some(first) = rest.first() {
            let (code, more) = rest.split_at((first >> 16) as usize);
            if first & 0xffff == LOAD {
                out.push(code[2..].to_vec());
            }
            rest = more;
        }
        out
    }

    #[test]
    fn only_loads_of_the_named_bindings_get_the_hint() {
        let mut m = module(&[]);
        assert_eq!(hint(&mut m, &[1]).unwrap(), 2);
        let want: [&[u32]; 4] = [&[30, 20, 4], &[31, 21], &[32, 12], &[33, 20, 6, 16]];
        assert_eq!(loads(&m), want);
        // A second time changes nothing.
        let once = m.clone();
        hint(&mut m, &[1]).unwrap();
        assert_eq!(m, once);
        assert_eq!(hint(&mut module(&[]), &[1, 2]).unwrap(), 3);
    }

    #[test]
    fn what_it_cannot_follow_is_refused() {
        for (more, bindings) in [
            (vec![], &[3][..]),
            (vec![op(83, &[2, 40, 20])], &[1]),
            (vec![vec![0]], &[1]),
        ] {
            let mut m = module(&more);
            let before = m.clone();
            assert!(hint(&mut m, bindings).is_err());
            assert_eq!(m, before);
        }
    }

    #[test]
    fn a_source_changes_in_its_comments_only() {
        let g =
            "#version 450\n// generated kernel: mixer-input/r2/g8-p2-joined/x\nvoid main() {}\n";
        let s = streamed(g).unwrap();
        assert!(s.contains("// generated kernel: mixer-input/r2/g8-p2-joined/x/stream\n"));
        assert_eq!(listed(&s), Some(vec![1, 2]));
        let code = |t: &str| -> Vec<String> {
            let lines = t.lines().filter(|l| !l.starts_with("//"));
            lines.map(str::to_owned).collect()
        };
        assert_eq!(code(&s), code(g));
        assert_eq!(listed(g), None);
        assert_eq!(weights("mixer-input/r2/g8-p2/x"), Some(&[1][..]));
        for other in [
            "attn-chunk/x",
            "gdp-quad/r2",
            "pf16/x",
            "head-logits/a/r1/list/strict",
            "draft-panel-v1/final/x",
        ] {
            assert_eq!(
                streamed(&g.replace("mixer-input/r2/g8-p2-joined/x", other)),
                None
            );
        }
        assert_eq!(streamed("void main() {}\n"), None);
    }

    /// With the compiler: the translated module differs from the one without in nothing but the
    /// bits, and is valid where `spirv-val` can be asked.
    #[test]
    fn a_translated_kernel_gets_the_bits_and_nothing_else() {
        let Some(mut k) = crate::kernels::for_test("a_translated_kernel_gets_the_bits") else {
            return;
        };
        let g = "#version 450\n// generated kernel: dense/x\nlayout(local_size_x = 64) in;\n\
                 layout(std430, binding = 1) readonly buffer A { uint w[]; } W;\n\
                 layout(std430, binding = 2) readonly buffer B { uint x[]; } X;\n\
                 layout(std430, binding = 3) writeonly buffer C { uint y[]; } Y;\n\
                 void main() { uint i = gl_GlobalInvocationID.x; Y.y[i] = W.w[i] * X.x[i]; }\n";
        let plain = k.compiler.spirv(g).unwrap();
        k.compiler.set_weight_stream(true);
        let made = k.compiler.spirv(g).unwrap();
        let mut want = plain.clone();
        assert_eq!(hint(&mut want, &[1]).unwrap(), 1);
        assert!(made == want && made != plain);
        let file = std::env::temp_dir().join(format!("moe-stream-{}.spv", std::process::id()));
        let bytes: Vec<u8> = made.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&file, bytes).unwrap();
        let mut val = std::process::Command::new("spirv-val");
        match val.args(["--target-env", "vulkan1.1"]).arg(&file).output() {
            Ok(o) => assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr)),
            Err(_) => eprintln!("no `spirv-val`: the module was not validated"),
        }
        let _ = std::fs::remove_file(&file);
    }
}
