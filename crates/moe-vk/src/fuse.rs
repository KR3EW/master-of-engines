//! The products of the write path with one multiply-add per weight instead of a multiplication
//! and an addition (`mul_add = fma` in a kernel tuning, [`crate::variant8::FastChoice::mul_add`]).
//!
//! The kernels of one product at different row counts give the same bits because all of them do
//! the same operations in the same order. That stays true if the same pair becomes one operation
//! in every one of them; the bits themselves are others, since a fused multiply-add rounds once.
//! So the switch covers whole families: the dense products of the trunk and of the draft block,
//! and both products of the experts. The head, the attention sums, the recurrent state and the
//! prompt path keep their operations.
//!
//! The rewriting works on the source of a kernel, in the one place all of them pass
//! ([`crate::compile::Compiler::spirv`]), and refuses a kernel of these families in which it does
//! not find every product: a kernel left behind would write other tokens at its row count.
//! For the same reason it refuses a kernel that multiplies like them and is in neither of the
//! two lists below. A new form of a product has to be put into one of them.

use crate::error::{Error, Result};

/// First parts of the names of the kernels it covers.
const FAMILIES: [&str; 15] = [
    "trunk-prod/",
    "trunk-dual/",
    "dense/",
    "mixer-input/",
    "joined-input/",
    "expert-up/",
    "expert-down/",
    "expert-pair/",
    "variant2/up-",
    "variant2/down-",
    "variant2/fused-",
    "variant/expert-up-lane/",
    "variant/expert-down-cols/",
    "variant/expert-fused64/",
    "variant3/dense/",
];

/// First parts of the names of kernels with sums of products that stay as they are, in every
/// form and at every number of rows: attention and its indexer, the logits, the recurrent
/// state, the draft panel, and what reads prompts.
const APART: [&str; 12] = [
    "attn-",
    "variant7/",
    "idx-",
    "index-",
    "head-",
    "variant5/head-logits/",
    "gdp-",
    "variant3/gdp-state/",
    "draft-panel-",
    "pf-",
    "pf16/",
    "pdense-",
];

/// Marks of a kernel that takes the codes of a weight matrix apart.
const DECODERS: [&str; 3] = ["DEC4", "DEC8", "BLOCK_SCALE"];

thread_local! {
    /// For tests: what this thread forgets, and how many kernels that were so far.
    static FORGOTTEN: std::cell::Cell<(Option<&'static str>, usize)> =
        const { std::cell::Cell::new((None, 0)) };
}

/// For tests of the comparisons: covered kernels with `part` in their names keep their two
/// operations on this thread, without a word, as if nobody had thought of them. Returns how
/// many were left out since the last call.
#[doc(hidden)]
pub fn forget(part: Option<&'static str>) -> usize {
    FORGOTTEN.replace((part, 0)).1
}

/// Name of a generated kernel, from its first lines.
fn name(glsl: &str) -> Option<&str> {
    glsl.lines()
        .find_map(|l| l.strip_prefix("// generated kernel: "))
        .map(str::trim)
}

/// Whether the kernel belongs to the products of the write path.
pub fn covers(glsl: &str) -> bool {
    name(glsl).is_some_and(|n| FAMILIES.iter().any(|f| n.starts_with(f)))
}

/// The two factors of `A * B`; `None` for anything else. Indices multiply too, so only what
/// stands outside of all brackets counts.
fn factors(value: &str) -> Option<(&str, &str)> {
    let (mut depth, mut at) = (0i32, None);
    for (i, c) in value.char_indices() {
        match c {
            '(' | '[' => depth += 1,
            ')' | ']' => depth -= 1,
            '*' if depth == 0 && at.is_none() => at = Some(i),
            '*' | '+' | '-' | '/' | '?' | ',' if depth == 0 => return None,
            _ => {}
        }
    }
    let at = at?;
    Some((value[..at].trim(), value[at + 1..].trim()))
}

/// `N = A * B` of a statement that declares a vector product.
fn product(line: &str) -> Option<(&str, &str, &str)> {
    let line = line.trim_start();
    let rest = line
        .strip_prefix("PREC vec4 ")
        .or_else(|| line.strip_prefix("precise vec4 "))?;
    let (name, value) = rest.split_once('=')?;
    let (a, b) = factors(value.trim().strip_suffix(';')?)?;
    // The scale of a block is applied once per 32 columns, in some kernels to four rows at a
    // time and in others to one: it stays a step of its own in all of them.
    (!name.trim().starts_with("scaled")).then(|| (name.trim(), a, b))
}

/// `T` of `T += N;`.
fn target<'a>(line: &'a str, n: &str) -> Option<&'a str> {
    let (to, added) = line.trim().split_once("+=")?;
    (added.trim().strip_suffix(';')?.trim() == n).then(|| to.trim())
}

/// The source with every product fused into its sum, and how many there were.
fn rewrite(glsl: &str) -> (String, usize) {
    let lines: Vec<&str> = glsl.lines().collect();
    // A macro goes on behind the backslash; it is put back.
    let cut = |l: &'_ str| -> (String, &'static str) {
        match l.trim_end().strip_suffix('\\') {
            Some(code) => (code.trim_end().to_owned(), " \\"),
            None => (l.trim_end().to_owned(), ""),
        }
    };
    let mut out = String::with_capacity(glsl.len() + 64);
    let mut fused = 0;
    let mut i = 0;
    while i < lines.len() {
        let (line, more) = cut(lines[i]);
        // Declarations of products, then as many sums in the same order.
        let mut n = 0;
        while i + n < lines.len() && product(&cut(lines[i + n]).0).is_some() {
            n += 1;
        }
        // Not every declared product is summed: the last ones before the sums are.
        let sums = (1..=n).rev().find(|&k| {
            (0..k).all(|j| {
                let of = cut(lines[i + n - k + j]).0;
                let sum = lines.get(i + n + j).map(|l| cut(l).0);
                match (product(&of), sum) {
                    (Some((name, ..)), Some(sum)) => target(&sum, name).is_some(),
                    _ => false,
                }
            })
        });
        if let Some(k) = sums {
            for l in &lines[i..i + n - k] {
                out.push_str(l);
                out.push('\n');
            }
            for j in 0..k {
                let (of, more) = cut(lines[i + n - k + j]);
                let sum = cut(lines[i + n + j]).0;
                if let Some((name, a, b)) = product(&of)
                    && let Some(to) = target(&sum, name)
                {
                    out.push_str(&format!("{to} = fma({a}, {b}, {to});{more}\n"));
                    fused += 1;
                }
            }
            i += n + k;
            continue;
        }
        // `T+=A*activation;`
        let short = line.trim().split_once("+=").and_then(|(to, value)| {
            let a = value.strip_suffix("*activation;")?;
            Some((to.trim(), a.trim()))
        });
        if let Some((to, a)) = short {
            out.push_str(&format!("{to} = fma({a}, activation, {to});{more}\n"));
            fused += 1;
        } else {
            out.push_str(lines[i]);
            out.push('\n');
        }
        i += 1;
    }
    (out, fused)
}

/// The source to translate instead of `glsl`; `None` for a kernel it does not cover.
///
/// # Errors
/// A kernel of the covered families without a product, or with one that is still apart; a
/// kernel outside of them with products of weights that nobody decided about.
pub fn fused(glsl: &str) -> Result<Option<String>> {
    let id = name(glsl).unwrap_or_default();
    let (part, left) = FORGOTTEN.get();
    if part.is_some_and(|p| covers(glsl) && id.contains(p)) {
        FORGOTTEN.set((part, left + 1));
        return Ok(None);
    }
    let (out, n) = rewrite(glsl);
    if !covers(glsl) {
        let weights = n > 0 || DECODERS.iter().any(|d| glsl.contains(d));
        if weights && !APART.iter().any(|f| id.starts_with(f)) {
            return Err(Error::Plan(format!(
                "kernel tuning: `mul_add` does not know `{id}`: a product left as it is would \
                 round otherwise than its other forms"
            )));
        }
        return Ok(None);
    }
    // A vector product that is added somewhere else than where it is looked for.
    let apart = out.lines().find(|l| {
        let l = l.trim().trim_end_matches('\\').trim_end();
        product(l).is_some_and(|(name, ..)| {
            let sum = [format!("+= {name};"), format!("+={name};")];
            out.lines()
                .any(|m| sum.iter().any(|s| m.contains(s.as_str())))
        }) || l.ends_with("*activation;")
    });
    if n == 0 || apart.is_some() {
        return Err(Error::Plan(format!(
            "kernel tuning: `mul_add` finds {n} products in `{id}`{}",
            apart.map_or(String::new(), |l| format!(" and leaves `{}`", l.trim()))
        )));
    }
    Ok(Some(out.replacen(id, &format!("{id}/fma"), 1)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kernel(name: &str, body: &str) -> String {
        format!("#version 450\n// generated kernel: {name}\nvoid main() {{\n{body}}}\n")
    }

    #[test]
    fn a_product_and_its_sum_become_one_operation() {
        // The forms the generators write: one after the other, two and two, in a macro, with a
        // name of its own for the activation. Indices multiply too.
        for (name, body, sums) in [
            (
                "dense/x/r2",
                "  PREC vec4 prod = v * X.x[xb[n] + k * 8u + j];\n  t[n] += prod;\n",
                &["t[n] = fma(v, X.x[xb[n] + k * 8u + j], t[n]);"][..],
            ),
            (
                "expert-down/x",
                "PREC vec4 vlo = dlo * sclo;\nPREC vec4 plo = h * vlo;\nPREC vec4 phi = h * vhi;\n\
                 lo[n] += plo;\nhi[n] += phi;\n",
                &[
                    "PREC vec4 vlo = dlo * sclo;",
                    "lo[n] = fma(h, vlo, lo[n]);",
                    "hi[n] = fma(h, vhi, hi[n]);",
                ],
            ),
            (
                "variant2/up-t64/x",
                "PREC vec4 prod_ = vv_[hh_] * XV(n_, (K) * 8u + j_); \\\nt_[n_] += prod_; \\\n} \\\n",
                &["t_[n_] = fma(vv_[hh_], XV(n_, (K) * 8u + j_), t_[n_]); \\"],
            ),
            (
                "joined-input/x",
                "t[R+n]+=vb*activation;\n",
                &["t[R+n] = fma(vb, activation, t[R+n]);"],
            ),
        ] {
            let out = fused(&kernel(name, body)).unwrap().unwrap();
            for sum in sums {
                assert!(out.contains(sum), "{name}: {out}");
            }
            assert!(out.contains(&format!("// generated kernel: {name}/fma")));
            assert!(!out.contains("+="), "{name}: {out}");
        }
    }

    #[test]
    fn a_kernel_is_covered_as_a_whole_or_not_at_all() {
        let sum = "PREC vec4 prod = v * x;\nt += prod;\n";
        for other in ["head-logits/x", "attn-sum/x", "pf16/x", "gdp-quad/r2"] {
            assert_eq!(fused(&kernel(other, sum)).unwrap(), None);
        }
        // Nothing to decide about: no name, no product.
        assert_eq!(fused("no name at all").unwrap(), None);
        assert_eq!(fused(&kernel("router/x", "a = b;\n")).unwrap(), None);
        // A form nobody thought of: refused, whether its products look like the others or not.
        for body in [sum, "x += int_at(k) * BLOCK_SCALE(sb, k);\n"] {
            let e = fused(&kernel("new-form/x", body)).unwrap_err().to_string();
            assert!(e.contains("new-form/x"), "{e}");
        }
        // The scale of a block stays apart, for four rows at a time as for one.
        let scale = "PREC vec4 scaled = sc * blocksum;\nacc += scaled;\n";
        let out = fused(&kernel("trunk-prod/x", &format!("{sum}{scale}")));
        assert!(out.unwrap().unwrap().contains(scale));
        // No product, and a product whose sum stands elsewhere: refused, not passed on.
        for body in [
            "t += prod;\n".to_owned(),
            format!("{sum}PREC vec4 late = v * y;\nif (n > 0u) continue;\nt += late;\n"),
        ] {
            let e = fused(&kernel("trunk-prod/x", &body))
                .unwrap_err()
                .to_string();
            assert!(e.contains("trunk-prod/x"), "{e}");
        }
    }
}
