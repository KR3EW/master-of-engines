//! Rows of the matrix operands in workgroup memory a multiple of 16 bytes apart
//! (`prefill.even_rows` in the device profile).
//!
//! Vulkan asks for it: the pointer and the stride of a cooperative matrix load must be aligned to
//! 16 bytes, or to a row of the matrix if that is smaller
//! (VUID-RuntimeSpirv-OpCooperativeMatrixLoadKHR-08986). The products of the prompt path stage
//! their operands in rows with 8 spare bytes, so that consecutive rows start in different banks:
//! 72, 136 or 264 bytes apart. With the switch the spare part has 16 bytes.
//!
//! Only the distance between two rows changes. A row is written and read through the same
//! constant, and what is written stays shorter than it, so every product has the same operands in
//! the same order and gives the same bits.
//!
//! The rewriting works on the source of a kernel, in the one place all kernels with matrix
//! instructions pass ([`crate::prefill::f16::spirv`]), and refuses a distance it cannot make even.

use crate::error::{Error, Result};

/// At the end of the name of a kernel whose source this changed.
pub const MARK: &str = "/even";

/// Row distances counted in vectors of four FP16 values (8 bytes): an even number is a multiple of
/// 16 bytes.
const VECTORS: [&str; 2] = ["KP4", "MP4"];

/// Row distances counted in FP16 values, as the sources write them and as they have to be.
const HALVES: [(&str, &str); 2] = [
    ("#define WSTR (KDW + 4u)", "#define WSTR (KDW + 8u)"),
    ("#define ASTR (KDA + 4u)", "#define ASTR (KDA + 8u)"),
];

/// The source with even row distances; `None` if nothing changes.
pub fn even(glsl: &str) -> Result<Option<String>> {
    if !glsl.contains("coopMatLoad(") {
        return Ok(None);
    }
    let mut changed = false;
    let mut out = String::with_capacity(glsl.len() + 8);
    for line in glsl.split_inclusive('\n') {
        let text = line.trim_end();
        if let Some((from, to)) = HALVES
            .iter()
            .find(|(from, to)| text == *from || text == *to)
        {
            out.push_str(to);
            out.push_str(&line[text.len()..]);
            changed |= text == *from;
            continue;
        }
        let mut words = text.split(' ');
        let name = match (words.next(), words.next()) {
            (Some("#define"), Some(name)) => name,
            _ => "",
        };
        if HALVES
            .iter()
            .any(|(from, _)| from.split(' ').nth(1) == Some(name))
        {
            return Err(unknown(text));
        }
        if !VECTORS.contains(&name) {
            out.push_str(line);
            continue;
        }
        let value: u32 = words
            .next()
            .and_then(|v| v.strip_suffix('u').unwrap_or(v).parse().ok())
            .filter(|_| words.next().is_none())
            .ok_or_else(|| unknown(text))?;
        if value.is_multiple_of(2) {
            out.push_str(line);
        } else {
            out.push_str(&format!("#define {name} {}u", value + 1));
            out.push_str(&line[text.len()..]);
            changed = true;
        }
    }
    Ok(changed.then_some(out))
}

fn unknown(line: &str) -> Error {
    Error::Plan(format!(
        "`even_rows` does not know the row distance `{line}`"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn odd_distances_grow_and_even_ones_stay() {
        let g = "#define KP4 17u\n#define MP4 34u\n#define KD 64u\ncoopMatLoad(a);\n";
        let e = even(g).unwrap().unwrap();
        assert_eq!(
            e,
            "#define KP4 18u\n#define MP4 34u\n#define KD 64u\ncoopMatLoad(a);\n"
        );
        assert_eq!(even(&e).unwrap(), None);
        let g = "#define WSTR (KDW + 4u)\n#define ASTR (KDA + 4u)\ncoopMatLoad(a);\n";
        let e = even(g).unwrap().unwrap();
        assert!(e.contains("(KDW + 8u)") && e.contains("(KDA + 8u)"));
        assert_eq!(even(&e).unwrap(), None);
    }

    #[test]
    fn kernels_without_matrix_loads_stay() {
        assert_eq!(even("#define KP4 17u\n#define WSTR 9u\n").unwrap(), None);
    }

    #[test]
    fn a_distance_written_in_another_way_is_refused() {
        for line in ["#define KP4 (KD / 4u + 1u)", "#define WSTR (KDW + 12u)"] {
            assert!(even(&format!("{line}\ncoopMatLoad(a);\n")).is_err());
        }
    }
}
