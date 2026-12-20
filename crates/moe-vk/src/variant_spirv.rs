//! A static look at a SPIR-V module: how many instructions of which kind,
//! counted per vector component (an addition of two `vec4` counts four).
//!
//! The counts are static (an unrolled loop counts once per copy, a loop
//! that stays a loop counts once); they compare variants of the same kernel,
//! they are not a run-time measurement.

use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};

/// Instruction classes.
const CLASSES: [&str; 9] = [
    "float", "int", "bits", "convert", "compare", "load", "store", "atomic", "barrier",
];

fn class(op: u32) -> Option<usize> {
    Some(match op {
        // FNegate, FAdd, FSub, FMul, FDiv, FRem, FMod, VectorTimesScalar, Dot
        127 | 129 | 131 | 133 | 136 | 140 | 141 | 142 | 148 => 0,
        // SNegate, IAdd, ISub, IMul, UDiv, SDiv, UMod, SRem, SMod
        126 | 128 | 130 | 132 | 134 | 135 | 137 | 138 | 139 => 1,
        // shifts, bitwise, Not, BitFieldInsert/Extract, BitReverse, BitCount
        194..=205 => 2,
        // ConvertFToU .. ConvertUToF, UConvert, SConvert, FConvert, Bitcast
        109..=115 | 124 => 3,
        // LogicalEqual .. Select, integer and float comparisons
        164..=191 => 4,
        61 => 5,
        62 => 6,
        227..=242 => 7,
        224 | 225 => 8,
        _ => return None,
    })
}

/// Static instruction counts of a module by class, per vector component;
/// `ext` counts extended instructions (`fma`, `findLSB`, `min`, ...).
pub fn histogram(words: &[u32]) -> BTreeMap<&'static str, u64> {
    let mut out: BTreeMap<&'static str, u64> = CLASSES.iter().map(|c| (*c, 0)).collect();
    out.insert("ext", 0);
    out.insert("total", 0);
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return out;
    }
    // Component count of every vector type (OpTypeVector = 23).
    let mut width: HashMap<u32, u64> = HashMap::new();
    let mut i = 5;
    while i < words.len() {
        let n = (words[i] >> 16) as usize;
        let op = words[i] & 0xFFFF;
        if n == 0 || i + n > words.len() {
            break;
        }
        if op == 23 && n >= 4 {
            width.insert(words[i + 1], u64::from(words[i + 3]));
        }
        let comps = |w: &HashMap<u32, u64>| -> u64 {
            if n >= 2 {
                w.get(&words[i + 1]).copied().unwrap_or(1)
            } else {
                1
            }
        };
        if let Some(c) = class(op) {
            let k = comps(&width);
            *out.get_mut(CLASSES[c]).expect("class") += k;
            *out.get_mut("total").expect("total") += k;
        } else if op == 12 {
            let k = comps(&width);
            *out.get_mut("ext").expect("ext") += k;
            *out.get_mut("total").expect("total") += k;
        }
        i += n;
    }
    out
}

/// [`histogram`] as JSON.
pub fn histogram_json(words: &[u32]) -> Value {
    json!(histogram(words))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_garbage() {
        assert_eq!(histogram(&[1, 2, 3])["total"], 0);
    }
}
