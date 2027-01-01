//! Whether the matrix loads and stores of a module keep to what Vulkan asks of their addresses.
//!
//! The pointer and the distance between two rows must be a multiple of 16 bytes, or of a row of
//! the matrix if that is smaller (VUID-RuntimeSpirv-OpCooperativeMatrixLoadKHR-08986, for loads
//! and stores). A driver may compute something else otherwise, and none has to say so.
//!
//! Both follow from constants, from the numbers of the lane and the workgroup, and from push
//! constants. [`rows`] takes from the SPIR-V what is certain about their divisors. Either no push
//! constants make every address right ([`Rows::odd`]), or it is enough that those of
//! [`Rows::words`] are multiples of four. The table of the device profile keeps both for every
//! module, and `moe kernels` compares it with every dispatch it records.
//!
//! Addresses count from the start of the buffer or of the array in workgroup memory. Where such an
//! array begins is up to the driver.

use std::collections::{BTreeSet, HashMap};

use crate::device::PC_WORDS;

/// The capability of a module with matrix instructions.
pub const CAPABILITY: u32 = 6022;

/// What a module with matrix loads or stores asks for.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Rows {
    /// An address or a distance is not known to be a multiple of 16 bytes, whatever the push
    /// constants are.
    pub odd: bool,
    /// The push constants that have to be multiples of four, as bits.
    pub words: u16,
}

/// Zero bits at the end of a value that is zero.
const ALL: u32 = 32;

const FUNCTION: u32 = 7;
const PRIVATE: u32 = 6;
const PUSH_CONSTANT: u32 = 9;

struct Module<'a> {
    code: Vec<(u32, &'a [u32])>,
    /// Instruction by its result.
    made: HashMap<u32, usize>,
    /// Variables whose value is followed: only loaded and stored as a whole.
    local: BTreeSet<u32>,
}

/// Place of the result among the words behind the opcode, for the instructions looked at here.
fn result(op: u32) -> Option<usize> {
    match op {
        19..=33 | 4456 => Some(0),
        43
        | 46
        | 59
        | 61
        | 65
        | 66
        | 83
        | 124
        | 128
        | 130
        | 132
        | 134
        | 137
        | 169
        | 194..=199
        | 245
        | 4457 => Some(1),
        _ => None,
    }
}

impl<'a> Module<'a> {
    fn read(spirv: &'a [u32]) -> Option<Module<'a>> {
        if spirv.len() < 5 || spirv[0] != 0x0723_0203 {
            return None;
        }
        let mut code = Vec::new();
        let mut rest = &spirv[5..];
        while let Some(first) = rest.first() {
            let count = (first >> 16) as usize;
            if count == 0 || count > rest.len() {
                return None;
            }
            code.push((first & 0xffff, &rest[1..count]));
            rest = &rest[count..];
        }
        let mut made = HashMap::new();
        let mut local = BTreeSet::new();
        for (i, (op, a)) in code.iter().enumerate() {
            if let Some(id) = result(*op).and_then(|at| a.get(at)) {
                made.insert(*id, i);
            }
            if *op == 59 && a.len() >= 3 && matches!(a[2], FUNCTION | PRIVATE) {
                local.insert(a[1]);
            }
        }
        for (op, a) in &code {
            let whole: &[usize] = match op {
                61 => &[2],
                62 => &[0],
                // Names, decorations, constants and what takes numbers beside ids.
                3..=11 | 14..=33 | 43 | 59 | 71 | 72 | 79 | 81 | 82 | 246..=248 => continue,
                _ => &[],
            };
            for (i, id) in a.iter().enumerate() {
                if !whole.contains(&i) {
                    local.remove(id);
                }
            }
        }
        Some(Module { code, made, local })
    }

    fn of(&self, id: u32) -> Option<(u32, &'a [u32])> {
        self.made.get(&id).map(|i| self.code[*i])
    }

    fn constant(&self, id: u32) -> Option<u32> {
        match self.of(id)? {
            (43, [_, _, value]) => Some(*value),
            (46, _) => Some(0),
            _ => None,
        }
    }

    /// The push constant a pointer leads to.
    fn push_constant(&self, pointer: u32) -> Option<usize> {
        let (65 | 66, [_, _, base, member, word]) = self.of(pointer)? else {
            return None;
        };
        let (59, [_, _, PUSH_CONSTANT, ..]) = self.of(*base)? else {
            return None;
        };
        let word = self.constant(*word)? as usize;
        (self.constant(*member) == Some(0) && word < PC_WORDS).then_some(word)
    }

    /// Bytes of a number or a vector.
    fn size(&self, kind: u32) -> Option<u32> {
        match self.of(kind)? {
            (21 | 22, [_, bits, ..]) => Some(bits / 8),
            (23, [_, part, n]) => Some(self.size(*part)? * n),
            _ => None,
        }
    }

    /// Zero bits at the end of every integer, if the push constants `four` are multiples of
    /// four and nothing is known of the others. Starts from the most there can be and takes away
    /// until nothing changes, so what is left holds in loops too.
    fn zeros(&self, four: u16) -> HashMap<u32, u32> {
        let mut z: HashMap<u32, u32> = HashMap::new();
        let mut changed = true;
        while changed {
            changed = false;
            for (op, a) in &self.code {
                let get = |id: u32| {
                    z.get(&id).copied().unwrap_or(match self.made.get(&id) {
                        // Not looked at yet.
                        Some(i) if follows(self.code[*i].0) => ALL,
                        _ => 0,
                    })
                };
                let (id, value) = match (*op, *a) {
                    (43, [_, id, value]) => (*id, value.trailing_zeros()),
                    (46, [_, id]) => (*id, ALL),
                    (83 | 124, [_, id, x]) => (*id, get(*x)),
                    (128 | 130, [_, id, x, y]) | (197, [_, id, x, y]) => {
                        (*id, get(*x).min(get(*y)))
                    }
                    (169, [_, id, _, x, y]) => (*id, get(*x).min(get(*y))),
                    (132, [_, id, x, y]) => (*id, (get(*x) + get(*y)).min(ALL)),
                    (199, [_, id, x, y]) => (*id, get(*x).max(get(*y))),
                    (137, [_, id, x, y]) => (*id, get(*x).min(get(*y))),
                    (196, [_, id, x, by]) => {
                        let by = self.constant(*by).unwrap_or(0);
                        (*id, (get(*x) + by.min(ALL)).min(ALL))
                    }
                    (194 | 195, [_, id, x, by]) => (*id, less(get(*x), self.constant(*by))),
                    (134, [_, id, x, by]) => {
                        let by = self.constant(*by).filter(|c| c.is_power_of_two());
                        (*id, less(get(*x), by.map(u32::trailing_zeros)))
                    }
                    (245, [_, id, from @ ..]) => {
                        let from = from.iter().step_by(2).map(|x| get(*x));
                        (*id, from.min().unwrap_or(0))
                    }
                    (61, [_, id, from, ..]) => (
                        *id,
                        match self.push_constant(*from) {
                            Some(w) if four >> w & 1 == 1 => 2,
                            None if self.local.contains(from) => get(*from),
                            _ => 0,
                        },
                    ),
                    // The value a variable begins with.
                    (59, [_, id, _, first]) if self.local.contains(id) => (*id, get(*first)),
                    (62, [to, x, ..]) if self.local.contains(to) => (*to, get(*x)),
                    // In a form this does not know, such as a constant of 64 bits.
                    (op, [_, id, ..]) if op != 59 && follows(op) => (*id, 0),
                    _ => continue,
                };
                let old = z.get(&id).copied().unwrap_or(ALL);
                if value < old || !z.contains_key(&id) {
                    changed |= value < old;
                    z.insert(id, value.min(old));
                }
            }
        }
        z
    }

    /// The matrix loads and stores whose pointer or distance is not known to be right.
    fn faults(&self, four: u16) -> BTreeSet<usize> {
        let z = self.zeros(four);
        let known = |id: u32| z.get(&id).copied().unwrap_or(0);
        let mut out = BTreeSet::new();
        for (i, (op, a)) in self.code.iter().enumerate() {
            let fine = match (*op, *a) {
                (4457, [kind, _, pointer, layout, stride, ..]) => {
                    self.fine(*kind, *pointer, *layout, *stride, &known)
                }
                (4458, [pointer, object, layout, stride, ..]) => self
                    .kind(*object)
                    .and_then(|kind| self.fine(kind, *pointer, *layout, *stride, &known)),
                // Without a distance: nothing here is made that way.
                (4457 | 4458, _) => None,
                _ => continue,
            };
            if fine != Some(true) {
                out.insert(i);
            }
        }
        out
    }

    /// Type of a value, whatever instruction made it.
    fn kind(&self, id: u32) -> Option<u32> {
        let made = |(_, a): &&(u32, &'a [u32])| {
            a.get(1) == Some(&id) && matches!(self.of(a[0]), Some((4456, _)))
        };
        self.code.iter().find(made).map(|(_, a)| a[0])
    }

    fn fine(
        &self,
        kind: u32,
        pointer: u32,
        layout: u32,
        stride: u32,
        known: &dyn Fn(u32) -> u32,
    ) -> Option<bool> {
        let (4456, [_, part, _, rows, columns, _]) = self.of(kind)? else {
            return None;
        };
        let row = match self.constant(layout)? {
            0 => columns,
            1 => rows,
            _ => return None,
        };
        let need = (self.constant(*row)? * self.size(*part)?).min(16);
        let (65 | 66, [to, _, _, before @ .., last]) = self.of(pointer)? else {
            return None;
        };
        // Whatever lies in front of the array would count too.
        if before.iter().any(|i| self.constant(*i) != Some(0)) {
            return None;
        }
        let (32, [_, _, element]) = self.of(*to)? else {
            return None;
        };
        let element = self.size(*element)?;
        let zeros = |id: u32| known(id) + element.trailing_zeros();
        let right = need.is_power_of_two() && element.is_power_of_two();
        let need = need.trailing_zeros();
        Some(right && zeros(*last) >= need && zeros(stride) >= need)
    }
}

/// Whether [`Module::zeros`] follows the result of an instruction.
fn follows(op: u32) -> bool {
    matches!(
        op,
        43 | 46 | 59 | 61 | 83 | 124 | 128 | 130 | 132 | 134 | 137 | 169 | 194..=197 | 199 | 245
    )
}

/// Zero bits after a shift to the right; `None`: nobody knows how far.
fn less(zeros: u32, by: Option<u32>) -> u32 {
    match by {
        _ if zeros == ALL => ALL,
        Some(by) => zeros.saturating_sub(by),
        None => 0,
    }
}

/// What the matrix loads and stores of a module ask for; `None` if it has none. A module that
/// cannot be read counts as wrong.
pub fn rows(spirv: &[u32]) -> Option<Rows> {
    let Some(module) = Module::read(spirv) else {
        return Some(Rows {
            odd: true,
            words: 0,
        });
    };
    if !module.code.iter().any(|(op, _)| matches!(op, 4457 | 4458)) {
        return None;
    }
    let least = module.faults(u16::MAX);
    let mut words = 0;
    for w in 0..PC_WORDS {
        if module.faults(!(1 << w)) != least {
            words |= 1 << w;
        }
    }
    // Each alone is needed; if they are not enough together, all are asked for.
    if module.faults(words) != least {
        words = u16::MAX;
    }
    Some(Rows {
        odd: !least.is_empty(),
        words,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A module with one array in workgroup memory (vectors of four FP16 values), push constants
    /// and one load of 16 x 16 FP16 values, whose place and distance `body` leaves in 50 and 51.
    fn module(body: &[(u32, &[u32])]) -> Vec<u32> {
        const CONSTANTS: [u32; 9] = [0, 1, 2, 3, 16, 17, 18, 64, 5];
        let mut code: Vec<(u32, Vec<u32>)> =
            vec![(21, vec![1, 32, 0]), (22, vec![2, 16]), (23, vec![3, 2, 4])];
        // Constant n of the list has the id 10 + n.
        for (id, value) in (10..).zip(CONSTANTS) {
            code.push((43, vec![1, id, value]));
        }
        code.extend([
            (4456, vec![4, 2, 13, 14, 14, 10]),
            (28, vec![5, 3, 17]),
            (32, vec![6, 4, 5]),
            (32, vec![7, 4, 3]),
            (59, vec![6, 30, 4]),
            (28, vec![20, 1, 14]),
            (30, vec![21, 20]),
            (32, vec![22, PUSH_CONSTANT, 21]),
            (32, vec![23, PUSH_CONSTANT, 1]),
            (59, vec![22, 31, PUSH_CONSTANT]),
            (32, vec![24, FUNCTION, 1]),
            (59, vec![24, 32, FUNCTION]),
        ]);
        code.extend(body.iter().map(|(op, a)| (*op, a.to_vec())));
        code.extend([(65, vec![7, 40, 30, 50]), (4457, vec![4, 41, 40, 10, 51])]);
        let mut out = vec![0x0723_0203, 0x0001_0600, 0, 100, 0];
        for (op, a) in code {
            out.push((a.len() as u32 + 1) << 16 | op);
            out.extend(a);
        }
        out
    }

    fn found(body: &[(u32, &[u32])]) -> (bool, u16) {
        let r = rows(&module(body)).unwrap();
        (r.odd, r.words)
    }

    const NUMBER_16: &[u32] = &[1, 50, 14];

    #[test]
    fn distances_of_whole_vectors_have_to_be_even() {
        // 17 vectors of 8 bytes are 136 bytes, 18 are 144.
        assert_eq!(found(&[(83, NUMBER_16), (83, &[1, 51, 15])]), (true, 0));
        assert_eq!(found(&[(83, NUMBER_16), (83, &[1, 51, 16])]), (false, 0));
        // The same for the place.
        assert_eq!(found(&[(83, &[1, 50, 15]), (83, &[1, 51, 16])]), (true, 0));
        // 5 * 2.
        assert_eq!(
            found(&[(132, &[1, 50, 18, 12]), (83, &[1, 51, 16])]),
            (false, 0)
        );
    }

    #[test]
    fn push_constants_are_asked_for() {
        // Word 3 is the distance, word 1 times 5 plus 16 the place.
        let body: [(u32, &[u32]); 6] = [
            (65, &[23, 60, 31, 10, 13]),
            (61, &[1, 51, 60]),
            (65, &[23, 61, 31, 10, 11]),
            (61, &[1, 62, 61]),
            (132, &[1, 63, 62, 18]),
            (128, &[1, 50, 63, 14]),
        ];
        assert_eq!(found(&body), (false, 0b1010));
        // Halved, a multiple of four is still even; divided by four it is anything.
        let halved: [(u32, &[u32]); 4] = [
            (65, &[23, 60, 31, 10, 13]),
            (61, &[1, 62, 60]),
            (194, &[1, 51, 62, 11]),
            (83, NUMBER_16),
        ];
        assert_eq!(found(&halved), (false, 0b1000));
        let quartered: [(u32, &[u32]); 4] = [
            (65, &[23, 60, 31, 10, 13]),
            (61, &[1, 62, 60]),
            (194, &[1, 51, 62, 12]),
            (83, NUMBER_16),
        ];
        assert_eq!(found(&quartered), (true, 0));
    }

    /// A variable has the least of what is ever written, also through itself.
    #[test]
    fn a_loop_keeps_only_what_every_round_keeps() {
        let grows = |by: u32| {
            found(&[
                (62, &[32, 10]),
                (61, &[1, 50, 32]),
                (128, &[1, 62, 50, by]),
                (62, &[32, 62]),
                (83, &[1, 51, 16]),
            ])
        };
        assert_eq!(grows(14), (false, 0));
        assert_eq!(grows(13), (true, 0));
        let shrinks: [(u32, &[u32]); 5] = [
            (62, &[32, 14]),
            (61, &[1, 50, 32]),
            (194, &[1, 62, 50, 11]),
            (62, &[32, 62]),
            (83, &[1, 51, 16]),
        ];
        assert_eq!(found(&shrinks), (true, 0));
        // An address handed on: anybody may write there.
        let handed: [(u32, &[u32]); 4] = [
            (62, &[32, 14]),
            (57, &[1, 62, 63, 32]),
            (61, &[1, 50, 32]),
            (83, &[1, 51, 16]),
        ];
        assert_eq!(found(&handed), (true, 0));
    }

    #[test]
    fn other_modules() {
        assert_eq!(rows(&crate::device::EMPTY_KERNEL), None);
        let cut = &module(&[(83, NUMBER_16), (83, &[1, 51, 16])])[..60];
        assert!(rows(cut).is_some_and(|r| r.odd));
        assert!(rows(&[]).is_some_and(|r| r.odd));
    }
}
