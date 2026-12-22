//! Edits the output makes more than once while it copies.
//!
//! Renaming a word or adding a field breaks the copied run at every place alike. After the
//! first of these breaks the change is known: `cut` tokens of the source became `put`. Where
//! the source comes to `cut` again, the same change is proposed instead of the source.
//!
//! One change is thin evidence, so three things speak against repeating it: every place where
//! the same tokens were copied unchanged, before the change and after it, judged by the longest
//! context in front that has been seen; and the proposals as a whole, which end as soon as more
//! of them were wrong than right. Proposals are verified like every draft.

use crate::model::Token;

/// Tokens in front of a change that are compared.
const CONTEXT: usize = 3;
/// Edits kept per conversation; the oldest goes first.
const EDITS: usize = 64;
/// Contexts kept per edit.
const FRONTS: usize = 16;
/// How far back unchanged places are counted when an edit is new, in tokens.
const BACK: usize = 4096;

#[derive(Debug)]
struct Edit {
    cut: Vec<Token>,
    put: Vec<Token>,
    /// By the length of the equal context: places changed like this, and left alone.
    seen: [(u32, u32); CONTEXT + 1],
    /// Tokens in front of the changed places, the last one first.
    fronts: Vec<[Token; CONTEXT]>,
}

impl Edit {
    /// Longest context in front of `at + 1` that an earlier place of this edit had.
    fn context(&self, source: &[Token], at: usize) -> usize {
        let equal = |f: &[Token; CONTEXT]| {
            (0..CONTEXT)
                .take_while(|&k| at >= k && source[at - k] == f[k])
                .count()
        };
        self.fronts.iter().map(equal).max().unwrap_or(0)
    }

    fn fits(&self, source: &[Token], at: usize) -> bool {
        source[at + 1..].starts_with(&self.cut)
    }

    fn left_alone(&mut self, source: &[Token], at: usize) {
        let context = self.context(source, at);
        for s in &mut self.seen[..=context] {
            s.1 += 1;
        }
    }

    fn changed(&mut self, source: &[Token], at: usize) {
        let context = self.context(source, at);
        for s in &mut self.seen[..=context] {
            s.0 += 1;
        }
        self.remember(source, at);
    }

    fn remember(&mut self, source: &[Token], at: usize) {
        if at + 1 >= CONTEXT && self.fronts.len() < FRONTS {
            let front = std::array::from_fn(|k| source[at - k]);
            if !self.fronts.contains(&front) {
                self.fronts.push(front);
            }
        }
    }
}

/// The next predicted token and the place reached with it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Step {
    pub token: Token,
    /// Source token the output is at.
    pub at: usize,
    /// Inside the new text of an edit: which one, and how many of its tokens are written.
    pub inside: Option<(usize, usize)>,
    /// The edit that begins with this token.
    begins: Option<usize>,
}

/// The edits of one conversation.
#[derive(Debug, Default)]
pub(crate) struct Edits {
    list: Vec<Edit>,
    /// Proposed repetitions that were right, and wrong.
    right: u32,
    wrong: u32,
}

impl Edits {
    /// The edit to repeat behind source token `at`.
    fn repeats(&self, source: &[Token], at: usize) -> Option<usize> {
        if self.wrong > self.right {
            return None;
        }
        self.list.iter().rposition(|e| {
            e.fits(source, at)
                && e.seen[..=e.context(source, at)]
                    .iter()
                    .rev()
                    .find(|s| s.0 + s.1 > 0)
                    .is_some_and(|s| s.0 > s.1)
        })
    }

    /// What follows source token `at`, or the part of an edit written so far.
    pub(crate) fn next(
        &self,
        source: &[Token],
        at: usize,
        inside: Option<(usize, usize)>,
    ) -> Option<Step> {
        let begins = match inside {
            Some(_) => None,
            None => self.repeats(source, at),
        };
        let mut at = at;
        if let Some((i, written)) = inside.or(begins.map(|i| (i, 0))) {
            let e = &self.list[i];
            if let Some(&token) = e.put.get(written) {
                return Some(Step {
                    token,
                    at,
                    inside: Some((i, written + 1)),
                    begins,
                });
            }
            at += e.cut.len();
        }
        source.get(at + 1).map(|&token| Step {
            token,
            at: at + 1,
            inside: None,
            begins,
        })
    }

    /// The output took `step` from source token `at`.
    pub(crate) fn followed(&mut self, source: &[Token], at: usize, step: &Step) {
        if let Some(i) = step.begins {
            self.right += 1;
            self.list[i].changed(source, at);
        } else if step.inside.is_none() && step.at == at + 1 {
            self.kept(source, at);
        }
    }

    /// The output copied the source behind `at` although an edit was proposed.
    pub(crate) fn refused(&mut self, source: &[Token], at: usize) {
        self.wrong += 1;
        self.kept(source, at);
    }

    fn kept(&mut self, source: &[Token], at: usize) {
        for e in &mut self.list {
            if e.fits(source, at) {
                e.left_alone(source, at);
            }
        }
    }

    /// Source token behind which the copy goes on after a wrong token.
    pub(crate) fn left(&self, at: usize, inside: Option<(usize, usize)>) -> usize {
        match inside {
            Some((i, written)) if written == self.list[i].put.len() => at + self.list[i].cut.len(),
            _ => at,
        }
    }

    /// Learns that `source[cut]` was replaced by `source[put]` (the output is part of the
    /// source) in a copy that began at source token `from`. No place inside an edit may be
    /// held across this call.
    pub(crate) fn learn(
        &mut self,
        source: &[Token],
        cut: std::ops::Range<usize>,
        put: std::ops::Range<usize>,
        from: usize,
    ) {
        if cut.start < CONTEXT || cut.end >= source.len() {
            return;
        }
        let at = cut.start - 1;
        let (mut old, mut new) = (source[cut.clone()].to_vec(), source[put].to_vec());
        if old.is_empty() {
            // Something was added: it belongs in front of the token that follows.
            old.push(source[cut.end]);
            new.push(source[cut.end]);
        }
        if let Some(e) = self.list.iter_mut().find(|e| e.cut == old && e.put == new) {
            e.changed(source, at);
            return;
        }
        let mut e = Edit {
            cut: old,
            put: new,
            seen: [(0, 0); CONTEXT + 1],
            fronts: Vec::new(),
        };
        e.remember(source, at);
        for before in from.max(at.saturating_sub(BACK)).max(CONTEXT)..at {
            if e.fits(source, before) {
                e.left_alone(source, before);
            }
        }
        for s in &mut e.seen {
            s.0 += 1;
        }
        if self.list.len() == EDITS {
            self.list.remove(0);
        }
        self.list.push(e);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `a b c X d ...`: the word at index 3 became `99 98`; the source holds it again.
    fn learned(tail: &[Token]) -> (Vec<Token>, Edits) {
        let mut source = vec![1, 2, 3, 50, 4, 5, 6];
        source.extend(tail);
        let put = source.len();
        source.extend([99, 98, 4, 5, 6]);
        let mut edits = Edits::default();
        edits.learn(&source, 3..4, put..put + 2, 0);
        (source, edits)
    }

    #[test]
    fn a_change_is_repeated_until_it_is_refused() {
        let (source, mut edits) = learned(&[7, 50, 8, 9, 50, 8]);
        let s = edits.next(&source, 7, None).unwrap();
        assert_eq!((s.token, s.at, s.inside), (99, 7, Some((0, 1))));
        let s = edits.next(&source, s.at, s.inside).unwrap();
        assert_eq!((s.token, s.at, s.inside), (98, 7, Some((0, 2))));
        assert_eq!(edits.left(s.at, s.inside), 8);
        let s = edits.next(&source, s.at, s.inside).unwrap();
        assert_eq!((s.token, s.at, s.inside), (8, 9, None));
        // One refusal without a success ends it, here and everywhere.
        edits.refused(&source, 7);
        assert_eq!(edits.next(&source, 7, None).unwrap().token, 50);
        assert_eq!(edits.next(&source, 10, None).unwrap().token, 50);
    }

    #[test]
    fn a_right_repetition_allows_one_mistake() {
        let (source, mut edits) = learned(&[7, 50, 8, 9, 50, 8, 7, 50]);
        let s = edits.next(&source, 7, None).unwrap();
        edits.followed(&source, 7, &s);
        edits.refused(&source, 10);
        // Still two against one by the token alone.
        assert_eq!(edits.next(&source, 7, None).unwrap().token, 99);
    }

    #[test]
    fn unchanged_places_before_the_change_count() {
        // 50 was copied unchanged at index 4 before it was changed at index 8.
        let mut source = vec![1, 2, 3, 4, 50, 5, 6, 7, 50, 8, 9, 10, 50, 11];
        let put = source.len();
        source.extend([99, 8, 9, 10]);
        let mut edits = Edits::default();
        edits.learn(&source, 8..9, put..put + 1, 0);
        assert_eq!(edits.next(&source, 11, None).unwrap().token, 50);
        // The same context as at the change is evidence of its own.
        assert_eq!(edits.next(&source, 7, None).unwrap().token, 99);
        // Where the copy began behind that place, it says nothing.
        let mut edits = Edits::default();
        edits.learn(&source, 8..9, put..put + 1, 5);
        assert_eq!(edits.next(&source, 11, None).unwrap().token, 99);
    }

    #[test]
    fn additions_and_removals_are_edits() {
        let mut source = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 4, 5];
        let put = source.len();
        source.extend([70, 71, 4, 5]);
        let mut edits = Edits::default();
        // 70 71 added in front of the 4 at index 3.
        edits.learn(&source, 3..3, put..put + 2, 0);
        let (mut at, mut inside, mut out) = (8, None, Vec::new());
        for _ in 0..4 {
            let s = edits.next(&source, at, inside).unwrap();
            out.push(s.token);
            (at, inside) = (s.at, s.inside);
        }
        assert_eq!(out, [70, 71, 4, 5]);
        // The 4 removed.
        let mut edits = Edits::default();
        edits.learn(&source, 3..4, put..put, 0);
        let s = edits.next(&source, 8, None).unwrap();
        assert_eq!((s.token, s.at), (5, 10));
        edits.followed(&source, 8, &s);
        assert_eq!(edits.right, 1);
    }

    #[test]
    fn the_memory_of_edits_is_bounded() {
        let mut source: Vec<Token> = (0..400).collect();
        source.extend(1000..1400);
        let mut edits = Edits::default();
        for i in 4..304 {
            edits.learn(&source, i..i + 1, 400 + i..401 + i, 0);
        }
        assert_eq!(edits.list.len(), EDITS);
        assert_eq!(edits.list.last().unwrap().cut, [303]);
    }
}
