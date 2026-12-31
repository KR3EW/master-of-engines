//! Reusing what was read with the tokens of a cold read: where a prompt leaves checkpoints, and
//! the finished conversations that wait in host memory.

use moe_core::{PICTURE_TOKENS, StateImage};

use crate::worker::visible;

/// Checkpoints a conversation takes along into host memory.
const PARKED_POINTS: usize = 4;

/// How prompts are reused so that the answer has the tokens of a cold read.
///
/// A backend may round the rows of a prompt by the group they are computed in, and written
/// tokens in yet another way. A prompt then continues only from a checkpoint a cold read of
/// the same prompt would pass with the same bits: at a multiple of the group, inside the part
/// that was read as a prompt. What the model wrote is read again as a prompt while no request
/// is there, or else when it comes back as part of the next prompt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactReuse {
    /// Rows of a prompt that are rounded together, counted from its start.
    pub step: usize,
    /// Shortest prompt the backend reads on its prompt path; shorter ones leave nothing.
    pub min: usize,
    /// Only prompts the backend read on a path of its own count
    /// ([`moe_core::PrefillTask::is_native`]).
    pub native: bool,
    /// Tokens after which prompts part: the beginnings of messages.
    pub parts: Vec<u32>,
    /// Smallest distance of the checkpoints in between.
    pub grid: usize,
    /// How far before its end a prompt leaves its last checkpoint. A client that sends no
    /// answer back for a stopped turn has its next message joined to the last one, which
    /// changes the tokens at the very end.
    pub slack: usize,
}

impl ExactReuse {
    /// The last length up to `at` a prompt can be continued from.
    pub(crate) fn floor(&self, at: usize) -> usize {
        let at = at - at % self.step.max(1);
        if at < self.min { 0 } else { at }
    }

    /// Where reading `prompt` from `done` leaves checkpoints, most useful first: its end, where
    /// it is known to part from others (`shared`), its first and last message, the end of its
    /// first picture, a grid.
    pub(crate) fn points(&self, prompt: &[u32], done: usize, shared: &[usize]) -> Vec<usize> {
        let target = prompt.len().saturating_sub(1);
        let after = |i: usize| i + 1;
        let is_part = |t: &u32| self.parts.contains(t);
        let first = prompt.iter().position(is_part).map(after);
        let last = prompt.iter().rposition(is_part).map(after);
        // At most four on the way, however long the prompt is.
        let step = self.step.max(1);
        let grid = self
            .grid
            .max(target.div_ceil(5))
            .max(1)
            .next_multiple_of(step);
        // A client that shortens a chat keeps its beginning. Without this point a picture there
        // would be read again: the one before it stands at the start of its message.
        let picture = first_picture_end(prompt).map(|end| end.next_multiple_of(step));
        let mut out = Vec::new();
        for at in std::iter::once(target.saturating_sub(self.slack))
            .chain(shared.iter().copied())
            .chain(first)
            .chain(last)
            .chain(picture)
            .chain((grid..target).step_by(grid).rev())
        {
            let at = self.floor(at.min(target));
            if at > done && !out.contains(&at) {
                out.push(at);
            }
        }
        out
    }
}

/// The end of the first picture in a prompt. One other token ends each of its rows.
fn first_picture_end(prompt: &[u32]) -> Option<usize> {
    let place = |i: &usize| prompt.get(*i).is_some_and(|&t| t >= PICTURE_TOKENS);
    let mut last = prompt.iter().position(|&t| t >= PICTURE_TOKENS)?;
    while let Some(next) = [last + 1, last + 2].into_iter().find(place) {
        last = next;
    }
    Some(last + 1)
}

/// A finished conversation in host memory.
pub(crate) struct Parked {
    pub(crate) image: StateImage,
    pub(crate) key: Option<u64>,
    pub(crate) last_used: u64,
}

/// The conversations in host memory, within a number of bytes.
#[derive(Default)]
pub(crate) struct Lot {
    pub(crate) parked: Vec<Parked>,
    pub(crate) max_bytes: u64,
    /// [`crate::EngineConfig::separate_keys`].
    pub(crate) separate: bool,
    pub(crate) dropped: u64,
}

impl Lot {
    pub(crate) fn bytes(&self) -> u64 {
        StateImage::bytes(self.parked.iter().map(|p| &p.image))
    }

    /// The parked conversation that covers most of `prompt[..limit]`: its place, the point and
    /// the tokens up to there. On a tie one under the key of the request, then the latest.
    pub(crate) fn best(
        &self,
        prompt: &[u32],
        limit: usize,
        key: Option<u64>,
    ) -> Option<(usize, usize, usize)> {
        let mut best = None;
        for (i, p) in self.parked.iter().enumerate() {
            if !visible(self.separate, p.key, key) {
                continue;
            }
            let common = p.image.common(prompt).min(limit);
            let Some(point) = p.image.points.iter().rposition(|q| q.len <= common) else {
                continue;
            };
            let rank = (
                p.image.points[point].len,
                key.is_some() && p.key == key,
                p.last_used,
            );
            if best.is_none_or(|(r, _, _)| rank > r) {
                best = Some((rank, i, point));
            }
        }
        best.map(|((len, _, _), i, point)| (i, point, len))
    }

    /// Whether a conversation read up to `tokens` is here already, with its end as a point.
    pub(crate) fn covers(&mut self, tokens: &[u32], key: Option<u64>, clock: u64) -> bool {
        let separate = self.separate;
        let found = self.parked.iter_mut().find(|p| {
            visible(separate, p.key, key)
                && p.image.common(tokens) == tokens.len()
                && p.image.points.iter().any(|q| q.len == tokens.len())
        });
        if let Some(p) = found {
            p.last_used = clock;
            return true;
        }
        false
    }

    /// Drops the conversation used longest ago; `false` if there is none.
    pub(crate) fn drop_oldest(&mut self) -> bool {
        let oldest = (0..self.parked.len()).min_by_key(|&i| self.parked[i].last_used);
        if let Some(i) = oldest {
            self.parked.remove(i);
            self.dropped += 1;
        }
        oldest.is_some()
    }

    /// Takes a conversation in. An earlier state of the same conversation gives its points to
    /// it and goes; then the least valuable ones go until the rest fits.
    pub(crate) fn add(&mut self, mut new: Parked, clock: u64) {
        self.parked.retain(|old| {
            let same = !self.separate || old.key == new.key;
            let inside = same && old.image.common(&new.image.tokens) == old.image.tokens.len();
            if inside {
                for q in &old.image.points {
                    let points = &mut new.image.points;
                    if let Err(at) = points.binary_search_by_key(&q.len, |p| p.len) {
                        points.insert(at, q.clone());
                    }
                }
            }
            !inside
        });
        thin_to(&mut new.image.points, PARKED_POINTS, |p| p.len);
        self.parked.push(new);
        while !self.parked.is_empty() && self.bytes() > self.max_bytes {
            let value = |p: &Parked| {
                p.image.tokens.len() as f64 / (clock.saturating_sub(p.last_used) as f64 + 1.0)
            };
            let least = (0..self.parked.len())
                .min_by(|&a, &b| value(&self.parked[a]).total_cmp(&value(&self.parked[b])));
            if let Some(i) = least {
                self.parked.remove(i);
                self.dropped += 1;
            }
        }
    }
}

/// Drops inner entries, the one with the closest neighbours first, until `most` are left. The
/// first (a common beginning) and the last (the next turn) stay.
pub(crate) fn thin_to<T>(list: &mut Vec<T>, most: usize, len: impl Fn(&T) -> usize) {
    while list.len() > most.max(2) {
        let inner = (1..list.len() - 1).min_by_key(|&i| len(&list[i + 1]) - len(&list[i - 1]));
        let Some(i) = inner else { return };
        list.remove(i);
    }
}

/// The checkpoints of a held conversation worth taking along.
pub(crate) fn worth_parking<C>(checkpoints: &[(usize, C)]) -> Vec<&C> {
    let mut list: Vec<&(usize, C)> = checkpoints.iter().collect();
    thin_to(&mut list, PARKED_POINTS, |c| c.0);
    list.into_iter().map(|c| &c.1).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use moe_core::ImagePoint;

    fn exact() -> ExactReuse {
        ExactReuse {
            step: 4,
            min: 32,
            native: true,
            parts: vec![3],
            grid: 100,
            slack: 0,
        }
    }

    #[test]
    fn a_prompt_leaves_a_point_behind_its_first_picture() {
        let rule = ExactReuse {
            step: 4,
            min: 4,
            native: false,
            parts: vec![3],
            grid: 4096,
            slack: 0,
        };
        // Two rows of two places from position 5 on, text, a second picture, text.
        let place = |n: u32| PICTURE_TOKENS + n;
        let picture = [place(0), place(1), 12, place(2), place(3), 13];
        let mut prompt = vec![1, 1, 1, 3, 9];
        prompt.extend(picture);
        prompt.extend([8; 20]);
        let text: Vec<u32> = prompt.iter().map(|t| (*t).min(99)).collect();
        prompt.extend(picture);
        prompt.extend([8; 9]);
        assert_eq!(first_picture_end(&prompt), Some(10));
        assert_eq!(rule.points(&prompt, 0, &[]), [44, 4, 12]);
        assert_eq!(first_picture_end(&text), None);
        assert_eq!(rule.points(&text, 0, &[]), [28, 4]);
    }

    #[test]
    fn points_lie_on_whole_groups_inside_the_prompt() {
        let mut prompt = vec![9; 1000];
        prompt[201] = 3;
        prompt[950] = 3;
        let points = exact().points(&prompt, 0, &[333]);
        // End, shared, first message, last message, grid (four at most).
        assert_eq!(points, [996, 332, 200, 948, 800, 600, 400]);
        assert_eq!(exact().points(&prompt, 800, &[333]), [996, 948]);
        assert!(exact().points(&prompt, 996, &[]).is_empty());
        // Too short for the prompt path of the backend, and the first length that is not.
        assert!(exact().points(&[9; 32], 0, &[]).is_empty());
        assert_eq!(exact().points(&[9; 33], 0, &[]), [32]);
    }

    fn image(tokens: &[u32], points: &[usize]) -> StateImage {
        StateImage {
            tokens: tokens.to_vec(),
            points: points
                .iter()
                .map(|&len| ImagePoint {
                    len,
                    mtp_len: 0,
                    hidden: Vec::new().into(),
                    state: vec![0; 25].into(),
                })
                .collect(),
            blocks: Vec::new(),
        }
    }

    fn parked(tokens: &[u32], points: &[usize], last_used: u64) -> Parked {
        Parked {
            image: image(tokens, points),
            key: None,
            last_used,
        }
    }

    #[test]
    fn a_later_turn_replaces_the_earlier_one_and_keeps_its_points() {
        let mut lot = Lot {
            max_bytes: 10_000,
            ..Lot::default()
        };
        let long: Vec<u32> = (0..80).collect();
        lot.add(parked(&long[..40], &[8, 40], 1), 1);
        lot.add(parked(&long, &[80], 2), 2);
        assert_eq!(lot.parked.len(), 1);
        let lens: Vec<usize> = lot.parked[0].image.points.iter().map(|p| p.len).collect();
        assert_eq!(lens, [8, 40, 80]);
        assert_eq!(lot.best(&long, 79, None), Some((0, 1, 40)));
        assert_eq!(lot.best(&long[..20], 19, None), Some((0, 0, 8)));
        assert_eq!(lot.best(&[7; 20], 19, None), None);
        assert!(lot.covers(&long, None, 3) && !lot.covers(&long[..41], None, 3));
    }

    #[test]
    fn the_bytes_stay_within_the_limit() {
        let mut lot = Lot {
            max_bytes: 700,
            ..Lot::default()
        };
        for k in 0..5u32 {
            lot.add(parked(&[k; 50], &[48], u64::from(k)), u64::from(k));
            assert!(lot.bytes() <= 700);
        }
        assert_eq!((lot.parked.len(), lot.dropped), (2, 3));
        assert_eq!(lot.parked[1].last_used, 4);
        lot.max_bytes = 100;
        lot.add(parked(&[9; 50], &[48], 9), 9);
        assert!(lot.parked.is_empty());
    }
}
