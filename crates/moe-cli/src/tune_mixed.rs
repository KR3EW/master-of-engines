//! `moe tune --mixed`: with eight users, many switches at once in 24 fixed rows. Every row counts
//! for every switch, so gains are seen that are too small for the four readings of a single one.
//!
//! A switch is on in half of the rows and every two of them together in a quarter. The second half
//! of the rows mirrors the first, so what two switches do to each other does not pass for a gain
//! of a third. Every row goes through the same rounds of proof as any other set of kernels, and its
//! answers must have the tokens of a reading without any switch. In the end the winners are
//! measured as one set against nothing; only a set that is faster then is on.
//!
//! Every row is written down by itself: a stop costs one row at most.
//!
//! There is no such plan for one user. In simulations it found hardly more there than one switch
//! after the other: new kernels take much longer than a reading, and the time at equal rows tells
//! small gains already.

use super::*;

/// The only number of users there are rows for. With two and four most switches wait for another
/// one to win.
const USERS: u32 = 8;
const NAMES: [&str; 8] = [
    "eight_rows_quad8",
    "gdp_waves_users",
    "expert_start",
    "attn_fetch_users",
    "attn_uniform_users",
    "final_stretch_users",
    "small_ones_users",
    "mtp_context",
];
/// Which of [`NAMES`] are on in each row, a bit for each.
const ROWS: [u8; 24] = [
    93, 140, 231, 186, 82, 11, 52, 151, 110, 249, 33, 192, 6, 244, 203, 24, 115, 222, 173, 104, 69,
    145, 63, 162,
];
/// The number of the reading without any switch. It comes first.
const NOTHING: usize = ROWS.len();

/// How much larger than its error a gain has to be, for as many rows as one likes. The drift is
/// estimated from the same rows, so chance gets there more often than the normal curve says.
const CLEAR: f64 = 2.8;
/// Fewest rows with a switch, and without it, that say something about it.
const LEAST_ROWS: usize = 3;
/// Rows beyond the number of switches that show how much rows spread.
const LEAST_FREE: usize = 4;
/// Rows with other tokens before one switch is blamed for them.
const LEAST_WRONG: usize = 3;
/// Seconds the proofs of the winners take at most: back to nothing, three new rounds, and back.
const PROOFS: f64 = 125.0;

/// The switches of a row.
fn on(row: usize) -> Vec<&'static str> {
    let bits = ROWS.get(row).copied().unwrap_or(0);
    let names = NAMES.iter().enumerate();
    let on = names.filter(|(i, _)| bits >> i & 1 == 1);
    on.map(|(_, n)| *n).collect()
}

/// For [`super::rehearse`]: the row with the most switches.
pub(super) fn widest(users: u32) -> Option<Vec<&'static str>> {
    let rows = (0..ROWS.len()).map(on);
    rows.max_by_key(Vec::len).filter(|_| users == USERS)
}

/// What is measured of the rows, for the next call.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(super) struct Mixed {
    calls: u32,
    rows: BTreeMap<usize, Row>,
    /// Being measured. Still there at the next start: it ended the program.
    trying: Option<(usize, Vec<String>)>,
    /// Switches that are off in all rows to come, and why.
    held: BTreeMap<String, String>,
    /// The winners as one set, joined by `+`, and its measurement.
    check: Option<(String, Block)>,
    /// Why the winners are not on: as one set they were not faster.
    refused: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct Row {
    names: Vec<String>,
    /// Seconds; between two calls lie many.
    at: f64,
    reading: Reading,
    /// Why it does not count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    wrong: Option<String>,
}

const OTHER_TOKENS: &str = "other tokens than without them";

/// What the rows say about a switch.
struct Judged {
    name: &'static str,
    /// Percent, and the standard deviation of that.
    gain: f64,
    error: f64,
    wins: bool,
}

impl Mixed {
    fn good(&self) -> impl Iterator<Item = &Row> {
        self.rows.values().filter(|r| r.wrong.is_none())
    }

    /// Switches of a row that never were on in a good one.
    fn unproven<'a>(&self, names: &'a [String]) -> Vec<&'a String> {
        let seen = |n: &String| self.good().any(|r| r.names.contains(n));
        names.iter().filter(|n| !seen(n)).collect()
    }

    /// A row ended the program. Which of its switches did, nobody knows: those that never were on
    /// in a good row stay off here. After a signal the row is tried once more.
    pub fn after_a_crash(&mut self, asked: bool, ended: &mut BTreeSet<String>) -> Option<String> {
        let (row, names) = self.trying.take()?;
        if names.is_empty() {
            return None;
        }
        let list = names.join("+");
        if asked && ended.insert(list.clone()) {
            return Some(format!(
                "{list} was being measured when the last call was ended; it is measured again"
            ));
        }
        let held: Vec<String> = self.unproven(&names).into_iter().cloned().collect();
        let ended_it = Row {
            names,
            wrong: Some("the program ended".into()),
            ..Row::default()
        };
        self.rows.insert(row, ended_it);
        for n in &held {
            let why =
                "the program ended in a row with it; a call without --mixed measures it alone";
            self.held.insert(n.clone(), why.into());
        }
        let off = match &held[..] {
            [] => "this set is left out".to_owned(),
            _ => format!("no row to come has {}", held.join(", ")),
        };
        Some(format!("{list} ended the last call; {off}"))
    }

    /// The one switch that explains all rows with other tokens, if there is one.
    fn to_blame(&self) -> Option<String> {
        let wrong = self.rows.values();
        let wrong = wrong.filter(|r| r.wrong.as_deref() == Some(OTHER_TOKENS));
        let wrong: Vec<&Row> = wrong.collect();
        let first = wrong.first().filter(|_| wrong.len() >= LEAST_WRONG)?;
        let mut names = self.unproven(&first.names);
        names.retain(|n| wrong.iter().all(|r| r.names.contains(n)));
        match &names[..] {
            [one] => Some((*one).clone()),
            _ => None,
        }
    }

    /// What the good rows say about every switch that enough of them had on and off.
    fn judge(&self) -> Vec<Judged> {
        let points: Vec<(&Row, f64)> = self
            .good()
            .filter_map(|r| Some((r, speed(&r.reading)?)))
            .collect();
        let has = |r: &Row, n: &str| r.names.iter().any(|m| m == n);
        let with = |n: &str| points.iter().filter(|p| has(p.0, n)).count();
        let said = |n: &&&str| with(n) >= LEAST_ROWS && points.len() - with(n) >= LEAST_ROWS;
        let names: Vec<&'static str> = NAMES.iter().filter(said).copied().collect();
        // Tokens per second depend on the rows of the passes as well.
        let wide: Vec<f64> = points.iter().map(|p| p.0.reading.mean_rows()).collect();
        let first = wide.first().copied().unwrap_or(0.0);
        let varies = wide.iter().any(|w| (w - first).abs() > 0.02);
        if points.len() < 1 + names.len() + usize::from(varies) + LEAST_FREE {
            return Vec::new();
        }
        let line = |(p, wide): (&(&Row, f64), &f64)| {
            let switches = names.iter().map(|n| f64::from(u8::from(has(p.0, n))));
            let more = varies.then_some(wide - first);
            [1.0].into_iter().chain(switches).chain(more).collect()
        };
        let x: Vec<Vec<f64>> = points.iter().zip(&wide).map(line).collect();
        let y: Vec<f64> = points.iter().map(|p| p.1).collect();
        let at: Vec<f64> = points.iter().map(|p| p.0.at).collect();
        let Some(fit) = fit::with_drift(&x, &y, &at) else {
            return Vec::new();
        };
        let bar = fit::student(CLEAR, fit.free);
        let judged = names.iter().zip(fit.of.iter().skip(1));
        judged
            .map(|(name, (gain, error))| Judged {
                name,
                gain: *gain,
                error: *error,
                wins: *gain > bar * error,
            })
            .collect()
    }

    fn won(&self) -> Vec<&'static str> {
        let wins = self.judge().into_iter().filter(|j| j.wins);
        wins.map(|j| j.name).collect()
    }
}

/// How fast a reading was, the mean of both languages: percent on a scale that begins anywhere.
fn speed(r: &Reading) -> Option<f64> {
    let of = |m: &str| {
        r.values
            .get(m)
            .filter(|v| **v > 0.0)
            .map(|v| 100.0 * v.ln())
    };
    Some((of(rules::TOGETHER_EN)? + of(rules::TOGETHER_DE)?) / 2.0)
}

/// Whether there are rows, said before anything is opened.
pub(super) fn goes_with(users: u32) -> Result<(), String> {
    if users != USERS {
        return Err(format!(
            "--mixed goes only with --users {USERS}: for {users} there are no rows of switches. \
             Leave it out here; nothing was loaded or measured"
        ));
    }
    Ok(())
}

/// Said before the model is loaded.
pub(super) fn outlook(minutes: u32) -> String {
    format!(
        "--mixed: {} switches in {} rows of several at once, then the winners as one set. Computed, \
         not measured: 40 to 55 minutes. This call ends after {minutes} at the latest; every row \
         is kept, and the next call goes on",
        NAMES.len(),
        ROWS.len()
    )
}

/// The set that is on in the end, and its measurement.
type Outcome = (Vec<&'static str>, Option<Block>);

impl Run<'_> {
    /// All rows that are left, then the winners as one set. None: the time was up before, or a
    /// reading gave no answers; what is measured stays.
    pub(super) fn mixed(&mut self, m: &mut impl Measure) -> Result<Option<Outcome>, End> {
        self.work().mixed.calls += 1;
        self.progress.save(&self.dir, &self.key)?;
        let begun = (self.now)();
        for row in [NOTHING].into_iter().chain(0..ROWS.len()) {
            if !self.row(m, row, begun)? {
                return Ok(None);
            }
        }
        self.set_of_winners(m)
    }

    /// Measures a row, if it is not there yet. Whether the next one may follow.
    fn row(&mut self, m: &mut impl Measure, row: usize, begun: Instant) -> Result<bool, End> {
        let work = self.work();
        let mut names = on(row);
        names.retain(|n| !work.left_out.contains_key(*n) && !work.mixed.held.contains_key(*n));
        if work.mixed.rows.contains_key(&row) || names.is_empty() && row != NOTHING {
            return Ok(true);
        }
        if (self.now)() + self.longest > self.deadline {
            say("the time is used up; the same command goes on with the next row");
            return Ok(false);
        }
        let list = names.join("+");
        if row == NOTHING {
            say("measuring without any switch");
        } else {
            say(&format!("row {} of {}: {list}", row + 1, ROWS.len()));
        }
        let from = (self.now)();
        let owned: Vec<String> = names.iter().map(|n| (*n).to_owned()).collect();
        self.work().mixed.trying = Some((row, owned.clone()));
        self.progress.save(&self.dir, &self.key)?;
        let reading = m.row(self, &names);
        let reading = reading.and_then(|r| same_power(&self.key, &(self.power)()).map(|()| r));
        // As with a single switch: kept only if the device or a rule ended it.
        if !matches!(reading, Err(End::Broken(_))) {
            self.work().mixed.trying = None;
            self.progress.save(&self.dir, &self.key)?;
        }
        let mut reading = reading?;
        let now = (self.now)();
        self.longest = self.longest.max(now - from);
        if row == NOTHING && reading.answers.is_empty() {
            say("no answers without any switch; nothing can be told here");
            return Ok(false);
        }
        let mixed = &mut self.work().mixed;
        let nothing = mixed.rows.get(&NOTHING).map(|r| &r.reading.answers);
        let same = nothing.is_none_or(|a| *a == reading.answers);
        if !same {
            say(&format!("{list}: {OTHER_TOKENS}; this set does not count"));
            reading = Reading::default();
        }
        let new = Row {
            names: owned,
            // What is alike in one call is not in the next, however soon that begins.
            at: f64::from(mixed.calls) * 1e6 + (now - begun).as_secs_f64().round(),
            reading,
            wrong: (!same).then(|| OTHER_TOKENS.to_owned()),
        };
        mixed.rows.insert(row, new);
        if let Some(one) = mixed.to_blame().filter(|_| !same) {
            let why = "LOCKED: every row with it had other tokens";
            say(&format!("{one}: {why}"));
            mixed.held.insert(one, why.into());
        }
        self.progress.save(&self.dir, &self.key)?;
        Ok(true)
    }

    /// Winners of earlier calls that no row has and that go with these.
    fn beside(&self, won: &[&str]) -> Vec<&'static str> {
        let mut names = self.prompts_won_alone();
        names.extend(rules::together(&self.verdicts()));
        let excluded = |n: &str| won.iter().any(|w| rules::exclude_each_other(w, n));
        names.retain(|n| !NAMES.contains(n) && !excluded(n));
        names
    }

    /// The winners of the rows as one set, on top of what no row has. If that is not faster, they
    /// stay off, and are not measured again until they are.
    fn set_of_winners(&mut self, m: &mut impl Measure) -> Result<Option<Outcome>, End> {
        let names = self.work().mixed.won();
        let list = names.join("+");
        let upon = self.beside(&names);
        let whole = [&upon[..], &names].concat();
        let known = self.work().mixed.check.clone();
        if let Some((_, block)) = known.filter(|(l, b)| *l == list && b.upon == upon) {
            return Ok(Some((whole, Some(block))));
        }
        // A set that ended the program is noted there.
        if !names.is_empty() && self.work().not_together.contains(&list) {
            self.work().mixed.refused = Some("the program ended with them as one set".into());
        }
        if names.is_empty() || self.work().mixed.refused.is_some() {
            say("no switch of the rows is on; what calls without --mixed found stays");
            return self.winners(m).map(Some);
        }
        let task = task_of_all(self.users, &whole);
        let takes = 4.0 * seconds_of(task, self.users) + PROOFS;
        if (self.now)() + Duration::from_secs_f64(takes) > self.deadline {
            say("no time left to measure the winners as one set; the same command goes on");
            return Ok(None);
        }
        say(&format!("the winners as one set: {list}"));
        let block = self.tried(m, &names, &upon, task, None)?;
        let why = not_faster(&block, &whole);
        let work = self.work();
        if why.is_none() {
            work.mixed.check = Some((list, block.clone()));
        }
        work.mixed.refused = why.clone();
        self.progress.save(&self.dir, &self.key)?;
        if let Some(why) = why {
            say(&format!("the winners stay off: {why}"));
            return self.winners(m).map(Some);
        }
        Ok(Some((whole, Some(block))))
    }

    /// The switches of a call without `--mixed` that no row has and nobody has measured.
    pub(super) fn not_in_rows(&self) -> Option<String> {
        let list = chosen(self.users, false, false);
        let left = self.progress.left(self.call(), &list).into_iter();
        let left = left.map(|l| l.0).filter(|s| !NAMES.contains(&s.name));
        let left: Vec<&Switch> = left.collect();
        (!left.is_empty()).then(|| {
            format!(
                "in no row, only a call without --mixed measures them: {}",
                names_of(&left)
            )
        })
    }

    /// Puts what the rows say into the file, in place of single measurements.
    pub(super) fn enter_mixed(&self, t: &mut Tuned) {
        let work = self.progress.users.get(&self.users);
        let (Some(found), Some(work)) = (t.users.get_mut(&self.users), work) else {
            return;
        };
        let judged = work.mixed.judge();
        for name in NAMES {
            let held = work.mixed.held.get(name).or(work.left_out.get(name));
            let entry = match (held, judged.iter().find(|j| j.name == name)) {
                (Some(why), _) => json!({"verdict": why, "gains": null}),
                (None, None) => json!({"verdict": "not measured: too few rows", "gains": null}),
                (None, Some(j)) => {
                    let verdict = match (j.wins, &work.mixed.refused) {
                        (true, None) => format!("faster by {:.1} % in rows of several", j.gain),
                        (true, Some(why)) => format!("faster in rows of several, but off: {why}"),
                        (false, _) => "no clear gain in rows of several".to_owned(),
                    };
                    let round = |v: f64| (v * 100.0).round() / 100.0;
                    let gain = json!({"gain_percent": round(j.gain),
                                      "error_percent": round(j.error)});
                    json!({"verdict": verdict, "gains": {"together_tokens_per_s": gain}})
                }
            };
            found.measured.insert(name.to_owned(), entry);
        }
    }
}

/// Why the winners are not on, if as one set they are not faster.
fn not_faster(block: &Block, whole: &[&str]) -> Option<String> {
    let four = [&block.before, &block.after, &block.first, &block.second];
    let answers = &block.before.answers;
    if answers.is_empty() || four.iter().any(|r| r.answers != *answers) {
        return Some(OTHER_TOKENS.into());
    }
    let speeds: Option<Vec<f64>> = four.iter().map(|r| speed(r)).collect();
    let gain = speeds.map_or(0.0, |v| (v[2] + v[3] - v[0] - v[1]) / 2.0);
    if gain <= 0.0 {
        return Some(format!("as one set they are not faster ({gain:+.1} %)"));
    }
    rules::got_worse(block, whole).map(|m| format!("{m} got worse with them as one set"))
}

/// Least squares for a machine whose speed wanders.
mod fit {
    type Lines = [Vec<f64>];

    pub struct Fit {
        /// Of every column: its value and the standard deviation of that.
        pub of: Vec<(f64, f64)>,
        /// Rows beyond the columns.
        pub free: f64,
        /// How well it explains the rows (logarithm of the restricted likelihood).
        likely: f64,
    }

    /// The columns `x` that explain `y`. Readings near in time (`at`, seconds) are alike; how much
    /// and for how long is what explains the rows best.
    pub fn with_drift(x: &Lines, y: &[f64], at: &[f64]) -> Option<Fit> {
        let shares = [0.3, 0.6, 0.8, 0.9, 0.97];
        let ways = shares
            .iter()
            .flat_map(|s| [180.0, 600.0, 2400.0].map(|k| (*s, k)));
        let mut best: Option<Fit> = None;
        for (share, keeps) in [(0.0, 1.0)].into_iter().chain(ways) {
            if let Some(f) = least_squares(x, y, at, share, keeps)
                && best.as_ref().is_none_or(|b| f.likely > b.likely)
            {
                best = Some(f);
            }
        }
        best
    }

    /// For readings that are alike by `share · exp(-distance / keeps)`.
    fn least_squares(x: &Lines, y: &[f64], at: &[f64], share: f64, keeps: f64) -> Option<Fit> {
        let (n, p) = (y.len(), x.first()?.len());
        if n <= p {
            return None;
        }
        let alike = |i: usize, j: usize| match i == j {
            true => 1.0,
            false => share * (-(at[i] - at[j]).abs() / keeps).exp(),
        };
        let square = |n: usize, of: &dyn Fn(usize, usize) -> f64| -> Vec<Vec<f64>> {
            (0..n).map(|i| (0..n).map(|j| of(i, j)).collect()).collect()
        };
        let l = root(&square(n, &alike))?;
        let column = |c: usize| solve(&l, &x.iter().map(|r| r[c]).collect::<Vec<_>>());
        let xs: Vec<Vec<f64>> = (0..p).map(column).collect();
        let ys = solve(&l, y);
        let g = root(&square(p, &|i, j| dot(&xs[i], &xs[j])))?;
        let one = |c: usize| {
            (0..p)
                .map(|i| f64::from(u8::from(i == c)))
                .collect::<Vec<_>>()
        };
        let inverse: Vec<Vec<f64>> = (0..p).map(|c| solve(&g, &one(c))).collect();
        let right = solve(&g, &xs.iter().map(|x| dot(x, &ys)).collect::<Vec<_>>());
        let value: Vec<f64> = inverse.iter().map(|c| dot(c, &right)).collect();
        let explained = |i: usize| xs.iter().zip(&value).map(|(x, v)| x[i] * v).sum::<f64>();
        let rest: f64 = (0..n).map(|i| (ys[i] - explained(i)).powi(2)).sum();
        let free = (n - p) as f64;
        let size = |l: &Lines| l.iter().enumerate().map(|(i, r)| r[i].ln()).sum::<f64>();
        let error = |c: &Vec<f64>| (dot(c, c) * rest / free).sqrt();
        let of = value.iter().copied().zip(inverse.iter().map(error));
        Some(Fit {
            of: of.collect(),
            free,
            likely: -size(&l) - size(&g) - 0.5 * free * rest.max(1e-12).ln(),
        })
    }

    fn dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(a, b)| a * b).sum()
    }

    /// The lower triangle `l` with `l lᵀ = a`; none if a column repeats others.
    fn root(a: &Lines) -> Option<Vec<Vec<f64>>> {
        let mut l: Vec<Vec<f64>> = Vec::with_capacity(a.len());
        for (i, row) in a.iter().enumerate() {
            let mut new: Vec<f64> = Vec::with_capacity(i + 1);
            for (above, v) in l.iter().zip(row) {
                let k = new.len();
                new.push((v - dot(&new, above)) / above[k]);
            }
            let rest = row[i] - dot(&new, &new);
            if rest.is_nan() || rest <= 1e-9 * row[i] {
                return None;
            }
            new.push(rest.sqrt());
            l.push(new);
        }
        Some(l)
    }

    /// `x` with `l x = b`.
    fn solve(l: &Lines, b: &[f64]) -> Vec<f64> {
        let mut x: Vec<f64> = Vec::with_capacity(b.len());
        for (row, b) in l.iter().zip(b) {
            let known = dot(&x, row);
            x.push((b - known) / row[x.len()]);
        }
        x
    }

    /// Student's t that is as rare as `z` is with rows without end (series by 1 / `free`).
    pub fn student(z: f64, free: f64) -> f64 {
        let (z3, z5, z7) = (z.powi(3), z.powi(5), z.powi(7));
        z + (z3 + z) / (4.0 * free)
            + (5.0 * z5 + 16.0 * z3 + 3.0 * z) / (96.0 * free.powi(2))
            + (3.0 * z7 + 19.0 * z5 + 17.0 * z3 - 15.0 * z) / (384.0 * free.powi(3))
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Known values: a line through points, and the table of Student's t.
        #[test]
        fn the_arithmetic_is_right() {
            let x: Vec<Vec<f64>> = (0..5).map(|i| vec![1.0, f64::from(i)]).collect();
            let y = [1.0, 3.1, 4.9, 7.2, 8.8];
            let far: Vec<f64> = (0..5).map(|i| f64::from(i) * 1e9).collect();
            let f = least_squares(&x, &y, &far, 0.0, 1.0).unwrap();
            // By hand: slope 1.97, its error sqrt(0.091 / 3 / 10).
            assert!((f.of[0].0 - 1.06).abs() < 1e-9 && (f.of[1].0 - 1.97).abs() < 1e-9);
            assert!((f.of[1].1 - (0.091_f64 / 30.0).sqrt()).abs() < 1e-9);
            assert!((student(1.645, 10.0) - 1.812).abs() < 0.002);
            assert!((student(2.326, 12.0) - 2.681).abs() < 0.005);
            // Two equal columns cannot be told apart.
            let twice: Vec<Vec<f64>> = (0..5).map(|i| vec![1.0, 1.0, f64::from(i)]).collect();
            assert!(with_drift(&twice, &y, &far).is_none());
        }
    }
}

#[cfg(test)]
#[path = "tune_mixed_tests.rs"]
mod tests;
