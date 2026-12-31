//! Whether the rows of `moe tune --mixed` find more than one switch after the other: both as they
//! are, for eight users, on the same machines of numbers and for the same time.

use super::*;

/// Name, whose time it shortens, usual size of the gain in percent.
const SIZES: [(&str, &str, f64); 9] = [
    ("eight_rows_quad8", "products", 4.0),
    ("eight_rows_quad4", "products", 2.5),
    ("gdp_waves_users", "products", 2.5),
    ("expert_start", "steps", 2.6),
    ("attn_fetch_users", "attention", 0.5),
    ("attn_uniform_users", "attention", 1.0),
    ("final_stretch_users", "gap", 0.5),
    ("small_ones_users", "head", 1.0),
    ("mtp_context", "draft", 0.5),
];

#[derive(Clone)]
struct World(Vec<(&'static str, &'static str, f64)>);
impl World {
    fn new(dice: &mut Dice) -> World {
        let one = |(n, g, m): &(&'static str, &'static str, f64)| {
            let u = dice.unit();
            let gain = if u < 0.3 {
                0.0
            } else if u < 0.8 {
                m * dice.between(0.3, 1.7)
            } else {
                -m.max(0.5) * dice.between(0.2, 1.5)
            };
            (*n, *g, gain)
        };
        World(SIZES.iter().map(one).collect())
    }
    /// Gains that shorten the same time count half beside the largest of them.
    fn gain(&self, on: &[&str]) -> f64 {
        let groups: BTreeSet<&str> = self.0.iter().map(|w| w.1).collect();
        let of = |g: &str| {
            let here = self.0.iter().filter(|w| w.1 == g && on.contains(&w.0));
            let (mut plus, mut most, mut minus) = (0.0, 0.0_f64, 0.0);
            for w in here {
                if w.2 > 0.0 {
                    plus += w.2;
                    most = most.max(w.2);
                } else {
                    minus += w.2;
                }
            }
            minus + most + 0.5 * (plus - most)
        };
        groups.into_iter().map(of).sum()
    }
    /// Of all that gain something, the better one of two values of a switch.
    fn best(&self) -> f64 {
        let of = |n: &str| self.0.iter().find(|w| w.0 == n).map_or(0.0, |w| w.2);
        let less = match of("eight_rows_quad8") < of("eight_rows_quad4") {
            true => "eight_rows_quad8",
            false => "eight_rows_quad4",
        };
        let good = self.0.iter().filter(|w| w.2 > 0.0 && w.0 != less);
        self.gain(&good.map(|w| w.0).collect::<Vec<_>>())
    }
}

struct Many {
    world: World,
    spread: Spread,
    dice: Dice,
    clock: std::rc::Rc<Cell<Instant>>,
    begun: Instant,
    looked: Instant,
    step: f64,
    wandered: f64,
    deeper: f64,
    /// Seconds of one round of proof.
    proof: f64,
    proven: BTreeSet<Vec<&'static str>>,
    now: Vec<&'static str>,
}

impl Many {
    fn new(world: World, spread: Spread, seed: u64, proof: f64) -> Many {
        let begun = Instant::now();
        let mut dice = Dice(seed);
        let deeper = if dice.unit() < 0.5 { 1.0 } else { -1.0 };
        let wandered = spread.wanders * dice.normal();
        let clock = std::rc::Rc::new(Cell::new(begun));
        let mut m = Many {
            world,
            spread,
            dice,
            clock,
            begun,
            looked: begun,
            step: 0.0,
            wandered,
            deeper,
            proof,
            proven: BTreeSet::new(),
            now: Vec::new(),
        };
        m.load();
        m
    }
    fn pass(&mut self, seconds: f64) {
        self.clock
            .set(self.clock.get() + Duration::from_secs_f64(seconds));
    }
    /// A new call. The machine cools down between two of them.
    fn load(&mut self) {
        self.pass(150.0);
        self.begun = self.clock.get();
        self.proven = [Vec::new()].into();
        self.now.clear();
    }
    /// As the real one: which rounds of proof a change takes.
    fn set(&mut self, names: &[&'static str]) {
        let differs = |s: &&Switch| names.contains(&s.name) != self.now.contains(&s.name);
        let mut changed = rules::SWITCHES.iter().filter(differs);
        let kernels = changed.any(new_kernels);
        let mut set = names.to_vec();
        set.retain(|n| rules::find(n).is_some_and(new_kernels));
        set.sort_unstable();
        let rounds = if self.proven.insert(set) { 3.0 } else { 1.0 };
        if kernels {
            self.pass(rounds * self.proof);
        }
        self.now = names.to_vec();
    }
    /// What the machine is faster by now, whatever is switched on.
    fn speed(&mut self) -> f64 {
        let (s, now) = (self.spread, self.clock.get());
        let since = (now - self.looked).as_secs_f64();
        self.looked = now;
        if self.dice.unit() < since / 600.0 {
            self.step = self.dice.between(-1.0, 1.0) * s.steps;
        }
        let keeps = (-since / 180.0).exp();
        self.wandered =
            self.wandered * keeps + (1.0 - keeps * keeps).sqrt() * s.wanders * self.dice.normal();
        let warm = (-(now - self.begun).as_secs_f64() / 120.0).exp();
        let beside = if self.dice.unit() < s.beside {
            self.dice.between(3.0, 5.0)
        } else {
            0.0
        };
        self.step + self.wandered + s.cold * warm - beside
    }
    fn reading(&mut self, task: Task) -> Reading {
        // One round in each language instead of two.
        let half = task == Task::TogetherOnce;
        let (speed, on, s) = (self.speed(), self.now.clone(), self.spread);
        let mut r = Reading::default();
        r.answers.insert("a".into(), "t".into());
        let each = s.each * if half { std::f64::consts::SQRT_2 } else { 1.0 };
        let put = |r: &mut Reading, dice: &mut Dice, m: &str, at: f64, gain: f64| {
            let all = 1.0 + (gain + speed + each * dice.normal()) / 100.0;
            r.put(
                m,
                if rules::higher_is_better(m) {
                    at * all
                } else {
                    at / all
                },
            );
        };
        let other = self.dice.unit() < s.rows;
        let share = if other {
            self.dice.between(0.05, 0.7)
        } else {
            0.0
        };
        let gain = self.world.gain(&on);
        let more = gain + 6.0 * share * self.deeper;
        put(&mut r, &mut self.dice, rules::TOGETHER_EN, 150.0, more);
        put(&mut r, &mut self.dice, rules::TOGETHER_DE, 150.0, more);
        put(&mut r, &mut self.dice, rules::PASS[3].0, 48.0, gain);
        let ms = r.values[rules::PASS[3].0];
        let less = (900.0 * share) as u64;
        r.rows.insert(8, (1000 - less, ms));
        if less > 0 {
            r.rows.insert(7, (less, ms * 0.94));
        }
        self.pass(if half { 36.0 } else { 72.0 });
        r
    }
}

impl Measure for Many {
    fn block(
        &mut self,
        _: &Run,
        names: &[&'static str],
        upon: &[&'static str],
        task: Task,
        base: Option<Reading>,
    ) -> Result<Block, End> {
        let before = match base {
            Some(r) => r,
            None => {
                self.set(upon);
                self.reading(task)
            }
        };
        self.set(&[upon, names].concat());
        let first = self.reading(task);
        let second = self.reading(task);
        self.set(upon);
        let after = self.reading(task);
        let upon = upon.iter().map(|n| (*n).to_owned()).collect();
        Ok(Block {
            before,
            first,
            second,
            after,
            likeness: None,
            upon,
        })
    }

    fn row(&mut self, _: &Run, names: &[&'static str]) -> Result<Reading, End> {
        self.set(names);
        Ok(self.reading(Task::TogetherOnce))
    }
}

/// What is on in the end.
struct Outcome {
    on: Vec<&'static str>,
    /// Of it what was called faster by itself. The small ones win only as one.
    own: Vec<&'static str>,
    minutes: f64,
}

/// `moe tune --mixed`, or with `--repeat` and one switch after the other, in calls of at most an
/// hour until nothing is left or the `minutes` are over.
fn calls(m: &mut Many, mixed: bool, minutes: f64) -> Outcome {
    let hour = Duration::from_secs(3600);
    let from = m.clock.get() - Duration::from_secs(150);
    let end = from + Duration::from_secs_f64(minutes * 60.0);
    let mut list = chosen(8, false, false);
    // They have a measure of their own, and no row has them.
    list.retain(|s| !["join_prompts", "pass_rule"].contains(&s.name));
    let stop = AtomicBool::new(false);
    let clock = m.clock.clone();
    let now = || clock.get();
    let mut run = Run {
        prompts: Prompts {
            read: Vec::new(),
            write: Vec::new(),
            round: Vec::new(),
            users: Vec::new(),
            long: Vec::new(),
        },
        stop: &stop,
        deadline: end.min(from + hour),
        dir: PathBuf::new(),
        key: Key::sample(),
        progress: Progress::default(),
        users: 8,
        allow_rounding: false,
        quick: false,
        repeat: !mixed,
        longest: LONGEST,
        now: &now,
        power: &|| Key::sample().power,
    };
    let mut on = Vec::new();
    loop {
        let open = if mixed {
            let Ok(done) = run.mixed(m) else {
                panic!("the run broke");
            };
            let open = done.is_none();
            on = done.map_or(on, |d| d.0);
            open
        } else {
            assert!(run.switches(m, &list).is_ok());
            let Ok((names, _)) = run.winners(m) else {
                panic!("the run broke");
            };
            on = names;
            !run.progress.left(run.call(), &list).is_empty() || !run.once().is_empty()
        };
        assert!(now() <= run.deadline + Duration::from_secs(60));
        if !open || now() + Duration::from_secs(600) > end {
            break;
        }
        let call = now();
        m.load();
        run.longest = LONGEST;
        run.deadline = end.min(call + hour);
    }
    let verdicts = run.verdicts();
    let wins = |n: &&&str| mixed || matches!(verdicts.get(**n), Some(Verdict::Faster(_)));
    let own = on.iter().filter(wins).copied().collect();
    let minutes = (now() - from).as_secs_f64() / 60.0;
    Outcome { on, own, minutes }
}

/// Both ways over many machines, in percent.
#[derive(Default, Debug)]
struct Way {
    /// Of what all switches with a gain bring together.
    found: f64,
    /// Of the switches without effect: called faster.
    none: f64,
    /// Of those that cost one percent or more: on.
    harm: f64,
    /// Sets slower than nothing by half a percent.
    slower: f64,
    minutes: f64,
}

/// One after the other and mixed, and how far apart they are in `found` with its error.
fn compare(runs: u64, seed: u64, proof: f64, spread: Spread) -> ([Way; 2], f64, f64) {
    let mut sums = [Way::default(), Way::default()];
    let (mut best, mut nones, mut harms) = (0.0, 0.0, 0.0);
    let mut apart = Vec::new();
    for i in 0..runs {
        let mix = |k: u64| {
            let mut z = ((seed << 40) | (i << 4) | k).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            (z ^ (z >> 31)) | 1
        };
        let w = World::new(&mut Dice(mix(1)));
        let mut m = Many::new(w.clone(), spread, mix(2), proof);
        let many = calls(&mut m, true, 600.0);
        // The same time for the other way.
        let mut m = Many::new(w.clone(), spread, mix(3), proof);
        let single = calls(&mut m, false, many.minutes);
        apart.push(w.gain(&many.on) - w.gain(&single.on));
        for (sum, e) in sums.iter_mut().zip([&single, &many]) {
            let count = |which: &dyn Fn(f64) -> bool, on: &[&str]| {
                w.0.iter()
                    .filter(|s| which(s.2) && on.contains(&s.0))
                    .count() as f64
            };
            sum.found += w.gain(&e.on);
            sum.none += count(&|g| g == 0.0, &e.own);
            sum.harm += count(&|g| g <= -1.0, &e.on);
            sum.slower += f64::from(u8::from(w.gain(&e.on) < -0.5));
            sum.minutes += e.minutes;
        }
        best += w.best();
        nones += w.0.iter().filter(|s| s.2 == 0.0).count() as f64;
        harms += w.0.iter().filter(|s| s.2 <= -1.0).count() as f64;
    }
    let n = runs as f64;
    for s in &mut sums {
        s.found *= 100.0 / best;
        s.none *= 100.0 / nones.max(1.0);
        s.harm *= 100.0 / harms.max(1.0);
        s.slower *= 100.0 / n;
        s.minutes /= n;
    }
    let mean = apart.iter().sum::<f64>() / n;
    let spread = apart.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / n;
    let by = 100.0 * n / best;
    (sums, mean * by, (spread / n).sqrt() * by)
}

/// The table for people, `RUNS` and `SEED` from outside.
#[test]
#[ignore = "takes minutes; prints a table"]
fn table_of_mixed() {
    let number = |n: &str, d| std::env::var(n).map_or(d, |v| v.parse().unwrap_or(d));
    let (runs, seed) = (number("RUNS", 200), number("SEED", 1));
    println!(
        "seconds of a proof, spread | found: single, mixed, apart +- 2 errors | without effect: \
         single, mixed | harmful: single, mixed | slower sets: single, mixed | minutes"
    );
    for proof in [12.0, 25.0] {
        let mut mean = [0.0; 2];
        for (name, spread) in SPREADS {
            let ([a, b], apart, error) = compare(runs, seed, proof, spread);
            mean = [mean[0] + a.found / 11.0, mean[1] + b.found / 11.0];
            println!(
                "{proof} {name:16} | {:5.1} {:5.1} {apart:+5.1} +-{:.1} | {:5.2} {:5.2} | {:5.2} {:5.2} | {:4.1} {:4.1} | {:5.1} {:5.1}",
                a.found,
                b.found,
                2.0 * error,
                a.none,
                b.none,
                a.harm,
                b.harm,
                a.slower,
                b.slower,
                a.minutes,
                b.minutes
            );
        }
        let [a, b] = mean;
        println!("{proof} MEAN | {a:5.1} {b:5.1} {:+5.1}", b - a);
    }
}

/// What docs/tuning.md says of the rows: in the same time they find more than one switch after
/// the other, and hardly ever anything without effect.
#[test]
fn rows_of_many_find_more_in_the_same_time() {
    let mut mean = 0.0;
    for (name, spread) in SPREADS {
        let ([_, b], apart, _) = compare(20, 3, 12.0, spread);
        assert!(b.none < 5.0 && b.harm < 3.0, "{name}: {b:?}");
        mean += apart / 11.0;
    }
    assert!(mean > 15.0, "{mean}");
}
