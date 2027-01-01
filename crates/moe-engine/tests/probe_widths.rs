//! [`EngineConfig::probe_widths`] in the worker itself: requests that come and go, on a device
//! whose passes take the time of a table, by a clock that only the backend moves.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use moe_core::prefill::{PrefillRequest, PrefillTask};
use moe_core::{
    Backend, ConversationState, DraftPicker, ModelDesc, MtpDraft, PassOptions, PassOutput,
    PickSpec, PickedDraft, PickedPass, RowRequest,
};
use moe_engine::stage::Stage;
use moe_engine::toy::{ToyBackend, ToyError};
use moe_engine::{
    CostChoice, DeviceCost, Engine, EngineConfig, EngineStats, Event, PassRule, Policy, Priority,
    Request, SamplerParams,
};

const VOCAB: usize = 50;
/// Tokens of every prompt, so that the backend knows when one is read.
const PROMPT: usize = 60;

/// Milliseconds of a pass by rows in the starting table: five and more cost far more than four.
const TABLE: [f64; 8] = [20.0, 22.0, 25.0, 28.8, 44.0, 46.0, 48.0, 53.8];
/// The device computes them faster than the table says ...
const CHEAP: [f64; 8] = [20.0, 22.0, 25.0, 28.8, 34.0, 37.0, 40.0, 43.0];
/// ... or slower.
const DEAR: [f64; 8] = [20.0, 22.0, 25.0, 28.8, 48.0, 52.0, 56.0, 60.0];

/// A writing pass: the conversation of each row, and whether a prompt was still to be read.
#[derive(Clone, Debug)]
struct Written {
    rows: Vec<u64>,
    unread: bool,
}

impl Written {
    fn users(&self) -> usize {
        let mut ids = self.rows.clone();
        ids.dedup();
        ids.sort_unstable();
        ids.dedup();
        ids.len()
    }
}

/// The toy at the pace of a table.
struct Paced {
    toy: ToyBackend,
    table: [f64; 8],
    stage: Arc<Stage>,
    /// Prompt rows read of every open conversation.
    read: HashMap<u64, usize>,
    log: Arc<Mutex<Vec<Written>>>,
}

impl Backend for Paced {
    type Error = ToyError;
    type Checkpoint = usize;

    fn desc(&self) -> &ModelDesc {
        self.toy.desc()
    }
    fn open(&mut self, c: u64) -> Result<(), ToyError> {
        self.read.insert(c, 0);
        self.toy.open(c)
    }
    fn close(&mut self, c: u64) -> Result<(), ToyError> {
        self.read.remove(&c);
        self.toy.close(c)
    }
    fn committed_len(&self, c: u64) -> Option<u64> {
        self.toy.committed_len(c)
    }
    fn forward(
        &mut self,
        rows: &[RowRequest],
        options: &PassOptions,
    ) -> Result<PassOutput, ToyError> {
        for r in rows {
            *self.read.entry(r.row.conversation).or_default() += 1;
        }
        self.stage.advance(Duration::from_millis(5));
        self.toy.forward(rows, options)
    }
    fn forward_picked(
        &mut self,
        rows: &[RowRequest],
        specs: &[Option<PickSpec<'_>>],
        options: &PassOptions,
    ) -> Result<PickedPass, ToyError> {
        let mut log = self.log.lock().unwrap();
        // A few percent more or less from pass to pass.
        let noise = 0.96 + 0.01 * (log.len() * 5 % 9) as f64;
        let ms = self.table[rows.len() - 1] * noise;
        self.stage.advance(Duration::from_secs_f64(ms * 1e-3));
        log.push(Written {
            rows: rows.iter().map(|r| r.row.conversation).collect(),
            unread: self.read.values().any(|&n| n < PROMPT - 1),
        });
        self.toy.forward_picked(rows, specs, options)
    }
    fn commit(&mut self, rows: &[u32]) -> Result<(), ToyError> {
        self.toy.commit(rows)
    }
    fn checkpoint(&mut self, c: u64) -> Result<usize, ToyError> {
        self.toy.checkpoint(c)
    }
    fn rollback(&mut self, c: u64, checkpoint: &usize) -> Result<(), ToyError> {
        self.toy.rollback(c, checkpoint)
    }
    fn export_state(&self, c: u64) -> Result<ConversationState, ToyError> {
        self.toy.export_state(c)
    }
    fn import_state(&mut self, c: u64, state: ConversationState) -> Result<(), ToyError> {
        self.toy.import_state(c, state)
    }
    /// Short prompts that [`EngineConfig::join_prompts`] brings together.
    fn prefill_begin_joint(
        &mut self,
        requests: &[PrefillRequest],
    ) -> Result<Option<Vec<PrefillTask>>, ToyError> {
        let mut tasks = Vec::new();
        for r in requests {
            tasks.push(self.prefill_begin(r.clone())?);
        }
        Ok(Some(tasks))
    }
    fn mtp_draft(&mut self, c: u64, first: u32, steps: usize) -> Result<MtpDraft, ToyError> {
        self.toy.mtp_draft(c, first, steps)
    }
    fn mtp_draft_with(
        &mut self,
        c: u64,
        first: u32,
        steps: usize,
        picker: &mut dyn DraftPicker,
    ) -> Result<PickedDraft, ToyError> {
        self.stage.advance(Duration::from_millis(2));
        self.toy.mtp_draft_with(c, first, steps, picker)
    }
}

/// A request, the round in which it comes, and after how many tokens its client leaves.
#[derive(Clone)]
struct Guest {
    request: Request,
    comes: usize,
    leaves: usize,
}

fn guest(seed: u32, tokens: u32, comes: usize) -> Guest {
    let prompt = (0..PROMPT as u32)
        .map(|i| (i.wrapping_mul(2_654_435_761).wrapping_add(seed * 9973) >> 7) % VOCAB as u32)
        .collect();
    let sampler = match seed % 3 {
        0 => SamplerParams::greedy(),
        1 => SamplerParams::default(),
        _ => SamplerParams::temperature(0.7),
    };
    Guest {
        request: Request {
            prompt,
            sampler,
            seed: Some(u64::from(seed)),
            max_tokens: tokens,
            stop_sequences: Vec::new(),
            logprobs: None,
            prediction: Vec::new(),
            copy_texts: Vec::new(),
            opening: None,
            cache_key: None,
            common: false,
            draft: None,
            pass_rule: None,
            background: false,
            urgent: false,
            pictures: Vec::new(),
            mask: None,
        },
        comes,
        leaves: usize::MAX,
    }
}

/// Everybody comes at once and stays.
fn together(users: u32, tokens: u32) -> Vec<Guest> {
    (0..users).map(|i| guest(i + 1, tokens, 0)).collect()
}

fn config(probe_widths: bool) -> EngineConfig {
    EngineConfig {
        draft: Policy::Off,
        cost: CostChoice::Given(DeviceCost {
            name: "test".into(),
            profile: moe_draft::CostProfile::new(TABLE.map(|ms| ms * 1e-3).to_vec()).unwrap(),
            draft_step_s: 0.002,
            draft_step_list_s: None,
            max_rows: Some(4),
        }),
        pass_rule: PassRule::Cost,
        probe_widths,
        max_active: 8,
        max_held: 8,
        serial_prompts: true,
        prefill_chunk: 16,
        ..EngineConfig::default()
    }
}

struct Played {
    answers: Vec<Vec<u32>>,
    stats: EngineStats,
    passes: Vec<Written>,
    /// Indices of the passes that tried a width.
    tried: Vec<usize>,
    /// Indices of the passes that computed drafts to learn their time.
    drafts_tried: Vec<usize>,
    time: Duration,
}

impl Played {
    /// Probes of each width: passes and those measured.
    fn probes(&self) -> BTreeMap<usize, (u64, u64)> {
        let probes = self.stats.width_probes.as_ref().expect("switched on");
        probes
            .iter()
            .map(|p| (p.rows, (p.passes, p.measured)))
            .collect()
    }
    fn passes_of(&self, users: usize) -> usize {
        self.passes.iter().filter(|p| p.users() == users).count()
    }
    /// Most passes in a row in which a conversation that writes has no part.
    fn longest_wait(&self) -> usize {
        let mut last = HashMap::new();
        let mut most = 0;
        for (i, pass) in self.passes.iter().enumerate() {
            for &c in &pass.rows {
                let before = last.insert(c, i).unwrap_or(i);
                most = most.max(i.saturating_sub(before + 1));
            }
        }
        most
    }
}

fn play(config: EngineConfig, table: [f64; 8], guests: &[Guest]) -> Played {
    play_with(0.5, config, table, guests)
}

/// With a draft head that is off by so much.
fn play_with(mtp_error: f32, config: EngineConfig, table: [f64; 8], guests: &[Guest]) -> Played {
    let stage = Arc::new(Stage::default());
    let log = Arc::new(Mutex::new(Vec::new()));
    let backend = Paced {
        toy: ToyBackend::new(VOCAB, 3).with_mtp_error(mtp_error),
        table,
        stage: stage.clone(),
        read: HashMap::new(),
        log: log.clone(),
    };
    let rounds = stage.rounds();
    let engine = Engine::start_on_stage(backend, config, stage.clone()).unwrap();
    // Goes before the engine does.
    let mut rounds = rounds;
    let mut running: Vec<_> = guests.iter().map(|_| None).collect();
    let mut answers = vec![Vec::new(); guests.len()];
    let (mut tried, mut drafts_tried) = (Vec::new(), Vec::new());
    let (mut to_come, mut round, mut before) = (guests.len(), 0, 0);
    while to_come > 0 || running.iter().any(Option::is_some) {
        // Without anybody the worker would sleep: then the next one comes at once.
        let nobody = running.iter().all(Option::is_none);
        let next = guests.iter().map(|g| g.comes).filter(|&c| c >= round).min();
        if nobody {
            round = next.expect("somebody comes");
        }
        for (g, slot) in guests.iter().zip(&mut running) {
            if g.comes == round {
                *slot = Some(engine.generate(g.request.clone()).unwrap());
                to_come -= 1;
            }
        }
        rounds.go(Duration::ZERO);
        round += 1;
        for ((slot, got), g) in running.iter_mut().zip(&mut answers).zip(guests) {
            let mut over = false;
            while let Some(Ok(event)) = slot.as_ref().map(|s| s.try_recv()) {
                match event {
                    Event::Token { id, .. } => got.push(id),
                    Event::End(_) => over = true,
                    Event::Prompt { .. } => {}
                }
            }
            if over || got.len() >= g.leaves {
                *slot = None;
            }
        }
        let probes = engine.stats().width_probes.unwrap_or_default();
        let now: u64 = probes.iter().map(|p| p.passes).sum();
        assert!(now <= before + 1, "one pass in a round");
        if now > before {
            tried.push(log.lock().unwrap().len() - 1);
        }
        before = now;
        let now = engine.stats().draft_probes.unwrap_or_default();
        if now > drafts_tried.len() as u64 {
            drafts_tried.push(log.lock().unwrap().len() - 1);
        }
        assert_eq!(now, drafts_tried.len() as u64, "one pass in a round");
    }
    let stats = engine.stats();
    drop(rounds);
    drop(engine);
    let passes = log.lock().unwrap().clone();
    Played {
        answers,
        stats,
        passes,
        tried,
        drafts_tried,
        time: stage.time(),
    }
}

/// What each of them gets alone, without drafts and without other users.
fn alone(guests: &[Guest]) -> Vec<Vec<u32>> {
    let plain = EngineConfig {
        draft: Policy::Off,
        ..EngineConfig::default()
    };
    guests
        .iter()
        .map(|g| {
            let engine = Engine::start(ToyBackend::new(VOCAB, 3), plain.clone()).unwrap();
            let answer = engine.generate(g.request.clone()).unwrap();
            answer.collect().unwrap().0
        })
        .collect()
}

#[test]
fn six_writers_after_a_cold_start_find_the_faster_width() {
    for users in [5, 6] {
        let guests = together(users as u32, 700);
        let off = play(config(false), CHEAP, &guests);
        assert_eq!(off.stats.width_probes, None);
        assert_eq!(off.passes_of(users), 0, "the table alone never tries it");
        let on = play(config(true), CHEAP, &guests);
        let (tries, measured) = on.probes()[&users];
        assert!((1..=8).contains(&tries) && measured == tries, "{tries}");
        let wide = on.passes_of(users);
        assert!(wide > 500, "{wide} of {}", on.passes.len());
        // By the table of the device 6 % faster with five and 17 % with six, reading aside.
        let least = if users == 5 { 0.96 } else { 0.88 };
        assert!(
            on.time < off.time.mul_f64(least),
            "{:?}",
            (on.time, off.time)
        );
        let plain = alone(&guests);
        assert_eq!((&on.answers, &off.answers), (&plain, &plain));
        assert!(on.longest_wait() <= 1, "{}", on.longest_wait());
        let json = on.stats.to_json();
        let of = |rows: usize| {
            let all = json["width_probes"].as_array().unwrap();
            all.iter().find(|p| p["rows"] == rows).unwrap().clone()
        };
        assert_eq!(of(users)["passes"], tries);
        assert_eq!(of(users)["measured"], tries);
        assert!(off.stats.to_json().get("width_probes").is_none());
    }
}

#[test]
fn a_dear_width_is_tried_eight_times_and_never_again() {
    for users in [5, 6] {
        let guests = together(users as u32, 2500);
        let on = play(config(true), DEAR, &guests);
        assert_eq!(on.probes()[&users], (8, 8));
        // Nobody writes wide but in the tries, and nobody waits longer for it.
        assert_eq!(on.passes_of(users), 8);
        assert!(on.longest_wait() <= 1);
        let eighth = on.tried[7];
        assert!(eighth < 200 && on.passes.len() > 3000, "{eighth}");
        assert_eq!(on.answers, alone(&guests));
    }
}

/// Requests come and go, some leave in the middle, some draft: a pass is tried only when nobody
/// waits to be read, never more often than one in sixteen, a few times for each width, and it has
/// a row for everybody who writes and no other.
#[test]
fn a_changing_load_is_not_probed_without_end() {
    let (mut probes, mut beside_reading) = (0, 0);
    for seed in 0..12u32 {
        let mut rng = moe_draft::toy::TestRng(u64::from(seed) + 1);
        let guests: Vec<Guest> = (0..40)
            .map(|i| {
                let tokens = 20 + rng.below(400) as u32;
                let mut g = guest(1000 * seed + i, tokens, rng.below(1800) as usize);
                if rng.below(5) == 0 {
                    g.leaves = 1 + rng.below(u64::from(tokens)) as usize;
                }
                g
            })
            .collect();
        let drafts = seed % 2 == 1;
        let config = EngineConfig {
            draft: [Policy::Off, Policy::OneOrTwo][usize::from(drafts)],
            copy: moe_draft::CopyConfig::up_to(if drafts { 8 } else { 0 }),
            priority: [Priority::Off, Priority::Asked][(seed / 2 % 2) as usize],
            ..config(true)
        };
        let table = [CHEAP, DEAR][(seed / 4 % 2) as usize];
        let on = play(config, table, &guests);
        for ((got, all), g) in on.answers.iter().zip(alone(&guests)).zip(&guests) {
            let whole = g.leaves == usize::MAX;
            assert!(all.starts_with(got) && (!whole || got.len() == all.len()));
        }
        assert!(on.passes.iter().all(|p| p.rows.len() <= 8));
        for &i in &on.tried {
            let pass = &on.passes[i];
            assert!(!pass.unread, "{seed}: a prompt waits behind pass {i}");
            assert_eq!(pass.users(), pass.rows.len(), "{seed}: drafts in {i}");
        }
        assert!(on.tried.windows(2).all(|w| w[1] - w[0] >= 16), "{seed}");
        for (width, (passes, measured)) in on.probes() {
            assert!((5..=8).contains(&width), "{seed}: {width}");
            assert!(passes <= 8 && measured == passes, "{seed}: {width}");
        }
        assert!(on.longest_wait() <= 8, "{seed}: {}", on.longest_wait());
        probes += on.tried.len();
        beside_reading += on.passes.iter().filter(|p| p.unread).count();
    }
    assert!(
        probes > 60 && beside_reading > 500,
        "{probes} {beside_reading}"
    );
}

/// Passes that only some are let into ([`EngineConfig::priority`]) are not used for a try.
#[test]
fn a_pass_for_those_who_go_first_tries_nothing() {
    let mut guests = together(6, 900);
    for g in &mut guests[..5] {
        g.request.urgent = true;
    }
    let config = EngineConfig {
        priority: Priority::Asked,
        ..config(true)
    };
    // Two passes of three are for five of them, whose width is not known either.
    let on = play(config, DEAR, &guests);
    assert!(on.stats.priority_passes > 200);
    let users: Vec<usize> = on.tried.iter().map(|&i| on.passes[i].users()).collect();
    assert_eq!(users[..8], [6; 8], "{users:?}");
    assert_eq!(on.answers, alone(&guests));
}

/// Nor while somebody waits for a place.
#[test]
fn nothing_is_tried_while_requests_wait() {
    let mut guests = together(7, 900);
    for g in &mut guests[..2] {
        g.request.max_tokens = 200;
    }
    let config = EngineConfig {
        max_active: 5,
        ..config(true)
    };
    let on = play(config, DEAR, &guests);
    assert!(on.passes.len() > 600 && !on.tried.is_empty());
    let last = on.passes.iter().flat_map(|p| &p.rows).max().unwrap();
    for &i in &on.tried {
        assert!(on.passes[i].rows.contains(last), "{i}: the last one waits");
    }
}

/// Only `cost` probes, also where the requests choose the rule, and a long answer that has a row
/// in every pass is not put into wider ones.
#[test]
fn other_rules_and_long_answers_stay_as_they_are() {
    let asks = |rule| {
        let mut guests = together(6, 400);
        for g in &mut guests {
            g.request.pass_rule = rule;
        }
        guests
    };
    let with = |pass_rule, long_ns| EngineConfig {
        pass_rule,
        conversations_per_pass: 3,
        long_answer_after: Duration::from_nanos(long_ns),
        ..config(true)
    };
    for (what, config, guests) in [
        ("count", with(PassRule::Count, 0), asks(None)),
        ("limits", with(PassRule::Limits, 0), asks(None)),
        (
            "asked for count",
            with(PassRule::Cost, 0),
            asks(Some(PassRule::Count)),
        ),
        ("long answers", with(PassRule::Cost, 1), asks(None)),
    ] {
        let off = EngineConfig {
            probe_widths: false,
            ..config.clone()
        };
        let (on, off) = (play(config, CHEAP, &guests), play(off, CHEAP, &guests));
        assert_eq!(on.stats.width_probes, Some(Vec::new()), "{what}");
        let rows = |p: &Played| p.passes.iter().map(|w| w.rows.clone()).collect::<Vec<_>>();
        assert_eq!(rows(&on), rows(&off), "{what}");
        assert_eq!(on.answers, off.answers, "{what}");
    }
    // The other way round it does.
    let asked = play(with(PassRule::Count, 0), CHEAP, &asks(Some(PassRule::Cost)));
    assert!(asked.probes()[&6].0 >= 1 && asked.passes_of(6) > 300);
}

/// Four writers with a draft each ([`EngineConfig::probe_drafts`]): the table holds eight rows for
/// so dear that no pass has them, and the worker finds out that they are not.
#[test]
fn four_writers_find_out_that_drafts_pay() {
    const EIGHT: [f64; 8] = [20.0, 22.0, 25.0, 28.8, 36.0, 36.0, 36.0, 36.0];
    let guests = together(4, 1500);
    let with = |probe_drafts| EngineConfig {
        draft: Policy::OneOrTwo,
        probe_drafts,
        ..config(false)
    };
    let off = play_with(0.2, with(false), EIGHT, &guests);
    let on = play_with(0.2, with(true), EIGHT, &guests);
    let wide = |p: &Played| p.passes.iter().filter(|w| w.rows.len() > 4).count();
    assert_eq!(off.stats.draft_probes, None);
    assert!(off.stats.to_json().get("draft_probes").is_none());
    let tried = on.stats.draft_probes.expect("switched on");
    let shape = format!(
        "{tried} tries, {} and {} wide, {:?} {:?}",
        wide(&on),
        wide(&off),
        on.time,
        off.time
    );
    assert!((1..=24).contains(&tried), "{shape}");
    assert_eq!(on.stats.to_json()["draft_probes"], tried);
    assert!(wide(&on) > on.passes.len() / 2, "{shape}");
    assert!(on.time < off.time.mul_f64(0.97), "{shape}");
    let plain = alone(&guests);
    assert_eq!((&on.answers, &off.answers), (&plain, &plain));
    // The other rules do not probe.
    let count = EngineConfig {
        pass_rule: PassRule::Count,
        ..with(true)
    };
    let count = play_with(0.2, count, EIGHT, &guests);
    assert_eq!(count.stats.draft_probes, Some(0));
    assert_eq!(count.answers, plain);
}

/// Requests come and go: the answers stay the same, with either kind of probes or both.
#[test]
fn draft_probes_change_no_answer_under_a_changing_load() {
    let mut probes = 0;
    for seed in 0..8u32 {
        let mut rng = moe_draft::toy::TestRng(u64::from(seed) + 77);
        let guests: Vec<Guest> = (0..24)
            .map(|i| {
                let tokens = 20 + rng.below(400) as u32;
                let mut g = guest(1000 * seed + i, tokens, rng.below(2500) as usize);
                if rng.below(5) == 0 {
                    g.leaves = 1 + rng.below(u64::from(tokens)) as usize;
                }
                g.request.draft = [None, None, Some(true), Some(false)][rng.below(4) as usize];
                g
            })
            .collect();
        let config = EngineConfig {
            draft: Policy::OneOrTwo,
            copy: moe_draft::CopyConfig::up_to([0, 8][(seed / 2 % 2) as usize]),
            probe_drafts: true,
            ..config(seed % 2 == 1)
        };
        let on = play_with(0.2, config, [CHEAP, DEAR][(seed / 4) as usize], &guests);
        for ((got, all), g) in on.answers.iter().zip(alone(&guests)).zip(&guests) {
            let whole = g.leaves == usize::MAX;
            assert!(all.starts_with(got) && (!whole || got.len() == all.len()));
        }
        assert!(on.passes.iter().all(|p| p.rows.len() <= 8));
        probes += on.stats.draft_probes.expect("switched on");
    }
    assert!(probes > 8, "{probes}");
}

/// Requests come in groups whose prompts are read together ([`EngineConfig::join_prompts`]), as
/// with the switches a server can have without a measurement: no draft is computed only for its
/// time while one of them is still to be read, and the answers stay the same.
#[test]
fn draft_probes_wait_for_prompts_that_are_read_together() {
    let (mut probes, mut joint, mut beside_reading) = (0, 0, 0);
    for seed in 0..8u32 {
        let mut rng = moe_draft::toy::TestRng(u64::from(seed) + 501);
        let mut guests = Vec::new();
        for group in 0..20u32 {
            let comes = rng.below(2500) as usize;
            for i in 0..2 + rng.below(2) as u32 {
                let tokens = 20 + rng.below(300) as u32;
                guests.push(guest(1000 * seed + 10 * group + i, tokens, comes));
            }
        }
        let config = EngineConfig {
            draft: Policy::OneOrTwo,
            probe_drafts: true,
            join_prompts: 8,
            max_active: 4,
            ..config(seed % 2 == 1)
        };
        let on = play_with(0.2, config, [CHEAP, DEAR][(seed / 4) as usize], &guests);
        assert_eq!(on.answers, alone(&guests), "{seed}");
        for &i in &on.drafts_tried {
            assert!(!on.passes[i].unread, "{seed}: a prompt waits behind {i}");
        }
        probes += on.drafts_tried.len();
        joint += on.stats.joint_prompts;
        beside_reading += on.passes.iter().filter(|p| p.unread).count();
    }
    let seen = format!("{probes} tries, {joint} joined, {beside_reading} beside reading");
    println!("{seen}");
    assert!(probes > 8 && joint > 40 && beside_reading > 100, "{seen}");
}
