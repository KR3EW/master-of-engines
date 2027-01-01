//! Single cases of several users beside each other: who left the queue, conversations longer than
//! proven, work of the backend in idle time, and a machine without memory for one more state.

use std::sync::atomic::Ordering::Relaxed;
use std::time::Duration;

use super::first_token::{Table, ask, config, prompt};
use super::model::{Did, INST, PAGE, sampled};
use super::{Dir, UnderWay, text};
use moe_engine::shelf::{Keep, ShelfConfig};
use moe_engine::{DiskOptions, EngineConfig, Request, SamplerParams};

const ROOM: u64 = 1 << 14;
/// Longer than the engine waits before it reads an answer again.
const NEVER: Duration = Duration::from_secs(1_000_000);

fn on_disk(name: &str, rest: Duration, min_tokens: usize) -> (Dir, DiskOptions) {
    let name = format!("moe-crowd-{name}-{}", std::process::id());
    let dir = Dir(std::env::temp_dir().join(name));
    let options = DiskOptions {
        shelf: ShelfConfig {
            dir: dir.0.clone(),
            keep: Keep::Run,
            max_bytes: 1 << 30,
            max_bytes_per_day: 1 << 40,
            keep_free: 0,
            page: PAGE,
            origin: "test".into(),
        },
        min_tokens,
        rest,
        under_way: UnderWay {
            back: 16 << 10,
            away: 4 << 10,
        },
    };
    (dir, options)
}

/// The next turn of user `i`.
fn next_turn(t: &Table, i: usize, max: u32) -> Request {
    let u = &t.users[i];
    let mut next = u.request.prompt.clone();
    next.extend(&u.got);
    next.push(INST);
    next.extend(text(77, 40));
    Request {
        prompt: next,
        max_tokens: max,
        ..u.request.clone()
    }
}

fn whole(t: &Table) {
    whole_but(t, usize::MAX);
}

/// The same but for user `left`.
fn whole_but(t: &Table, left: usize) {
    for (i, u) in t.users.iter().enumerate().filter(|u| u.0 != left) {
        assert_eq!(u.got.len() as u32, u.request.max_tokens, "user {i}");
    }
}

/// The first one in the queue waits for memory and leaves. The one behind it has room and does not
/// wait until a running answer has ended.
#[test]
fn who_left_the_queue_holds_nobody_up() {
    let mut t = Table::new(config(false), 4000);
    t.ask(ask(10, 500, 900));
    t.until("it writes", |t| t.users[0].got.len() > 3);
    t.ask(ask(11, 2500, 1000));
    t.ask(ask(12, 100, 20));
    (0..5).for_each(|_| t.round());
    assert!(t.users[2].got.is_empty(), "it waits its turn");
    t.answers.lock().unwrap()[1].cancel();
    t.until("the last one ends", |t| t.users[2].ended);
    assert!(!t.users[0].ended, "it waited for the whole answer");
    assert_eq!(t.users[2].got.len(), 20);
}

/// All places are taken and the queue is full of requests whose clients have gone: a new one is
/// let in, not turned away.
#[test]
fn who_left_the_queue_takes_no_place_in_it() {
    let small = EngineConfig {
        max_active: 1,
        max_queue: 2,
        ..config(false)
    };
    let mut t = Table::new(small, ROOM);
    t.ask(ask(10, 100, 900));
    t.until("it writes", |t| t.users[0].got.len() > 3);
    t.ask(ask(11, 100, 5));
    t.ask(ask(12, 100, 5));
    t.round();
    assert!(t.engine.generate(ask(13, 100, 5)).is_err(), "it is full");
    (1..3).for_each(|i| t.answers.lock().unwrap()[i].cancel());
    (0..3).for_each(|_| t.round());
    assert_eq!(t.engine.stats().queued, 0);
    t.ask(ask(13, 100, 5));
    t.play();
    assert_eq!(t.users[3].got.len(), 5);
    assert_eq!(t.engine.stats().cancelled, 2);
}

/// A request that is read much sooner passes the first one. If it is longer than what is proven,
/// the proof comes before it all the same.
#[test]
fn nobody_passes_the_proof() {
    let turns = EngineConfig {
        read_in_turns: true,
        ..config(false)
    };
    let mut t = Table::new(turns, 1 << 20);
    t.machine.proven.store(1100, Relaxed);
    // Somebody writes all the time, or the proof would come by itself.
    t.ask(ask(9, 100, 900));
    t.ask(ask(10, 1000, 3));
    t.until("it is held", |t| t.users[1].ended);
    t.ask(ask(11, 900, 5));
    let mut longer = prompt(10, 1000);
    longer.extend(text(5, 110));
    t.ask(Request {
        prompt: longer,
        ..ask(10, 1, 5)
    });
    t.play();
    whole(&t);
    assert!(t.did().contains(&Did::Proof));
}

/// Before the proof the prompts under way are read. One of them needs memory that has to be written
/// to a disk that hangs: that is given up in time, for somebody looks at it.
#[test]
fn the_proof_does_not_wait_for_a_disk_nobody_looks_at() {
    // Only the one that lies idle is long enough to be written, and nobody asks for another one.
    let (_dir, disk) = on_disk("proof", NEVER, 1300);
    let with_disk = EngineConfig {
        disk: Some(disk),
        ..config(false)
    };
    let mut t = Table::new(with_disk, ROOM);
    t.machine.proven.store(1600, Relaxed);
    t.ask(ask(9, 100, 1200));
    t.ask(ask(10, 1400, 3));
    t.until("it is held", |t| t.users[1].ended);
    t.stage.let_disk(0);
    t.machine.full_us.store(1000, Relaxed);
    // Room for some passes, but not for the next part of the prompt.
    let used = 1403 + 100 + t.users[0].got.len() as u64;
    *t.squeeze.lock().unwrap() = Some((Did::Read(11, false), ROOM - used - 100));
    t.ask(ask(11, 900, 5));
    t.until("it is read", |t| t.did().contains(&Did::Read(11, false)));
    // Until everybody but the last one has what is needed.
    *t.squeeze.lock().unwrap() = Some((Did::Proof, 0));
    // Longer than what is proven. It goes on from the idle one, so it does not ask the disk.
    let mut longer = next_turn(&t, 1, 5);
    longer.prompt.extend(text(78, 200));
    t.ask(longer);
    t.until("it is proven", |t| t.did().contains(&Did::Proof));
    t.stage.let_disk(u64::MAX);
    t.play();
    whole(&t);
}

/// A request whose conversation comes from the disk is not idleness: work of the backend's own
/// does not go first, nor does the time before it.
#[test]
fn work_for_idle_time_does_not_hold_up_the_disk() {
    let first = |spare| {
        let (_dir, disk) = on_disk(&format!("spare{spare}"), Duration::ZERO, 64);
        let with_disk = EngineConfig {
            disk: Some(disk),
            ..config(false)
        };
        let mut t = Table::new(with_disk, ROOM);
        // The model refuses to fill the third conversation.
        t.ask(ask(9, 40, 1));
        t.play();
        t.ask(ask(10, 2000, 5));
        t.play();
        t.ask(ask(11, 600, 5));
        t.play();
        t.until("both are on disk", |t| t.engine.stats().disk_saved == 2);
        t.machine.short.store(1, Relaxed);
        t.until("the first one has gone", |t| t.engine.stats().held == 2);
        t.machine.short.store(0, Relaxed);
        t.machine.spare.store(spare, Relaxed);
        let next = next_turn(&t, 1, 5);
        t.ask(next);
        let asked = t.stage.time();
        t.play();
        assert_eq!(t.engine.stats().disk_fetched, 1);
        whole(&t);
        t.users[3].first.unwrap() - asked
    };
    let (without, with) = (first(0), first(1000));
    assert!(
        with <= without + Duration::from_millis(50),
        "{with:?} {without:?}"
    );
}

/// The background has its pass, and in it an answer reaches the end of its room. It pauses until
/// there is more, and does not go on because that pass is over.
#[test]
fn an_answer_that_pauses_for_memory_stays_paused_behind_the_background() {
    let mut in_its_pass = 0;
    for after in [10, 12, 20, 30, 40] {
        let c = EngineConfig {
            background: true,
            background_pass_after: Duration::from_millis(after),
            ..config(false)
        };
        let mut t = Table::new(c, ROOM);
        t.ask(Request {
            background: true,
            ..ask(9, 100, 900)
        });
        t.until("it writes", |t| t.users[0].got.len() > 3);
        t.ask(ask(10, 100, 1020));
        t.ask(ask(11, 100, 3000));
        t.until("both write", |t| t.users[2].got.len() > 900);
        // Enough for what was promised, and nothing beyond.
        t.machine.taken.store(ROOM - 2900, Relaxed);
        t.until("one pauses", |t| t.engine.stats().room_pauses > 0);
        let has = t.users[2].got.len();
        in_its_pass += u32::from(t.did().pop() == Some(Did::Pass(vec![9])));
        (0..6).for_each(|_| t.round());
        assert_eq!(
            t.users[2].got.len(),
            has,
            "{after}: it goes on without room"
        );
        assert_eq!(t.engine.stats().room_restarts, 0);
        t.machine.taken.store(0, Relaxed);
        t.play();
        whole(&t);
    }
    assert!(in_its_pass > 0);
}

/// A request in the background is broken off and leaves. What was held for it says nothing about
/// the next one.
#[test]
fn the_next_in_the_background_has_its_own_count_of_held_tokens() {
    let c = EngineConfig {
        background: true,
        ..config(false)
    };
    let mut t = Table::new(c, ROOM);
    t.ask(ask(10, 600, 5));
    t.play();
    let behind = |request| Request {
        background: true,
        ..request
    };
    t.ask(behind(ask(11, 3000, 5)));
    let begun = |t: &Table| t.did().contains(&Did::Read(11, false));
    t.until("it is read", begun);
    t.ask(ask(12, 100, 60));
    t.until("it is broken off", |t| {
        t.engine.stats().background_stops > 0
    });
    t.answers.lock().unwrap()[1].cancel();
    let next = behind(next_turn(&t, 0, 5));
    t.ask(next);
    t.play();
    assert!(t.users[3].cached >= Some(500), "{:?}", t.users[3].cached);
}

/// One in the background was broken off and looks for its conversation on disk. Another one behind
/// it leaves the queue: what was kept for the first one stays its own, and is not counted as
/// found.
#[test]
fn who_leaves_the_background_takes_nothing_from_the_one_broken_off() {
    for memory_is_short in [false, true] {
        // Only the long one asks the disk, and what is read of it is too short to be written.
        let (_dir, disk) = on_disk(&format!("left{memory_is_short}"), NEVER, 2000);
        let c = EngineConfig {
            background: true,
            disk: Some(disk),
            ..config(false)
        };
        let mut t = Table::new(c, ROOM);
        let behind = |request| Request {
            background: true,
            ..request
        };
        let steps = |t: &Table| {
            let did = t.did();
            did.iter().filter(|d| matches!(d, Did::Read(11, _))).count()
        };
        t.ask(behind(ask(11, 3000, 5)));
        t.until("a part is read", |t| steps(t) > 4);
        t.ask(ask(12, 100, 60));
        t.until("it is broken off", |t| {
            t.engine.stats().background_stops > 0
        });
        t.ask(behind(ask(13, 100, 5)));
        t.stage.let_disk(0);
        t.until("it asks the disk", |t| {
            t.users[1].ended && t.stage.disk_owes() > 0
        });
        t.answers.lock().unwrap()[2].cancel();
        t.until("the other one has left", |t| t.users[2].ended);
        if memory_is_short {
            // What is idle goes now, pass by pass.
            t.machine.short.store(1, Relaxed);
            t.ask(ask(14, 100, 40));
            t.until("somebody else has an answer", |t| t.users[3].ended);
            t.machine.short.store(0, Relaxed);
        }
        t.stage.let_disk(u64::MAX);
        t.play();
        whole_but(&t, 2);
        assert_eq!(t.users[0].cached_at_end, Some(0), "it has read all itself");
        // 24 parts, and one more for where it was broken off.
        assert!(steps(&t) <= 25, "{} parts are read", steps(&t));
    }
}

/// One writes, and what lies idle beside it is written to disk only when its memory is needed.
fn beside_an_idle_one(name: &str, room: u64) -> (Dir, Table) {
    let (dir, disk) = on_disk(name, NEVER, 2500);
    let with_disk = EngineConfig {
        disk: Some(disk),
        ..config(false)
    };
    let mut t = Table::new(with_disk, room);
    // Nobody asks the disk for the shorter ones.
    t.ask(ask(9, 3000, 5));
    t.play();
    t.ask(ask(10, 300, 400));
    t.until("it writes", |t| t.users[1].got.len() > 3);
    t.stage.let_disk(0);
    (dir, t)
}

/// A prompt that waits until the disk has written another conversation is asked about once in a
/// round: whoever writes goes on at full pace meanwhile, and the disk is looked after.
#[test]
fn nobody_waits_beside_a_prompt_that_waits_for_the_disk() {
    const PASS: Duration = Duration::from_millis(12);
    const ROOM: u64 = 8000;
    let (_dir, mut t) = beside_an_idle_one("beside", ROOM);
    t.machine.full_us.store(1000, Relaxed);
    t.ask(ask(11, 2200, 40));
    let steps = |t: &Table| {
        let did = t.did();
        did.iter().filter(|d| **d == Did::Read(11, false)).count()
    };
    t.until("a part is read", |t| steps(t) > 0);
    // Another program leaves room for some passes, but not for the next chunk.
    let used = 3004 + 300 + t.users[1].got.len() as u64;
    t.machine.taken.store(ROOM - used - 100, Relaxed);
    let (from, before) = (t.log().len(), t.machine.full.load(Relaxed));
    (0..20).for_each(|_| t.round());
    let full = t.machine.full.load(Relaxed) - before;
    assert!((15..=20).contains(&full), "asked {full} times");
    let log = t.log().split_off(from);
    assert!(log.iter().all(|l| l.1 == Did::Pass(vec![10])), "{log:?}");
    let longest = log.windows(2).map(|w| w[1].0 - w[0].0).max().unwrap();
    assert!(longest <= PASS, "{longest:?}");
    // The room comes from the disk alone.
    let before = steps(&t);
    t.stage.let_disk(u64::MAX);
    t.until("it is read on", |t| steps(t) > before);
    assert_eq!(t.engine.stats().disk_saved, 1);
    t.machine.taken.store(0, Relaxed);
    t.play();
}

/// Somebody else waits for the disk, the prompt has its room: several steps follow each other as
/// ever.
#[test]
fn a_prompt_with_room_does_not_wait_for_the_disk() {
    let (_dir, mut t) = beside_an_idle_one("room", 1 << 20);
    t.machine.short.store(1, Relaxed);
    (0..2).for_each(|_| t.round());
    t.ask(ask(11, 1500, 40));
    t.until("it is read", |t| t.did().contains(&Did::Read(11, true)));
    let steps = [Did::Read(11, false), Did::Read(11, false)];
    let did = t.did();
    assert!(did.windows(2).any(|w| w == steps), "{did:?}");
    t.machine.short.store(0, Relaxed);
    t.stage.let_disk(u64::MAX);
    t.play();
}

/// The engine chose the seed of an answer that gives its memory to others: the second time it is
/// the same one, and the client gets the answer of the seed it is told.
#[test]
fn an_answer_that_is_set_back_keeps_the_seed_of_the_engine() {
    let mut t = Table::new(config(false), 3000);
    for name in 10..12 {
        t.ask(Request {
            seed: None,
            sampler: SamplerParams::default(),
            ..ask(name, 300, 100)
        });
    }
    t.until("both write", |t| t.users[1].got.len() > 3);
    t.machine.taken.store(3000 - 640, Relaxed);
    t.until("one is set back", |t| t.engine.stats().room_restarts > 0);
    t.machine.taken.store(0, Relaxed);
    t.until("all answers end", |t| t.users.iter().all(|u| u.ended));
    whole(&t);
    for u in &t.users {
        let seed = u.seed.unwrap();
        let want = sampled(&u.request.prompt, 100, &u.request.sampler, seed);
        assert_eq!(u.got, want, "seed {seed}");
    }
}

/// Going back in a conversation fails halfway: that request ends with the reason, and nobody goes
/// on from what is left.
#[test]
fn nobody_goes_on_from_an_unknown_state() {
    let mut t = Table::new(config(false), ROOM);
    t.ask(ask(10, 600, 5));
    t.play();
    let next = next_turn(&t, 0, 5);
    t.machine.bad_rollback.store(1, Relaxed);
    t.ask(next.clone());
    t.play();
    assert_eq!(t.engine.stats().failed, 1);
    t.ask(next);
    // Compares the tokens.
    t.play();
    assert_eq!(t.users[2].got.len(), 5);
}

/// `moe serve` ends at the first fault of the device. No memory is none: the answer is not read
/// again then, and a request waits for memory or gets that of an idle conversation. The switch
/// holds for the whole process, so this one has its own.
#[test]
fn a_machine_without_memory_is_no_fault() {
    const OWN: &str = "MOE_CROWD_AUDITED";
    if std::env::var_os(OWN).is_none() {
        let mut ended = Vec::new();
        for case in 0..6 {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "crowd::a_machine_without_memory_is_no_fault"])
                .args(["--nocapture"])
                .env(OWN, case.to_string())
                .output()
                .unwrap();
            if !out.status.success() {
                let said = String::from_utf8_lossy(&out.stderr).into_owned();
                ended.push(format!("case {case}, {}: {said}", out.status));
            }
        }
        assert!(ended.is_empty(), "{}", ended.join("\n"));
        return;
    }
    moe_engine::enable_audit();
    let case: u32 = std::env::var(OWN).unwrap().parse().unwrap();
    let mut t = Table::new(config(false), ROOM);
    t.ask(ask(10, 300, 200));
    t.until("it writes", |t| t.users[0].got.len() > 3);
    match case {
        // For reading the finished answer again.
        0 => t.machine.no_buffers.store(1, Relaxed),
        // For a new conversation, while somebody writes and nothing is idle.
        1 => {
            t.machine.no_state.store(1, Relaxed);
            t.ask(ask(11, 300, 20));
        }
        // For the copy of one that writes, and for the checkpoint in it.
        2 | 3 => {
            let times = [&t.machine.no_state, &t.machine.no_point][case as usize - 2];
            times.store(1, Relaxed);
            let mut same = prompt(10, 300);
            same.extend(text(3, 50));
            t.ask(Request {
                prompt: same,
                ..ask(10, 1, 20)
            });
        }
        // For the next part of a prompt: of one that is read beside somebody, and of the finished
        // answer.
        4 => {
            t.ask(ask(11, 900, 20));
            t.until("it is read", |t| t.did().contains(&Did::Read(11, false)));
            t.machine.no_step.store(1, Relaxed);
        }
        5 => t.machine.no_step.store(1, Relaxed),
        _ => unreachable!(),
    }
    t.play();
    whole(&t);
    (0..20).for_each(|_| t.round());
    let left = &t.machine;
    let all = [
        &left.no_buffers,
        &left.no_state,
        &left.no_point,
        &left.no_step,
    ];
    assert!(all.iter().all(|n| n.load(Relaxed) == 0), "it was asked for");
    // What was held is still there.
    let next = next_turn(&t, 0, 5);
    t.ask(next);
    t.play();
    assert!(t.users.last().unwrap().cached >= Some(290));
    (0..20).for_each(|_| t.round());
    // With an idle one whose memory can go.
    t.machine.no_state.store(1, Relaxed);
    t.ask(ask(12, 300, 20));
    t.play();
    whole(&t);
    (0..20).for_each(|_| t.round());
    let stats = t.engine.stats();
    assert_eq!(t.machine.open.load(Relaxed), stats.held, "forgotten");
    assert_eq!(stats.failed, 0);
}

/// A conversation of 1,400 tokens (user 1) that is on disk and no longer in memory.
fn one_on_disk(name: &str, how: EngineConfig) -> (Dir, Table) {
    let (dir, disk) = on_disk(name, Duration::ZERO, 64);
    let with_disk = EngineConfig {
        disk: Some(disk),
        // The requests of a test have the time of the machine: the stage must not run far ahead.
        settle_after: Duration::ZERO,
        ..how
    };
    let mut t = Table::new(with_disk, ROOM);
    // The model refuses to fill the third conversation.
    t.ask(ask(9, 40, 1));
    t.play();
    t.ask(ask(10, 1400, 5));
    t.play();
    t.ask(ask(11, 600, 5));
    t.play();
    t.until("both are on disk", |t| t.engine.stats().disk_saved == 2);
    t.machine.short.store(1, Relaxed);
    t.until("the first one has gone", |t| t.engine.stats().held == 2);
    t.machine.short.store(0, Relaxed);
    (dir, t)
}

/// The next turn of the one on disk, longer than what is proven: from now on no prompt of more than
/// 1,560 tokens is read.
fn too_long(t: &Table) -> Request {
    t.machine.proven.store(1600, Relaxed);
    let mut longer = next_turn(t, 1, 5);
    longer.prompt.extend(text(78, 200));
    longer
}

/// The request that is next becomes the first one in the middle of a round, behind the look at its
/// length: it still is not fetched ahead of its turn before that length is proven.
#[test]
fn what_is_too_long_yet_is_not_fetched_ahead() {
    let ahead = EngineConfig {
        fetch_ahead: true,
        max_active: 1,
        ..config(false)
    };
    let (_dir, mut t) = one_on_disk("ahead", ahead);
    let longer = too_long(&t);
    // Both are there when the first one is let in.
    t.ask(ask(13, 40, 400));
    t.ask(longer);
    t.until("it is proven", |t| t.did().contains(&Did::Proof));
    assert_eq!(t.engine.stats().disk_fetched, 0, "it came before the proof");
    t.until("it is there", |t| t.engine.stats().disk_fetched_ahead == 1);
    assert!(!t.users[3].ended, "ahead of its turn");
    t.play();
    whole(&t);
    assert!(t.users[4].cached >= Some(1390), "{:?}", t.users[4].cached);
}

/// The same while a long prompt is read, which sends all that wait to the disk.
#[test]
fn what_is_too_long_yet_is_not_fetched_beside_a_prompt() {
    let turns = EngineConfig {
        read_in_turns: true,
        ..config(false)
    };
    let (_dir, mut t) = one_on_disk("too-long", turns);
    let longer = too_long(&t);
    t.ask(ask(13, 1500, 5));
    // It comes while that one is read, and behind another one.
    t.until("it is read", |t| t.did().contains(&Did::Read(13, false)));
    t.ask(ask(14, 1400, 5));
    t.ask(longer);
    t.until("it is proven", |t| t.did().contains(&Did::Proof));
    assert_eq!(t.engine.stats().disk_fetched, 0, "it came before the proof");
    t.play();
    whole(&t);
}

/// While a long prompt is read, the conversation of one that waits comes back from disk, and then
/// that one is read much sooner: it passes.
#[test]
fn who_comes_from_the_disk_passes_a_long_prompt() {
    for fetch_ahead in [false, true] {
        let turns = EngineConfig {
            read_in_turns: true,
            fetch_ahead,
            ..config(false)
        };
        let (_dir, mut t) = one_on_disk(&format!("passes{fetch_ahead}"), turns);
        // Less than four times as long as the other one, were that read as a whole.
        t.ask(ask(13, 4000, 5));
        t.until("it is read", |t| t.did().contains(&Did::Read(13, false)));
        let next = next_turn(&t, 1, 1);
        t.ask(next);
        t.until("it ends", |t| t.users[4].ended);
        assert!(t.users[3].got.is_empty(), "it waited for the long one");
        assert_eq!(t.engine.stats().disk_fetched, 1);
        t.play();
        whole(&t);
    }
}

/// One place is free, and the conversation of the one that is next comes from disk. It keeps its
/// place meanwhile: who comes behind it waits. Without [`EngineConfig::fetch_ahead`] that one goes
/// first.
#[test]
fn nobody_takes_the_place_of_one_at_the_disk() {
    for fetch_ahead in [false, true] {
        let two = EngineConfig {
            fetch_ahead,
            max_active: 2,
            ..config(false)
        };
        let (_dir, mut t) = one_on_disk(&format!("place{fetch_ahead}"), two);
        t.ask(ask(13, 40, 400));
        t.until("it writes", |t| t.users[3].got.len() > 3);
        t.stage.let_disk(0);
        let next = next_turn(&t, 1, 20);
        t.ask(next);
        t.until("it asks the disk", |t| t.stage.disk_owes() > 0);
        t.ask(ask(14, 60, 5));
        (0..5).for_each(|_| t.round());
        let let_in = t.users[5].cached.is_some();
        assert_eq!(let_in, !fetch_ahead, "fetch_ahead: {fetch_ahead}");
        t.stage.let_disk(u64::MAX);
        t.play();
        whole(&t);
        assert!(t.users[4].cached >= Some(1390), "{:?}", t.users[4].cached);
        assert_eq!(t.users[4].first < t.users[5].first, fetch_ahead);
    }
}

/// What was fetched ahead has to go again before there is a place for its request: it is fetched
/// once more, and not read.
#[test]
fn what_was_fetched_ahead_and_had_to_go_is_fetched_again() {
    let ahead = EngineConfig {
        fetch_ahead: true,
        max_active: 1,
        ..config(false)
    };
    let (_dir, mut t) = one_on_disk("again", ahead);
    t.ask(ask(13, 40, 400));
    let next = next_turn(&t, 1, 5);
    t.ask(next);
    t.until("it is there", |t| t.engine.stats().disk_fetched_ahead == 1);
    // Another program needs the memory of all that lies idle.
    t.machine.short.store(1, Relaxed);
    t.until("it has gone", |t| t.machine.open.load(Relaxed) == 1);
    t.machine.short.store(0, Relaxed);
    assert!(!t.users[3].ended && t.users[4].cached.is_none(), "too late");
    t.play();
    whole(&t);
    assert_eq!(t.engine.stats().disk_fetched, 2);
    assert!(t.users[4].cached >= Some(1390), "{:?}", t.users[4].cached);
}

/// With separate keys a request without one leaves nothing behind, also if it was broken off and
/// its client has gone.
#[test]
fn a_request_without_a_key_that_left_leaves_nothing() {
    let c = EngineConfig {
        background: true,
        separate_keys: true,
        ..config(false)
    };
    let mut t = Table::new(c, ROOM);
    t.ask(Request {
        background: true,
        ..ask(11, 3000, 5)
    });
    let begun = |t: &Table| t.did().contains(&Did::Read(11, false));
    t.until("it is read", begun);
    t.ask(ask(12, 100, 60));
    let stopped = |t: &Table| t.engine.stats().background_stops > 0;
    t.until("it is broken off", stopped);
    t.answers.lock().unwrap()[0].cancel();
    t.play();
    (0..5).for_each(|_| t.round());
    assert_eq!(t.machine.open.load(Relaxed), 0);
}
