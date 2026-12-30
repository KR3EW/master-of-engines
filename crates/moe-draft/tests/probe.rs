//! Width probes of the gate ([`moe_draft::Gate::probe_width`]): a width that the starting table
//! holds for too dear is tried a few times, and then its own time decides.

use moe_draft::toy::TestRng;
use moe_draft::{CostProfile, CostTable, Gate, GateConfig};

const MOST: usize = 8;
/// Milliseconds of a pass by rows in the starting table: five and more cost far more than four.
const TABLE: [f64; MOST] = [20.0, 22.0, 25.0, 28.8, 44.0, 46.0, 48.0, 53.8];
/// The device computes them faster than the table says ...
const CHEAP: [f64; MOST] = [20.0, 22.0, 25.0, 28.8, 34.0, 37.0, 40.0, 43.0];
/// ... or slower.
const DEAR: [f64; MOST] = [20.0, 22.0, 25.0, 28.8, 48.0, 52.0, 56.0, 60.0];

fn gate(on: bool) -> Gate {
    let mut gate = Gate::new(CostTable::planning_baseline(), GateConfig::default());
    gate.set_cost_profile(CostProfile::new(TABLE.map(|ms| ms * 1e-3).to_vec()));
    gate.set_width_probes(on);
    gate
}

/// What a pass was: its rows, and whether it tried them.
type Pass = (usize, bool);

/// One pass of `running` conversations; `time` gives milliseconds by rows.
fn pass(gate: &mut Gate, running: usize, time: impl FnOnce(usize) -> f64) -> Pass {
    let tried = gate.probe_width(running, MOST);
    let rows = tried.unwrap_or_else(|| gate.best_width(running, MOST));
    gate.observe_pass(rows, time(rows) * 1e-3);
    (rows, tried.is_some())
}

fn passes(gate: &mut Gate, n: usize, running: usize, time: &[f64; MOST]) -> Vec<Pass> {
    (0..n)
        .map(|_| pass(gate, running, |rows| time[rows - 1]))
        .collect()
}

fn tries(passes: &[Pass]) -> Vec<usize> {
    let tried = passes.iter().enumerate().filter(|(_, p)| p.1);
    tried.map(|(i, _)| i).collect()
}

#[test]
fn a_cheap_width_is_found_after_a_few_tries_far_apart() {
    for running in [5, 6] {
        // The narrow width wins by the table alone, however long it goes on.
        let off = passes(&mut gate(false), 2000, running, &CHEAP);
        assert!(off.iter().all(|p| *p == (4, false)), "{running}");
        let on = passes(&mut gate(true), 2000, running, &CHEAP);
        // Never more than eight, fewer if the first ones say enough beside the table.
        let at = tries(&on);
        assert!((1..=8).contains(&at.len()), "{running}: {at:?}");
        assert!(at.iter().zip(1..).all(|(&i, k)| i == 16 * k - 1), "{at:?}");
        assert!(at.iter().all(|&i| on[i].0 == running));
        let found = at[at.len() - 1] + 1;
        assert!(on[..found].iter().all(|p| p.1 || p.0 == 4));
        assert!(on[found..].iter().all(|p| *p == (running, false)));
    }
}

#[test]
fn a_slow_spell_during_the_first_eight_passes_does_not_lock_out_the_full_width() {
    let mut g = gate(true);
    for _ in 0..8 {
        g.observe_pass(4, 0.0288);
    }
    assert_eq!(passes(&mut g, 3, 8, &TABLE), vec![(8, false); 3]);
    let mut slow = TABLE;
    slow[7] *= 1.12;
    assert_eq!(passes(&mut g, 5, 8, &slow), vec![(8, false); 5]);
    assert_eq!(g.width_measurements(8), 8);
    assert!(g.best_width(8, MOST) < 8);
    let next = passes(&mut g, 2000, 8, &TABLE);
    assert_eq!(tries(&next).first(), Some(&63));
    assert!(next[1500..].iter().all(|p| *p == (8, false)));
}

#[test]
fn a_width_that_used_to_win_can_recover_after_a_slow_spell() {
    for normal in [true, false] {
        let mut g = gate(true);
        for _ in 0..8 {
            g.observe_pass(4, 0.0288);
            g.observe_pass(8, 0.0538);
        }
        assert_eq!(passes(&mut g, 16, 8, &TABLE), vec![(8, false); 16]);
        let mut slow = TABLE;
        slow[7] *= 1.12;
        assert_eq!(passes(&mut g, 5, 8, &slow), vec![(8, false); 5]);
        assert!(g.best_width(8, MOST) < 8);
        let next = passes(&mut g, 2000, 8, if normal { &TABLE } else { &slow });
        let tried = tries(&next);
        assert_eq!(tried.first(), Some(&63));
        assert!(tried.windows(2).all(|p| p[1] - p[0] >= 64));
        assert!(tried.len() <= 16);
        let expected = if normal { 8 } else { 7 };
        assert!(next[1500..].iter().all(|p| *p == (expected, false)));
    }
}

#[test]
fn a_dear_width_is_left_alone_after_eight_tries() {
    for running in [5, 6] {
        let mut gate = gate(true);
        let on = passes(&mut gate, 5000, running, &DEAR);
        assert_eq!(tries(&on).len(), 8, "{running}");
        assert!(on.iter().all(|p| p.0 == if p.1 { running } else { 4 }));
        assert_eq!(gate.width_measurements(running), 8);
    }
}

/// The first use of a row stage takes far longer than the ones behind it. Counted like the others
/// it would keep the width out for good, since nobody tries it again.
#[test]
fn a_few_slow_passes_do_not_condemn_a_width() {
    let mut gate = gate(true);
    let mut wide = 0;
    for _ in 0..2000 {
        pass(&mut gate, 6, |rows| {
            wide += u32::from(rows == 6);
            CHEAP[rows - 1] * if rows == 6 && wide <= 3 { 3.0 } else { 1.0 }
        });
    }
    assert_eq!(gate.best_width(6, MOST), 6);
}

/// Times that do not count (many times the table) do not lead to tries without end.
#[test]
fn a_width_that_cannot_be_measured_is_given_up() {
    let mut gate = gate(true);
    let on: Vec<Pass> = (0..5000)
        .map(|_| {
            pass(&mut gate, 6, |rows| {
                TABLE[rows - 1] * if rows == 6 { 10.0 } else { 1.0 }
            })
        })
        .collect();
    assert_eq!(tries(&on).len(), 16);
    assert_eq!(gate.width_measurements(6), 0);
    assert!(on[256..].iter().all(|p| p.0 == 4));
}

/// Conversations come and go: tries stay as rare, each width has its own few, and passes of a
/// width that were computed anyway count as measurements.
#[test]
fn a_changing_load_keeps_retries_bounded() {
    for seed in 0..50 {
        let mut rng = TestRng(seed);
        let mut gate = gate(true);
        let mut running = 1;
        let mut all = Vec::new();
        let mut won = [false; MOST];
        let mut skipped = [0; MOST];
        for i in 0..6000 {
            if i % (1 + rng.below(12) as usize) == 0 {
                running = 1 + rng.below(10) as usize;
            }
            let noise = 0.8 + 0.4 * rng.unit();
            let width = running.min(MOST);
            let known = gate.width_measurements(width) >= 8;
            let one = pass(&mut gate, running, |rows| DEAR[rows - 1] * noise);
            skipped[width - 1] += 1;
            if known && one.1 {
                assert!(won[width - 1]);
                assert!(skipped[width - 1] >= 64);
            }
            won[width - 1] |= one == (width, false);
            skipped[one.0 - 1] = 0;
            assert!(one.0 <= running.min(MOST));
            assert!(!one.1 || one.0 == running.min(MOST), "all that fit");
            all.push(one);
        }
        let at = tries(&all);
        assert!(at.windows(2).all(|w| w[1] - w[0] >= 16), "{seed}: {at:?}");
        for width in 1..=MOST {
            let n = at.iter().filter(|&&i| all[i].0 == width).count();
            let limit = if won[width - 1] { 16 } else { 8 };
            assert!(n <= limit, "{seed}: {n} tries of {width}");
        }
        assert!(!at.is_empty(), "{seed}");
    }
}

/// The probes change which width is chosen, not what drafts are weighed with.
#[test]
fn drafts_are_priced_as_without_probes() {
    let (mut off, mut on) = (gate(false), gate(true));
    for i in 0..400 {
        let rows = 1 + i % MOST;
        for gate in [&mut off, &mut on] {
            gate.observe_pass(rows, CHEAP[rows - 1] * 1e-3);
        }
    }
    for rows in 1..=MOST {
        let price = |g: &Gate| g.expected_pass_seconds(rows);
        assert_eq!(price(&off), price(&on));
    }
}
