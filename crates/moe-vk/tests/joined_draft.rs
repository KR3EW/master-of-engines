//! A draft of one step in one submission with the pass behind it: every number the caller
//! sees is the one of two submissions, whether it asks for that pass next or for another.
//!
//! Needs a device, `glslc` and `MOE_TINY_MODEL_DIR`; skips otherwise.

mod backend_support;

use backend_support::Checkpoint;
use moe_core::{Backend, DraftPick, DraftPicker, PassOptions, PickSpec, Row, RowRequest};
use moe_sample::SamplerParams;
use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::kernel_choice::KernelTuning;

const OPTIONS: PassOptions = PassOptions { mtp_context: true };
const SEED: u64 = 17;

struct Coupled(SamplerParams);

impl DraftPicker for Coupled {
    fn pick(&mut self, _: u64, _: u64, _: &[f32]) -> Option<DraftPick> {
        panic!("the device draws")
    }
    fn sampling(&self, _: u64) -> Option<(SamplerParams, u64)> {
        Some((self.0.clone(), SEED))
    }
}

fn open(join: bool, ahead: &str) -> Option<VkBackend> {
    open_with(join, ahead, "std")
}

fn open_with(join: bool, ahead: &str, filter: &str) -> Option<VkBackend> {
    let options = VkOptions {
        max_context: 4096,
        // Without the short list there is no chain, and nothing to join.
        draft_shortlist: true,
        // One submission per pass, as the folded plan of the write path has it.
        cost: moe_vk::CostModel {
            weight_bytes_per_s: 1e15,
            seconds_per_dispatch: 1e-12,
        },
        ..VkOptions::default()
    };
    let mut b = backend_support::backend(Checkpoint::TinyX32, "joined_draft", options)?;
    let fast = serde_json::json!({"draft_rows": "one", "ahead": ahead, "draft_filter": filter});
    let one = serde_json::json!({"moe_kernel_tuning": 1, "fast": fast});
    b.set_kernel_tuning(KernelTuning::from_json(&one).unwrap())
        .unwrap();
    b.set_draft_chain(true);
    b.set_draft_shortlist_in_step(true);
    b.set_join(join);
    // A real device keeps its limit and is fast enough for it.
    let _ = b.join_without_time_limit();
    let _ = b.draft_behind_without_time_limit();
    b.open(1).unwrap();
    let list: Vec<u32> = (0..4096).collect();
    b.set_draft_shortlist(1, &list);
    Some(b)
}

fn rows(at: u64, tokens: &[u32]) -> Vec<RowRequest> {
    tokens
        .iter()
        .enumerate()
        .map(|(i, &token)| RowRequest {
            row: Row {
                conversation: 1,
                position: at + i as u64,
                parent: (i > 0).then(|| i as u32 - 1),
            },
            token,
            logits: false,
        })
        .collect()
}

/// Everything a run shows, bit by bit.
fn run(b: &mut VkBackend, params: &SamplerParams) -> Vec<Vec<u32>> {
    let mut seen = Vec::new();
    let mut last = 1000;
    for step in 0..180u64 {
        let at = b.committed_len(1).unwrap();
        let mut tokens = vec![last];
        if at > 0 {
            // Now and then the caller did not expect the pair, or asks for something else.
            b.expect_pair(step % 7 != 3);
            let depth = 1 + usize::from(step % 11 == 5);
            let d = b
                .mtp_draft_with(1, last, depth, &mut Coupled(params.clone()))
                .unwrap();
            seen.push(d.tokens.clone());
            seen.push(
                d.hidden
                    .iter()
                    .chain(&d.probabilities)
                    .map(|x| x.to_bits())
                    .collect(),
            );
            tokens.extend(&d.tokens);
        }
        match step % 13 {
            4 => tokens.truncate(1),
            8 => tokens.push(77),
            9 if tokens.len() > 1 => tokens[1] = 78,
            _ => {}
        }
        let requests = rows(at, &tokens);
        let specs: Vec<_> = (0..tokens.len() as u64)
            .map(|i| {
                Some(PickSpec {
                    params,
                    seed: SEED,
                    position: at + i + 1,
                })
            })
            .collect();
        let pass = b.forward_picked(&requests, &specs, &OPTIONS).unwrap();
        let picks: Vec<u32> = pass
            .picks
            .iter()
            .map(|p| p.as_ref().unwrap().as_ref().unwrap().token)
            .collect();
        for i in 0..tokens.len() {
            seen.push(pass.output.hidden(i).iter().map(|x| x.to_bits()).collect());
        }
        // As far as the rows were right, and every fifth time only the first.
        let mut keep = 1;
        while keep < tokens.len() && picks[keep - 1] == tokens[keep] && step % 5 != 0 {
            keep += 1;
        }
        b.commit(&(0..keep as u32).collect::<Vec<_>>()).unwrap();
        last = picks[keep - 1];
        seen.push(picks);
    }
    let state = b.export_state(1).unwrap();
    for a in &state.attn {
        for x in [&a.k, &a.v] {
            seen.push(x.iter().map(|x| x.to_bits()).collect());
        }
    }
    seen
}

#[test]
fn a_joined_pass_has_the_bits_of_two_submissions() {
    for params in [SamplerParams::greedy(), SamplerParams::default()] {
        let (Some(mut apart), Some(mut joined)) = (open(false, "std"), open(true, "std")) else {
            return;
        };
        let (want, got) = (run(&mut apart, &params), run(&mut joined, &params));
        assert_eq!(want.len(), got.len());
        for (i, (w, g)) in want.iter().zip(&got).enumerate() {
            assert!(w == g, "entry {i} differs");
        }
        assert_eq!(apart.joined_passes(), (0, 0));
        let (used, missed) = joined.joined_passes();
        println!("{used} joined passes used, {missed} dropped");
        assert!(used > 60 && missed > 10, "{used} used, {missed} dropped");
    }
}

/// Writes 120 tokens with drafts of `depth` steps, checked as the engine does: the tokens, how many drafted rows were taken and refused, and the state at the end.
fn written(
    b: &mut VkBackend,
    params: &SamplerParams,
    depth: usize,
) -> (Vec<u32>, [u32; 2], Vec<u32>) {
    let mut text = vec![1000u32];
    let mut rows_taken = [0; 2];
    while text.len() < 120 {
        let at = b.committed_len(1).unwrap();
        let mut tokens = vec![text[at as usize]];
        if at > 0 && depth > 0 {
            b.expect_pair(depth == 1);
            let mut picker = Any(params.clone());
            let d = b.mtp_draft_with(1, tokens[0], depth, &mut picker).unwrap();
            tokens.extend(d.tokens);
        }
        let specs: Vec<_> = (1..=tokens.len() as u64)
            .map(|i| {
                Some(PickSpec {
                    params,
                    seed: SEED,
                    position: at + i,
                })
            })
            .collect();
        let pass = (b.forward_picked(&rows(at, &tokens), &specs, &OPTIONS)).unwrap();
        let picks: Vec<u32> = (pass.picks.iter())
            .map(|p| p.as_ref().unwrap().as_ref().unwrap().token)
            .collect();
        let mut keep = 1;
        while keep < tokens.len() && picks[keep - 1] == tokens[keep] {
            keep += 1;
        }
        rows_taken[0] += keep as u32 - 1;
        rows_taken[1] += (tokens.len() - keep) as u32;
        // The same end for every depth, so that the states can be compared.
        keep = keep.min(120 - text.len());
        b.commit(&(0..keep as u32).collect::<Vec<_>>()).unwrap();
        text.extend(&picks[..keep]);
    }
    let s = b.export_state(1).unwrap();
    let trunk = s.attn.iter().flat_map(|a| a.k.iter().chain(&a.v));
    let state = trunk.chain(&s.last_hidden).map(|x| x.to_bits()).collect();
    (text, rows_taken, state)
}

/// Draws from logits like the sampler where the device does not.
struct Any(SamplerParams);

impl DraftPicker for Any {
    fn pick(&mut self, _: u64, position: u64, logits: &[f32]) -> Option<DraftPick> {
        let choice = moe_sample::sample(logits, &self.0, SEED, position).ok()?;
        Some(DraftPick {
            token: choice.token,
            probability: 0.5,
        })
    }
    fn sampling(&self, _: u64) -> Option<(SamplerParams, u64)> {
        Some((self.0.clone(), SEED))
    }
}

/// Requests with a nucleus filter whose drafts are drawn without it: the tokens and the state are
/// those of writing without drafts.
#[test]
fn drafts_without_the_nucleus_change_no_token() {
    for (temperature, top_p, top_k) in [(1.0, 0.95, 0), (0.7, 0.8, 20), (0.0, 0.9, 0)] {
        let params = SamplerParams {
            temperature,
            top_p,
            top_k,
            ..SamplerParams::default()
        };
        let Some(mut plain) = open(false, "std") else {
            return;
        };
        let want = written(&mut plain, &params, 0);
        for (join, depth) in [(false, 1), (true, 1), (false, 2), (false, 3)] {
            let mut b = open_with(join, "std", "free").expect("as before");
            let got = written(&mut b, &params, depth);
            let what = format!("top_p {top_p}, join {join}, depth {depth}");
            assert_eq!(got.0, want.0, "{what}");
            assert!(got.2 == want.2, "{what}: other state");
            let (used, missed) = b.joined_passes();
            let [taken, refused] = got.1;
            println!("{what}: {taken} rows taken, {refused} refused");
            assert!(b.chain_steps() > 20, "{what}");
            // Such a draft runs by itself, whatever `join` says.
            assert_eq!((used, missed), (0, 0), "{what}");
        }
    }
}

/// With the page tables made while the device computes: the same bits, joined or not.
#[test]
fn tables_made_ahead_change_no_bit() {
    let params = SamplerParams::default();
    let Some(mut plain) = open(false, "std") else {
        return;
    };
    let want = run(&mut plain, &params);
    for join in [false, true] {
        let mut b = open(join, "tables").expect("as before");
        let got = run(&mut b, &params);
        assert_eq!(want.len(), got.len());
        for (i, (w, g)) in want.iter().zip(&got).enumerate() {
            assert!(w == g, "join {join}: entry {i} differs");
        }
        let t = b.write_times();
        println!("join {join}: {t:?}");
        assert!(t.tables_ahead > t.tables_late, "{t:?}");
    }
}

/// Drafts and passes over a text that is known, so that rows are accepted: one, two, three or
/// four of them, and sometimes a wrong one between. Without `truth` the text itself.
fn run_known(b: &mut VkBackend, params: &SamplerParams, truth: Option<&[u32]>) -> Vec<Vec<u32>> {
    let mut seen = Vec::new();
    let mut text = vec![1000u32];
    let steps = if truth.is_some() { 100 } else { 330 };
    for step in 0..steps {
        let at = b.committed_len(1).unwrap();
        let last = text[at as usize];
        let mut tokens = vec![last];
        // Longer than one step with each depth: the engine expects the last one again.
        let depth = 1 + step / 12 % 3;
        if let Some(truth) = truth {
            if at > 0 && step % 17 != 0 {
                let mut picker = Coupled(params.clone());
                let d = b.mtp_draft_with(1, last, depth, &mut picker).unwrap();
                seen.push(d.tokens.clone());
                let floats = d.hidden.iter().chain(&d.probabilities);
                seen.push(floats.map(|x| x.to_bits()).collect());
            }
            tokens.extend(&truth[at as usize + 1..][..depth]);
            if step % 4 == 1 {
                let wrong = 1 + step / 4 % depth;
                tokens[wrong] = (tokens[wrong] + 1) % 4000;
            }
        }
        let specs: Vec<_> = (0..tokens.len() as u64)
            .map(|i| {
                Some(PickSpec {
                    params,
                    seed: SEED,
                    position: at + i + 1,
                })
            })
            .collect();
        let pass = b
            .forward_picked(&rows(at, &tokens), &specs, &OPTIONS)
            .unwrap();
        let picks: Vec<u32> = (pass.picks.iter())
            .map(|p| p.as_ref().unwrap().as_ref().unwrap().token)
            .collect();
        for i in 0..tokens.len() {
            seen.push(pass.output.hidden(i).iter().map(|x| x.to_bits()).collect());
        }
        let mut keep = 1;
        while keep < tokens.len() && picks[keep - 1] == tokens[keep] {
            keep += 1;
        }
        if step % 23 == 22 {
            // The answer ends before the last accepted row.
            keep = 1;
        }
        b.commit(&(0..keep as u32).collect::<Vec<_>>()).unwrap();
        text.extend(&picks[..keep]);
        seen.push(picks);
    }
    let state = b.export_state(1).unwrap();
    for a in &state.attn {
        for x in [&a.k, &a.v] {
            seen.push(x.iter().map(|x| x.to_bits()).collect());
        }
    }
    if truth.is_none() { vec![text] } else { seen }
}

/// The draft behind the pass it begins from, in one submission: every draft, every pass and the
/// state at the end have the bits of two submissions, however many rows were accepted.
#[test]
fn a_draft_behind_its_pass_changes_no_bit() {
    let params = SamplerParams::default();
    let Some(mut first) = open(false, "std") else {
        return;
    };
    let truth = run_known(&mut first, &params, None).remove(0);
    let want = run_known(
        &mut open(false, "std").expect("as before"),
        &params,
        Some(&truth),
    );
    for join in [false, true] {
        let mut b = open(join, "draft").expect("as before");
        let got = run_known(&mut b, &params, Some(&truth));
        let (used, unused) = b.drafts_behind();
        println!("join {join}: {used} drafts used, {unused} not");
        assert_eq!(want.len(), got.len());
        for (i, (w, g)) in want.iter().zip(&got).enumerate() {
            assert!(w == g, "join {join}: entry {i} differs");
        }
        assert!(used > 20 && unused > 0, "{used} used, {unused} not");
    }
}

/// What the caller does after a pass that handed a draw back.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Then {
    /// Goes on as ever.
    On,
    /// Asks for a draft of other depth.
    OtherDepth,
    /// Ends the answer behind the first row.
    First,
    /// Drops the pass and asks for a shorter one.
    Dropped,
    /// Ends the conversation with the pass still open, and begins it again in its pages.
    Closed,
    /// Accepts the rows and goes back to the beginning.
    Back,
    /// Turns to another conversation first.
    Other,
}

const HEAD: usize = 3;

/// One conversation after the other, as a caller sees them.
struct Caller<'a> {
    b: &'a mut VkBackend,
    text: &'a [u32],
    params: SamplerParams,
    seen: Vec<(String, Vec<u32>)>,
    what: String,
}

impl Caller<'_> {
    fn see(&mut self, name: &str, words: Vec<u32>) {
        self.seen.push((format!("{}: {name}", self.what), words));
    }

    fn at(&self, id: u64) -> usize {
        self.b.committed_len(id).unwrap() as usize
    }

    fn draft(&mut self, id: u64, depth: usize) {
        let first = self.text[self.at(id)];
        let mut picker = Coupled(self.params.clone());
        let d = self
            .b
            .mtp_draft_with(id, first, depth, &mut picker)
            .unwrap();
        let floats = d.hidden.iter().chain(&d.probabilities);
        let words = d.tokens.iter().copied().chain(floats.map(|x| x.to_bits()));
        self.see("draft", words.collect());
    }

    /// A pass over the next `n` tokens of the text, so every row but the last can be accepted.
    fn pass(&mut self, id: u64, n: usize) {
        let at = self.at(id);
        let mut requests = rows(at as u64, &self.text[at..at + n]);
        for r in &mut requests {
            r.row.conversation = id;
        }
        let specs: Vec<_> = (1..=n as u64)
            .map(|i| {
                Some(PickSpec {
                    params: &self.params,
                    seed: SEED,
                    position: at as u64 + i,
                })
            })
            .collect();
        let pass = self.b.forward_picked(&requests, &specs, &OPTIONS).unwrap();
        let picks: Vec<u32> = (pass.picks.iter())
            .map(|p| p.as_ref().unwrap().as_ref().unwrap().token)
            .collect();
        assert_eq!(picks, self.text[at + 1..=at + n], "{}", self.what);
        for i in 0..n {
            let hidden = pass.output.hidden(i).iter().map(|x| x.to_bits());
            self.see("row", hidden.collect());
        }
    }

    fn commit(&mut self, n: usize) {
        self.b.commit(&(0..n as u32).collect::<Vec<_>>()).unwrap();
    }

    /// Every number the conversation holds, the rows of the draft block among them.
    fn state(&mut self, id: u64) {
        let s = self.b.export_state(id).unwrap();
        let mut words: Vec<u32> = s.last_hidden.iter().map(|x| x.to_bits()).collect();
        for a in s.attn.iter().chain(&s.mtp) {
            words.extend(
                [&a.k, &a.v, &a.ki]
                    .into_iter()
                    .flatten()
                    .map(|x| x.to_bits()),
            );
        }
        for g in &s.gdp {
            words.extend(g.z.iter().chain(&g.window).map(|x| x.to_bits()));
        }
        self.see("state", words);
    }

    fn begin(&mut self, id: u64) {
        self.b.open(id).unwrap();
        let list: Vec<u32> = (0..4096).collect();
        self.b.set_draft_shortlist(id, &list);
        for _ in 0..HEAD {
            self.pass(id, 1);
            self.commit(1);
        }
    }
}

/// Depth of the drafts, the row that is handed back, whether the full head draws it, whether
/// the pass is to go with the draft before it, and what comes then.
type Case = (usize, usize, bool, bool, Then);

fn cases() -> Vec<Case> {
    use Then::*;
    let all = [On, OtherDepth, First, Dropped, Closed, Back, Other];
    let mut out = Vec::new();
    for depth in 1..=3 {
        for row in 0..=depth {
            // Two steps and a row behind the one handed back: there the draft writes its own
            // rows where the host will accept some of the pass.
            let most = if depth > 1 && row < depth { 7 } else { 2 };
            out.extend(
                all[..most]
                    .iter()
                    .map(|then| (depth, row, true, false, *then)),
            );
            out.push((depth, row, false, false, all[(depth + row) % 7]));
        }
    }
    for (row, full) in [(0, true), (1, true), (0, false), (1, false)] {
        out.push((1, row, full, true, On));
    }
    out
}

/// Goes through all cases; `hand_back`: the draws really come back.
fn handed_back(b: &mut VkBackend, text: &[u32], hand_back: bool) -> Vec<(String, Vec<u32>)> {
    let mut c = Caller {
        b,
        text,
        params: SamplerParams::default(),
        seen: Vec::new(),
        what: "begin".into(),
    };
    c.b.close(1).unwrap();
    c.begin(1);
    c.begin(2);
    let mut start = c.b.checkpoint(1).unwrap();
    // Every kind of pass and draft once by itself: only what has a time goes together.
    c.b.expect_pair(false);
    for depth in 1..=3 {
        c.draft(1, depth);
        c.pass(1, depth + 1);
        c.commit(1);
    }
    for (depth, row, full, pair, then) in cases() {
        c.what = format!("depth {depth}, row {row}, full {full}, pair {pair}, {then:?}");
        c.b.rollback(1, &start).unwrap();
        // Two drafts of one depth, then a pass takes its draft with it; else this one is ready
        // and there is nothing to join.
        c.draft(1, if pair { 2 } else { depth });
        c.pass(1, 1);
        c.commit(1);
        if pair && hand_back {
            c.b.hand_back_draw(row, full).unwrap();
        }
        c.b.expect_pair(pair);
        c.draft(1, depth);
        c.b.expect_pair(false);
        if !pair && hand_back {
            c.b.hand_back_draw(row, full).unwrap();
        }
        c.pass(1, depth + 1);
        let mut next = depth;
        match then {
            Then::On => c.commit(depth + 1),
            Then::OtherDepth => {
                c.commit(depth + 1);
                next = depth % 3 + 1;
            }
            Then::First => c.commit(1),
            Then::Dropped => {
                c.pass(1, 2);
                c.commit(2);
            }
            Then::Closed => {
                c.b.close(1).unwrap();
                c.begin(1);
                start = c.b.checkpoint(1).unwrap();
            }
            Then::Back => {
                c.commit(depth + 1);
                c.b.rollback(1, &start).unwrap();
            }
            Then::Other => {
                c.commit(depth + 1);
                c.state(1);
                let begun = c.b.checkpoint(2).unwrap();
                c.draft(2, depth);
                c.pass(2, 2);
                c.commit(2);
                c.state(2);
                c.b.rollback(2, &begun).unwrap();
            }
        }
        c.state(1);
        c.draft(1, next);
        c.state(1);
        c.pass(1, 2);
        c.commit(2);
        c.state(1);
    }
    c.seen
}

fn known_text(b: &mut VkBackend) -> Vec<u32> {
    let params = SamplerParams::default();
    let mut text = vec![1000];
    for at in 0..20 {
        let spec = Some(PickSpec {
            params: &params,
            seed: SEED,
            position: at + 1,
        });
        let last = *text.last().unwrap();
        let pass = b.forward_picked(&rows(at, &[last]), &[spec], &OPTIONS);
        let pick = pass.unwrap().picks[0]
            .as_ref()
            .unwrap()
            .as_ref()
            .unwrap()
            .token;
        text.push(pick);
        b.commit(&[0]).unwrap();
    }
    text
}

fn compare_handed_back(ahead: &str) {
    let Some(mut plain) = open(false, "std") else {
        return;
    };
    let text = known_text(&mut plain);
    let want = handed_back(&mut plain, &text, false);
    assert_eq!(plain.handed_back(), [0; 3]);
    let pairs = cases().iter().filter(|c| c.3).count() as u64;
    let others = cases().len() as u64 - pairs;
    let mut wrong = Vec::new();
    for join in [false, true] {
        let mut b = open(join, ahead).expect("as before");
        let got = handed_back(&mut b, &text, true);
        // Every case came about, in the way it was meant.
        let [alone, behind, joined] = b.handed_back();
        let t = b.write_times();
        println!(
            "{ahead}, join {join}: handed back {alone} alone, {behind} before a draft, {joined} behind one; {t:?}"
        );
        assert_eq!(joined, if join { pairs } else { 0 });
        assert_eq!(behind, if ahead == "draft" { others } else { 0 });
        assert_eq!(alone + behind + joined, pairs + others);
        assert!(t.tables_ahead > t.tables_late, "{t:?}");
        assert_eq!(want.len(), got.len());
        for ((name, w), (_, g)) in want.iter().zip(&got) {
            if w != g {
                wrong.push(format!("{ahead}, join {join}, {name}"));
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} differ:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// The device counts the rows that are accepted, and a draw it hands back ends its count. The
/// host then draws and may accept more, among them rows the draft has written over.
#[test]
fn a_draw_handed_back_before_its_draft_costs_no_row() {
    compare_handed_back("draft");
}

/// Tables made ahead are for one number of accepted rows each: a draw that comes back, a pass
/// computed again and one that is dropped take those of their own outcome.
#[test]
fn a_draw_handed_back_takes_no_tables_of_another_outcome() {
    compare_handed_back("tables");
}
