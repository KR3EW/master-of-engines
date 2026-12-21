//! Evaluation of the raw records of `draft_acceptance run` (no model needed).

use std::collections::BTreeMap;
use std::path::Path;

use moe_draft::{ClaimReading, CostTable, Gate, GateCandidate, GateConfig, LookupIndex};
use serde_json::{Value, json};

use crate::AnyError;

/// Time model of a pass for the modelled tokens per second.
#[derive(Clone, Debug)]
pub(crate) struct CostModel {
    /// A pass with one row, in seconds.
    pub(crate) pass_s: f64,
    /// Each further row.
    pub(crate) row_s: f64,
    /// One MTP draft step.
    pub(crate) step_s: f64,
    /// One MTP draft step from the short list.
    pub(crate) list_step_s: f64,
    /// Pass time by row count (a device profile); replaces `pass_s` and `row_s`.
    pub(crate) by_rows: Option<Vec<f64>>,
}

impl Default for CostModel {
    fn default() -> Self {
        CostModel {
            pass_s: 0.020,
            row_s: 0.002,
            step_s: 0.0013,
            list_step_s: 0.0013,
            by_rows: None,
        }
    }
}

impl CostModel {
    fn profile(&self) -> Option<moe_draft::CostProfile> {
        self.by_rows.clone().and_then(moe_draft::CostProfile::new)
    }

    /// Seconds of a pass with `rows` rows.
    fn pass(&self, rows: usize) -> f64 {
        match self.profile() {
            Some(p) => p.pass_seconds(rows),
            None => self.table().pass_seconds(rows),
        }
    }

    fn table(&self) -> CostTable {
        CostTable {
            pass_base_s: (self.pass_s - self.row_s).max(0.0),
            row_s: self.row_s,
        }
    }
}

pub(crate) fn main(args: &[String]) -> Result<(), AnyError> {
    let mut out = None;
    let mut cost = CostModel::default();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut ms = || -> Result<f64, String> {
            it.next()
                .and_then(|v| v.parse::<f64>().ok())
                .map(|v| v / 1000.0)
                .ok_or(format!("{a} needs milliseconds"))
        };
        match a.as_str() {
            "--out" => out = it.next().cloned(),
            "--pass-ms" => cost.pass_s = ms()?,
            "--row-ms" => cost.row_s = ms()?,
            "--step-ms" => cost.step_s = ms()?,
            "--list-step-ms" => cost.list_step_s = ms()?,
            "--rows-ms" => {
                let list = it.next().ok_or("--rows-ms needs a list of milliseconds")?;
                let v: Vec<f64> = list
                    .split(',')
                    .map(|x| x.trim().parse::<f64>().map(|ms| ms / 1000.0))
                    .collect::<Result<_, _>>()
                    .map_err(|_| format!("--rows-ms: {list}"))?;
                cost.by_rows = Some(v);
            }
            _ => return Err(format!("unknown option {a}").into()),
        }
    }
    let out = out.ok_or("summarize needs --out <dir>")?;
    summarize(Path::new(&out), &cost)
}

/// One draft of a record: the picks of every way per step, and the truth.
struct Draft {
    at: usize,
    truth: Vec<u32>,
    picks: BTreeMap<String, Vec<u32>>,
    second: Vec<u32>,
    in_list: Vec<Vec<bool>>,
    q: Vec<f64>,
    margin: Vec<f64>,
    alt1: Option<u32>,
    probe_swap: Option<u32>,
    probe_same: Option<u32>,
}

struct Record {
    case: String,
    mode: String,
    lang: String,
    kind: String,
    format: String,
    lists: Vec<usize>,
    prompt: Vec<u32>,
    generated: Vec<u32>,
    thinking: Vec<bool>,
    drafts: Vec<Option<Draft>>,
    seconds: Vec<f64>,
    partial: bool,
}

fn u32s(v: &Value) -> Vec<u32> {
    v.as_array()
        .into_iter()
        .flatten()
        .map(|t| t.as_u64().map_or(u32::MAX, |t| t as u32))
        .collect()
}

fn f64s(v: &Value) -> Vec<f64> {
    v.as_array()
        .into_iter()
        .flatten()
        .map(|t| t.as_f64().unwrap_or(0.0))
        .collect()
}

fn load(path: &Path) -> Result<Record, AnyError> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let v: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let lists: Vec<usize> = u32s(&v["lists"]).into_iter().map(|n| n as usize).collect();
    let generated = u32s(&v["generated"]);
    let mut drafts: Vec<Option<Draft>> = (0..generated.len()).map(|_| None).collect();
    let sampled = v["mode"] == "sampled";
    for d in v["drafts"].as_array().into_iter().flatten() {
        let at = d["at"].as_u64().unwrap_or(u64::MAX) as usize;
        if at >= drafts.len() {
            continue;
        }
        let mut picks = BTreeMap::new();
        let (full, list) = if sampled {
            ("coupled", "coupled_list")
        } else {
            ("full", "list")
        };
        picks.insert(full.to_string(), u32s(&d["full"]));
        for (j, n) in lists.iter().enumerate() {
            picks.insert(format!("{list}{n}"), u32s(&d["lists"][j]));
        }
        if sampled {
            picks.insert("uncoupled".to_string(), u32s(&d["unc"]));
            for (j, n) in lists.iter().enumerate() {
                picks.insert(format!("uncoupled_list{n}"), u32s(&d["unc_lists"][j]));
            }
        }
        let in_list = (0..lists.len())
            .map(|j| {
                d["in_list"][j]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|b| b.as_u64() == Some(1))
                    .collect()
            })
            .collect();
        drafts[at] = Some(Draft {
            at,
            truth: u32s(&d["truth"]),
            picks,
            second: u32s(&d["second"]),
            in_list,
            q: f64s(&d["q"]),
            margin: f64s(&d["margin"]),
            alt1: d["alt1"].as_u64().map(|t| t as u32),
            probe_swap: d["probe_swap"].as_u64().map(|t| t as u32),
            probe_same: d["probe_same"].as_u64().map(|t| t as u32),
        });
    }
    Ok(Record {
        case: v["case"].as_str().unwrap_or("?").to_string(),
        mode: v["mode"].as_str().unwrap_or("?").to_string(),
        lang: v["lang"].as_str().unwrap_or("?").to_string(),
        kind: v["kind"].as_str().unwrap_or("?").to_string(),
        format: v["format"].as_str().unwrap_or("?").to_string(),
        lists,
        prompt: u32s(&v["prompt"]),
        thinking: v["thinking"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|b| b.as_u64() == Some(1))
            .collect(),
        generated,
        drafts,
        seconds: f64s(&v["seconds_per_token"]),
        partial: path.to_string_lossy().ends_with(".partial.json"),
    })
}

/// Leading hits of a pick sequence against the truth.
fn leading(picks: &[u32], truth: &[u32]) -> usize {
    picks.iter().zip(truth).take_while(|(p, t)| p == t).count()
}

#[derive(Default, Clone)]
struct Rate {
    trials: Vec<u64>,
    hits: Vec<u64>,
}

impl Rate {
    fn add(&mut self, picks: &[u32], truth: &[u32]) {
        let depth = picks.len().min(truth.len());
        if self.trials.len() < depth {
            self.trials.resize(depth, 0);
            self.hits.resize(depth, 0);
        }
        for k in 0..depth {
            self.trials[k] += 1;
            if picks[k] == truth[k] {
                self.hits[k] += 1;
            } else {
                break;
            }
        }
    }

    fn json(&self) -> Value {
        Value::Array(
            self.trials
                .iter()
                .zip(&self.hits)
                .map(|(&n, &h)| {
                    json!({"trials": n, "hits": h, "rate": if n > 0 { json!(h as f64 / n as f64) } else { Value::Null }})
                })
                .collect(),
        )
    }

    fn rate(&self, k: usize) -> Option<f64> {
        let n = *self.trials.get(k)?;
        (n > 0).then(|| self.hits[k] as f64 / n as f64)
    }
}

#[derive(Default)]
struct Group {
    positions: u64,
    rates: BTreeMap<String, Rate>,
    /// Depth 1: drafts, full miss with runner-up right.
    second_saves: (u64, u64),
    /// Truth on the list at depth 1, per list.
    coverage: Vec<(u64, u64)>,
    /// Greedy: first step with the previous token (trials, hits) and with the right one.
    alt_pairing: (u64, u64, u64),
    /// Greedy probes: trials, swapped inputs right, same-position pairing right for the next
    /// token, and for the one after.
    probes: (u64, u64, u64, u64),
    /// Depth 2 of a chain (hit at 1) against a fresh depth-1 draft one token later.
    transition: (u64, u64, u64),
    /// Fixed depth d: (passes, tokens) per way.
    fixed: BTreeMap<String, Vec<(u64, u64)>>,
    /// Lookup: positions, with proposal, first right, accepted tokens, per match length bucket.
    lookup: BTreeMap<String, (u64, u64, u64, u64)>,
    /// Better of MTP chain (fixed depth 3, main way) and lookup chain, per pass.
    oracle: (u64, u64),
    /// Gate simulation: (passes, tokens, seconds) per policy.
    gate: BTreeMap<String, (u64, u64, f64)>,
}

fn add_draft_stats(g: &mut Group, r: &Record, d: &Draft, lists: usize) {
    g.positions += 1;
    for (way, picks) in &d.picks {
        g.rates.entry(way.clone()).or_default().add(picks, &d.truth);
    }
    let main = if r.mode == "sampled" {
        "coupled"
    } else {
        "full"
    };
    if let (Some(full), Some(&t)) = (d.picks.get(main), d.truth.first()) {
        g.second_saves.0 += 1;
        if full.first() != Some(&t) && d.second.first() == Some(&t) {
            g.second_saves.1 += 1;
        }
    }
    if g.coverage.len() < lists {
        g.coverage.resize(lists, (0, 0));
    }
    for (j, row) in d.in_list.iter().enumerate().take(lists) {
        if let Some(&hit) = row.first() {
            g.coverage[j].0 += 1;
            g.coverage[j].1 += u64::from(hit);
        }
    }
    if let (Some(alt), Some(&t), Some(full)) = (d.alt1, d.truth.first(), d.picks.get(main)) {
        g.alt_pairing.0 += 1;
        g.alt_pairing.1 += u64::from(alt == t);
        g.alt_pairing.2 += u64::from(full.first() == Some(&t));
    }
    if let (Some(swap), Some(&t)) = (d.probe_swap, d.truth.first()) {
        g.probes.0 += 1;
        g.probes.1 += u64::from(swap == t);
        if let Some(same) = d.probe_same {
            g.probes.2 += u64::from(same == t);
            g.probes.3 += u64::from(d.truth.get(1) == Some(&same));
        }
    }
    // Depth transition: chain at `at` right at depth 1; compare its depth 2 with the fresh
    // depth-1 draft at `at + 1` (both name the same token).
    if let (Some(full), Some(next)) = (
        d.picks.get(main),
        r.drafts.get(d.at + 1).and_then(Option::as_ref),
    ) && full.len() >= 2
        && d.truth.len() >= 2
        && full[0] == d.truth[0]
        && let Some(fresh) = next.picks.get(main).and_then(|p| p.first())
    {
        g.transition.0 += 1;
        g.transition.1 += u64::from(full[1] == d.truth[1]);
        g.transition.2 += u64::from(*fresh == d.truth[1]);
    }
}

/// Lookup proposals at every generated position: (match length, accepted tokens).
fn lookup_runs(r: &Record) -> Vec<Option<(usize, usize, Vec<u32>)>> {
    let mut index = LookupIndex::new(3);
    index.extend(&r.prompt);
    let mut out = Vec::with_capacity(r.generated.len());
    let mut buffer = Vec::new();
    for (i, &t) in r.generated.iter().enumerate() {
        index.push(t);
        let truth = &r.generated[i + 1..];
        let proposal = index.longest_match(32, 8).map(|m| {
            buffer.clear();
            index.continuation(m, 16, &mut buffer);
            let accepted = leading(&buffer, truth);
            (m.len, accepted, buffer.clone())
        });
        out.push(proposal);
    }
    out
}

fn length_bucket(len: usize) -> &'static str {
    match len {
        0..=3 => "3",
        4..=7 => "4-7",
        8..=15 => "8-15",
        _ => "16+",
    }
}

/// The ways of picking a draft that are simulated under the gate.
fn gate_policies(mode: &str) -> Vec<(&'static str, &'static str, ClaimReading, bool, bool)> {
    let main = if mode == "sampled" { "coupled" } else { "full" };
    vec![
        // (name, way, reading of the MTP claim, lookup as second source, claim from the margin)
        ("mtp_scaled", main, ClaimReading::Scaled, false, false),
        ("mtp_binned", main, ClaimReading::Binned, false, false),
        ("mtp_scaled+lookup", main, ClaimReading::Scaled, true, false),
        ("mtp_binned+lookup", main, ClaimReading::Binned, true, false),
        (
            "margin_binned+lookup",
            main,
            ClaimReading::Binned,
            true,
            true,
        ),
        (
            "list2048_binned+lookup",
            if mode == "sampled" {
                "coupled_list2048"
            } else {
                "list2048"
            },
            ClaimReading::Binned,
            true,
            false,
        ),
    ]
}

/// One gate run over a record. Returns (passes, tokens, seconds).
#[allow(clippy::too_many_arguments)]
fn simulate_gate(
    r: &Record,
    looks: &[Option<(usize, usize, Vec<u32>)>],
    gate: &mut Gate,
    conv: u64,
    way: &str,
    with_lookup: bool,
    margin_claim: bool,
    cost: &CostModel,
) -> (u64, u64, f64) {
    let (mtp, lookup) = (0usize, 1usize);
    let n = r.generated.len();
    let (mut passes, mut tokens, mut seconds) = (0u64, 0u64, 0f64);
    let mut i = 0usize;
    while i < n {
        let truth = &r.generated[i + 1..];
        // Lookup chain with its claims.
        let mut look: Vec<(u32, f64)> = Vec::new();
        if with_lookup && let Some(Some((len, _, chain))) = looks.get(i) {
            let first = f64::from(moe_draft::LookupSource::first_p(*len));
            let rest = 0.9f64.max(first);
            let mut reach = 1.0;
            for (k, &t) in chain.iter().enumerate() {
                reach *= if k == 0 { first } else { rest };
                if reach < 0.05 {
                    break;
                }
                look.push((t, if k == 0 { first } else { rest }));
            }
        }
        let mut covered = Vec::new();
        let mut reach = 1.0;
        for (k, &(_, c)) in look.iter().enumerate() {
            reach *= gate.p_accept_in(conv, lookup, k as u32 + 1, c);
            covered.push(reach);
        }
        let draft = r.drafts.get(i).and_then(Option::as_ref);
        let available = draft.map_or(0, |d| {
            d.truth.len().min(d.picks.get(way).map_or(0, Vec::len))
        });
        let depth = if available > 0 {
            gate.draft_depth_in(conv, mtp, 1, available, &covered)
        } else {
            0
        };
        let mtp_chain: Vec<(u32, f64)> = match draft {
            Some(d) if depth > 0 => (0..depth)
                .map(|k| {
                    let claim = if margin_claim {
                        // A perturbed margin of m: the winner stays if the target's scores move
                        // by less than m; 1 - exp(-m) maps it into [0, 1) in order.
                        1.0 - (-d.margin.get(k).copied().unwrap_or(0.0).max(0.0)).exp()
                    } else {
                        d.q.get(k).copied().unwrap_or(0.5).max(0.05)
                    };
                    (d.picks[way][k], claim)
                })
                .collect(),
            _ => Vec::new(),
        };
        // Candidate tree: a shared prefix is one row.
        let mut cands: Vec<GateCandidate> = Vec::new();
        let mut tokens_of: Vec<u32> = Vec::new();
        let mut parent: Option<u32> = None;
        let (mut reach_m, mut reach_l) = (1.0f64, 1.0f64);
        let shared = mtp_chain
            .iter()
            .zip(&look)
            .take_while(|(a, b)| a.0 == b.0)
            .count();
        for k in 0..shared {
            reach_m *= gate.p_accept_in(conv, mtp, k as u32 + 1, mtp_chain[k].1);
            reach_l *= gate.p_accept_in(conv, lookup, k as u32 + 1, look[k].1);
            cands.push(GateCandidate {
                parent,
                p_reach: reach_m.max(reach_l),
                eligible: true,
            });
            tokens_of.push(mtp_chain[k].0);
            parent = Some(cands.len() as u32 - 1);
        }
        for (chain, source, mut reach) in [(&mtp_chain, mtp, reach_m), (&look, lookup, reach_l)] {
            let mut p = parent;
            for (k, &(t, c)) in chain.iter().enumerate().skip(shared) {
                reach *= gate.p_accept_in(conv, source, k as u32 + 1, c);
                cands.push(GateCandidate {
                    parent: p,
                    p_reach: reach,
                    eligible: true,
                });
                tokens_of.push(t);
                p = Some(cands.len() as u32 - 1);
            }
        }
        let mut chosen = Vec::new();
        gate.select(&cands, 1, 16, &mut chosen);
        // Accepted: follow chosen rows whose token is the truth.
        let mut accepted = 0usize;
        let mut at: Option<u32> = None;
        while let Some(&t) = truth.get(accepted) {
            let next = chosen
                .iter()
                .copied()
                .find(|&c| cands[c as usize].parent == at && tokens_of[c as usize] == t);
            match next {
                Some(c) => {
                    accepted += 1;
                    at = Some(c);
                }
                None => break,
            }
        }
        // Learning from every proposal, whether or not a row was spent on it.
        for (chain, source) in [(&mtp_chain, mtp), (&look, lookup)] {
            for (k, &(t, c)) in chain.iter().enumerate() {
                let Some(&want) = truth.get(k) else { break };
                gate.record_in(conv, source, k as u32 + 1, c, t == want);
                if t != want {
                    break;
                }
            }
        }
        passes += 1;
        tokens += accepted as u64 + 1;
        let step = if way.contains("list") {
            cost.list_step_s
        } else {
            cost.step_s
        };
        seconds += cost.pass(1 + chosen.len()) + depth as f64 * step;
        i += accepted + 1;
    }
    (passes, tokens, seconds)
}

fn ratio(a: u64, b: u64) -> Value {
    if b == 0 {
        Value::Null
    } else {
        json!(a as f64 / b as f64)
    }
}

fn group_json(g: &Group, lists: &[usize], cost: &CostModel) -> Value {
    let rates: serde_json::Map<String, Value> =
        g.rates.iter().map(|(k, v)| (k.clone(), v.json())).collect();
    let fixed: serde_json::Map<String, Value> = g
        .fixed
        .iter()
        .map(|(k, v)| {
            let rows: Vec<Value> = v
                .iter()
                .enumerate()
                .map(|(d, &(p, t))| {
                    let tpp = if p > 0 { t as f64 / p as f64 } else { 0.0 };
                    let step = if k.contains("list") {
                        cost.list_step_s
                    } else {
                        cost.step_s
                    };
                    let pass = cost.pass(d + 2) + (d + 1) as f64 * step;
                    json!({"depth": d + 1, "passes": p, "tokens": t, "tokens_per_pass": tpp,
                           "modelled_tokens_per_s": tpp / pass})
                })
                .collect();
            (k.clone(), Value::Array(rows))
        })
        .collect();
    let lookup: serde_json::Map<String, Value> = g
        .lookup
        .iter()
        .map(|(k, &(n, prop, first, acc))| {
            (
                k.clone(),
                json!({"positions": n, "with_proposal": prop, "first_right": first,
                       "accepted_tokens": acc, "share_proposed": ratio(prop, n),
                       "first_right_given_proposal": ratio(first, prop),
                       "accepted_per_proposal": ratio(acc, prop)}),
            )
        })
        .collect();
    let gate: serde_json::Map<String, Value> = g
        .gate
        .iter()
        .map(|(k, &(p, t, s))| {
            (
                k.clone(),
                json!({"passes": p, "tokens": t, "seconds": s,
                       "tokens_per_pass": ratio(t, p), "modelled_tokens_per_s": if s > 0.0 { json!(t as f64 / s) } else { Value::Null }}),
            )
        })
        .collect();
    json!({
        "positions": g.positions,
        "acceptance": rates,
        "runner_up_saves_depth1": {"drafts": g.second_saves.0, "saves": g.second_saves.1, "share": ratio(g.second_saves.1, g.second_saves.0)},
        "coverage_depth1": lists.iter().zip(&g.coverage).map(|(n, &(a, b))| json!({"list": n, "share": ratio(b, a)})).collect::<Vec<_>>(),
        "pairing_check_greedy_depth1": {"trials": g.alt_pairing.0, "previous_token_hits": g.alt_pairing.1, "next_token_hits": g.alt_pairing.2},
        "depth_transition": {"trials": g.transition.0, "chain_depth2_hits": g.transition.1, "fresh_depth1_hits": g.transition.2},
        "pairing_probes_greedy_depth1": {"trials": g.probes.0, "swapped_inputs_hits": g.probes.1, "same_position_hits_next": g.probes.2, "same_position_hits_after_next": g.probes.3},
        "fixed_depth": fixed,
        "lookup_by_match_length": lookup,
        "better_of_mtp3_and_lookup": {"passes": g.oracle.0, "tokens": g.oracle.1, "tokens_per_pass": ratio(g.oracle.1, g.oracle.0)},
        "gate": gate,
    })
}

pub(crate) fn summarize(out: &Path, cost: &CostModel) -> Result<(), AnyError> {
    let raw = out.join("raw");
    let mut paths: Vec<_> = std::fs::read_dir(&raw)
        .map_err(|e| format!("{}: {e}", raw.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    // A partial record counts only while there is no complete one of the same case and mode.
    let complete: std::collections::HashSet<String> = paths
        .iter()
        .filter_map(|p| p.file_name().and_then(|n| n.to_str()))
        .filter(|n| !n.ends_with(".partial.json"))
        .map(str::to_string)
        .collect();
    paths.retain(|p| {
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        match name.strip_suffix(".partial.json") {
            Some(stem) => !complete.contains(&format!("{stem}.json")),
            None => true,
        }
    });
    paths.sort();
    let records: Vec<Record> = paths.iter().map(|p| load(p)).collect::<Result<_, _>>()?;
    let lists = records.first().map(|r| r.lists.clone()).unwrap_or_default();
    // Groups: by language and mode; by language, kind, format and mode; and by region.
    let mut groups: BTreeMap<String, Group> = BTreeMap::new();
    let mut gates: BTreeMap<(String, &'static str), Gate> = BTreeMap::new();
    for (conv, r) in records.iter().enumerate() {
        let looks = lookup_runs(r);
        let keys = [
            format!("{} {}", r.lang, r.mode),
            format!("{} {} {} {}", r.lang, r.kind, r.format, r.mode),
        ];
        for d in r.drafts.iter().flatten() {
            let region = if r.format == "text" {
                "text"
            } else if r.thinking.get(d.at).copied().unwrap_or(false) {
                "thinking"
            } else {
                "answer"
            };
            for key in keys
                .iter()
                .cloned()
                .chain([format!("{} {} {}", r.lang, r.mode, region)])
            {
                add_draft_stats(groups.entry(key).or_default(), r, d, lists.len());
            }
        }
        for key in &keys {
            let g = groups.entry(key.clone()).or_default();
            // Fixed depths per way.
            let ways: Vec<String> = r
                .drafts
                .iter()
                .flatten()
                .next()
                .map(|d| d.picks.keys().cloned().collect())
                .unwrap_or_default();
            for way in &ways {
                let entry = g.fixed.entry(way.clone()).or_default();
                let max = r
                    .drafts
                    .iter()
                    .flatten()
                    .map(|d| d.truth.len())
                    .max()
                    .unwrap_or(0);
                if entry.len() < max {
                    entry.resize(max, (0, 0));
                }
                for (dd, slot) in entry.iter_mut().enumerate() {
                    let mut i = 0usize;
                    while i < r.generated.len() {
                        let a = r.drafts[i].as_ref().map_or(0, |d| {
                            leading(&d.picks[way][..(dd + 1).min(d.picks[way].len())], &d.truth)
                        });
                        slot.0 += 1;
                        slot.1 += a as u64 + 1;
                        i += a + 1;
                    }
                }
            }
            // Lookup per match length.
            for (i, l) in looks.iter().enumerate() {
                if i + 1 >= r.generated.len() {
                    break;
                }
                let all = g.lookup.entry("all".into()).or_default();
                all.0 += 1;
                if let Some((len, acc, _)) = l {
                    all.1 += 1;
                    all.2 += u64::from(*acc > 0);
                    all.3 += *acc as u64;
                    let b = g.lookup.entry(length_bucket(*len).to_string()).or_default();
                    b.0 += 1;
                    b.1 += 1;
                    b.2 += u64::from(*acc > 0);
                    b.3 += *acc as u64;
                }
            }
            // Better of MTP (main way, depth 3) and lookup, per pass.
            let main = if r.mode == "sampled" {
                "coupled"
            } else {
                "full"
            };
            let mut i = 0usize;
            while i < r.generated.len() {
                let m = r.drafts[i].as_ref().map_or(0, |d| {
                    leading(&d.picks[main][..3.min(d.picks[main].len())], &d.truth)
                });
                let l = looks[i].as_ref().map_or(0, |x| x.1);
                let a = m.max(l);
                g.oracle.0 += 1;
                g.oracle.1 += a as u64 + 1;
                i += a + 1;
            }
        }
        // The gate, with statistics shared over the records of one mode (like a server).
        for (name, way, reading, with_lookup, margin_claim) in gate_policies(&r.mode) {
            if r.drafts
                .iter()
                .flatten()
                .next()
                .is_some_and(|d| !d.picks.contains_key(way))
            {
                continue;
            }
            let gate = gates.entry((r.mode.clone(), name)).or_insert_with(|| {
                let mut g = Gate::new(cost.table(), GateConfig::default());
                g.set_cost_profile(cost.profile());
                let m = g.add_source(if way.contains("list") {
                    cost.list_step_s
                } else {
                    cost.step_s
                });
                g.add_source(0.0);
                g.set_claim_reading(m, reading);
                g
            });
            let result = simulate_gate(
                r,
                &looks,
                gate,
                conv as u64,
                way,
                with_lookup,
                margin_claim,
                cost,
            );
            for key in &keys {
                let e = groups
                    .entry(key.clone())
                    .or_default()
                    .gate
                    .entry(name.to_string())
                    .or_default();
                e.0 += result.0;
                e.1 += result.1;
                e.2 += result.2;
            }
        }
    }
    let mut summary = serde_json::Map::new();
    for (k, g) in &groups {
        summary.insert(k.clone(), group_json(g, &lists, cost));
    }
    let seconds: Vec<f64> = records
        .iter()
        .flat_map(|r| r.seconds.iter().copied())
        .collect();
    let records_json: Vec<Value> = records
        .iter()
        .map(|r| {
            json!({"case": r.case, "mode": r.mode, "generated": r.generated.len(),
                   "prompt": r.prompt.len(), "partial": r.partial,
                   "thinking_tokens": r.thinking.iter().filter(|t| **t).count()})
        })
        .collect();
    let value = json!({
        "cost_model": {"pass_ms": cost.pass_s * 1e3, "row_ms": cost.row_s * 1e3, "step_ms": cost.step_s * 1e3,
                       "list_step_ms": cost.list_step_s * 1e3,
                       "rows_ms": cost.by_rows.as_ref().map(|v| v.iter().map(|s| s * 1e3).collect::<Vec<_>>())},
        "lists": lists,
        "records": records_json,
        "seconds_per_written_token_mean": if seconds.is_empty() { 0.0 } else { seconds.iter().sum::<f64>() / seconds.len() as f64 },
        "groups": summary,
    });
    crate::write_json(&out.join("summary.json"), &value)?;
    std::fs::write(out.join("summary.md"), markdown(&groups, &lists, cost))
        .map_err(|e| format!("{}: {e}", out.display()))?;
    eprintln!(
        "summary of {} records -> {}",
        records.len(),
        out.join("summary.md").display()
    );
    Ok(())
}

fn pct(v: Option<f64>) -> String {
    v.map_or("-".into(), |v| format!("{:.1} %", 100.0 * v))
}

fn markdown(groups: &BTreeMap<String, Group>, lists: &[usize], cost: &CostModel) -> String {
    let mut s = String::new();
    s.push_str("# Draft acceptance on the reference\n\n");
    match &cost.by_rows {
        Some(v) => s.push_str(&format!(
            "Cost model for tokens per second: pass by rows {:?} ms, draft step {:.2} ms (from the \
             short list {:.2} ms).\n\n",
            v.iter()
                .map(|x| (x * 1e4).round() / 10.0)
                .collect::<Vec<_>>(),
            cost.step_s * 1e3,
            cost.list_step_s * 1e3
        )),
        None => s.push_str(&format!(
            "Cost model for tokens per second: pass {:.1} ms, row {:.1} ms, draft step {:.1} ms \
             (from the short list {:.1} ms).\n\n",
            cost.pass_s * 1e3,
            cost.row_s * 1e3,
            cost.step_s * 1e3,
            cost.list_step_s * 1e3
        )),
    }
    s.push_str("## Acceptance per depth (1 / 2 / 3 / 4), main ways\n\n");
    s.push_str("| group | positions | way | depth 1 | depth 2 | depth 3 | depth 4 |\n|---|---:|---|---:|---:|---:|---:|\n");
    for (k, g) in groups {
        for (way, rate) in &g.rates {
            if way.contains("list") && !way.ends_with("2048") && !way.ends_with("4096") {
                continue;
            }
            s.push_str(&format!(
                "| {k} | {} | {way} | {} | {} | {} | {} |\n",
                g.positions,
                pct(rate.rate(0)),
                pct(rate.rate(1)),
                pct(rate.rate(2)),
                pct(rate.rate(3))
            ));
        }
    }
    s.push_str("\n## Short lists: coverage of the target token and acceptance at depth 1\n\n");
    s.push_str("| group | list | coverage | acceptance with list | without list |\n|---|---:|---:|---:|---:|\n");
    for (k, g) in groups {
        let sampled = k.contains("sampled");
        let (main, prefix) = if sampled {
            ("coupled", "coupled_list")
        } else {
            ("full", "list")
        };
        for (j, n) in lists.iter().enumerate() {
            let cov = g
                .coverage
                .get(j)
                .and_then(|&(a, b)| (a > 0).then(|| b as f64 / a as f64));
            let with = g.rates.get(&format!("{prefix}{n}")).and_then(|r| r.rate(0));
            let without = g.rates.get(main).and_then(|r| r.rate(0));
            s.push_str(&format!(
                "| {k} | {n} | {} | {} | {} |\n",
                pct(cov),
                pct(with),
                pct(without)
            ));
        }
    }
    s.push_str("\n## Tokens per pass: fixed depth (main way), better of MTP and lookup, gate\n\n");
    s.push_str("| group | depth 1 | depth 2 | depth 3 | depth 4 | MTP3 or lookup (best) | gate: scaled | binned | scaled+lookup | binned+lookup | margin binned+lookup | list 2048 binned+lookup | tok/s binned+lookup |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for (k, g) in groups {
        if g.gate.is_empty() {
            continue;
        }
        let main = if k.contains("sampled") {
            "coupled"
        } else {
            "full"
        };
        let fixed = g.fixed.get(main).cloned().unwrap_or_default();
        let f = |d: usize| {
            fixed.get(d).map_or("-".into(), |&(p, t)| {
                format!("{:.2}", t as f64 / p.max(1) as f64)
            })
        };
        let gt = |name: &str| {
            g.gate.get(name).map_or("-".into(), |&(p, t, _)| {
                format!("{:.2}", t as f64 / p.max(1) as f64)
            })
        };
        let rate = g
            .gate
            .get("mtp_binned+lookup")
            .map_or("-".into(), |&(_, t, sec)| {
                format!("{:.1}", t as f64 / sec.max(1e-9))
            });
        s.push_str(&format!(
            "| {k} | {} | {} | {} | {} | {:.2} | {} | {} | {} | {} | {} | {} | {rate} |\n",
            f(0),
            f(1),
            f(2),
            f(3),
            g.oracle.1 as f64 / g.oracle.0.max(1) as f64,
            gt("mtp_scaled"),
            gt("mtp_binned"),
            gt("mtp_scaled+lookup"),
            gt("mtp_binned+lookup"),
            gt("margin_binned+lookup"),
            gt("list2048_binned+lookup"),
        ));
    }
    s.push_str("\n## Modelled tokens per second, fixed depth 0 to 4 (cost model above)\n\n");
    s.push_str("| group | way | depth 0 | 1 | 2 | 3 | 4 |\n|---|---|---:|---:|---:|---:|---:|\n");
    for (k, g) in groups {
        let sampled = k.contains("sampled");
        for way in if sampled {
            ["coupled", "coupled_list4096", "coupled_list16384"]
        } else {
            ["full", "list4096", "list16384"]
        } {
            let Some(fixed) = g.fixed.get(way) else {
                continue;
            };
            let step = if way.contains("list") {
                cost.list_step_s
            } else {
                cost.step_s
            };
            let mut row = format!("| {k} | {way} | {:.1} |", 1.0 / cost.pass(1));
            for (d, &(p, t)) in fixed.iter().enumerate().take(4) {
                let tpp = t as f64 / p.max(1) as f64;
                let rate = tpp / (cost.pass(d + 2) + (d + 1) as f64 * step);
                row.push_str(&format!(" {rate:.1} |"));
            }
            row.push('\n');
            s.push_str(&row);
        }
    }
    s.push_str("\n## Lookup in the conversation (min. match 3)\n\n");
    s.push_str("| group | match length | share of positions | first token right | accepted per proposal |\n|---|---|---:|---:|---:|\n");
    for (k, g) in groups {
        let all = g.lookup.get("all").map_or(0, |v| v.0);
        for (bucket, &(_, prop, first, acc)) in &g.lookup {
            s.push_str(&format!(
                "| {k} | {bucket} | {} | {} | {:.2} |\n",
                pct((all > 0).then(|| prop as f64 / all as f64)),
                pct((prop > 0).then(|| first as f64 / prop as f64)),
                acc as f64 / prop.max(1) as f64
            ));
        }
    }
    s.push_str("\n## Checks: pairing, depth transition, runner-up\n\n");
    s.push_str("| group | runner-up right where the draft was wrong (depth 1, share of drafts) | pairing: previous token / next token (greedy, depth 1) | depth 2 of the chain / fresh depth 1 one token later | probes: inputs swapped / same position (next, after next) |\n|---|---:|---:|---:|---:|\n");
    for (k, g) in groups {
        let (a, b, c) = g.alt_pairing;
        let (t, x, y) = g.transition;
        s.push_str(&format!(
            "| {k} | {} | {} / {} | {} / {} | {} / {}, {} |\n",
            pct((g.second_saves.0 > 0).then(|| g.second_saves.1 as f64 / g.second_saves.0 as f64)),
            pct((a > 0).then(|| b as f64 / a as f64)),
            pct((a > 0).then(|| c as f64 / a as f64)),
            pct((t > 0).then(|| x as f64 / t as f64)),
            pct((t > 0).then(|| y as f64 / t as f64)),
            pct((g.probes.0 > 0).then(|| g.probes.1 as f64 / g.probes.0 as f64)),
            pct((g.probes.0 > 0).then(|| g.probes.2 as f64 / g.probes.0 as f64)),
            pct((g.probes.0 > 0).then(|| g.probes.3 as f64 / g.probes.0 as f64)),
        ));
    }
    s
}
