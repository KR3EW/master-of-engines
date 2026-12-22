//! Acceptance of draft tokens at the real model, measured on the scalar reference.
//!
//! ```text
//! draft_acceptance run <model-dir> --plan plan.json --out <dir> [--part N]... [--deadline-s S]
//! draft_acceptance summarize --out <dir> [--pass-ms 20] [--row-ms 2] [--step-ms 1.3]
//! ```
//!
//! `run` reads the cases of a plan (texts with their language, kind and prompt format), builds
//! each prompt with the model's tokenizer, reads it once and then lets the model write in two
//! ways from the same state: greedily and with the vendor's sampling (temperature 1, min_p
//! 0.005). After every written token the state is copied (`Backend::fork`); once the next
//! `depth` tokens are known, the MTP block drafts from the copy with those tokens as its inputs
//! (teacher forcing). Because a draft at depth `k` only counts when the draft tokens before it
//! were right, feeding the right tokens gives the exact acceptance of every way of picking
//! the draft tokens at once:
//!
//! - greedy text: the argmax of the full draft logits, and of the logits restricted to short
//!   lists (frequent tokens plus the tokens of the conversation);
//! - sampled text: drawn with the same keyed noise as the target (coupled) and with other noise
//!   (uncoupled), each from the full logits and from the short lists;
//! - the same from lists composed as the engine composes them (`engine_lists` of the plan:
//!   tokens on every list, tokens of the conversation, size the list is filled up to), with the
//!   probability of each list's token under the softmax of the listed logits (the confidence
//!   a draft head that reads only the list reports);
//! - the runner-up of each step (for a draft tree with two candidates);
//! - for greedy text, also the first step paired with the previous token instead of the next
//!   one (a check of the pairing of token and hidden state).
//!
//! Every case and way of writing goes to `raw/<case>.<mode>.json` as soon as it is done; a run
//! skips cases whose file exists, so it can be stopped and continued. `summarize` needs no model:
//! it reads `raw/` and writes `summary.json` and `summary.md` (acceptance per depth, coverage of
//! the short lists, draft lookup in the conversation, tokens per pass for fixed depths and for
//! the gate of the draft driver under a cost model).

mod summary;

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use moe_core::{Backend, DraftPick, DraftPicker, PassOptions, Row, RowRequest};
use moe_ref::{RefBackend, RefModel, WeightMode, WeightSource};
use moe_sample::SamplerParams;
use moe_tokenizer::{
    ChatRequest, Message, PromptFormat, ReasoningEffort, SpecialTokenPolicy, Tekken,
};
use serde_json::{Value, json};

pub(crate) type AnyError = Box<dyn std::error::Error>;

/// The frequency list of the draft short list (always-listed tokens, then the mixed ranking).
const FREQUENT: &str = include_str!("../../data/mistral5-nano-frequent-tokens.json");

/// Rows read per pass while a prompt is read.
const PREFILL_CHUNK: usize = 16;

const USAGE: &str = "usage: draft_acceptance run <model-dir> --plan <plan.json> --out <dir> \
[--part N]... [--deadline-s S] [--only <case>]...\n       draft_acceptance summarize --out <dir> \
[--pass-ms MS] [--row-ms MS] [--step-ms MS]";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    Text,
    Chat,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Greedy,
    Sampled,
}

impl Mode {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Mode::Greedy => "greedy",
            Mode::Sampled => "sampled",
        }
    }
}

struct Case {
    name: String,
    part: u32,
    lang: String,
    kind: String,
    format: Format,
    source: PathBuf,
    /// Text: prompt tokens taken from the source. Chat: tokens of the excerpt in the message.
    prompt_tokens: usize,
    system: String,
    instruction: String,
    /// Reasoning effort of a chat prompt (`None`: the model's default).
    reasoning: Option<ReasoningEffort>,
    generate: usize,
    modes: Vec<Mode>,
    alt_pairing: bool,
}

struct Plan {
    /// Weights of the model: a built-in recipe of `moe-pack` or a recipe file next to the
    /// plan; `None`: the checkpoint in its normative reading.
    recipe: Option<String>,
    seed: u64,
    depth: usize,
    lists: Vec<usize>,
    /// Lists composed like the engine's: (tokens of the built-in list on every list, distinct
    /// tokens of the conversation, size the list is filled up to with further built-in tokens).
    engine_lists: Vec<(usize, usize, usize)>,
    context: usize,
    cases: Vec<Case>,
}

fn fnv1a(text: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in text.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn read_plan(path: &Path) -> Result<Plan, AnyError> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let v: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let dir = path.parent().unwrap_or(Path::new("."));
    let num = |v: &Value, key: &str, default: u64| -> Result<u64, String> {
        match &v[key] {
            Value::Null => Ok(default),
            other => other
                .as_u64()
                .ok_or(format!("plan: {key} must be a number")),
        }
    };
    let text_of = |v: &Value, key: &str, default: &str| -> String {
        v[key].as_str().unwrap_or(default).to_string()
    };
    let defaults = &v["defaults"];
    let mut cases = Vec::new();
    for c in v["cases"].as_array().ok_or("plan: no cases")? {
        let name = c["name"]
            .as_str()
            .ok_or("plan: a case has no name")?
            .to_string();
        if name.is_empty() || name.contains(['/', '\\']) || name.starts_with('.') {
            return Err(format!("plan: bad case name {name:?}").into());
        }
        let format = match c["format"].as_str() {
            Some("text") => Format::Text,
            Some("chat") => Format::Chat,
            other => return Err(format!("plan: case {name}: format {other:?}").into()),
        };
        let modes = match c["modes"].as_array() {
            None => vec![Mode::Greedy, Mode::Sampled],
            Some(list) => list
                .iter()
                .map(|m| match m.as_str() {
                    Some("greedy") => Ok(Mode::Greedy),
                    Some("sampled") => Ok(Mode::Sampled),
                    other => Err(format!("plan: case {name}: mode {other:?}")),
                })
                .collect::<Result<_, _>>()?,
        };
        let source = c["source"]
            .as_str()
            .ok_or(format!("plan: case {name} has no source"))?;
        cases.push(Case {
            part: num(c, "part", 1)? as u32,
            lang: text_of(c, "lang", "?"),
            kind: text_of(c, "kind", "?"),
            format,
            source: dir.join(source),
            prompt_tokens: num(c, "prompt_tokens", num(defaults, "prompt_tokens", 160)?)? as usize,
            system: match c["system_file"].as_str() {
                // A long system text lives in a file next to the plan.
                Some(file) => std::fs::read_to_string(dir.join(file))
                    .map_err(|e| format!("plan: case {name}: {file}: {e}"))?
                    .trim_end()
                    .to_string(),
                None => text_of(c, "system", defaults["system"].as_str().unwrap_or("")),
            },
            instruction: text_of(c, "instruction", "{text}"),
            reasoning: match c["reasoning"].as_str() {
                None => None,
                Some(name) => Some(
                    ReasoningEffort::from_name(name)
                        .ok_or(format!("plan: case {name}: unknown reasoning effort"))?,
                ),
            },
            generate: num(c, "generate", num(defaults, "generate", 300)?)? as usize,
            modes,
            alt_pairing: c["alt_pairing"]
                .as_bool()
                .or(defaults["alt_pairing"].as_bool())
                .unwrap_or(true),
            name,
        });
    }
    let lists = match v["lists"].as_array() {
        None => vec![256, 1024, 2048, 4096, 16384],
        Some(l) => l
            .iter()
            .map(|n| {
                n.as_u64()
                    .map(|n| n as usize)
                    .ok_or("plan: lists must be numbers")
            })
            .collect::<Result<_, _>>()?,
    };
    let mut engine_lists = Vec::new();
    for l in v["engine_lists"].as_array().into_iter().flatten() {
        let part = |i: usize| -> Result<usize, String> {
            l[i].as_u64()
                .map(|n| n as usize)
                .ok_or("plan: engine_lists holds [builtin, context, fill] triples".to_string())
        };
        engine_lists.push((part(0)?, part(1)?, part(2)?));
    }
    let recipe = v["recipe"].as_str().map(|r| {
        if moe_pack::Recipe::builtin(r).is_some() {
            r.to_string()
        } else {
            dir.join(r).display().to_string()
        }
    });
    Ok(Plan {
        recipe,
        seed: num(&v, "seed", 20_261_221)?,
        depth: num(&v, "depth", 4)?.clamp(1, 8) as usize,
        lists,
        engine_lists,
        context: num(&v, "context", 2048)? as usize,
        cases,
    })
}

/// The frequency order of the short lists: always-listed tokens, the mixed ranking, then the
/// vocabulary fill. `rank[t]` is the place of token `t` (`u32::MAX`: not ranked).
pub(crate) struct Frequent {
    pub(crate) always: usize,
    pub(crate) order: Vec<u32>,
    pub(crate) rank: Vec<u32>,
}

impl Frequent {
    pub(crate) fn load(vocab: usize, longest: usize) -> Result<Self, AnyError> {
        let v: Value = serde_json::from_str(FREQUENT)?;
        let ids = |key: &Value| -> Vec<u32> {
            key.as_array()
                .into_iter()
                .flatten()
                .filter_map(|t| t.as_u64().map(|t| t as u32))
                .collect()
        };
        let always = ids(&v["always"]);
        let mixed = ids(&v["lists"]["mixed"]);
        let fill_from = v["fill"]["from"].as_u64().unwrap_or(1256) as u32;
        let mut order = Vec::new();
        let mut seen = HashSet::new();
        for &t in &always {
            if (t as usize) < vocab && seen.insert(t) {
                order.push(t);
            }
        }
        let n_always = order.len();
        let mut add = |t: u32, order: &mut Vec<u32>| {
            if (t as usize) < vocab && seen.insert(t) {
                order.push(t);
            }
        };
        for &t in &mixed {
            add(t, &mut order);
        }
        let mut t = fill_from;
        while order.len() < n_always + longest && (t as usize) < vocab {
            add(t, &mut order);
            t += 1;
        }
        let mut rank = vec![u32::MAX; vocab];
        for (i, &t) in order.iter().enumerate() {
            rank[t as usize] = i as u32;
        }
        Ok(Frequent {
            always: n_always,
            order,
            rank,
        })
    }

    /// Whether `token` is among the always-listed tokens plus the first `n` ranked ones.
    pub(crate) fn contains(&self, token: u32, n: usize) -> bool {
        self.rank
            .get(token as usize)
            .is_some_and(|&r| (r as usize) < self.always + n)
    }
}

/// The last `context` distinct tokens of `history`, most recent first.
fn recent_distinct(history: &[u32], context: usize) -> Vec<u32> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for &t in history.iter().rev() {
        if out.len() >= context {
            break;
        }
        if seen.insert(t) {
            out.push(t);
        }
    }
    out
}

/// One step of a teacher-forced draft: what every way of picking would have drawn.
#[derive(Clone, Debug, Default)]
struct StepRecord {
    truth: u32,
    full: u32,
    second: u32,
    lists: Vec<u32>,
    unc: Option<u32>,
    unc_lists: Vec<u32>,
    in_list: Vec<bool>,
    /// Per list: probability of the list's token under the softmax of the listed logits.
    list_q: Vec<f32>,
    /// Per engine list: the token drawn from it, its probability within the list, and whether
    /// the target token was on the list.
    elists: Vec<u32>,
    elist_q: Vec<f32>,
    e_in_list: Vec<bool>,
    q: f32,
    pmax: f32,
    margin: f32,
}

struct Teacher<'a> {
    mode: Mode,
    params: &'a SamplerParams,
    seed: u64,
    unc_seed: u64,
    truth: &'a [u32],
    /// Per list size: the sorted tokens of the short list.
    lists: &'a [Vec<u32>],
    /// The sorted tokens of every engine list.
    elists: &'a [Vec<u32>],
    list_sizes: &'a [usize],
    frequent: &'a Frequent,
    context: &'a HashSet<u32>,
    steps: Vec<StepRecord>,
    mismatches: u64,
}

fn argmax_two(logits: &[f32]) -> (u32, u32) {
    let (mut a, mut b) = (0usize, usize::MAX);
    for i in 1..logits.len() {
        if logits[i] > logits[a] {
            b = a;
            a = i;
        } else if b == usize::MAX || logits[i] > logits[b] {
            b = i;
        }
    }
    (a as u32, if b == usize::MAX { a as u32 } else { b as u32 })
}

fn log_sum_exp(logits: &[f32]) -> f64 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = logits.iter().map(|&l| (l as f64 - max).exp()).sum();
    max + sum.ln()
}

impl Teacher<'_> {
    fn record(&mut self, position: u64, logits: &[f32]) -> StepRecord {
        let k = self.steps.len();
        let truth = self.truth[k];
        let lse = log_sum_exp(logits);
        let mut r = StepRecord {
            truth,
            in_list: self
                .list_sizes
                .iter()
                .map(|&n| self.frequent.contains(truth, n) || self.context.contains(&truth))
                .collect(),
            ..StepRecord::default()
        };
        let (a, b) = argmax_two(logits);
        r.pmax = ((logits[a as usize] as f64) - lse).exp() as f32;
        let sub = |list: &[u32]| -> Vec<f32> { list.iter().map(|&t| logits[t as usize]).collect() };
        match self.mode {
            Mode::Greedy => {
                r.full = a;
                r.second = b;
                r.q = r.pmax;
                r.margin = logits[a as usize] - logits[b as usize];
                for list in self.lists {
                    let best = list
                        .iter()
                        .copied()
                        .max_by(|x, y| {
                            logits[*x as usize]
                                .total_cmp(&logits[*y as usize])
                                .then(y.cmp(x))
                        })
                        .unwrap_or(a);
                    r.lists.push(best);
                }
            }
            Mode::Sampled => {
                let chosen = moe_sample::sample(logits, self.params, self.seed, position)
                    .map(|c| c.token)
                    .unwrap_or(a);
                r.full = chosen;
                // Survivors of min_p at temperature 1 and their perturbed scores.
                let ln_min_p = f64::from(self.params.min_p.max(1e-30)).ln();
                let zmax = f64::from(logits[a as usize]);
                let key = moe_sample::NoiseKey::new(self.seed, position);
                let (mut s1, mut s2) =
                    ((f64::NEG_INFINITY, u32::MAX), (f64::NEG_INFINITY, u32::MAX));
                let mut kept_sum = 0.0f64;
                for (i, &l) in logits.iter().enumerate() {
                    let z = f64::from(l);
                    if z < zmax + ln_min_p {
                        continue;
                    }
                    kept_sum += (z - zmax).exp();
                    let s = z + key.gumbel(i as u32);
                    if s > s1.0 {
                        s2 = s1;
                        s1 = (s, i as u32);
                    } else if s > s2.0 {
                        s2 = (s, i as u32);
                    }
                }
                if s1.1 != chosen {
                    self.mismatches += 1;
                }
                r.second = if s2.1 == u32::MAX { chosen } else { s2.1 };
                r.margin = if s2.1 == u32::MAX {
                    f32::INFINITY
                } else {
                    (s1.0 - s2.0) as f32
                };
                r.q = ((f64::from(logits[chosen as usize]) - zmax).exp() / kept_sum) as f32;
                r.unc = moe_sample::sample(logits, self.params, self.unc_seed, position)
                    .ok()
                    .map(|c| c.token);
                for list in self.lists {
                    let l = sub(list);
                    r.lists.push(
                        moe_sample::sample_sparse(list, &l, self.params, self.seed, position)
                            .map(|c| c.token)
                            .unwrap_or(u32::MAX),
                    );
                    r.unc_lists.push(
                        moe_sample::sample_sparse(list, &l, self.params, self.unc_seed, position)
                            .map(|c| c.token)
                            .unwrap_or(u32::MAX),
                    );
                }
            }
        }
        let within = |list: &[u32], token: u32| -> f32 {
            if list.is_empty() || token as usize >= logits.len() {
                return 0.0;
            }
            (f64::from(logits[token as usize]) - log_sum_exp(&sub(list))).exp() as f32
        };
        for (list, token) in self.lists.iter().zip(&r.lists) {
            r.list_q.push(within(list, *token));
        }
        for list in self.elists {
            let token = match self.mode {
                Mode::Greedy => list
                    .iter()
                    .copied()
                    .max_by(|x, y| {
                        logits[*x as usize]
                            .total_cmp(&logits[*y as usize])
                            .then(y.cmp(x))
                    })
                    .unwrap_or(a),
                Mode::Sampled => {
                    moe_sample::sample_sparse(list, &sub(list), self.params, self.seed, position)
                        .map(|c| c.token)
                        .unwrap_or(u32::MAX)
                }
            };
            r.elists.push(token);
            r.elist_q.push(within(list, token));
            r.e_in_list.push(list.binary_search(&truth).is_ok());
        }
        r
    }
}

impl DraftPicker for Teacher<'_> {
    fn pick(&mut self, _conversation: u64, position: u64, logits: &[f32]) -> Option<DraftPick> {
        if self.steps.len() >= self.truth.len() {
            return None;
        }
        let record = self.record(position, logits);
        let token = record.truth;
        self.steps.push(record);
        Some(DraftPick {
            token,
            probability: 1.0,
        })
    }
}

/// The greedy argmax of the first draft step, for the pairing check.
struct FirstArgmax(Option<u32>);

impl DraftPicker for FirstArgmax {
    fn pick(&mut self, _conversation: u64, _position: u64, logits: &[f32]) -> Option<DraftPick> {
        let (a, _) = argmax_two(logits);
        self.0 = Some(a);
        None
    }
}

fn row(
    conversation: u64,
    position: usize,
    token: u32,
    parent: Option<u32>,
    logits: bool,
) -> RowRequest {
    RowRequest {
        row: Row {
            conversation,
            position: position as u64,
            parent,
        },
        token,
        logits,
    }
}

fn write_json(path: &Path, value: &Value) -> Result<(), AnyError> {
    let text = serde_json::to_string(value)? + "\n";
    let temporary = path.with_extension("json.tmp");
    std::fs::write(&temporary, text).map_err(|e| format!("{}: {e}", temporary.display()))?;
    std::fs::rename(&temporary, path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(())
}

struct Runner<'a> {
    backend: RefBackend,
    plan: &'a Plan,
    frequent: &'a Frequent,
    options: PassOptions,
    eos: u32,
    think: (Option<u32>, Option<u32>),
    next_conv: u64,
}

impl Runner<'_> {
    fn new_conv(&mut self) -> u64 {
        self.next_conv += 1;
        self.next_conv
    }

    /// Reads `tokens` into a new conversation; returns it with the logits of the last token.
    fn prefill(&mut self, tokens: &[u32]) -> Result<(u64, Vec<f32>), AnyError> {
        let conv = self.new_conv();
        self.backend.open(conv)?;
        let mut logits = Vec::new();
        let mut at = 0;
        while at < tokens.len() {
            let end = (at + PREFILL_CHUNK).min(tokens.len());
            let rows: Vec<RowRequest> = (at..end)
                .map(|p| {
                    let parent = (p > at).then(|| (p - at - 1) as u32);
                    row(conv, p, tokens[p], parent, p + 1 == tokens.len())
                })
                .collect();
            let out = self.backend.forward(&rows, &self.options)?;
            if end == tokens.len() {
                logits = out
                    .logits(rows.len() - 1)
                    .ok_or("no logits for the last prompt token")?
                    .to_vec();
            }
            let all: Vec<u32> = (0..rows.len() as u32).collect();
            self.backend.commit(&all)?;
            at = end;
        }
        Ok((conv, logits))
    }

    /// Writes `generate` tokens in `conv` (which holds `prompt`) and drafts after each.
    #[allow(clippy::too_many_arguments)]
    fn write(
        &mut self,
        case: &Case,
        mode: Mode,
        conv: u64,
        prompt: &[u32],
        mut logits: Vec<f32>,
        starts_in_thinking: bool,
        deadline: Option<Instant>,
    ) -> Result<Value, AnyError> {
        let depth = self.plan.depth;
        let seed = self.plan.seed ^ fnv1a(&case.name);
        let unc_seed = seed ^ 0x9e37_79b9_7f4a_7c15;
        let params = match mode {
            Mode::Greedy => SamplerParams::greedy(),
            Mode::Sampled => SamplerParams::default(),
        };
        let mut history: Vec<u32> = prompt.to_vec();
        let mut generated: Vec<u32> = Vec::new();
        let mut thinking: Vec<u8> = Vec::new();
        let mut in_thinking = starts_in_thinking;
        let mut seconds: Vec<f64> = Vec::new();
        let mut drafts: Vec<Value> = Vec::new();
        let mut pending: Vec<(usize, u64)> = Vec::new(); // (index in generated, fork)
        // Hidden state of every written position (for the pairing probes).
        let mut hiddens: Vec<Vec<f32>> = Vec::new();
        let mut mismatches = 0u64;
        let mut eos = false;
        let mut stopped_early = false;
        let started = Instant::now();
        let mut draft_seconds = 0.0f64;
        for i in 0..case.generate {
            if deadline.is_some_and(|d| Instant::now() > d) {
                stopped_early = true;
                break;
            }
            let t0 = Instant::now();
            let position = history.len();
            let token = moe_sample::sample(&logits, &params, seed, position as u64)?.token;
            history.push(token);
            generated.push(token);
            if Some(token) == self.think.0 {
                in_thinking = true;
            }
            thinking.push(u8::from(in_thinking));
            if Some(token) == self.think.1 {
                in_thinking = false;
            }
            // Drafts whose truth is complete now.
            let d0 = Instant::now();
            self.resolve(
                &mut pending,
                &history,
                &hiddens,
                prompt.len(),
                depth,
                mode,
                &params,
                seed,
                unc_seed,
                case,
                &mut drafts,
                &mut mismatches,
                false,
            )?;
            draft_seconds += d0.elapsed().as_secs_f64();
            if token == self.eos {
                eos = true;
                seconds.push(t0.elapsed().as_secs_f64());
                break;
            }
            // The state at this length, for the draft once the next tokens are known.
            let fork = self.new_conv();
            self.backend.fork(conv, fork, None)?;
            pending.push((i, fork));
            let out = self
                .backend
                .forward(&[row(conv, position, token, None, true)], &self.options)?;
            logits = out.logits(0).ok_or("no logits")?.to_vec();
            hiddens.push(out.hidden(0).to_vec());
            self.backend.commit(&[0])?;
            seconds.push(t0.elapsed().as_secs_f64());
            if i % 25 == 0 {
                eprintln!(
                    "[{} {}] {}/{} tokens, {:.2} s per token",
                    case.name,
                    mode.name(),
                    i + 1,
                    case.generate,
                    started.elapsed().as_secs_f64() / (i + 1) as f64
                );
            }
        }
        // The rest with the truth that exists.
        self.resolve(
            &mut pending,
            &history,
            &hiddens,
            prompt.len(),
            depth,
            mode,
            &params,
            seed,
            unc_seed,
            case,
            &mut drafts,
            &mut mismatches,
            true,
        )?;
        Ok(json!({
            "case": case.name,
            "mode": mode.name(),
            "part": case.part,
            "lang": case.lang,
            "kind": case.kind,
            "format": match case.format { Format::Text => "text", Format::Chat => "chat" },
            "reasoning": case.reasoning.map(ReasoningEffort::as_str),
            "seed": seed,
            "uncoupled_seed": unc_seed,
            "recipe": self.plan.recipe,
            "depth": depth,
            "lists": self.plan.lists,
            "engine_lists": self
                .plan
                .engine_lists
                .iter()
                .map(|&(b, c, f)| json!([b, c, f]))
                .collect::<Vec<Value>>(),
            "context": self.plan.context,
            "prompt": prompt,
            "generated": generated,
            "thinking": thinking,
            "eos": eos,
            "stopped_early": stopped_early,
            "noise_winner_mismatches": mismatches,
            "seconds_per_token": seconds,
            "draft_seconds": draft_seconds,
            "drafts": drafts,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve(
        &mut self,
        pending: &mut Vec<(usize, u64)>,
        history: &[u32],
        hiddens: &[Vec<f32>],
        prompt_len: usize,
        depth: usize,
        mode: Mode,
        params: &SamplerParams,
        seed: u64,
        unc_seed: u64,
        case: &Case,
        drafts: &mut Vec<Value>,
        mismatches: &mut u64,
        all: bool,
    ) -> Result<(), AnyError> {
        let generated = history.len() - prompt_len;
        let mut keep = Vec::new();
        for (index, fork) in pending.drain(..) {
            let known = generated - 1 - index; // tokens known after the first draft input
            if known < depth && !all {
                keep.push((index, fork));
                continue;
            }
            let steps = known.min(depth);
            let start = prompt_len + index; // position of the first draft input
            if steps > 0 {
                let truth = &history[start + 1..start + 1 + steps];
                let context: HashSet<u32> = recent_distinct(&history[..=start], self.plan.context)
                    .into_iter()
                    .collect();
                let lists: Vec<Vec<u32>> = self
                    .plan
                    .lists
                    .iter()
                    .map(|&n| {
                        let mut l: Vec<u32> = self.frequent.order
                            [..(self.frequent.always + n).min(self.frequent.order.len())]
                            .to_vec();
                        l.extend(
                            context
                                .iter()
                                .copied()
                                .filter(|t| !self.frequent.contains(*t, n)),
                        );
                        l.sort_unstable();
                        l.dedup();
                        l
                    })
                    .collect();
                let list_lens: Vec<usize> = lists.iter().map(Vec::len).collect();
                // Lists as the engine composes them, from the conversation up to this token.
                let desc = self.backend.desc();
                let (family, vocab) = (desc.family(), desc.vocab);
                let elists: Vec<Vec<u32>> = self
                    .plan
                    .engine_lists
                    .iter()
                    .map(|&(builtin, context, fill)| {
                        let ranked = moe_engine::builtin_frequent(family, vocab, builtin.max(fill));
                        let mut list =
                            moe_engine::DraftShortlist::with_fill(&ranked, builtin, context, fill);
                        list.observe(0, &history[..=start]);
                        list.tokens(0)
                    })
                    .collect();
                let elist_lens: Vec<usize> = elists.iter().map(Vec::len).collect();
                let mut teacher = Teacher {
                    mode,
                    params,
                    seed,
                    unc_seed,
                    truth,
                    lists: &lists,
                    elists: &elists,
                    list_sizes: &self.plan.lists,
                    frequent: self.frequent,
                    context: &context,
                    steps: Vec::new(),
                    mismatches: 0,
                };
                self.backend
                    .mtp_draft_with(fork, history[start], steps, &mut teacher)?;
                *mismatches += teacher.mismatches;
                let alt = if mode == Mode::Greedy && case.alt_pairing && start > 0 {
                    let mut first = FirstArgmax(None);
                    self.backend
                        .mtp_draft_with(fork, history[start - 1], 1, &mut first)?;
                    first.0
                } else {
                    None
                };
                // Pairing probes (greedy): the hidden state before the embedding, and the
                // token paired with the hidden state of its own position.
                let probes = if mode == Mode::Greedy && case.alt_pairing {
                    let swapped = self.backend.mtp_probe(fork, history[start], None, true)?;
                    let same = match hiddens.get(index) {
                        Some(h) => {
                            let l = self
                                .backend
                                .mtp_probe(fork, history[start], Some(h), false)?;
                            Some(argmax_two(&l).0)
                        }
                        None => None,
                    };
                    Some((argmax_two(&swapped).0, same))
                } else {
                    None
                };
                let s = &teacher.steps;
                let col = |f: &dyn Fn(&StepRecord) -> Value| -> Value {
                    Value::Array(s.iter().map(f).collect())
                };
                let per_list = |f: &dyn Fn(&StepRecord, usize) -> Value| -> Value {
                    Value::Array(
                        (0..self.plan.lists.len())
                            .map(|j| Value::Array(s.iter().map(|r| f(r, j)).collect()))
                            .collect(),
                    )
                };
                let mut d = json!({
                    "at": index,
                    "truth": col(&|r| json!(r.truth)),
                    "full": col(&|r| json!(r.full)),
                    "second": col(&|r| json!(r.second)),
                    "lists": per_list(&|r, j| json!(r.lists.get(j))),
                    "in_list": per_list(&|r, j| json!(u8::from(r.in_list[j]))),
                    "list_len": list_lens,
                    "q": col(&|r| json!(r.q)),
                    "pmax": col(&|r| json!(r.pmax)),
                    "margin": col(&|r| if r.margin.is_finite() { json!(r.margin) } else { json!(1e9) }),
                });
                d["list_q"] = per_list(&|r, j| json!(r.list_q.get(j)));
                if !elists.is_empty() {
                    let per_elist = |f: &dyn Fn(&StepRecord, usize) -> Value| -> Value {
                        Value::Array(
                            (0..elists.len())
                                .map(|j| Value::Array(s.iter().map(|r| f(r, j)).collect()))
                                .collect(),
                        )
                    };
                    d["elists"] = per_elist(&|r, j| json!(r.elists.get(j)));
                    d["elist_q"] = per_elist(&|r, j| json!(r.elist_q.get(j)));
                    d["e_in_list"] =
                        per_elist(&|r, j| json!(r.e_in_list.get(j).map(|b| u8::from(*b))));
                    d["elist_len"] = json!(elist_lens);
                }
                if mode == Mode::Sampled {
                    d["unc"] = col(&|r| json!(r.unc));
                    d["unc_lists"] = per_list(&|r, j| json!(r.unc_lists.get(j)));
                }
                if let Some(a) = alt {
                    d["alt1"] = json!(a);
                }
                if let Some((swap, same)) = probes {
                    d["probe_swap"] = json!(swap);
                    d["probe_same"] = json!(same);
                }
                drafts.push(d);
            }
            self.backend.close(fork)?;
        }
        *pending = keep;
        Ok(())
    }
}

/// The prompt of a case and whether it ends inside a reasoning block.
fn build_prompt(tekken: &Tekken, case: &Case) -> Result<(Vec<u32>, bool), AnyError> {
    let text = std::fs::read_to_string(&case.source)
        .map_err(|e| format!("{}: {e}", case.source.display()))?;
    let tokens = tekken.encode(&text)?;
    let take = case.prompt_tokens.min(tokens.len());
    match case.format {
        Format::Text => {
            let mut prompt = Vec::with_capacity(take + 1);
            prompt.extend(tekken.bos_id());
            prompt.extend_from_slice(&tokens[..take]);
            Ok((prompt, false))
        }
        Format::Chat => {
            let excerpt = tekken.decode(&tokens[..take], SpecialTokenPolicy::Ignore)?;
            let user = case.instruction.replace("{text}", excerpt.trim_end());
            let mut messages = Vec::new();
            if !case.system.is_empty() {
                messages.push(Message::system(case.system.clone()));
            }
            messages.push(Message::user(user));
            let format = PromptFormat::new(tekken)?;
            let encoded = format.encode_chat(&ChatRequest {
                messages,
                reasoning_effort: case.reasoning,
                ..ChatRequest::default()
            })?;
            Ok((encoded.tokens, encoded.ends_in_thinking))
        }
    }
}

fn run(args: &[String]) -> Result<(), AnyError> {
    let mut it = args.iter();
    let model_dir = PathBuf::from(it.next().ok_or(USAGE)?);
    let (mut plan_path, mut out, mut parts, mut deadline_s, mut only) =
        (None, None, Vec::new(), None, Vec::new());
    while let Some(a) = it.next() {
        let mut value = || it.next().cloned().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--plan" => plan_path = Some(PathBuf::from(value()?)),
            "--out" => out = Some(PathBuf::from(value()?)),
            "--part" => parts.push(
                value()?
                    .parse::<u32>()
                    .map_err(|_| "--part needs a number")?,
            ),
            "--deadline-s" => {
                deadline_s = Some(
                    value()?
                        .parse::<f64>()
                        .map_err(|_| "--deadline-s needs a number")?,
                )
            }
            "--only" => only.push(value()?),
            _ => return Err(format!("unknown option {a}\n{USAGE}").into()),
        }
    }
    let plan_path = plan_path.ok_or(USAGE)?;
    let out = out.ok_or(USAGE)?;
    let plan = read_plan(&plan_path)?;
    let raw = out.join("raw");
    std::fs::create_dir_all(&raw).map_err(|e| format!("{}: {e}", raw.display()))?;
    let started = Instant::now();
    let deadline = deadline_s.map(|s| started + std::time::Duration::from_secs_f64(s));
    let tekken = Tekken::from_file(model_dir.join("tekken.json"))?;
    let format = PromptFormat::new(&tekken)?;
    let controls = format.control_tokens();
    let think = (controls.begin_think, controls.end_think);
    let eos = controls.eos;
    let model = match &plan.recipe {
        None => RefModel::load(&model_dir, WeightMode::Fp8)?,
        Some(spec) => {
            let recipe = match moe_pack::Recipe::builtin(spec) {
                Some(r) => r,
                None => moe_pack::Recipe::from_json(
                    &std::fs::read_to_string(spec).map_err(|e| format!("recipe {spec}: {e}"))?,
                )?,
            };
            eprintln!("weights: recipe {}", recipe.name);
            RefModel::load_from(&model_dir, WeightSource::Recipe(&recipe))?
        }
    };
    if model.desc().mtp.is_none() {
        return Err("the model has no MTP block".into());
    }
    let vocab = model.desc().vocab;
    let longest = plan.lists.iter().copied().max().unwrap_or(0);
    let frequent = Frequent::load(vocab, longest)?;
    eprintln!(
        "loaded in {:.1} s: vocabulary {vocab}, {} always-listed tokens, lists {:?}",
        started.elapsed().as_secs_f64(),
        frequent.always,
        plan.lists
    );
    let mut runner = Runner {
        backend: RefBackend::new(model),
        plan: &plan,
        frequent: &frequent,
        options: PassOptions { mtp_context: true },
        eos,
        think,
        next_conv: 0,
    };
    let mut done = 0usize;
    for case in &plan.cases {
        if !parts.is_empty() && !parts.contains(&case.part) {
            continue;
        }
        if !only.is_empty() && !only.contains(&case.name) {
            continue;
        }
        let todo: Vec<Mode> = case
            .modes
            .iter()
            .copied()
            .filter(|m| {
                !raw.join(format!("{}.{}.json", case.name, m.name()))
                    .exists()
            })
            .collect();
        if todo.is_empty() {
            eprintln!("[{}] done before, skipped", case.name);
            continue;
        }
        if deadline.is_some_and(|d| Instant::now() > d) {
            eprintln!("deadline reached before case {}", case.name);
            break;
        }
        let (prompt, in_thinking) = build_prompt(&tekken, case)?;
        if prompt.iter().any(|&t| t as usize >= vocab) {
            return Err(format!("{}: a prompt token is outside the vocabulary", case.name).into());
        }
        let t0 = Instant::now();
        let (base, logits) = runner.prefill(&prompt)?;
        let prefill_s = t0.elapsed().as_secs_f64();
        eprintln!(
            "[{}] prompt of {} tokens read in {prefill_s:.1} s",
            case.name,
            prompt.len()
        );
        for mode in todo {
            let conv = runner.new_conv();
            runner.backend.fork(base, conv, None)?;
            let t1 = Instant::now();
            let mut record = runner.write(
                case,
                mode,
                conv,
                &prompt,
                logits.clone(),
                in_thinking,
                deadline,
            )?;
            runner.backend.close(conv)?;
            record["prefill_seconds"] = json!(prefill_s);
            record["write_seconds"] = json!(t1.elapsed().as_secs_f64());
            record["threads"] = json!(std::env::var("RAYON_NUM_THREADS").ok());
            let complete = !record["stopped_early"].as_bool().unwrap_or(false);
            let name = if complete {
                format!("{}.{}.json", case.name, mode.name())
            } else {
                format!("{}.{}.partial.json", case.name, mode.name())
            };
            write_json(&raw.join(&name), &record)?;
            eprintln!(
                "[{} {}] {} tokens written in {:.1} s -> {name}",
                case.name,
                mode.name(),
                record["generated"].as_array().map_or(0, Vec::len),
                t1.elapsed().as_secs_f64()
            );
            done += 1;
        }
        runner.backend.close(base)?;
    }
    eprintln!(
        "run finished: {done} records in {:.1} s",
        started.elapsed().as_secs_f64()
    );
    summary::summarize(&out, &summary::CostModel::default())?;
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("run") => run(&args[1..]),
        Some("summarize") => summary::main(&args[1..]),
        _ => Err(USAGE.into()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("draft_acceptance: {error}");
            ExitCode::FAILURE
        }
    }
}
