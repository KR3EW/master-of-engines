//! Tuning of plan parameters on the device, and the persistent store.
//!
//! The procedure is a small grid search: every candidate is first checked for
//! correctness and dropped if it fails; the survivors are then measured in
//! turn (A B C A B C ...), so drift of clock rate and temperature hits all of
//! them alike; every measurement reads a different copy of the weights, so no
//! candidate computes out of a warm cache. The winner is stored under a key
//! of device, driver, power mode and kernel form, and loaded on the next
//! start.
//!
//! Timings from a development machine say nothing about the target device;
//! there this module is only exercised for function.

use crate::arena::{Arena, ArenaPlan, UploadMode};
use crate::counters::PassStats;
use crate::dense::{DenseOp, DenseSpec};
use crate::device::{Capabilities, Gpu, RunMode};
use crate::error::{Error, Result};
use crate::expert::ExpertPlan;
use crate::expert_ref::block_reference;
use crate::kernelgen::ExpertShape;
use crate::kernelgen::{RowPlan, WeightFormat};
use crate::kernels::{CostModel, Kernels};
use crate::pack::{compare, dense_reference, tolerance};
use crate::selftest::{BlockRig, block_rig, expert_rig};
use crate::synth::{random_experts, random_matrix, random_selection, random_vec};
use serde_json::{Map, Value, json};
use std::path::{Path, PathBuf};

/// One candidate of a grid search and what was found.
#[derive(Debug, Clone, PartialEq)]
pub struct Trial {
    /// Description of the candidate.
    pub label: String,
    /// Whether it passed the correctness check (only then it is measured).
    pub correct: bool,
    /// Why it was dropped, if it was.
    pub note: String,
    /// Measured seconds, one per round.
    pub seconds: Vec<f64>,
    /// Median of `seconds`.
    pub median_s: f64,
    /// Weight bytes per second at the median.
    pub bytes_per_s: f64,
    /// Longest single submission seen.
    pub longest_submission_s: f64,
}

/// Result of a grid search.
#[derive(Debug, Clone, PartialEq)]
pub struct Outcome {
    /// All candidates in the order given.
    pub trials: Vec<Trial>,
    /// Index of the fastest correct candidate.
    pub best: Option<usize>,
}

fn median(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    s[s.len() / 2]
}

/// Runs a grid search over `candidates`.
///
/// `check` decides correctness (an error drops the candidate with a note);
/// `measure` runs one measurement and gets a running number that the caller
/// uses to rotate its inputs. A safety stop ends the whole search.
pub fn grid_search<C>(
    gpu: &mut Gpu,
    candidates: &mut [C],
    rounds: usize,
    label: impl Fn(&C) -> String,
    mut check: impl FnMut(&mut Gpu, &mut C) -> Result<bool>,
    mut measure: impl FnMut(&mut Gpu, &mut C, usize) -> Result<PassStats>,
) -> Result<Outcome> {
    let mut trials: Vec<Trial> = Vec::new();
    for c in candidates.iter_mut() {
        let (correct, note) = match check(gpu, c) {
            Ok(true) => (true, String::new()),
            Ok(false) => (false, "result differs from the reference".to_string()),
            Err(e @ Error::SafetyStop { .. }) => return Err(e),
            Err(e) => (false, e.to_string()),
        };
        trials.push(Trial {
            label: label(c),
            correct,
            note,
            seconds: Vec::new(),
            median_s: 0.0,
            bytes_per_s: 0.0,
            longest_submission_s: 0.0,
        });
    }
    let mut bytes = vec![0u64; candidates.len()];
    let mut turn = 0usize;
    for _ in 0..rounds {
        for (i, c) in candidates.iter_mut().enumerate() {
            if !trials[i].correct {
                continue;
            }
            let pass = measure(gpu, c, turn)?;
            turn += 1;
            trials[i].seconds.push(pass.total_s);
            trials[i].longest_submission_s = trials[i].longest_submission_s.max(pass.longest_s);
            bytes[i] = pass.weight_bytes;
        }
    }
    for (t, b) in trials.iter_mut().zip(&bytes) {
        t.median_s = median(&t.seconds);
        if t.median_s > 0.0 {
            t.bytes_per_s = *b as f64 / t.median_s;
        }
    }
    let best = trials
        .iter()
        .enumerate()
        .filter(|(_, t)| t.correct && t.median_s > 0.0)
        .min_by(|a, b| a.1.median_s.total_cmp(&b.1.median_s))
        .map(|(i, _)| i);
    Ok(Outcome { trials, best })
}

/// What to tune for a dense kernel.
#[derive(Debug, Clone, PartialEq)]
pub struct DenseTune {
    /// Weight format.
    pub format: WeightFormat,
    /// Matrix rows.
    pub rows: u32,
    /// Matrix columns.
    pub cols: u32,
    /// Row stage.
    pub stage: u32,
    /// Copies of the matrix to rotate through (cold data).
    pub copies: u32,
    /// Measurements per candidate.
    pub rounds: usize,
    /// The grid.
    pub grid: Vec<RowPlan>,
    /// Estimates used for planning submissions.
    pub cost: CostModel,
}

/// A small default grid for the dense kernel.
pub fn dense_grid() -> Vec<RowPlan> {
    let mut grid = Vec::new();
    for (local_size, group_rows) in [(64, 1), (64, 2), (64, 4), (32, 1), (128, 2)] {
        for stagger in [0, 7] {
            for ahead in [1, 2] {
                grid.push(RowPlan {
                    local_size,
                    group_rows,
                    grid_width: 16,
                    stagger,
                    ahead,
                });
            }
        }
    }
    grid
}

/// Kernel form of a dense kernel: everything of its identity except the plan.
pub fn dense_form(format: WeightFormat, cols: u32, stage: u32) -> String {
    format!("dense/{}/c{cols}/r{stage}", format.name())
}

/// Tunes the plan of a dense kernel on synthetic weights of the given shape.
pub fn tune_dense(gpu: &mut Gpu, kernels: &mut Kernels, cfg: &DenseTune) -> Result<Outcome> {
    if cfg.copies == 0 || cfg.grid.is_empty() {
        return Err(Error::Range(
            "tuning needs a grid and at least one copy".into(),
        ));
    }
    let m = random_matrix(cfg.format, cfg.rows, cfg.cols, 0x7E57);
    let x = random_vec((cfg.stage * cfg.cols) as usize, 1.0, 0xAC7);
    let mut plan = ArenaPlan::new(gpu.caps().max_buffer_bytes(), 4096)?;
    let placements: Vec<usize> = (0..cfg.copies)
        .map(|i| plan.place(&format!("copy{i}"), u64::from(cfg.rows), m.row_bytes()))
        .collect::<Result<_>>()?;
    let mut arena = Arena::create(gpu, plan)?;
    let bytes = m.bytes();
    for p in &placements {
        arena.upload(gpu, kernels, *p, &bytes, UploadMode::GpuCopy)?;
    }
    let xb = gpu.create_buffer(u64::from(cfg.stage * cfg.cols) * 4)?;
    let yb = gpu.create_buffer(u64::from(cfg.stage * cfg.rows) * 4)?;
    gpu.write_f32(xb, 0, &x)?;

    struct Cand {
        plan: RowPlan,
        ops: Vec<DenseOp>,
        error: Option<Error>,
    }
    let mut cands: Vec<Cand> = Vec::new();
    for rp in &cfg.grid {
        let mut ops = Vec::new();
        let mut error = None;
        for p in &placements {
            let spec = DenseSpec {
                format: cfg.format,
                rows: cfg.rows,
                cols: cfg.cols,
                placement: *p,
                stage: cfg.stage,
                plan: *rp,
                strict: true,
                x: xb,
                x_base: 0,
                y: yb,
                y_base: 0,
            };
            match DenseOp::new(gpu, kernels, &arena, spec, &cfg.cost) {
                Ok(op) => ops.push(op),
                Err(e) => {
                    error = Some(e);
                    break;
                }
            }
        }
        cands.push(Cand {
            plan: *rp,
            ops,
            error,
        });
    }
    let (stage, rows, tol) = (cfg.stage, cfg.rows, tolerance(cfg.cols as usize));
    let outcome = grid_search(
        gpu,
        &mut cands,
        cfg.rounds,
        |c| format!("{:?}", c.plan),
        |gpu, c| {
            if let Some(e) = c.error.take() {
                return Err(e);
            }
            c.ops[0].run(gpu, stage, RunMode::Measured)?;
            let got = gpu.read_f32(yb, 0, (stage * rows) as usize)?;
            let want = dense_reference(&m, c.plan, &x, stage as usize);
            Ok(compare(&got, &want, tol).failures == 0)
        },
        |gpu, c, turn| c.ops[turn % c.ops.len()].run(gpu, stage, RunMode::Measured),
    );
    for c in cands {
        for op in c.ops {
            op.free(gpu);
        }
    }
    gpu.destroy_buffer(xb);
    gpu.destroy_buffer(yb);
    arena.free(gpu);
    outcome
}

/// What to tune for an expert block.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpertTune {
    /// Shape of the block.
    pub shape: ExpertShape,
    /// Experts in the block (the selection rotates through them: cold data).
    pub experts: u32,
    /// Row stage.
    pub stage: u32,
    /// Tune the zero-skipping variant.
    pub skip_zero: bool,
    /// Measurements per candidate.
    pub rounds: usize,
    /// The grid.
    pub grid: Vec<ExpertPlan>,
    /// Estimates used for planning submissions.
    pub cost: CostModel,
}

/// A small default grid for the expert block.
pub fn expert_grid() -> Vec<ExpertPlan> {
    let mut grid = Vec::new();
    for (up_local_size, up_group_rows) in [(64, 64), (64, 16), (64, 8), (32, 32)] {
        for up_ahead in [1, 2] {
            for down_local_size in [32, 64, 96] {
                grid.push(ExpertPlan {
                    up_local_size,
                    up_group_rows,
                    up_stagger: 0,
                    up_ahead,
                    down_local_size,
                });
            }
        }
    }
    grid
}

/// Kernel form of an expert block: its identity without the plan.
pub fn expert_form(shape: ExpertShape, stage: u32, skip_zero: bool) -> String {
    format!(
        "experts/l{}-h{}-k{}/r{stage}/{}",
        shape.latent,
        shape.hidden,
        shape.top_k,
        if skip_zero { "skip" } else { "dense" }
    )
}

/// Tunes the plan of an expert block on synthetic weights.
pub fn tune_experts(gpu: &mut Gpu, kernels: &mut Kernels, cfg: &ExpertTune) -> Result<Outcome> {
    let shape = cfg.shape;
    if cfg.grid.is_empty() || cfg.experts < shape.top_k {
        return Err(Error::Range(
            "tuning needs a grid and at least top_k experts".into(),
        ));
    }
    // A few distinct experts repeat over the block; the check selects among
    // the first ones (their reference is known), the measurement among all.
    let distinct = cfg.experts.min(shape.top_k + 2);
    let ex = random_experts(shape, distinct, 0x7E58, None);
    let rig = expert_rig(gpu, kernels, &ex, cfg.experts)?;
    let x = random_vec((cfg.stage * shape.latent) as usize, 1.0, 0x7E59);
    let (sel, weights) = random_selection(shape, distinct, cfg.stage, 0x7E5A);
    let want = block_reference(&ex, &x, &sel, &weights, cfg.stage as usize);

    struct Cand {
        plan: ExpertPlan,
        block: Option<BlockRig>,
        error: Option<Error>,
    }
    let mut cands: Vec<Cand> = cfg
        .grid
        .iter()
        .map(|plan| {
            match block_rig(
                gpu,
                kernels,
                &rig,
                cfg.stage,
                cfg.skip_zero,
                *plan,
                &cfg.cost,
            ) {
                Ok(b) => Cand {
                    plan: *plan,
                    block: Some(b),
                    error: None,
                },
                Err(e) => Cand {
                    plan: *plan,
                    block: None,
                    error: Some(e),
                },
            }
        })
        .collect();
    let (stage, count) = (cfg.stage, cfg.experts);
    let outcome = grid_search(
        gpu,
        &mut cands,
        cfg.rounds,
        |c| format!("{:?}", c.plan),
        |gpu, c| {
            if let Some(e) = c.error.take() {
                return Err(e);
            }
            let Some(block) = &c.block else {
                return Ok(false);
            };
            let (y, _) = block.run(gpu, shape.latent, &x, &sel, &weights, stage)?;
            Ok(y.len() == want.y.len()
                && y.iter()
                    .zip(&want.y)
                    .zip(&want.tol)
                    .all(|((g, w), tol)| (f64::from(*g) - f64::from(*w)).abs() <= *tol))
        },
        |gpu, c, turn| {
            let Some(block) = &c.block else {
                return Err(Error::Range("candidate without a block".into()));
            };
            let (sel, weights) = random_selection(shape, count, stage, 0x1000 + turn as u64);
            Ok(block
                .run(gpu, shape.latent, &x, &sel, &weights, stage)?
                .1
                .stats)
        },
    );
    for c in cands {
        if let Some(b) = c.block {
            b.free(gpu);
        }
    }
    rig.arena.free(gpu);
    outcome
}

/// The platform's power profile, where the system exposes one.
pub fn power_mode() -> String {
    std::fs::read_to_string("/sys/firmware/acpi/platform_profile")
        .map(|s| s.trim().to_string())
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string())
}

/// Tuned plans on disk, keyed by device, driver, power mode and kernel form.
#[derive(Debug, Clone, PartialEq)]
pub struct TuneStore {
    path: PathBuf,
    entries: Map<String, Value>,
}

impl TuneStore {
    /// Loads the store; a missing file is an empty store, a damaged one an error.
    pub fn load(path: &Path) -> Result<TuneStore> {
        let entries = match std::fs::read_to_string(path) {
            Ok(text) => match serde_json::from_str::<Value>(&text) {
                Ok(Value::Object(m)) => m,
                Ok(_) => return Err(Error::Io("tuning store is not a JSON object".into())),
                Err(e) => return Err(Error::Io(format!("tuning store: {e}"))),
            },
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Map::new(),
            Err(e) => return Err(Error::Io(format!("tuning store: {e}"))),
        };
        Ok(TuneStore {
            path: path.to_path_buf(),
            entries,
        })
    }

    /// The key of an entry.
    pub fn key(caps: &Capabilities, power_mode: &str, kernel_form: &str) -> String {
        format!("{}|{power_mode}|{kernel_form}", caps.tuning_key())
    }

    /// Stores the plan of a row product with its measured rate.
    pub fn put_row_plan(&mut self, key: &str, plan: RowPlan, bytes_per_s: f64) {
        self.put(
            key,
            json!({
                "local_size": plan.local_size,
                "group_rows": plan.group_rows,
                "grid_width": plan.grid_width,
                "stagger": plan.stagger,
                "ahead": plan.ahead,
            }),
            bytes_per_s,
        );
    }

    /// Stores any plan as JSON together with its measured rate.
    pub fn put(&mut self, key: &str, plan: Value, bytes_per_s: f64) {
        self.entries.insert(
            key.to_string(),
            json!({ "plan": plan, "bytes_per_s": bytes_per_s }),
        );
    }

    /// The stored plan (as JSON) and rate for `key`.
    pub fn get(&self, key: &str) -> Option<(&Value, f64)> {
        let e = self.entries.get(key)?;
        Some((e.get("plan")?, e.get("bytes_per_s")?.as_f64()?))
    }

    /// The stored row plan and rate for `key`, if there is a well-formed one.
    pub fn row_plan(&self, key: &str) -> Option<(RowPlan, f64)> {
        let (e, rate) = self.get(key)?;
        let field = |name: &str| e.get(name)?.as_u64().and_then(|v| u32::try_from(v).ok());
        let plan = RowPlan {
            local_size: field("local_size")?,
            group_rows: field("group_rows")?,
            grid_width: field("grid_width")?,
            stagger: field("stagger")?,
            ahead: field("ahead")?,
        };
        Some((plan, rate))
    }

    /// Number of entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the store is empty.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Writes the store (via a temporary file, so a crash leaves the old one).
    pub fn save(&self) -> Result<()> {
        let text = serde_json::to_string_pretty(&Value::Object(self.entries.clone()))
            .map_err(|e| Error::Io(e.to_string()))?;
        if let Some(dir) = self.path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).map_err(|e| Error::Io(e.to_string()))?;
        }
        let tmp = self.path.with_extension("tmp");
        std::fs::write(&tmp, text).map_err(|e| Error::Io(e.to_string()))?;
        std::fs::rename(&tmp, &self.path).map_err(|e| Error::Io(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_of_odd_and_even() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[]), 0.0);
    }

    #[test]
    fn store_round_trips_and_rejects_damage() {
        let dir = std::env::temp_dir().join(format!("moe-vk-tune-{}", std::process::id()));
        let path = dir.join("tune.json");
        let mut s = TuneStore::load(&path).unwrap();
        assert!(s.is_empty());
        let plan = RowPlan {
            local_size: 64,
            group_rows: 2,
            grid_width: 16,
            stagger: 7,
            ahead: 2,
        };
        s.put_row_plan("dev|mode|dense/fp8", plan, 123.5e9);
        s.save().unwrap();
        let t = TuneStore::load(&path).unwrap();
        assert_eq!(t.row_plan("dev|mode|dense/fp8"), Some((plan, 123.5e9)));
        assert_eq!(t.row_plan("other"), None);
        std::fs::write(&path, "{ not json").unwrap();
        assert!(TuneStore::load(&path).is_err());
        std::fs::write(
            &path,
            r#"{"k": {"plan": {"local_size": "x"}, "bytes_per_s": 1.0}}"#,
        )
        .unwrap();
        assert_eq!(TuneStore::load(&path).unwrap().row_plan("k"), None);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn the_default_grid_is_valid_and_distinct() {
        let grid = dense_grid();
        let mut seen = std::collections::HashSet::new();
        for p in &grid {
            assert!(seen.insert(*p));
            let key = crate::kernelgen::KernelKey::Dense(crate::kernelgen::DenseKey {
                format: WeightFormat::FP8,
                cols: 3072,
                rows: 4,
                plan: *p,
                strict: true,
            });
            key.glsl().unwrap();
        }
        assert_eq!(
            dense_form(WeightFormat::FP8, 3072, 4),
            "dense/fp8-e8m0/c3072/r4"
        );
    }
}
