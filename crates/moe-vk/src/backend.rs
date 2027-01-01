//! The whole forward pass on the device: [`VkBackend`] implements the
//! backend interface of `moe-core`.
//!
//! # A pass
//!
//! The rows of a call of `forward` are cut into sub-passes of at most eight
//! rows (the largest row stage). Every sub-pass replays one recorded program
//! for its row stage:
//!
//! ```text
//! embedding -> per block: [shortcut read, router logits, router]   (MoE blocks)
//!                         mixer (GDP: 4 dispatches; attention: read, indexer, attention, wo + write)
//!                         feed-forward (dense: 3; MoE: the rest of the sublayer)
//!           -> final read (hidden state before the head)
//! ```
//!
//! A conversation whose rows form one long chain (at least
//! [`VkOptions::prefill_threshold`] rows) is read through the prefill path
//! instead ([`crate::prefill`]), with the same bits.
//!
//! The choice of experts, the indexer selection and the GDP chain never leave
//! the device. What the host reads per sub-pass is what the interface asks
//! for: the hidden state of every row, and the logits of the rows that want
//! them (one more recorded program, the head).
//!
//! # State
//!
//! * GDP: one slot per conversation (committed) and one per row of the
//!   current call (private), in one pool; committing is a pointer swap.
//! * Attention and the MTP block: one paged store per layer; the rows of a
//!   sub-pass are private slots, committing copies one record per token on
//!   the device.
//! * A call with more than eight rows needs one chain per conversation: the
//!   rows of a finished sub-pass are appended to the stores provisionally so
//!   that the next sub-pass sees them, and taken back if they are not
//!   committed.
//! * Checkpoints copy the GDP slot (a copy command) and remember the lengths.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use moe_core::backend::{
    DraftPick, DraftPicker, HeadMethod, MtpDraft, PickSpec, PickedDraft, PickedPass, RowPick,
};
use moe_core::prefill::{PrefillRequest, PrefillStep, PrefillTask};
use moe_core::row::{Row, validate_commit, validate_rows};
use moe_core::state::{AttnRows, GdpLayerState};
use moe_core::{
    Backend, ConversationId, ConversationState, ModelDesc, PassOptions, PassOutput, Position,
    RowRequest, StateSize, TokenId,
};

#[path = "decode_one.rs"]
mod decode_one;
#[path = "backend_memory.rs"]
pub mod memory;
use crate::arena::Arena;
use crate::attn::{AttnOp, AttnShape, AttnSources, AttnSpec, MatRef};
use crate::block_head::{self, BlockHead};
use crate::counters::PassStats;
use crate::device::{BINDINGS, BufferId, DeviceConfig, Gpu, PC_WORDS, RunMode};
use crate::error::{Error, Result};
use crate::ffn::DenseFfn;
use crate::gdp::{GdpLayerData, GdpMixer, GdpStatePool};
use crate::head::{Head, HeadChoice, HeadMethod as HeadMethodVk, HeadSpec, SampleSpec};
use crate::kernel_choice::{Generations, KernelTuning, STAGES};
use crate::kernelgen::{RowPlan, stage_for};
use crate::kernels::{CostModel, Kernels};
use crate::kvstore::{CommitCopy, KvStore, StorePrecision, StoreRow, StoreShape};
use crate::model::{DeviceFfn, DeviceMixer, DeviceModel, LoadOptions, attn_shape};
use crate::moe_block::{ExpertBuffers, MoeRegions, MoeSublayer};
use crate::mtp::{HiddenSource, MtpOp, MtpRegion, MtpShape, MtpSpec};
use crate::norm::{ReadSpec, push_read_params, read_stage};
use crate::prefill::run::{Prefill, PrefillOptions};
use crate::seq::{Program, Stage, Work};
use crate::trunk::{
    CountSources, MAX_STAGE, MatrixRef, Params, ParamsBuilder, ProdSpec, ROW_TABLE_BASE, TrunkCtx,
    WorkLayout, pipeline, prod_stages_from,
};
use crate::trunkgen::{Epilogue, RT_NONE, RT_WORDS, TrunkKey};

#[path = "draft_behind.rs"]
pub mod draft_behind;
#[path = "draft_chain.rs"]
mod draft_chain;
#[path = "draft_group.rs"]
pub mod draft_group;
#[path = "backend_early.rs"]
mod early;
#[path = "backend_image.rs"]
mod image;
#[path = "later_proof.rs"]
mod later_proof;
pub use later_proof::LaterProof;
#[path = "backend_prefill.rs"]
mod prefill_glue;
#[path = "backend_joint.rs"]
mod prefill_joint;
#[path = "backend_switch.rs"]
mod switch;
pub use prefill_glue::{BackendHook, PrefillDone};

/// Most tokens of a draft short list (the capacity of the MTP head's list).
const DRAFT_SHORTLIST_CAP: usize = 4096;

/// Marks a row without a GDP slot of its own (inside a prefill chain).
const NO_SLOT: u32 = u32::MAX;

/// Largest row stage whose hidden states are copied for the host ([`VkBackend`]).
const HIDDEN_IO_ROWS: u32 = MAX_STAGE;

/// A commit that kept only part of a prefill chain.
#[derive(Debug)]
struct Recompute {
    conversation: ConversationId,
    tokens: Vec<TokenId>,
    len: u64,
    mtp_len: u64,
    hidden_before: Vec<f32>,
    /// The rows had MTP rows.
    mtp: bool,
}

/// How a [`VkBackend`] is set up.
#[derive(Debug, Clone)]
pub struct VkOptions {
    /// How the weights are loaded.
    pub load: LoadOptions,
    /// Device selection and limits.
    pub device: DeviceConfig,
    /// Directory of the kernel cache (SPIR-V and pipelines).
    pub cache_dir: Option<PathBuf>,
    /// On a device opened for a walk ([`DeviceConfig::cache_walk`]): keep the
    /// sources of all kernels and translate none
    /// ([`VkBackend::recorded_kernels`]). Without effect on other devices.
    pub record_sources: bool,
    /// With `record_sources`: what the modules read and write, for the check of barriers.
    pub record_access: Arc<crate::compile::AccessTable>,
    /// For a rehearsal of a start on a device opened for a walk: the table of accesses, from
    /// which stand-ins take the place of the listed modules.
    pub stand_ins: Option<&'static str>,
    /// The list of the device profile, for a walk that does not read its modules
    /// ([`crate::compile::Compiler::set_listed`]).
    pub listed: Option<&'static str>,
    /// Largest context of a conversation (tokens).
    pub max_context: u32,
    /// Largest number of rows of one call of `forward`.
    pub max_pass_rows: u32,
    /// Largest number of open conversations.
    pub max_conversations: u32,
    /// Conversations written at the same time, for the memory plan of a start with
    /// [`VkOptions::grow`]: the warm-up has a long one for each.
    pub users: u32,
    /// Largest number of checkpoints alive at the same time.
    pub max_checkpoints: u32,
    /// Tokens per page of the stores.
    pub page_tokens: u32,
    /// Pages per pool buffer of the stores (their growth step).
    pub pages_per_buffer: u32,
    /// Create the pages of every conversation up front instead of on demand
    /// ([`VkOptions::for_users`]): the recorded passes then stay valid while
    /// several conversations grow.
    pub reserve_pages: bool,
    /// After a slow rehearsal a folded write plan needs two clean series in a row, may try five
    /// times and gets one more round at the end of the warm-up. Off: three series, and the last
    /// one decides.
    pub patient_rehearsal: bool,
    /// Make the buffers of the prompt path right after the weights, before the memory of the
    /// conversations. Off: after it, at the first prompt.
    pub prefill_first: bool,
    /// Reuse prompts with the bits of a cold read ([`VkOptions::hold`]): a prompt that
    /// continues a conversation takes the prefill path however few tokens are left of it, the
    /// pages of all conversations exist from the start, and conversations can go to host
    /// memory and back.
    pub reuse: bool,
    /// Let one chain of at least [`VkOptions::prefill_threshold`] rows and at most 128 draw its
    /// tokens from one product over all rows, and keep states inside it, so that a commit of its
    /// first rows computes at most seven of them again, on the write path. The logits have the
    /// rounding of the prompt path: a token can differ from the one of single rows.
    pub blocks: bool,
    /// Precision of the stores (keys, values, indexer keys).
    pub store_precision: StorePrecision,
    /// `precise` arithmetic in the products.
    pub strict: bool,
    /// Screened output head: the prepared second form of the output matrix
    /// ([`crate::head::screen::ScreenData`]). The drawn tokens do not change; rows it cannot
    /// serve use the full head. `None`: always the full head.
    pub head_screen: Option<std::sync::Arc<crate::head::screen::ScreenData>>,
    /// Skip the columns of the expert down-projection whose inner value is
    /// zero (same bits as the dense variant).
    pub skip_zero: bool,
    /// How passes are replayed: `Measured` times every submission.
    pub mode: RunMode,
    /// Read the counters the kernels keep (experts read, indexer keys
    /// scored) after every sub-pass. A few words per sublayer; off, the
    /// host reads nothing but the results.
    pub device_counters: bool,
    /// The cost model the planner cuts submissions with (bytes per second it
    /// assumes, fixed cost per dispatch). The default is cautious; a
    /// measured device can plan with its own numbers.
    pub cost: CostModel,
    /// A conversation whose rows in a pass form one chain of at least this
    /// many rows, continuing its committed state, is read through the
    /// prefill path (`0`: never). Shorter bundles and trees stay on the
    /// write path.
    pub prefill_threshold: u32,
    /// The FP16 copies of the dense weights the prompt path reads come from the weights of the
    /// checkpoint, not from the packed ones ([`crate::prompt_weights`]). Needs
    /// [`PrefillOptions::pdense_resident`]. Changes the values of the rows of prompts.
    pub prompt_original: bool,
    /// Rows per chunk of the prefill path (its buffers are sized for it).
    pub prefill_chunk: u32,
    /// Plan and rates of the prefill path (`max_rows` and `max_context`
    /// follow from `prefill_chunk` and `max_context`).
    pub prefill: crate::prefill::run::PrefillOptions,
    /// Draw MTP draft tokens from the draft short list of a conversation
    /// when there is one ([`Backend::set_draft_shortlist`]); `false`: always
    /// from the whole vocabulary. Off by default: a list that holds only
    /// the tokens of the conversation makes drafts cheaper but far less
    /// often right, so it only pays with a list of frequent tokens.
    pub draft_shortlist: bool,
    /// Draw from the short list inside the submission of the draft step (the MTP block and
    /// the head over the listed tokens in one submission). `false`: the head over the list
    /// runs as a submission of its own after the block, for comparing the two. The drafts
    /// are the same either way.
    pub draft_shortlist_in_step: bool,
    /// Kernel variants per kernel kind and row stage
    /// ([`crate::kernel_choice`]); `None`: the built-in choice for the
    /// device ([`KernelTuning::for_device`]).
    pub kernels: Option<KernelTuning>,
    /// Write GPU timestamps between the parts of every pass of the write
    /// path (expert kernels, the rest of the MoE sublayers, GDP mixers, dense
    /// feed-forward, attention, head, MTP block, the rest) and add up the
    /// time per part in [`PassCounters::gpu_seconds`]. Off: the programs have
    /// no timestamp commands. On: a draft never shares a submission with its pass, whatever
    /// [`VkBackend::set_join`] says, because their times could not be told apart.
    pub gpu_timestamps: bool,
    /// With [`VkOptions::gpu_timestamps`]: a timestamp wherever the kind of
    /// kernel changes inside a part, the time keyed `part:kind` (the GDP
    /// mixer's projections, state step and output; the attention's
    /// projections, scores, selection, gather, chunks and sums; the router,
    /// the shared expert and the expert kernels of a MoE sublayer; the
    /// head's kernels). For measurements: the keys of the coarse parts then
    /// hold only what no finer key took. A model with more kinds of stages
    /// per program than the timestamp queries of a program is refused. A chain of
    /// draft steps gets one at every barrier, keyed `draft_step/<number> step <k>: <kernels>`
    /// (step 0: what the pass before left to copy, and what runs beside it).
    pub gpu_timestamps_fine: bool,
    /// With [`VkOptions::gpu_timestamps`]: write the GPU seconds per part,
    /// summed since the start, and the passes per row stage into this JSON
    /// file after every pass (for callers that see only the engine).
    pub gpu_times_file: Option<PathBuf>,
    /// Accept every expert generation with slices (`G-slice-S` for any
    /// `S`), not only the generations of the model. For tests on small
    /// checkpoints whose experts are narrower than the slices of the
    /// model's generation.
    pub any_expert_generation: bool,
    /// Compute the whole MTP block for the context rows of a pass (and return its output in
    /// [`PassOutput::mtp_hidden`]); `false`: only what later drafts read, the block's keys,
    /// values and indexer keys of the rows (same bits). Tracing always computes the whole
    /// block.
    pub mtp_context_output: bool,
    /// A file every finished chunk of the prefill path is appended to as one
    /// JSON line: rows, base, the estimate and the measured time of every
    /// submission, the calibration factor and the rates before and after.
    pub prefill_trace: Option<PathBuf>,
    /// Conversation memory that follows the conversations instead of being
    /// planned for the longest context ([`memory`]); `None`: as planned.
    /// Needs a device with sparse buffers and `F32` stores.
    pub grow: Option<memory::GrowOptions>,
    /// Read pictures: loads the image encoder of the checkpoint beside the text model
    /// ([`crate::vision`]). `None`: neither its weights nor its buffers exist.
    pub vision: Option<crate::vision::VisionOptions>,
}

impl Default for VkOptions {
    fn default() -> Self {
        VkOptions {
            load: LoadOptions::default(),
            device: DeviceConfig::default(),
            cache_dir: None,
            record_sources: false,
            record_access: Default::default(),
            stand_ins: None,
            listed: None,
            max_context: 8192,
            // Every conversation, every row of a pass and every checkpoint holds one slot of
            // GDP state, and all slots lie in one buffer (at most 4 GiB). With the full model
            // (32 GDP layers, 31.6 MB per slot) 8 + 64 + 8 = 80 slots take 2.5 GiB; 128 rows
            // would not fit (`tests/tool_plan.rs` checks the defaults against the full shape).
            max_pass_rows: 64,
            max_conversations: 8,
            users: 1,
            max_checkpoints: 8,
            page_tokens: 256,
            pages_per_buffer: 64,
            reserve_pages: false,
            patient_rehearsal: false,
            prefill_first: false,
            reuse: false,
            blocks: false,
            store_precision: StorePrecision::F32,
            strict: true,
            head_screen: None,
            skip_zero: true,
            mode: RunMode::Batched,
            device_counters: true,
            cost: CostModel::default(),
            prefill_threshold: 32,
            prompt_original: false,
            prefill_chunk: 2048,
            prefill: crate::prefill::run::PrefillOptions::default(),
            draft_shortlist: DRAFT_SHORTLIST_DEFAULT,
            draft_shortlist_in_step: true,
            kernels: None,
            any_expert_generation: false,
            gpu_timestamps: false,
            gpu_timestamps_fine: false,
            gpu_times_file: None,
            mtp_context_output: false,
            prefill_trace: None,
            grow: None,
            vision: None,
        }
    }
}

impl VkOptions {
    /// Sizes stores, state pool and checkpoints for `users` conversations of
    /// [`VkOptions::max_context`] tokens at the same time, one finished one kept for reuse
    /// and one being opened. One user leaves the options as they are.
    pub fn for_users(&mut self, users: u32) {
        if users < 2 {
            return;
        }
        self.max_conversations = users + 2;
        // Per conversation: every chunk end, the end of the prompt and two pinned points.
        // The prompt path takes a slot only while a write pass keeps its room.
        let each = self.max_context.div_ceil(self.prefill_chunk.max(1)) + 2;
        self.max_checkpoints = self.max_checkpoints.max(each * (users + 1) + 1);
        self.pages_per_buffer =
            self.max_context.div_ceil(self.page_tokens.max(1)) * self.max_conversations;
        self.reserve_pages = true;
    }

    /// Room for `held` finished conversations next to `users` in use, and
    /// [`VkOptions::reuse`]. One user with one or two finished conversations finds eight
    /// checkpoints for each, otherwise there are up to four for every conversation, finished or
    /// not; a short context has no use for as many. One more, because a prompt being read takes
    /// a slot of its own.
    pub fn hold(&mut self, held: u32, users: u32) {
        self.reuse = true;
        self.max_conversations = (held + users).max(3);
        let checkpoints = if users > 1 || held > 2 {
            let each = (self.max_context.div_ceil(8192) + 1).clamp(2, 4);
            each * (held + users)
        } else {
            8 * held
        };
        self.max_checkpoints = self.max_checkpoints.max(checkpoints + 1);
        self.pages_per_buffer =
            self.max_context.div_ceil(self.page_tokens.max(1)) * self.max_conversations;
        self.reserve_pages = true;
    }
}

/// Whether MTP drafts come from the draft short list by default
/// ([`VkOptions::draft_shortlist`]). The one switch for the default: it waits
/// for the acceptance with and without the list measured at the real model.
pub const DRAFT_SHORTLIST_DEFAULT: bool = false;

/// What one call of `forward` did on the device.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PassCounters {
    /// Rows computed.
    pub rows: u32,
    /// Sub-passes (programs replayed for the trunk).
    pub subpasses: u32,
    /// Dispatches with work, all programs.
    pub dispatches: u32,
    /// Submissions, all programs.
    pub submissions: u32,
    /// Duration of every submission (measured mode) or of every program
    /// (batched mode), in seconds.
    pub seconds: Vec<f64>,
    /// Wall clock of the call.
    pub total_s: f64,
    /// Bytes of dense trunk matrices read (each once per sub-pass; the
    /// indexer query only when a row selects).
    pub trunk_bytes: u64,
    /// Bytes of small tensors (gains, factors, taps) read.
    pub param_bytes: u64,
    /// Bytes of routed expert records read (as counted by the kernels).
    pub expert_bytes: u64,
    /// Bytes of the output matrix read.
    pub head_bytes: u64,
    /// Bytes of indexer keys read (as counted by the kernels).
    pub indexer_bytes: u64,
    /// Bytes of indexer keys the page tables say had to be read.
    pub indexer_bytes_expected: u64,
    /// Bytes the MTP block read (dense part).
    pub mtp_bytes: u64,
    /// Items (distinct experts per sub-pass and sublayer).
    pub expert_items: u64,
    /// Columns of expert `w2` read.
    pub expert_columns: u64,
    /// Bytes read back by the host.
    pub host_read_bytes: u64,
    /// Rows read through the prefill path.
    pub prefill_rows: u32,
    /// Chunks of the prefill path.
    pub prefill_chunks: u32,
    /// Submissions of the prefill path (also counted in `submissions`).
    pub prefill_submissions: u32,
    /// Seconds of the prefill submissions (fence to fence).
    pub prefill_seconds: f64,
    /// Longest prefill submission.
    pub prefill_longest_s: f64,
    /// Rows read again after a commit that kept only part of a prefill chain.
    pub prefill_recomputed_rows: u32,
    /// Prefill: seconds per kind of work (profile runs) and of recording.
    pub prefill_profile: BTreeMap<String, f64>,
    /// Draft steps of the MTP block.
    pub draft_steps: u32,
    /// Of those, steps whose token the head drew from the draft short list of the
    /// conversation ([`Backend::set_draft_shortlist`]) instead of the whole vocabulary.
    pub draft_shortlist_steps: u32,
    /// Rows drawn by the screened head ([`VkOptions::head_screen`]).
    pub head_screened_rows: u32,
    /// Rows of those it handed to the full head.
    pub head_screen_fallbacks: u32,
    /// Bytes of the output matrix the draft steps read (also counted in `head_bytes`).
    pub draft_head_bytes: u64,
    /// GPU seconds per part of the write-path passes
    /// ([`VkOptions::gpu_timestamps`]), keyed by part, and per row stage
    /// (`rows<R>/<part>`).
    pub gpu_seconds: BTreeMap<String, f64>,
}

impl PassCounters {
    fn add(&mut self, s: &PassStats) {
        self.dispatches += s.dispatches;
        self.submissions += s.submissions;
        self.seconds.extend_from_slice(&s.seconds);
    }

    /// The counters as JSON.
    pub fn to_json(&self) -> serde_json::Value {
        let mut json = serde_json::json!({
            "rows": self.rows,
            "subpasses": self.subpasses,
            "dispatches": self.dispatches,
            "submissions": self.submissions,
            "seconds": self.seconds,
            "total_s": self.total_s,
            "bytes": {
                "trunk": self.trunk_bytes,
                "params": self.param_bytes,
                "experts": self.expert_bytes,
                "head": self.head_bytes,
                "indexer": self.indexer_bytes,
                "indexer_expected": self.indexer_bytes_expected,
                "mtp": self.mtp_bytes,
                "host_read": self.host_read_bytes,
            },
            "expert_items": self.expert_items,
            "expert_columns": self.expert_columns,
            "prefill": {
                "rows": self.prefill_rows,
                "chunks": self.prefill_chunks,
                "submissions": self.prefill_submissions,
                "seconds": self.prefill_seconds,
                "longest_submission_s": self.prefill_longest_s,
                "recomputed_rows": self.prefill_recomputed_rows,
                "profile_s": self.prefill_profile,
            },
            "draft": {
                "steps": self.draft_steps,
                "shortlist_steps": self.draft_shortlist_steps,
                "head_bytes": self.draft_head_bytes,
            },
            "gpu_seconds": self.gpu_seconds,
        });
        if self.head_screened_rows > 0 {
            json["head_screen"] = serde_json::json!({
                "rows": self.head_screened_rows,
                "fallbacks": self.head_screen_fallbacks,
            });
        }
        json
    }
}

/// Intermediate values of the rows computed while tracing was on, keyed by
/// the names of the golden files (`read.3`, `router_topk.4`, `mtp.x0`, ...);
/// values of consecutive rows are appended.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Trace {
    /// Float quantities.
    pub floats: BTreeMap<String, Vec<f32>>,
    /// Integer quantities.
    pub ints: BTreeMap<String, Vec<i32>>,
}

/// A checkpoint of a conversation: its lengths, a copy of its GDP slot and
/// the last hidden state. The slot returns to the pool when the last clone
/// of the checkpoint is dropped.
#[derive(Debug, Clone)]
pub struct VkCheckpoint {
    len: usize,
    mtp_len: usize,
    last_hidden: Vec<f32>,
    slot: Arc<SlotGuard>,
}

impl VkCheckpoint {
    /// Committed tokens at the time of the checkpoint.
    pub fn len(&self) -> Position {
        self.len as Position
    }

    /// Whether the checkpoint was taken before the first token.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

#[derive(Debug)]
struct SlotGuard {
    slot: u32,
    released: Arc<Mutex<Vec<u32>>>,
}

impl Drop for SlotGuard {
    fn drop(&mut self) {
        if let Ok(mut r) = self.released.lock() {
            r.push(self.slot);
        }
    }
}

/// Regions of the work buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Regions {
    /// The trunk regions.
    pub work: WorkLayout,
    /// Router logits and latent input.
    pub rl: (u32, u32),
    /// Shortcut read.
    pub z: (u32, u32),
    /// Weighted expert sum (stride `L`).
    pub latent: u32,
    /// Normed expert sum.
    pub latent_normed: (u32, u32),
    /// Shared expert output.
    pub shared: (u32, u32),
    /// Final hidden state (stride `d`).
    pub hidden: u32,
    /// Total words.
    pub words: u32,
}

impl Regions {
    fn new(model: &DeviceModel) -> Result<Regions> {
        let desc = &model.desc;
        let d = desc.dim as u32;
        let g = &model.gdp;
        let m = &model.moe;
        let ffn_hidden = (desc.dense_hidden as u32).max(m.shared_hidden);
        let work = WorkLayout::new(
            MAX_STAGE,
            d,
            desc.streams as u32,
            g.proj_rows(),
            g.gate_len(),
            ffn_hidden,
        )?;
        let mut at = work.words;
        let mut region = |width: u32| {
            let stride = width.next_multiple_of(4).max(4);
            let base = at;
            at += stride * MAX_STAGE;
            (base, stride)
        };
        let rl = region(m.experts + m.latent);
        let z = region(d);
        let (latent, lstride) = region(m.latent);
        let latent_normed = region(m.latent);
        let shared = region(d);
        let (hidden, hstride) = region(d);
        if lstride != m.latent || hstride != d {
            return Err(Error::Plan(
                "work layout: the latent width and the model width must be multiples of 4".into(),
            ));
        }
        Ok(Regions {
            work,
            rl,
            z,
            latent,
            latent_normed,
            shared,
            hidden,
            words: at,
        })
    }

    fn moe(&self) -> MoeRegions {
        let w = &self.work;
        MoeRegions {
            streams: (w.streams_base, w.streams_stride),
            read: (w.read_base, w.read_stride),
            z: self.z,
            rl: self.rl,
            hidden: (w.hidden_base, w.hidden_stride),
            latent: self.latent,
            latent_normed: self.latent_normed,
            shared: self.shared,
            update: (w.update_base, w.update_stride),
        }
    }
}

/// One attention layer of the trunk.
#[derive(Debug)]
struct AttnLayer {
    op: AttnOp,
    store: KvStore,
    /// Commit copies waiting for the next pass.
    deferred: Vec<CommitCopy>,
    wo: MatrixRef,
    idx_q: MatRef,
    position: usize,
    read_base: u32,
    write_base: u32,
}

/// One step of the recorded pass.
#[derive(Debug)]
enum Step {
    Embed,
    Gdp(GdpMixer, usize),
    Attn(usize),
    Dense(DenseFfn, usize),
    MoePre(usize),
    MoePost(usize, usize),
    Final,
}

/// A copy of a work region into the trace buffer.
#[derive(Debug, Clone)]
struct Capture {
    name: String,
    stride: u32,
    width: u32,
    at: u32,
}

/// The recorded program of one row stage.
#[derive(Debug)]
struct PassProgram {
    program: Program,
    counts: CountSources,
    head_base: usize,
    head_sources: usize,
    attn: Vec<(AttnSources, usize, BufferId)>,
    /// Per attention layer: first count source of its commit stages (one
    /// per pool buffer) and their table.
    commits: Vec<(usize, BufferId)>,
    mtp: Option<MtpSection>,
    /// Recorded dispatches per step (label, count).
    steps: Vec<(String, usize)>,
    store_buffers: Vec<usize>,
    captures: Vec<Capture>,
    trace: Option<BufferId>,
    /// First timestamp query and the part of every interval between two
    /// consecutive timestamps ([`VkOptions::gpu_timestamps`]).
    timestamps: Option<(u32, Vec<&'static str>)>,
}

/// Timestamp queries per program (one block per row stage).
const TS_PER_PROGRAM: u32 = 512;

/// The finer part of a stage inside a coarse part, from the stage's label
/// ([`VkOptions::gpu_timestamps_fine`]); `None`: the stage stays in the
/// interval it is in. With `MOE_VK_STAGE_LABELS` set, the labels are printed
/// once per program (for extending this list).
fn fine_part(part: &str, label: &str) -> Option<&'static str> {
    if label.is_empty() {
        return None;
    }
    let has = |s: &str| label.contains(s);
    let starts = |s: &str| label.starts_with(s);
    Some(match part {
        "gdp" if has(" projections") => "gdp:projections",
        "gdp" if has(" state") => "gdp:state",
        "gdp" if has(" output") => "gdp:output",
        "gdp" => "gdp:other",
        // The norms and the write of the pending slot stay with the
        // projections they sit between (fewer timestamps per program).
        "attention" if starts("attn-prep") || starts("attn-post") => "attention:projections",
        "attention" if starts("idx-score") => "attention:score",
        "attention" if starts("idx-") => "attention:select",
        "attention" if starts("attn-gather") => "attention:gather",
        "attention" if starts("attn-chunk") => "attention:chunk",
        "attention" if starts("attn-sum") => "attention:sum",
        "attention" if has(" wo") => "attention:wo",
        "attention" => "attention:projections",
        "dense_ffn" if has(" w1") => "dense_ffn:w1",
        "dense_ffn" if has(" w2") => "dense_ffn:w2",
        "dense_ffn" => "dense_ffn:other",
        "moe_other" if has(" router") => "moe_other:router",
        "moe_other" if has(" shared w1") => "moe_other:shared_w1",
        "moe_other" if has(" experts up") => "experts:up",
        "moe_other" if has(" experts down") => "experts:down",
        "moe_other" if has(" experts mix") => "moe_other:mix",
        "moe_other" if has(" experts ") => "experts:other",
        "moe_other" if has(" shared w2") || has(" up rows") => "moe_other:up_w2",
        "moe_other" if has(" paired read") || has(" gate") || has(" down") => "moe_other:pre",
        "moe_other" => "moe_other:other",
        "rest" if starts("head-logits") => "head:logits",
        "rest" if starts("head-") => "head:draw",
        _ => return None,
    })
}

impl PassProgram {
    fn free(self, gpu: &mut Gpu) {
        self.program.free(gpu);
        for (_, _, tab) in self.attn {
            gpu.destroy_buffer(tab);
        }
        for (_, tab) in self.commits {
            gpu.destroy_buffer(tab);
        }
        if let Some(m) = self.mtp {
            gpu.destroy_buffer(m.tab);
        }
        if let Some(t) = self.trace {
            gpu.destroy_buffer(t);
        }
    }
}

#[derive(Debug, Clone)]
struct Conv {
    tokens: Vec<TokenId>,
    slot: u32,
    last_hidden: Vec<f32>,
    mtp_len: usize,
}

/// The rows of the last call of `forward`, until they are committed.
#[derive(Debug, Default)]
struct Pending {
    rows: Vec<Row>,
    tokens: Vec<TokenId>,
    slots: Vec<u32>,
    hidden: Vec<Vec<f32>>,
    /// Rows of the last sub-pass of the write path, in its order.
    last_rows: Vec<usize>,
    /// Rows of the last sub-pass that fed the MTP block, in their order.
    last_mtp_rows: Vec<usize>,
    /// Conversations extended provisionally: (store lengths before, MTP length before).
    provisional: HashMap<ConversationId, (u64, u64)>,
    /// Rows that fed the MTP block.
    has_mtp: Vec<bool>,
}

/// The MTP block with its own store and a head for drafts.
#[derive(Debug)]
struct MtpState {
    op: MtpOp,
    store: KvStore,
    head: Option<Head>,
    /// Commit copies waiting for the next program.
    deferred: Vec<CommitCopy>,
    /// Programs of one draft step (hidden from the input or from the
    /// previous step).
    drafts: HashMap<bool, PassProgram>,
    /// Chains that do not fit one submission: depth, and the buffers they were recorded for.
    chain_refused: HashMap<usize, Vec<usize>>,
    chain_enabled: bool,
    chains: HashMap<usize, draft_chain::Chain>,
    /// Steps for several conversations by their most rows, and those that do not fit one
    /// submission.
    groups: HashMap<u32, draft_group::Group>,
    group_refused: HashMap<u32, Vec<usize>>,
}

/// The MTP rows of a sub-pass.
#[derive(Debug, Clone, Default)]
struct MtpRows {
    rows: Vec<StoreRow>,
    tokens: Vec<u32>,
    /// Per MTP row: the row of the sub-pass whose hidden state it pairs
    /// with, or `u32::MAX` if the host writes it.
    gather: Vec<u32>,
    /// Hidden states the host writes: (MTP row, values).
    preload: Vec<(usize, Vec<f32>)>,
    /// Row of the call per MTP row.
    index: Vec<usize>,
}

/// Where the MTP block sits in a program.
#[derive(Debug)]
struct MtpSection {
    src: AttnSources,
    attn_base: usize,
    tab: BufferId,
    rows_source: usize,
    sources: std::ops::Range<usize>,
    /// Count sources of the block that no recorded stage reads (the stages after the keys
    /// when only the keys are kept); they stay at zero.
    idle: Vec<usize>,
}

/// What a sub-pass returned.
struct SubOut {
    hidden: Vec<Vec<f32>>,
    stage: u32,
    mtp_hidden: Vec<Vec<f32>>,
}

/// One row of a sub-pass.
#[derive(Debug, Clone, Copy)]
struct SubRow {
    conversation: ConversationId,
    token: TokenId,
    parent: Option<u32>,
    read_slot: u32,
    write_slot: u32,
}

/// The backend on a Vulkan device.
pub struct VkBackend {
    gpu: Gpu,
    kernels: Kernels,
    cost: CostModel,
    model: DeviceModel,
    /// With [`VkOptions::prompt_original`]: where the copies for prompts come from.
    prompt_source: Option<(std::path::PathBuf, LoadOptions)>,
    regions: Regions,
    work: BufferId,
    /// Hidden states of a short pass, copied where the host reads fast
    /// (`host_read` = `lean`; made on first use).
    hidden_io: Option<BufferId>,
    /// Vectors of the places in pictures among the rows of a write pass.
    picture_rows: Option<BufferId>,
    /// The image encoder ([`VkOptions::vision`]) and the picture it computes.
    vision: Option<crate::vision::VisionEncoder>,
    encoding: Option<crate::vision::Encoding>,
    /// Drafts of one step run in one submission with the pass behind them
    /// ([`VkBackend::set_join`]).
    join: bool,
    /// See [`VkBackend::join_without_time_limit`].
    join_untimed: bool,
    /// The caller will ask for the last token and the one drafted token next.
    pair_expected: bool,
    /// Live counts of the chain that goes before the pass being prepared.
    joint: Option<Vec<u32>>,
    ahead: Option<draft_chain::Ahead>,
    outlook: early::Outlook,
    behind: draft_behind::Behind,
    ahead_s: f64,
    /// Time of the last draft of one step by itself, and joined passes since then.
    chain_alone_s: Option<f64>,
    /// Time of the last pass of two rows by itself, in one submission.
    pair_alone_s: Option<f64>,
    joined_in_row: u32,
    joined_passes: u64,
    /// Drafts of steps for several conversations, and those steps.
    grouped: (u64, u64),
    joined_missed: u64,
    params: Params,
    tokens_base: u32,
    final_base: u32,
    /// MTP router biases, row count word and gather table in the parameters.
    mtp_params: (u32, u32, u32),
    steps: Vec<Step>,
    moe: Vec<MoeSublayer>,
    attn: Vec<AttnLayer>,
    pool: GdpStatePool,
    eb: Option<ExpertBuffers>,
    programs: HashMap<(u32, bool), PassProgram>,
    decode_pack: decode_one::Book,
    heads: HashMap<u32, Head>,
    /// The head for long chains ([`VkOptions::blocks`]), from their first use on.
    block_head: Option<BlockHead>,
    screen: Option<crate::head::screen::ScreenBuffers>,
    mtp: Option<MtpState>,
    convs: HashMap<ConversationId, Conv>,
    pending: Option<Pending>,
    /// Conversations with a row of which nobody knows whether it is in its page
    /// ([`settle_copies`]). They can only be closed.
    damaged: std::collections::HashSet<ConversationId>,
    released: Arc<Mutex<Vec<u32>>>,
    trace: Option<Trace>,
    opts: VkOptions,
    trunk_bytes: u64,
    param_bytes: u64,
    mtp_bytes: u64,
    /// Counters of the last call of `forward`.
    pub last: PassCounters,
    /// The prefill path (buffers made on first use).
    prefill: Option<crate::prefill::run::Prefill>,
    /// Growing conversation memory ([`VkOptions::grow`]).
    memory: Option<memory::Memory>,
    resident: Option<crate::prefill::f16::resident::Cache>,
    /// The conversations a stepwise prefill is reading (see
    /// [`VkBackend::prefill_conversation`]); nothing else may touch them.
    prefill_busy: Vec<ConversationId>,
    /// Where every finished prefill chunk is described ([`VkOptions::prefill_trace`]).
    prefill_trace: Option<std::fs::File>,
    /// The stepwise prefill in progress ([`Backend::prefill_step`]).
    stepping: Option<Box<prefill_glue::Stepping>>,
    /// Several prompts being read in one chunk ([`Backend::prefill_step_joint`]).
    shared_chunk: Option<Box<prefill_joint::Joint>>,
    /// Draft short lists by conversation ([`Backend::set_draft_shortlist`]).
    draft_lists: HashMap<ConversationId, Vec<TokenId>>,
    chain_steps: u64,
    /// The kernel variants in use and their generations.
    tuning: KernelTuning,
    generations: Generations,
    /// Why the prefill path is off for this choice of kernels (a kernel
    /// generation it does not have), if it is.
    prefill_blocked: Option<String>,
    /// Rows a commit computes again take the places it has just given back: they need no spare
    /// pages, and refusing them would leave the conversation without rows it already has.
    in_place: bool,
    /// GPU seconds per part since the start, and passes per row stage
    /// ([`VkOptions::gpu_timestamps`]).
    gpu_totals: BTreeMap<String, f64>,
    /// Staging buffer of the conversations in host memory, from their first use on.
    image_stage: Option<BufferId>,
    /// The proof that goes on while the server is open ([`VkBackend::prove_later`]).
    later: Option<later_proof::Later>,
    /// Work for idle time ([`VkBackend::set_spare_work`]); `None` while a step runs.
    pub(crate) spare: Option<Box<dyn crate::spare::SpareWork>>,
}

/// Result of a walk over a kernel cache ([`VkBackend::kernel_cache_walk`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelCacheWalk {
    /// Whose kernels were compiled (`this`, or a name of
    /// [`crate::device::WALK_DEVICES`]).
    pub device: String,
    /// Kernels the cache lacked and the walk compiled: file name without
    /// `.spv` and identifier.
    pub compiled: Vec<(String, String)>,
    /// Kernels the cache lacks and the walk could not compile (no compiler:
    /// the walk was a check). A cache with any of these is not complete.
    pub missing: Vec<(String, String)>,
    /// Kernels this device could not create (they are in the cache; another
    /// device may be able to).
    pub not_created: Vec<String>,
    /// Submissions the walk skipped.
    pub skipped_submissions: u64,
    /// Kernels taken from the cache.
    pub from_cache: u64,
}

impl KernelCacheWalk {
    /// As JSON, for the tools.
    pub fn to_json(&self) -> serde_json::Value {
        let list = |v: &[(String, String)]| -> Vec<serde_json::Value> {
            v.iter()
                .map(
                    |(hash, id)| serde_json::json!({ "file": format!("{hash}.spv"), "kernel": id }),
                )
                .collect()
        };
        serde_json::json!({
            "device": self.device,
            "computed": "nothing: kernels were compiled, none ran",
            "from_cache": self.from_cache,
            "compiled": list(&self.compiled),
            "missing": list(&self.missing),
            "not_created_on_this_device": self.not_created,
            "skipped_submissions": self.skipped_submissions,
        })
    }
}

impl std::fmt::Debug for VkBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VkBackend")
            .field("conversations", &self.convs.len())
            .field("programs", &self.programs.len())
            .finish()
    }
}

fn row_err(e: moe_core::RowError) -> Error {
    Error::Range(e.to_string())
}

impl VkBackend {
    /// Opens the device, loads the checkpoint in `dir` and prepares the
    /// buffers. Programs are recorded on first use of a row stage.
    pub fn open(dir: &Path, opts: VkOptions) -> Result<VkBackend> {
        Self::open_replay(dir, opts, None)
    }

    /// Check the sealed module inventory before opening the device; retain its words.
    pub fn open_replay(dir: &Path, opts: VkOptions, replay: Option<&str>) -> Result<VkBackend> {
        let mut kernels = Kernels::new(opts.cache_dir.clone());
        if let Some(keys) = replay {
            match &opts.stand_ins {
                Some(table) => kernels.compiler.pin_stand_ins(keys, table)?,
                None => {
                    kernels.compiler.pin_replay(keys)?;
                }
            }
        } else if let Some(list) = opts.listed {
            kernels.compiler.set_listed(list)?;
        }
        let mut opts = opts;
        if opts.vision.as_ref().is_some_and(|v| v.matrix) {
            // What the kernels of the image encoder need of the device.
            opts.device.cooperative = true;
            opts.device.half_buffers = true;
        }
        let halves =
            opts.prefill.half_gdp || opts.prefill.half_streams || opts.prefill.half_experts;
        opts.device.half_buffers |= halves;
        let mut gpu = Gpu::new(opts.device.clone())?;
        if let Some(keys) = replay {
            let c = gpu.caps();
            let target = &crate::device::WALK_DEVICES[0];
            let list = moe_pack::Digest::of(keys.as_bytes()).to_string();
            crate::drivers::accept(&c.driver(), &list)
                .map_err(|why| Error::Compile(format!("replay cache: {why}")))?;
            if c.device_name != target.device_name
                || c.subgroup_size != target.subgroup_size
                || c.max_shared_memory_size != target.shared_bytes
                || !c.cooperative_matrix
                || c.max_buffer_bytes() != crate::device::BUFFER_LIMIT
                || !crate::prefill::gdpseq::quad_support()
            {
                return Err(Error::Compile("replay cache: wrong device profile".into()));
            }
        }
        if opts.prefill.rounding == crate::prefill::f16::PrefillRounding::DeviceF16
            && !crate::prefill::f16::compile_only()
        {
            // Before gigabytes of weights are read. Each kernel is checked again when it is made.
            gpu.check_matrix_instruction(32)?;
            if opts.prefill.expert_lean {
                gpu.check_small_f16()?;
            }
            if halves {
                gpu.check_half_buffers()?;
            }
        }
        if gpu.cache_walk().is_some() {
            // A backend on a device opened for a walk over a kernel cache is
            // that walk (see `kernel_cache_walk`): loading may record too.
            gpu.begin_cache_walk()?;
            kernels.compiler.set_walk(true);
            if opts.record_sources {
                kernels.compiler.record_sources();
                kernels.compiler.set_access(opts.record_access.clone());
            }
        }
        // The expert records in the layout the chosen kernels read.
        let mut load = opts.load.clone();
        load.expert_layout = KernelTuning::resolve(
            opts.kernels.as_ref(),
            &gpu.caps().device_name,
            &gpu.caps().limits(),
        )?
        .expert_layout()?;
        if opts.prompt_original {
            if !opts.prefill.pdense_resident || opts.grow.is_some() {
                // Copies that are given back when idle would have to be read from disk again.
                return Err(Error::Plan(
                    "original weights for prompts need the resident copies, and memory that does not grow"
                        .into(),
                ));
            }
            load.prompt_copies = Some(opts.prefill.pdense_blocks);
        }
        if opts.prefill.pair == Some(crate::prefill::f16::pair::Choice::H128v) {
            crate::prefill::f16::pair::vector::check_device(&gpu)?;
        }
        if replay.is_some() {
            gpu.make_ahead(kernels.compiler.pinned_modules());
        }
        if replay.is_some() && opts.prefill.pair.is_some() {
            // The load below keeps its distance to what the heaps report.
            if gpu.memory_heaps().iter().any(|h| h.budget.is_none()) {
                return Err(Error::Plan("heap budget unavailable".into()));
            }
        }
        let mut model = DeviceModel::load(&mut gpu, &mut kernels, dir, &load)?;
        let prompt_source = opts.prompt_original.then(|| (dir.to_path_buf(), load));
        // Before the first use of a kernel, so that nothing else runs beside its proof.
        model.report.kernels_ahead = gpu.finish_ahead(true);
        let mut vision = None;
        if let Some(how) = &opts.vision {
            let checkpoint = moe_format::MistralCheckpoint::open(dir)
                .map_err(|e| Error::Plan(format!("image encoder: {e}")))?;
            let mut encoder = crate::vision::VisionEncoder::load(
                &mut gpu,
                &mut kernels,
                &checkpoint,
                how.clone(),
            )?;
            // For the largest picture now, not when somebody sends it.
            encoder.reserve(&mut gpu)?;
            encoder.warm(&mut gpu, &mut kernels)?;
            let (weights, buffers) = encoder.bytes();
            let left = opts.load.reserve_bytes.saturating_sub(weights + buffers);
            opts.load.reserve_bytes = left;
            model.pictures = Some(crate::pictures::Held::new(model.desc.dim));
            vision = Some(encoder);
        }
        let mut backend = Self::with_model(gpu, kernels, model, opts)?;
        backend.vision = vision;
        backend.prompt_source = prompt_source;
        Ok(backend)
    }

    /// Builds the backend around a loaded model.
    pub fn with_model(
        mut gpu: Gpu,
        mut kernels: Kernels,
        mut model: DeviceModel,
        opts: VkOptions,
    ) -> Result<VkBackend> {
        // The weights are there; again before the state and the working buffers, which are
        // many and need page tables of their own. The copies for prompts are there too.
        let copies = model.prompt_copies.as_ref().map_or(0, |c| c.bytes(&gpu));
        let more = opts.load.reserve_bytes.saturating_sub(copies);
        gpu.wait_for_room(more, opts.load.host_margin)?;
        let cost = opts.cost;
        let mut opts = opts;
        if gpu.cache_walk().is_some() {
            gpu.begin_cache_walk()?;
            kernels.compiler.set_walk(true);
        }
        let tuning = KernelTuning::resolve(
            opts.kernels.as_ref(),
            &gpu.caps().device_name,
            &gpu.caps().limits(),
        )?;
        let (generations, slices) = check_tuning(&tuning, &model, opts.any_expert_generation)?;
        kernels.fast = tuning.fast_choice()?;
        kernels.set_fuse(kernels.fast.mul_add);
        kernels.set_weight_stream(kernels.fast.weight_stream);
        kernels.compiler.set_even_rows(opts.prefill.even_rows);
        let prefill_blocked = prefill_block(&generations, model.expert_layout);
        if prefill_blocked.is_some() {
            opts.prefill_threshold = 0;
        }
        opts.prefill.expert_slice = prefill_expert_slice(&generations);
        let desc = model.desc.clone();
        let regions = Regions::new(&model)?;
        let d = desc.dim as u32;
        let streams = desc.streams as u32;
        let eps = desc.norm_eps;
        let mut params = ParamsBuilder::new();
        let tokens_base = params.push(&[0.0; MAX_STAGE as usize]);
        let mut steps = vec![Step::Embed];
        let mut moe = Vec::new();
        let mut attn_specs = Vec::new();
        let mut gdp_layer = 0u32;
        let mut trunk_bytes = 0u64;
        let mut param_bytes = 0u64;
        // Buffers made last get what the machine has left over; these are read the most.
        // With growing memory these buffers follow the context in use and come with the first
        // prompt.
        let (resident, prefill) = if opts.prefill_first && opts.grow.is_none() {
            let resident = build_resident(&mut gpu, &mut model, &mut kernels, &opts)?;
            let prefill =
                new_prefill(&mut gpu, &model, &opts, opts.max_context, resident.as_ref())?;
            (Some(resident), Some(prefill))
        } else {
            (None, None)
        };
        let pool_slots = state_slots(&opts);
        let gdp_layers = desc.count(moe_core::desc::SublayerKind::Gdp) as u32;
        let pool = if opts.grow.is_some() && gpu.has_sparse_buffers() {
            // As many as one buffer can address; memory follows the need.
            let most = GdpStatePool::most_slots(&model.gdp, gdp_layers.max(1)).min(MOST_STATES);
            GdpStatePool::new_virtual(&mut gpu, model.gdp, gdp_layers.max(1), most)?
        } else {
            GdpStatePool::new(&mut gpu, model.gdp, gdp_layers.max(1), pool_slots)?
        };
        for block in &model.blocks {
            let p = block.mixer_position;
            if let Some((q, DeviceFfn::Moe { mats, params: mp })) = &block.ffn {
                let s = MoeSublayer::new(
                    &mut params,
                    &format!("layers.{q}"),
                    model.moe,
                    *mats,
                    moe.len() as u32,
                    mp,
                    opts.skip_zero,
                    true,
                )?;
                trunk_bytes += s.bytes().matrices;
                param_bytes += s.bytes().params;
                moe.push(s);
                steps.push(Step::MoePre(moe.len() - 1));
            }
            match &block.mixer {
                DeviceMixer::Gdp {
                    proj,
                    wo,
                    params: gp,
                } => {
                    let m = GdpMixer::new(
                        &mut params,
                        &format!("layers.{p}"),
                        model.gdp,
                        d,
                        streams,
                        eps,
                        gdp_layer,
                        *proj,
                        *wo,
                        gp,
                        true,
                    )?;
                    gdp_layer += 1;
                    trunk_bytes += m.bytes().matrices;
                    param_bytes += m.bytes().params;
                    steps.push(Step::Gdp(m, p));
                }
                DeviceMixer::Attention { at, norms, conn } => {
                    let read_base = push_read_params(&mut params, &conn.read, &conn.gain);
                    let write_base = params.push(&conn.keep);
                    params.push(&conn.write);
                    attn_specs.push((p, *at, norms.clone(), read_base, write_base));
                    steps.push(Step::Attn(attn_specs.len() - 1));
                }
            }
            match &block.ffn {
                Some((q, DeviceFfn::Dense { w1, w2, params: fp })) => {
                    let f = DenseFfn::new(
                        &mut params,
                        &format!("layers.{q}"),
                        d,
                        streams,
                        eps,
                        desc.act_clamp,
                        *w1,
                        *w2,
                        fp,
                        true,
                    )?;
                    trunk_bytes += f.bytes().matrices;
                    param_bytes += f.bytes().params;
                    steps.push(Step::Dense(f, *q));
                }
                Some((q, DeviceFfn::Moe { .. })) => {
                    steps.push(Step::MoePost(moe.len() - 1, *q));
                }
                None => {}
            }
        }
        let final_base = push_read_params(&mut params, &model.readout.0, &model.readout.1);
        let mtp_params = match &model.mtp {
            Some(m) => (
                params.push(&m.router_bias),
                params.push(&[0.0]),
                params.push(&[0.0; MAX_STAGE as usize]),
            ),
            None => (0, 0, 0),
        };
        steps.push(Step::Final);
        param_bytes += u64::from(d + streams) * 4 + u64::from(d) * 2 * MAX_STAGE as u64;
        let params = params.create(&mut gpu)?;
        let work = gpu.create_buffer(u64::from(regions.words) * 4)?;
        let eb = if moe.is_empty() && model.mtp.is_none() {
            None
        } else {
            Some(ExpertBuffers::with_slices(
                &mut gpu,
                &model.moe,
                moe.len() as u32 + u32::from(model.mtp.is_some()),
                slices,
            )?)
        };
        let reserved = if opts.reserve_pages {
            (opts.max_context.div_ceil(opts.page_tokens.max(1)) * opts.max_conversations) as usize
        } else {
            0
        };
        let grow = opts.grow.clone();
        if let Some(g) = &grow {
            g.check()?;
            if !(gpu.has_sparse_buffers() || gpu.cache_walk().is_some()) {
                return Err(Error::Missing(
                    "growing conversation memory needs sparse buffers".into(),
                ));
            }
            opts.max_context = g.classes[g.classes.len() - 1];
        }
        // Offsets and kernels of the write path are those of the longest
        // context, with a few pages for rows not committed yet; an odd page
        // count keeps the score rows apart in the memory channels.
        let capacity = match &grow {
            Some(_) => opts.max_context + 3 * opts.page_tokens,
            None => opts.max_context,
        };
        let new_store = |gpu: &mut Gpu, shape| match &grow {
            Some(_) => KvStore::new_virtual(gpu, shape),
            None => KvStore::new(gpu, shape),
        };
        let store_shape = |a: &moe_core::desc::AttnDesc| StoreShape {
            key_dim: a.head_dim as u32,
            idx_dim: a.indexer_dim as u32,
            page_tokens: opts.page_tokens,
            pages_per_buffer: grow
                .as_ref()
                .map_or(opts.pages_per_buffer, |g| g.pages(opts.page_tokens)),
            max_rows: MAX_STAGE,
            precision: opts.store_precision,
        };
        let mut attn = Vec::new();
        for (position, at, norms, read_base, write_base) in attn_specs {
            let mut store = new_store(&mut gpu, store_shape(&desc.attn))?;
            let shape = attn_shape(&desc, &desc.attn);
            if sieves(&opts) && shape == AttnShape::NANO {
                store.keep_coarse(&mut gpu, crate::attn::sieve::FROM)?;
            }
            if grow.is_none() {
                store.reserve(&mut gpu, reserved)?;
            }
            let op = AttnOp::new(
                &mut gpu,
                &mut kernels,
                &model.arena,
                &store,
                AttnSpec {
                    shape,
                    weights: at,
                    norms,
                    stage: MAX_STAGE,
                    max_context: capacity,
                    plan: RowPlan::WIDE,
                    strict: opts.strict,
                    x: work,
                    x_base: regions.work.read_base,
                    y: work,
                    y_base: regions.work.update_base,
                },
                &cost,
            )?;
            let wo = MatrixRef {
                placement: at.wo.placement,
                format: at.wo.format,
                rows: at.wo.rows,
                cols: at.wo.cols,
                plan: RowPlan::WIDE,
            };
            trunk_bytes += [at.qkv, at.idx_kw, at.wo]
                .iter()
                .map(|m| u64::from(m.rows) * u64::from(m.format.row_words(m.cols)) * 4)
                .sum::<u64>();
            param_bytes += u64::from(2 * d + 2 * shape.idx_dim + d + 3 * streams) * 4;
            attn.push(AttnLayer {
                op,
                store,
                deferred: Vec::new(),
                wo,
                idx_q: at.idx_q,
                position,
                read_base,
                write_base,
            });
        }
        let mut mtp_bytes = 0u64;
        let mtp = match (&model.mtp, &desc.mtp) {
            (Some(m), Some(md)) => {
                let at = &m.at;
                mtp_bytes = [
                    at.linear,
                    at.gate,
                    at.down,
                    at.up,
                    at.shared_w1,
                    at.shared_w2,
                    at.attn.qkv,
                    at.attn.idx_kw,
                    at.attn.wo,
                ]
                .iter()
                .map(|r| u64::from(r.rows) * u64::from(r.format.row_words(r.cols)) * 4)
                .sum();
                let mut store = new_store(&mut gpu, store_shape(&md.attn))?;
                store.set_window(grow.as_ref().and_then(|g| g.draft_window));
                if grow.is_none() {
                    store.reserve(&mut gpu, reserved)?;
                }
                let ms = &model.moe;
                let mut op = MtpOp::new(
                    &mut gpu,
                    &mut kernels,
                    &model.arena,
                    &store,
                    MtpSpec {
                        shape: MtpShape {
                            dim: d,
                            experts: ms.experts,
                            top_k: ms.top_k,
                            latent: ms.latent,
                            expert_hidden: ms.hidden,
                            shared_hidden: ms.shared_hidden,
                            routed_scale: ms.routed_scale,
                            eps,
                            clamp: desc.act_clamp,
                        },
                        attn: attn_shape(&desc, &md.attn),
                        weights: m.at,
                        embedding: model.embedding,
                        gains: m.gains.clone(),
                        attn_norms: m.attn_norms.clone(),
                        router_bias: m.router_bias.clone(),
                        stage: MAX_STAGE,
                        max_context: capacity,
                        strict: opts.strict,
                    },
                    &cost,
                )?;
                op.set_expert_variant(tuning.expert_at(MAX_STAGE)?);
                Some(MtpState {
                    op,
                    store,
                    head: None,
                    deferred: Vec::new(),
                    drafts: HashMap::new(),
                    chain_refused: HashMap::new(),
                    chain_enabled: false,
                    chains: HashMap::new(),
                    groups: HashMap::new(),
                    group_refused: HashMap::new(),
                })
            }
            _ => None,
        };
        let prefill_trace = match &opts.prefill_trace {
            Some(path) => Some(
                std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                    .map_err(|e| Error::Io(format!("prefill trace {}: {e}", path.display())))?,
            ),
            None => None,
        };
        let resident = match resident {
            Some(resident) => resident,
            None => build_resident(&mut gpu, &mut model, &mut kernels, &opts)?,
        };
        let screen = match opts.head_screen.take() {
            None => None,
            // It only makes things faster: without it every row takes the full matrix.
            Some(s) if !s.check_source(&gpu, &model.arena, model.output)? => {
                eprintln!(
                    "{}",
                    serde_json::json!({"event": "head_screen", "used": false,
                        "reason": "the file was prepared for another output matrix",
                        "message": "The server writes without it; remove the file to have it made again."})
                );
                None
            }
            Some(s) => Some(s.upload(&mut gpu)?),
        };
        let picture_rows = crate::pictures::buffer(&mut gpu, model.pictures.as_ref(), MAX_STAGE)?;
        let mut backend = VkBackend {
            prompt_source: None,
            resident,
            gpu,
            kernels,
            cost,
            model,
            regions,
            work,
            hidden_io: None,
            picture_rows,
            vision: None,
            encoding: None,
            join: false,
            join_untimed: false,
            pair_expected: false,
            joint: None,
            ahead: None,
            ahead_s: 0.0,
            chain_alone_s: None,
            pair_alone_s: None,
            joined_in_row: 0,
            joined_passes: 0,
            outlook: Default::default(),
            behind: Default::default(),
            grouped: (0, 0),
            joined_missed: 0,
            params,
            tokens_base,
            final_base,
            mtp_params,
            steps,
            moe,
            attn,
            pool,
            eb,
            programs: HashMap::new(),
            decode_pack: decode_one::Book::default(),
            later: None,
            spare: None,
            heads: HashMap::new(),
            block_head: None,
            screen,
            mtp,
            convs: HashMap::new(),
            pending: None,
            damaged: Default::default(),
            released: Arc::new(Mutex::new(Vec::new())),
            trace: None,
            opts,
            trunk_bytes,
            param_bytes,
            mtp_bytes,
            last: PassCounters::default(),
            prefill,
            memory: None,
            prefill_busy: Vec::new(),
            prefill_trace,
            stepping: None,
            shared_chunk: None,
            draft_lists: HashMap::new(),
            chain_steps: 0,
            tuning,
            generations,
            prefill_blocked,
            in_place: false,
            gpu_totals: BTreeMap::new(),
            image_stage: None,
        };
        if let Some(g) = grow {
            let first = g.classes[0];
            backend.memory = Some(memory::Memory::new(g)?);
            backend.apply_reach(first);
            if !backend.have_room(1)? {
                return Err(Error::NoRoom(
                    "no room for the first segment beside the reserve of the machine".into(),
                ));
            }
        }
        backend.select_tables_ahead();
        Ok(backend)
    }

    /// GPU seconds per part summed since the start (keys as in
    /// [`PassCounters::gpu_seconds`], plus `passes/rows<R>` and
    /// `draft_step`), with [`VkOptions::gpu_timestamps`].
    pub fn gpu_totals(&self) -> &BTreeMap<String, f64> {
        &self.gpu_totals
    }

    fn add_gpu_time(&mut self, part: &str, stage: Option<u32>, s: f64) {
        *self.gpu_totals.entry(part.to_string()).or_insert(0.0) += s;
        if let Some(st) = stage {
            *self
                .gpu_totals
                .entry(format!("rows{st}/{part}"))
                .or_insert(0.0) += s;
        }
    }

    fn write_gpu_totals(&self) {
        write_gpu_totals(&self.opts, &self.gpu_totals);
    }

    /// What the router of MoE sublayer `index` (in model order) chose in the
    /// last sub-pass of `live` rows: per row the experts in selection order
    /// and their weights (the inputs of the expert block's weighted sum).
    pub fn router_choice(&self, index: usize, live: u32) -> Result<(Vec<u32>, Vec<f32>)> {
        let m = self
            .moe
            .get(index)
            .ok_or_else(|| Error::Range(format!("no MoE sublayer {index}")))?;
        let eb = self
            .eb
            .as_ref()
            .ok_or_else(|| Error::Plan("expert buffers missing".into()))?;
        let t = m.shape.tables();
        let tb = u64::from(eb.table_base(m.layer));
        let k = m.shape.top_k as usize;
        let chosen = self
            .gpu
            .read_u32(eb.tables, tb + u64::from(t.chosen()), live as usize * k)?;
        let mix = self.gpu.read_u32(
            eb.tables,
            tb + u64::from(t.mix()),
            live as usize * t.mix_words() as usize,
        )?;
        let w = t.mix_words() as usize;
        let weights = (0..live as usize * k)
            .map(|i| f32::from_bits(mix[(i / k) * w + 3 + 2 * (i % k)]))
            .collect();
        Ok((chosen, weights))
    }

    /// The record of expert `expert` of MoE sublayer `index` as uploaded
    /// (see [`moe_twin::expert::ExpertWeights::from_record`]).
    pub fn expert_record(&self, index: usize, expert: u32) -> Result<Vec<u32>> {
        let m = self
            .moe
            .get(index)
            .ok_or_else(|| Error::Range(format!("no MoE sublayer {index}")))?;
        if expert >= m.shape.experts {
            return Err(Error::Range(format!("no expert {expert}")));
        }
        let p = self.model.arena.plan().placement(m.mats.experts)?;
        let [seg] = p.segments.as_slice() else {
            return Err(Error::Plan("experts span several arena buffers".into()));
        };
        let words = u64::from(m.shape.experts_shape().record_words());
        self.gpu.read_u32(
            self.model.arena.buffer(seg.chunk),
            seg.offset / 4 + u64::from(expert) * words,
            words as usize,
        )
    }

    /// The kernel variants in use.
    pub fn kernel_tuning(&self) -> &KernelTuning {
        &self.tuning
    }

    /// The kernel generation of every kind in use.
    pub fn kernel_generations(&self) -> &Generations {
        &self.generations
    }

    /// The walk over a kernel cache this backend is, if its device was opened
    /// for one ([`crate::device::DeviceConfig::cache_walk`]): whose kernels,
    /// what the cache lacked, what this device could not create, and how
    /// many submissions were skipped. Such a backend goes through its
    /// programs like any other, so every kernel its configuration needs is
    /// looked up in the cache and compiled into it where a compiler is there,
    /// but it runs none of them: everything it hands out (logits, tokens,
    /// drafts, times) is void. `None` on a backend that computes.
    pub fn kernel_cache_walk(&self) -> Option<KernelCacheWalk> {
        let walk = self.gpu.cache_walk()?;
        let misses = self.kernels.compiler.misses();
        Some(KernelCacheWalk {
            device: walk.device.name().to_string(),
            compiled: misses
                .iter()
                .filter(|m| m.compiled)
                .map(|m| (m.hash.clone(), m.id.clone()))
                .collect(),
            missing: misses
                .iter()
                .filter(|m| !m.compiled)
                .map(|m| (m.hash.clone(), m.id.clone()))
                .collect(),
            not_created: walk.not_created.clone(),
            skipped_submissions: walk.skipped_submissions,
            from_cache: u64::from(self.kernels.compiler.stats.disk_hits),
        })
    }

    /// Conversations that can be open at the same time.
    pub fn max_conversations(&self) -> u32 {
        self.opts.max_conversations
    }

    /// [`Gpu::note_walk_round`].
    pub fn note_walk_round(&mut self, round: u8) {
        self.gpu.note_walk_round(round);
    }

    /// The sources of all kernels a walk asked for and the keys their pipelines
    /// have, if the backend was opened with [`VkOptions::record_sources`].
    pub fn recorded_kernels(&self) -> Vec<(crate::compile::KernelSource, Vec<String>)> {
        self.kernels.recorded(&self.gpu)
    }

    /// What the backend computes with, for reports: the tuning (source,
    /// variants per kind and row stage), the generations, and whether the
    /// prefill path is on.
    pub fn kernel_report(&self) -> serde_json::Value {
        let shape = (self.model.moe.hidden > 0).then(|| self.model.moe.experts_shape());
        let mut v = self.tuning.report(shape);
        v["prefill_path"] = match &self.prefill_blocked {
            None if self.opts.prefill.rounding
                == crate::prefill::f16::PrefillRounding::DeviceF16 =>
            {
                serde_json::json!("device-f16")
            }
            None => serde_json::json!("same order as the write path"),
            Some(why) => serde_json::json!(format!("off: {why}")),
        };
        let left = self.kernels.compiler.unstreamed();
        if !left.is_empty() {
            // `weight_loads = stream` with other switches: the listed kernels do not have both.
            v["weight_loads_not_streamed"] = serde_json::json!(left);
        }
        v
    }

    /// Gives a forked conversation its own copy of every page it shares. The state stays the
    /// same; a rehearsal reads as much memory as conversations that share nothing.
    pub fn separate(&mut self, conversation: ConversationId) -> Result<()> {
        self.check_idle(conversation)?;
        self.discard()?;
        self.flush_commits()?;
        // Every page may be shared.
        let len = self.committed_len(conversation).unwrap_or(0);
        if !self.have_pages(self.pages_for(len))? {
            return Err(Error::NoRoom("copies of shared pages".into()));
        }
        for a in &mut self.attn {
            a.store.separate(&mut self.gpu, conversation)?;
        }
        if let Some(m) = &mut self.mtp {
            m.store.separate(&mut self.gpu, conversation)?;
        }
        Ok(())
    }

    /// Drop isolated recordings before switching to normal packing.
    pub fn warm_mode(&mut self, isolated: bool) {
        for (_, p) in self.programs.drain() {
            p.free(&mut self.gpu)
        }
        self.forget_refusals();
        if let Some(m) = self.mtp.as_mut() {
            for (_, chain) in m.chains.drain() {
                chain.free(&mut self.gpu);
            }
            for (_, group) in m.groups.drain() {
                group.free(&mut self.gpu);
            }
            for (_, p) in m.drafts.drain() {
                p.free(&mut self.gpu)
            }
        }
        // Its programs draw with a head.
        if let Some(b) = self.block_head.take() {
            b.free(&mut self.gpu)
        }
        for (_, head) in self.heads.drain() {
            head.free(&mut self.gpu)
        }
        if let Some(h) = self.mtp.as_mut().and_then(|m| m.head.take()) {
            h.free(&mut self.gpu)
        }
        if let Some(p) = self.prefill.take() {
            p.free(&mut self.gpu)
        }
        self.opts.prefill.profile = isolated;
    }

    /// Switches MTP drafts from the draft short list on or off
    /// ([`VkOptions::draft_shortlist`]); lists given before stay until the
    /// next [`Backend::set_draft_shortlist`]. The output is the same either way.
    pub fn set_draft_shortlist_enabled(&mut self, on: bool) {
        self.opts.draft_shortlist = on;
        if !on {
            self.draft_lists.clear();
        }
    }

    /// Whether a draw from a short list runs inside the submission of its draft step
    /// ([`VkOptions::draft_shortlist_in_step`]).
    pub fn set_draft_shortlist_in_step(&mut self, on: bool) {
        self.opts.draft_shortlist_in_step = on;
    }

    /// Switches the kernel variants: every recorded program is dropped and
    /// built again on next use (the expert buffers grow if the new choice
    /// needs more room). Only between calls of `forward`; the state of the
    /// conversations stays.
    pub fn set_kernel_tuning(&mut self, tuning: KernelTuning) -> Result<()> {
        let tuning = KernelTuning::resolve(
            Some(&tuning),
            &self.gpu.caps().device_name,
            &self.gpu.caps().limits(),
        )?;
        if self.pending.is_some() {
            return Err(Error::Plan(
                "kernel tuning: commit the pending rows first".into(),
            ));
        }
        // A pass that ran ahead was computed by the kernels that go.
        self.discard()?;
        let (generations, slices) =
            check_tuning(&tuning, &self.model, self.opts.any_expert_generation)?;
        if generations != self.generations && !self.convs.is_empty() {
            return Err(Error::Plan(
                "kernel tuning: a new kernel generation needs a backend without open conversations"
                    .into(),
            ));
        }
        let fast = tuning.fast_choice()?;
        if fast.index_sieve != self.kernels.fast.index_sieve {
            // Off and on again: the copies are there from the start or never.
            let mut stores = self.attn.iter_mut().map(|a| &mut a.store);
            if !stores.all(|s| s.use_coarse(fast.index_sieve)) {
                return Err(Error::Plan(
                    "kernel tuning: `index_sieve` is chosen when the backend starts".into(),
                ));
            }
        }
        // The draft block holds its products from the start.
        let held = match &self.mtp {
            Some(m)
                if self.kernels.compiler.fuse() != fast.mul_add
                    || self.kernels.compiler.weight_stream() != fast.weight_stream =>
            {
                Some(m.op.products(&mut self.gpu, &mut self.kernels)?)
            }
            _ => None,
        };
        self.kernels.set_fuse(fast.mul_add);
        self.kernels.set_weight_stream(fast.weight_stream);
        for (_, p) in self.programs.drain() {
            p.free(&mut self.gpu);
        }
        self.kernels.fast = fast;
        self.select_tables_ahead();
        self.behind.clear(&mut self.gpu);
        self.forget_refusals();
        if let Some(m) = self.mtp.as_mut() {
            for (_, chain) in m.chains.drain() {
                chain.free(&mut self.gpu);
            }
            for (_, group) in m.groups.drain() {
                group.free(&mut self.gpu);
            }
            for (_, p) in m.drafts.drain() {
                p.free(&mut self.gpu);
            }
            m.op.set_expert_variant(tuning.expert_at(MAX_STAGE)?);
            if let Some(old) = held {
                m.op.renew_products(&mut self.gpu, &mut self.kernels, &old, &self.cost)?;
            }
        }
        if let Some(eb) = self.eb.take() {
            let layers = eb.layers();
            eb.free(&mut self.gpu);
            self.eb = Some(ExpertBuffers::with_slices(
                &mut self.gpu,
                &self.model.moe,
                layers,
                slices,
            )?);
        }
        self.prefill_blocked = prefill_block(&generations, self.model.expert_layout);
        if self.prefill_blocked.is_some() {
            self.opts.prefill_threshold = 0;
        }
        let slice = prefill_expert_slice(&generations);
        if slice != self.opts.prefill.expert_slice {
            // The prefill path is built again for the new generation.
            self.opts.prefill.expert_slice = slice;
            if let Some(pf) = self.prefill.take() {
                pf.free(&mut self.gpu);
            }
        }
        self.tuning = tuning;
        self.generations = generations;
        Ok(())
    }

    /// The device.
    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    /// The loaded model (arena, report of the load).
    pub fn model(&self) -> &DeviceModel {
        &self.model
    }

    /// The work regions.
    pub fn regions(&self) -> &Regions {
        &self.regions
    }

    /// Bytes of dense trunk matrices one sub-pass reads (every matrix
    /// once; the indexer query only when a row selects, not included).
    pub fn trunk_bytes(&self) -> u64 {
        self.trunk_bytes
    }

    /// Dispatches of the recorded program of a row stage, per step of the
    /// pass (label, recorded dispatches), for passes without and with the
    /// indexer selecting. Records the program if needed.
    pub fn dispatch_table(&mut self, stage: u32) -> Result<Vec<(String, usize)>> {
        self.ensure_program(stage, false)?;
        let p = &self.programs[&(stage, false)];
        Ok(p.steps.clone())
    }

    /// Changes the per-submission limits of the device (seconds): the
    /// planning target applies to programs recorded from now on, the abort
    /// limit to every following run.
    pub fn set_submission_limits(&mut self, budget_s: f64, abort_s: f64) {
        self.gpu.set_limits(budget_s, abort_s);
        self.forget_refusals();
    }

    /// Drafts that did not fit one submission are tried again.
    fn forget_refusals(&mut self) {
        if let Some(m) = self.mtp.as_mut() {
            m.chain_refused.clear();
            m.group_refused.clear();
        }
    }

    /// The planning target of the submissions of prompts, in seconds, if it differs from that of
    /// the device ([`VkBackend::set_submission_limits`]). The hard limits stay.
    pub fn set_prefill_budget(&mut self, budget_s: Option<f64>) {
        self.opts.prefill.budget_s = budget_s;
        if let Some(pf) = &mut self.prefill {
            pf.set_budget(budget_s);
        }
    }

    /// Switches [`VkOptions::gpu_timestamps_fine`]: the programs are built
    /// again on next use (as on [`VkBackend::set_kernel_tuning`]).
    pub fn set_gpu_timestamps_fine(&mut self, on: bool) -> Result<()> {
        if self.opts.gpu_timestamps_fine == on {
            return Ok(());
        }
        self.opts.gpu_timestamps_fine = on;
        let tuning = self.tuning.clone();
        self.set_kernel_tuning(tuning)
    }

    /// Draft steps recorded in two chains, and blocks recorded with the routed product first
    /// (`draft_order` and `moe_up` of a tuning).
    pub fn reordered(&self) -> (u32, u32) {
        (self.kernels.ordered_drafts, self.kernels.up_first_blocks)
    }

    /// Blocks recorded with their experts beside the projections (`expert_start` of a tuning).
    pub fn early_blocks(&self) -> u32 {
        self.kernels.early_blocks
    }

    /// GDP layers of prompts recorded with experts beside them (`experts_beside`).
    pub fn early_prompt_layers(&self) -> u32 {
        self.kernels.early_prompt_layers
    }

    /// Switches [`crate::DeviceConfig::all_barriers`]: the programs are built
    /// again on next use (as on [`VkBackend::set_kernel_tuning`]).
    pub fn set_all_barriers(&mut self, on: bool) -> Result<()> {
        if self.gpu.config().all_barriers == on {
            return Ok(());
        }
        self.gpu.set_all_barriers(on);
        let tuning = self.tuning.clone();
        self.set_kernel_tuning(tuning)
    }

    /// Switches [`crate::DeviceConfig::turned`], as [`VkBackend::set_all_barriers`].
    pub fn set_turned(&mut self, to: crate::device::Turned) -> Result<()> {
        if self.gpu.config().turned == to {
            return Ok(());
        }
        self.gpu.set_turned(to);
        let tuning = self.tuning.clone();
        self.set_kernel_tuning(tuning)
    }

    /// The per-submission limits of the device in seconds: the planning
    /// target and the abort limit ([`VkBackend::set_submission_limits`]).
    pub fn submission_limits(&self) -> (f64, f64) {
        let c = self.gpu.config();
        (c.budget_s, c.abort_s)
    }

    /// The submissions of the recorded program of a row stage: per
    /// submission the planner's time estimate, the weight bytes its
    /// dispatches read at capacity (routed experts at their capacity, so an
    /// upper bound; where a stage does not count its bytes, the bytes its
    /// share of the estimate stands for) and the number of dispatches.
    pub fn submission_plan(&mut self, stage: u32) -> Result<Vec<SubmissionEstimate>> {
        self.ensure_program(stage, false)?;
        let plan = &self.programs[&(stage, false)].program.plan;
        let mut subs = submission_estimates(plan);
        // Stages that do not count their bytes per unit: the bytes the cost
        // model put into the estimate.
        for s in &mut subs {
            let modelled = (s.seconds - s.dispatches as f64 * self.cost.seconds_per_dispatch)
                .max(0.0)
                * self.cost.weight_bytes_per_s;
            s.weight_bytes = s.weight_bytes.max(modelled as u64);
        }
        Ok(subs)
    }

    /// Starts recording intermediate values (dropping earlier ones) or stops.
    pub fn set_trace(&mut self, on: bool) {
        self.trace = on.then(Trace::default);
    }

    /// Takes the recorded intermediate values; recording continues.
    pub fn take_trace(&mut self) -> Trace {
        match &mut self.trace {
            Some(t) => std::mem::take(t),
            None => Trace::default(),
        }
    }

    /// Dispatches and submissions of the recorded trunk program of a row
    /// stage (records it if needed), and the dispatches per step.
    pub fn program_shape(&mut self, stage: u32) -> Result<(usize, usize)> {
        self.ensure_program(stage, false)?;
        let p = &self.programs[&(stage, false)];
        Ok((
            p.program.plan.dispatches(),
            p.program.plan.submissions.len(),
        ))
    }

    fn reclaim(&mut self) {
        let slots: Vec<u32> = match self.released.lock() {
            Ok(mut r) => r.drain(..).collect(),
            Err(_) => Vec::new(),
        };
        for s in slots {
            self.pool.release(s);
        }
    }

    fn stores_buffers(&self) -> Vec<usize> {
        let mut v: Vec<usize> = self.attn.iter().map(|a| a.store.buffers()).collect();
        if let Some(m) = &self.mtp {
            v.push(m.store.buffers());
        }
        v.extend(self.memory.as_ref().map(|m| m.reach as usize));
        v
    }

    fn ensure_program(&mut self, stage: u32, trace: bool) -> Result<()> {
        let now = self.stores_buffers();
        if let Some(p) = self.programs.get(&(stage, trace)) {
            if p.store_buffers == now {
                return Ok(());
            }
            if let Some(p) = self.programs.remove(&(stage, trace)) {
                p.free(&mut self.gpu);
            }
        }
        let p = self.build_program(stage, trace)?;
        self.programs.insert((stage, trace), p);
        Ok(())
    }

    fn build_program(&mut self, stage: u32, trace: bool) -> Result<PassProgram> {
        self.ensure_head(stage)?;
        let store_buffers = self.stores_buffers();
        if self.kernels.fast.host_lean && self.hidden_io.is_none() {
            let words = u64::from(HIDDEN_IO_ROWS) * self.model.desc.dim as u64;
            self.hidden_io = Some(self.gpu.create_io_buffer(words * 4)?);
        }
        let hidden_io = self
            .hidden_io
            .filter(|_| self.kernels.fast.host_lean && stage <= HIDDEN_IO_ROWS && !trace);
        let VkBackend {
            gpu,
            kernels,
            cost,
            model,
            regions,
            work,
            picture_rows,
            params,
            tokens_base,
            final_base,
            steps,
            moe,
            attn,
            pool,
            eb,
            opts,
            heads,
            mtp: mtp_state,
            mtp_params,
            tuning: self_tuning,
            ..
        } = self;
        let forms = self_tuning.forms_at(stage)?;
        let ctx = TrunkCtx {
            arena: &model.arena,
            cost,
            work: *work,
            params: params.buffer,
            state: pool.buffer,
            stage,
            strict: opts.strict,
            kernels: self_tuning.stage_kernels(stage)?,
            forms: &forms,
        };
        let desc = &model.desc;
        let d = desc.dim as u32;
        let streams = desc.streams as u32;
        let eps = desc.norm_eps;
        let w = regions.work;
        let mr = regions.moe();
        kernels.skip_update = kernels.fast.no_update && !trace;
        // Whether the experts of recurrent blocks start beside the projections of the mixer.
        let early = {
            let order = kernels.fast.decode_order;
            let from = kernels.fast.expert_early;
            from != 0
                && stage >= from
                && order.gdp
                && order.at(stage)
                && !trace
                && !opts.gpu_timestamps_fine
        };
        let mut counts = CountSources::new();
        let mut stages: Vec<Stage> = Vec::new();
        let mut attn_built = Vec::new();
        let mut captures: Vec<Capture> = Vec::new();
        let mut trace_words = 0u32;
        let work_buf = *work;
        let mut capture =
            |stages: &mut Vec<Stage>, name: String, base: u32, stride: u32, width: u32| {
                if trace {
                    captures.push(Capture {
                        name,
                        stride,
                        width,
                        at: trace_words,
                    });
                    // The destination is patched once the trace buffer exists.
                    stages.push(Stage::Copy {
                        src: work_buf,
                        src_offset: u64::from(base) * 4,
                        dst: TRACE_PLACEHOLDER,
                        dst_offset: u64::from(trace_words) * 4,
                        bytes: u64::from(stride * MAX_STAGE) * 4,
                    });
                    trace_words += stride * MAX_STAGE;
                }
            };
        let mut owned_tabs: Vec<BufferId> = Vec::new();
        let mut head_slot = (0usize, 0usize);
        let mut commits: Vec<(usize, BufferId)> = Vec::new();
        let mut mtp_section: Option<MtpSection> = None;
        let mut step_table: Vec<(String, usize)> = Vec::new();
        let mut marks: Vec<(usize, &'static str)> = vec![(0, "rest")];
        let result = (|| -> Result<()> {
            // Commits of the previous pass, before anything writes a
            // pending slot or reads a page.
            let stores: Vec<(&KvStore, String)> = attn
                .iter()
                .map(|a| (&a.store, format!("layers.{}", a.position)))
                .chain(mtp_state.as_ref().map(|m| (&m.store, "mtp".to_string())))
                .collect();
            for (store, name) in stores {
                let (base, tab) =
                    commit_stages(gpu, kernels, store, &name, &mut counts, &mut stages)?;
                owned_tabs.push(tab);
                commits.push((base, tab));
            }
            step_table.push(("commit".to_string(), count_dispatches(&stages)));
            let mut paired_read = false;
            let mut joined_tail = None;
            for (k, step) in steps.iter().enumerate() {
                let start = stages.len();
                let part = match step {
                    Step::Embed => "rest",
                    Step::Gdp(..) => "gdp",
                    Step::Attn(_) => "attention",
                    Step::Dense(..) => "dense_ffn",
                    Step::MoePre(_) | Step::MoePost(..) => "moe_other",
                    Step::Final => "rest",
                };
                marks.push((start, part));
                match step {
                    Step::Embed => {
                        let p = model.arena.plan().placement(model.embedding.placement)?;
                        let [seg] = p.segments.as_slice() else {
                            return Err(Error::Plan(
                                "the embedding table must lie in one arena buffer".into(),
                            ));
                        };
                        let key = TrunkKey::Embed {
                            d,
                            streams,
                            pictures: picture_rows.is_some(),
                        };
                        let pipe = pipeline(gpu, kernels, &key)?;
                        let mut pc = [0u32; PC_WORDS];
                        pc[1] = w.streams_base;
                        pc[2] = w.streams_stride;
                        pc[3] = *tokens_base;
                        pc[4] = (seg.offset / 4) as u32;
                        pc[5] = d / 2;
                        let buffers: [BufferId; BINDINGS - 1] = [
                            model.arena.buffer(seg.chunk),
                            *work,
                            *work,
                            params.buffer,
                            picture_rows.unwrap_or(params.buffer),
                        ];
                        stages.push(Stage::Work(Work {
                            label: "embedding".into(),
                            pipeline: pipe,
                            buffers,
                            pc,
                            x_groups: 1,
                            max_units: stage,
                            seconds_per_unit: 0.0,
                            weight_bytes_per_unit: 0,
                            barrier_before: true,
                            count_source: counts.live_rows(),
                        }));
                        capture(
                            &mut stages,
                            "embedding".into(),
                            w.streams_base,
                            w.streams_stride,
                            d,
                        );
                    }
                    Step::Gdp(m, p) => {
                        let s = if let Some(tail) = joined_tail.take() {
                            tail
                        } else {
                            let tile = (ctx.strict && !kernels.plain_trunk)
                                .then(|| {
                                    crate::variant3::mixer_input::pick(
                                        kernels.fast,
                                        stage,
                                        false,
                                        crate::trunk::quads(gpu, kernels, stage),
                                    )
                                })
                                .flatten()
                                .zip(crate::variant3::mixer_input::fits(m));
                            let tiled = match tile {
                                Some((t, bits)) => {
                                    let mut tmp = CountSources::new();
                                    let s = m.stages(gpu, kernels, &ctx, &w, pool, &mut tmp)?;
                                    crate::variant3::mixer_input::replace(
                                        gpu,
                                        kernels,
                                        &ctx,
                                        &mut counts,
                                        s,
                                        t,
                                        bits,
                                    )?
                                }
                                None => None,
                            };
                            let mut s = match tiled {
                                Some(s) => s,
                                None => m.stages(gpu, kernels, &ctx, &w, pool, &mut counts)?,
                            };
                            if paired_read {
                                // The paired read of the block wrote `a` already.
                                s.remove(0);
                            }
                            s
                        };
                        paired_read = false;
                        stages.extend(s);
                        capture(
                            &mut stages,
                            format!("read.{p}"),
                            w.read_base,
                            w.read_stride,
                            d,
                        );
                        capture(
                            &mut stages,
                            format!("update.{p}"),
                            w.update_base,
                            w.update_stride,
                            d,
                        );
                        capture(
                            &mut stages,
                            format!("streams.{p}"),
                            w.streams_base,
                            w.streams_stride,
                            streams * d,
                        );
                    }
                    Step::Attn(i) => {
                        let a = &attn[*i];
                        let read = read_stage(
                            gpu,
                            kernels,
                            &ctx,
                            &ReadSpec {
                                d,
                                streams,
                                eps,
                                streams_base: w.streams_base,
                                streams_stride: w.streams_stride,
                                out_base: w.read_base,
                                out_stride: w.read_stride,
                                params_base: a.read_base,
                            },
                            &mut counts,
                            &format!("layers.{} read", a.position),
                        )?;
                        if !paired_read {
                            stages.push(read);
                        }
                        paired_read = false;
                        let tab =
                            gpu.create_io_buffer(u64::from(a.op.table_words(&a.store)) * 4)?;
                        owned_tabs.push(tab);
                        let (mut local, src) =
                            a.op.build_stages(gpu, kernels, &model.arena, &a.store, stage, tab)?;
                        let base = counts.reserve(src.sources);
                        for s in &mut local {
                            if let Stage::Work(wk) | Stage::Indirect { work: wk, .. } = s {
                                wk.count_source += base;
                                // Bytes are counted by the owner of the pass.
                                wk.weight_bytes_per_unit = 0;
                            }
                        }
                        stages.extend(local);
                        let (act, mx) = a.op.mixed();
                        stages.extend(prod_stages_from(
                            gpu,
                            kernels,
                            &ctx,
                            &ProdSpec {
                                label: format!("layers.{} wo", a.position),
                                matrix: a.wo,
                                x_base: mx,
                                x_stride: a.wo.cols,
                                y_base: w.update_base,
                                y_stride: w.update_stride,
                                epilogue: Epilogue::Write {
                                    streams,
                                    d,
                                    store_update: !kernels.skip_update,
                                },
                                epi_pc: [a.write_base, w.streams_base, w.streams_stride],
                                epi_pc2: [0; 2],
                            },
                            act,
                            &mut counts,
                        )?);
                        attn_built.push((src, base, tab));
                        let p = a.position;
                        capture(
                            &mut stages,
                            format!("read.{p}"),
                            w.read_base,
                            w.read_stride,
                            d,
                        );
                        capture(
                            &mut stages,
                            format!("update.{p}"),
                            w.update_base,
                            w.update_stride,
                            d,
                        );
                        capture(
                            &mut stages,
                            format!("streams.{p}"),
                            w.streams_base,
                            w.streams_stride,
                            streams * d,
                        );
                    }
                    Step::Dense(f, q) => {
                        stages.extend(f.stages(gpu, kernels, &ctx, &w, &mut counts)?);
                        capture(
                            &mut stages,
                            format!("read.{q}"),
                            w.read_base,
                            w.read_stride,
                            d,
                        );
                        capture(
                            &mut stages,
                            format!("update.{q}"),
                            w.update_base,
                            w.update_stride,
                            d,
                        );
                        capture(
                            &mut stages,
                            format!("streams.{q}"),
                            w.streams_base,
                            w.streams_stride,
                            streams * d,
                        );
                    }
                    Step::MoePre(i) => {
                        let eb = eb
                            .as_ref()
                            .ok_or_else(|| Error::Plan("expert buffers missing".into()))?;
                        let m = &moe[*i];
                        // The mixer read and the shortcut read of the block
                        // in one dispatch.
                        let mixer_read = match steps.get(k + 1) {
                            Some(Step::Gdp(g, _)) => Some(g.read_params()),
                            Some(Step::Attn(j)) => Some(attn[*j].read_base),
                            _ => None,
                        };
                        if let Some(mixer_params) = mixer_read {
                            let pipe = pipeline(
                                gpu,
                                kernels,
                                &TrunkKey::ReadPair {
                                    d,
                                    streams,
                                    eps_bits: eps.to_bits(),
                                },
                            )?;
                            let mut pc = [0u32; PC_WORDS];
                            pc[1] = w.streams_base;
                            pc[2] = w.streams_stride;
                            pc[3] = w.read_base;
                            pc[4] = w.read_stride;
                            pc[5] = mixer_params;
                            pc[6] = mr.z.0;
                            pc[7] = mr.z.1;
                            pc[8] = m.shortcut_params();
                            stages.push(Stage::Work(Work {
                                label: format!("{} paired read", m.name),
                                pipeline: pipe,
                                buffers: [
                                    params.buffer,
                                    *work,
                                    *work,
                                    params.buffer,
                                    params.buffer,
                                ],
                                pc,
                                x_groups: 1,
                                max_units: stage,
                                seconds_per_unit: 0.0,
                                weight_bytes_per_unit: 0,
                                barrier_before: true,
                                count_source: counts.live_rows(),
                            }));
                            paired_read = true;
                        }
                        // With the experts beside the projections, gate and down come first.
                        if kernels.fast.gdp_joined
                            && !early
                            && ctx.strict
                            && !kernels.plain_trunk
                            && (stage <= 4 || kernels.fast.gdp_joined_wide)
                            && stage > 1
                            && let Some(Step::Gdp(g, _)) = steps.get(k + 1)
                            && let Some(bits) = crate::variant3::joined_input::supports(g, m)
                        {
                            let mut tmp = CountSources::new();
                            let pre = m.pre_stages(gpu, kernels, &ctx, &mr, eb, &mut tmp, false)?;
                            let mix = g.stages(gpu, kernels, &ctx, &w, pool, &mut tmp)?;
                            if let Some(mut joined) = crate::variant3::joined_input::join(
                                gpu,
                                kernels,
                                &ctx,
                                &mut counts,
                                &pre,
                                &mix,
                                bits,
                                crate::variant3::mixer_input::pick(
                                    kernels.fast,
                                    stage,
                                    true,
                                    crate::trunk::quads(gpu, kernels, stage),
                                ),
                            )? {
                                joined_tail = Some(joined.split_off(2));
                                stages.extend(joined);
                            }
                        }
                        if joined_tail.is_none() {
                            stages.extend(m.pre_stages(
                                gpu,
                                kernels,
                                &ctx,
                                &mr,
                                eb,
                                &mut counts,
                                mixer_read.is_none(),
                            )?);
                        }
                        let name = m.name.trim_start_matches("layers.").to_string();
                        capture(
                            &mut stages,
                            format!("shortcut_read.{name}"),
                            mr.z.0,
                            mr.z.1,
                            d,
                        );
                    }
                    Step::MoePost(i, q) => {
                        let eb = eb
                            .as_ref()
                            .ok_or_else(|| Error::Plan("expert buffers missing".into()))?;
                        // Where the blocks run in two chains.
                        let order = kernels.fast.decode_order;
                        let up_first = kernels.fast.up_first
                            && order.gdp
                            && order.attn
                            && order.at(stage)
                            && !trace
                            && !opts.gpu_timestamps_fine
                            && kernels.skip_update;
                        kernels.up_first_blocks += u32::from(up_first);
                        stages.extend(moe[*i].post_stages(
                            gpu,
                            kernels,
                            &ctx,
                            &mr,
                            eb,
                            &mut counts,
                            up_first,
                        )?);
                        capture(
                            &mut stages,
                            format!("read.{q}"),
                            w.read_base,
                            w.read_stride,
                            d,
                        );
                        capture(
                            &mut stages,
                            format!("routed_latent_normed.{q}"),
                            mr.latent_normed.0,
                            mr.latent_normed.1,
                            model.moe.latent,
                        );
                        // The expert block's input and its weighted sum
                        // before the norm (twin checks of the kernels).
                        capture(
                            &mut stages,
                            format!("experts_in.{q}"),
                            mr.rl.0 + model.moe.experts,
                            mr.rl.1,
                            model.moe.latent,
                        );
                        capture(
                            &mut stages,
                            format!("experts_out.{q}"),
                            mr.latent,
                            model.moe.latent,
                            model.moe.latent,
                        );
                        capture(
                            &mut stages,
                            format!("update.{q}"),
                            w.update_base,
                            w.update_stride,
                            d,
                        );
                        capture(
                            &mut stages,
                            format!("streams.{q}"),
                            w.streams_base,
                            w.streams_stride,
                            streams * d,
                        );
                    }
                    Step::Final => {
                        stages.push(read_stage(
                            gpu,
                            kernels,
                            &ctx,
                            &ReadSpec {
                                d,
                                streams,
                                eps,
                                streams_base: w.streams_base,
                                streams_stride: w.streams_stride,
                                out_base: regions.hidden,
                                out_stride: d,
                                params_base: *final_base,
                            },
                            &mut counts,
                            "final read",
                        )?);
                        // The head: logits of every row, then the draw; the
                        // owner of a pass turns either part off.
                        let head = heads
                            .get(&stage)
                            .ok_or_else(|| Error::Plan("head".into()))?;
                        let (mut hs, n) = head.pass_stages();
                        let base = counts.reserve(n);
                        head_slot = (base, n);
                        for s in &mut hs {
                            if let Stage::Work(wk) = s {
                                wk.count_source += base;
                                wk.weight_bytes_per_unit = 0;
                            }
                        }
                        stages.extend(hs);
                        // The MTP block on the context rows.
                        if let (Some(m), Some(eb)) = (mtp_state.as_ref(), eb.as_ref()) {
                            let first = counts.len();
                            let rows_source = counts.reserve(1);
                            let (wk, hin) = m.op.hidden_input();
                            let pipe = pipeline(gpu, kernels, &TrunkKey::RowGather { d })?;
                            let mut pc = [0u32; PC_WORDS];
                            pc[1] = regions.hidden;
                            pc[2] = hin;
                            pc[3] = mtp_params.2;
                            stages.push(Stage::Work(Work {
                                label: "mtp hidden gather".into(),
                                pipeline: pipe,
                                buffers: [*work, *work, wk, params.buffer, params.buffer],
                                pc,
                                x_groups: 1,
                                max_units: MAX_STAGE,
                                seconds_per_unit: 0.0,
                                weight_bytes_per_unit: 0,
                                barrier_before: true,
                                count_source: rows_source,
                            }));
                            let tab = gpu.create_io_buffer(
                                u64::from(m.op.attention().table_words(&m.store)) * 4,
                            )?;
                            owned_tabs.push(tab);
                            let whole = trace || opts.mtp_context_output;
                            let (ms, src, attn_base) = if kernels.fast.context_rows && !whole {
                                m.op.context_stages(
                                    gpu,
                                    kernels,
                                    &model.arena,
                                    &m.store,
                                    tab,
                                    rows_source,
                                    stage,
                                    &mut counts,
                                )?
                            } else {
                                let (mut ms, src, base) = m.op.pass_stages(
                                    gpu,
                                    kernels,
                                    &model.arena,
                                    &m.store,
                                    HiddenSource::Input,
                                    tab,
                                    eb,
                                    eb.layers() - 1,
                                    (params.buffer, mtp_params.0, mtp_params.1),
                                    rows_source,
                                    &mut counts,
                                )?;
                                if !whole {
                                    crate::mtp::MtpOp::keep_keys(&mut ms)?;
                                }
                                (ms, src, base)
                            };
                            let used: std::collections::HashSet<usize> = ms
                                .iter()
                                .filter_map(|st| match st {
                                    Stage::Work(w) => Some(w.count_source),
                                    _ => None,
                                })
                                .chain(std::iter::once(rows_source))
                                .collect();
                            let idle = (first..counts.len())
                                .filter(|c| !used.contains(c))
                                .collect();
                            stages.extend(ms);
                            mtp_section = Some(MtpSection {
                                src,
                                attn_base,
                                tab,
                                rows_source,
                                sources: first..counts.len(),
                                idle,
                            });
                        }
                    }
                }
                let label = match step {
                    Step::Embed => "embedding".to_string(),
                    Step::Gdp(_, p) => format!("gdp {p}"),
                    Step::Attn(i) => format!("attention {}", attn[*i].position),
                    Step::Dense(_, q) => format!("dense ffn {q}"),
                    Step::MoePre(i) => format!("{} before the mixer", moe[*i].name),
                    Step::MoePost(_, q) => format!("moe {q}"),
                    Step::Final => "final read, head, mtp".to_string(),
                };
                step_table.push((label, count_dispatches(&stages[start..])));
                // Finer parts: the expert kernels inside a MoE sublayer (mask
                // clear to mix), the head and the MTP block in the last step.
                let label_of = |s: &Stage| match s {
                    Stage::Work(w) | Stage::Indirect { work: w, .. } => w.label.clone(),
                    _ => String::new(),
                };
                if matches!(step, Step::MoePost(..)) {
                    let up = (start..stages.len())
                        .find(|i| label_of(&stages[*i]).ends_with(" experts up"));
                    let mix = (start..stages.len())
                        .rev()
                        .find(|i| label_of(&stages[*i]).contains(" experts mix"));
                    if let (Some(u), Some(x)) = (up, mix) {
                        let u = if u > start && matches!(stages[u - 1], Stage::Fill { .. }) {
                            u - 1
                        } else {
                            u
                        };
                        marks.push((u, "experts"));
                        marks.push((x + 1, "moe_other"));
                    }
                }
                if matches!(step, Step::Final) {
                    if let Some(h) =
                        (start..stages.len()).find(|i| label_of(&stages[*i]).starts_with("head"))
                    {
                        marks.push((h, "head"));
                    }
                    if let Some(m) =
                        (start..stages.len()).find(|i| label_of(&stages[*i]) == "mtp hidden gather")
                    {
                        marks.push((m, "mtp"));
                    }
                }
                if opts.gpu_timestamps_fine {
                    // The MTP block at the end of the last step keeps its
                    // one part.
                    let end = (start..stages.len())
                        .find(|i| label_of(&stages[*i]) == "mtp hidden gather")
                        .unwrap_or(stages.len());
                    let mut last = "";
                    let print = std::env::var_os("MOE_VK_STAGE_LABELS").is_some();
                    for (i, st) in stages.iter().enumerate().take(end).skip(start) {
                        let label = label_of(st);
                        if print && !label.is_empty() {
                            eprintln!("stage label [{part}] {label}");
                        }
                        if let Some(name) = fine_part(part, &label)
                            && name != last
                        {
                            marks.push((i, name));
                            last = name;
                        }
                    }
                }
            }
            Ok(())
        })();
        if let Err(e) = result {
            for t in owned_tabs {
                gpu.destroy_buffer(t);
            }
            return Err(e);
        }
        // One owner per block: the two chains take every block they know; the router
        // rule sees only the blocks left over, because a block of the chains has no
        // barrier behind its router any more.
        let order = crate::decode_order::DecodeOrder {
            early,
            ..kernels.fast.decode_order
        };
        let mut done = (0, 0, 0);
        if order.at(stage) && !trace && !opts.gpu_timestamps_fine {
            done = crate::decode_order::apply(order, &mut stages, &mut marks);
        }
        let early_blocks = crate::decode_order::early_blocks(&stages);
        kernels.early_blocks += early_blocks;
        let mut routers = 0;
        if kernels.fast.router_free
            && let Some(eb) = eb
        {
            routers = crate::router_free::release(&mut stages, eb.tables);
        }
        if order.any() || kernels.fast.router_free {
            eprintln!(
                "pass-order R{stage} chains={}+{} head={} routers={routers}{}",
                done.0,
                done.1,
                done.2,
                if early {
                    format!(" early={early_blocks}")
                } else {
                    String::new()
                }
            );
        }
        // Behind everything else, inside the last fence; the copy brings its barrier.
        if let Some(dst) = hidden_io {
            stages.push(Stage::Copy {
                src: *work,
                src_offset: u64::from(regions.hidden) * 4,
                dst,
                dst_offset: 0,
                bytes: u64::from(stage) * model.desc.dim as u64 * 4,
            });
        }
        let trace_buf = if trace && trace_words > 0 {
            Some(gpu.create_buffer(u64::from(trace_words) * 4)?)
        } else {
            None
        };
        if let Some(tb) = trace_buf {
            for s in &mut stages {
                if let Stage::Copy { dst, .. } = s
                    && *dst == TRACE_PLACEHOLDER
                {
                    *dst = tb;
                }
            }
        }
        let timestamps = if opts.gpu_timestamps {
            // One timestamp at every mark and one at the end; the interval
            // after a mark belongs to its part.
            marks.sort_by_key(|m| m.0);
            marks.dedup_by(|b, a| {
                if a.0 == b.0 {
                    a.1 = b.1;
                    true
                } else {
                    false
                }
            });
            // One block of queries per row stage (1, 2, 4, 8, 3), the draft
            // step after them.
            let block = match stage {
                3 => 4,
                s => s.trailing_zeros(),
            };
            let base = block * TS_PER_PROGRAM;
            if marks.len() as u32 + 1 > TS_PER_PROGRAM {
                return Err(Error::Plan("too many timestamps for one program".into()));
            }
            gpu.enable_timestamps(6 * TS_PER_PROGRAM)?;
            let n = marks.len() as u32;
            stages.push(Stage::Timestamp { query: base + n });
            for (i, (at, _)) in marks.iter().enumerate().rev() {
                stages.insert(
                    *at,
                    Stage::Timestamp {
                        query: base + i as u32,
                    },
                );
            }
            Some((base, marks.iter().map(|m| m.1).collect::<Vec<_>>()))
        } else {
            None
        };
        let proof = self.decode_pack.lookup(self_tuning, stage, trace);
        let idle = mtp_section.as_ref().map_or(&[][..], |s| &s.idle);
        let program = match counts
            .check(&stages, stage, idle)
            .and_then(|()| Program::build_decode(gpu, &stages, cost.seconds_per_dispatch, proof))
        {
            Ok(p) => p,
            Err(e) => {
                for t in owned_tabs {
                    gpu.destroy_buffer(t);
                }
                if let Some(t) = trace_buf {
                    gpu.destroy_buffer(t);
                }
                return Err(e);
            }
        };
        Ok(PassProgram {
            program,
            counts,
            head_base: head_slot.0,
            head_sources: head_slot.1,
            attn: attn_built,
            commits,
            mtp: mtp_section,
            steps: step_table,
            store_buffers,
            captures,
            trace: trace_buf,
            timestamps,
        })
    }

    /// Whether passes without logits draw from the screened head where it serves the draw.
    pub fn has_head_screen(&self) -> bool {
        self.screen.is_some()
    }

    /// Whether the screened head draws with `top_k` and `top_p` too.
    pub fn ranks(&self) -> bool {
        self.screen.is_some() && self.kernels.fast.head_rank
    }

    fn ensure_head(&mut self, stage: u32) -> Result<()> {
        if !self.heads.contains_key(&stage) {
            let rank = self.ranks();
            let h = Head::new(
                &mut self.gpu,
                &mut self.kernels,
                &self.model.arena,
                HeadSpec {
                    exact: self.model.output,
                    lowres: None,
                    eps: Vec::new(),
                    stage,
                    cap: if self.screen.is_some() { 4096 } else { 2048 },
                    strict: self.opts.strict,
                    x: self.work,
                    x_base: self.regions.hidden,
                    screen: self.screen,
                    rank,
                },
                &self.cost,
            )?;
            self.heads.insert(stage, h);
        }
        Ok(())
    }

    /// Runs one sub-pass of at most eight rows.
    fn run_subpass(
        &mut self,
        rows: &[SubRow],
        logits: bool,
        draws: Option<&[SampleSpec]>,
        mtp_rows: Option<&MtpRows>,
        counters: &mut PassCounters,
    ) -> Result<SubOut> {
        let live = rows.len() as u32;
        let stage = stage_for(live)?;
        let trace = self.trace.is_some();
        self.ensure_program(stage, trace)?;
        self.forget_behind();
        let context = mtp_rows.is_some_and(|m| m.rows.len() == rows.len());
        let ready = if context && self.outlook.whole && !logits {
            let ready = self.prepare_behind(rows, draws)?;
            // It may have made room for a longer context.
            self.ensure_program(stage, trace)?;
            ready
        } else {
            None
        };
        let d = self.model.desc.dim;
        // Tokens and the GDP row table.
        let mut tokens: Vec<u32> = rows.iter().map(|r| r.token).collect();
        if let (Some(buffer), Some(held)) = (self.picture_rows, &self.model.pictures) {
            tokens = held.upload(&mut self.gpu, buffer, &tokens)?;
        }
        self.gpu
            .write_u32(self.params.buffer, u64::from(self.tokens_base), &tokens)?;
        let mut table = Vec::with_capacity(rows.len() * RT_WORDS as usize);
        for r in rows {
            table.extend_from_slice(&[
                r.parent.unwrap_or(RT_NONE),
                self.pool.slot_base(r.read_slot),
                self.pool.slot_base(r.write_slot),
                0,
            ]);
        }
        self.gpu
            .write_u32(self.params.buffer, u64::from(ROW_TABLE_BASE), &table)?;
        let store_rows: Vec<StoreRow> = rows
            .iter()
            .map(|r| StoreRow {
                conversation: r.conversation,
                parent: r.parent,
            })
            .collect();
        let prog = self
            .programs
            .get(&(stage, trace))
            .ok_or_else(|| Error::Plan("pass program".into()))?;
        let mut counts = prog.counts.resolve(live);
        for (a, (base, tab)) in self.attn.iter().zip(&prog.commits) {
            commit_counts(
                &mut self.gpu,
                &a.store,
                &a.deferred,
                *base,
                *tab,
                &mut counts,
            )?;
        }
        if let (Some(m), Some((base, tab))) = (&self.mtp, prog.commits.get(self.attn.len())) {
            commit_counts(
                &mut self.gpu,
                &m.store,
                &m.deferred,
                *base,
                *tab,
                &mut counts,
            )?;
        }
        // The MTP block: its rows, or nothing.
        if let Some(sec) = &prog.mtp {
            match (mtp_rows, &mut self.mtp) {
                (Some(mr), Some(m)) if !mr.rows.is_empty() => {
                    let k = mr.rows.len();
                    self.gpu.write_u32(m.op.token_buffer(), 0, &mr.tokens)?;
                    let (wk, hin) = m.op.hidden_input();
                    for (row, h) in &mr.preload {
                        self.gpu
                            .write_f32(wk, u64::from(hin) + (*row * h.len()) as u64, h)?;
                    }
                    self.gpu.write_u32(
                        self.params.buffer,
                        u64::from(self.mtp_params.2),
                        &mr.gather,
                    )?;
                    if self.joint.is_none() {
                        // Else the chain before it has one row, and the link writes the two.
                        self.gpu.write_u32(
                            self.params.buffer,
                            u64::from(self.mtp_params.1),
                            &[k as u32],
                        )?;
                    }
                    counts[sec.rows_source] = k as u32;
                    let prep = m.op.attention().prepare(
                        &mut self.gpu,
                        &mut m.store,
                        &mr.rows,
                        &sec.src,
                        sec.tab,
                    )?;
                    counts[sec.attn_base..sec.attn_base + sec.src.sources]
                        .copy_from_slice(&prep.counts);
                    for &c in &sec.idle {
                        counts[c] = 0;
                    }
                    counters.mtp_bytes += self.mtp_bytes;
                }
                _ => {
                    for c in &mut counts[sec.sources.clone()] {
                        *c = 0;
                    }
                }
            }
        }
        let mut selecting = false;
        let mut coarse_keys = Vec::new();
        for (a, (src, base, tab)) in self.attn.iter_mut().zip(&prog.attn) {
            let prep =
                a.op.prepare(&mut self.gpu, &mut a.store, &store_rows, src, *tab)?;
            counts[*base..*base + src.sources].copy_from_slice(&prep.counts);
            selecting |= prep.selecting > 0;
            coarse_keys.push(prep.coarse_keys);
            counters.indexer_bytes_expected += prep.indexer_bytes_expected;
            if prep.selecting > 0 {
                let q = &a.idx_q;
                counters.trunk_bytes +=
                    u64::from(q.rows) * u64::from(q.format.row_words(q.cols)) * 4;
            }
        }
        let joined = self.joint.is_some();
        let head = self
            .heads
            .get(&stage)
            .ok_or_else(|| Error::Plan("head".into()))?;
        let hc = head.pass_counts(&mut self.gpu, live, logits, draws)?;
        counts[prog.head_base..prog.head_base + prog.head_sources].copy_from_slice(&hc);
        if logits || draws.is_some() {
            counters.head_bytes += match draws {
                Some(d) if !logits && head.screens(d) => head.screen_bytes(),
                _ => head.matrix_bytes(),
            };
        }
        let mut mtp = self.mtp.as_mut().map(|m| (&m.op, &mut m.store, &m.chains));
        let chain = mtp.as_ref().and_then(|(_, _, chains)| chains.get(&1));
        let behind = ready
            .as_ref()
            .and_then(|r| mtp.as_ref().and_then(|(_, _, chains)| chains.get(&r.depth)));
        // The steps that may come behind this pass, while the device computes it.
        let depth = if joined { 1 } else { self.outlook.depth };
        let drafted = joined || self.outlook.drafted;
        let steps: Vec<&AttnSources> = mtp
            .as_ref()
            .and_then(|(_, _, chains)| chains.get(&depth))
            .filter(|_| drafted && ready.is_none())
            .map_or_else(Vec::new, |c| c.sources().collect());
        let then = match (drafted, self.join) {
            // The draft is computed already.
            _ if ready.is_some() => vec![depth as u32 + 1],
            (true, false) => vec![],
            (true, true) => vec![2],
            (false, _) if live == 1 => vec![1],
            (false, _) => vec![live, 1],
        };
        let mut look = (self.kernels.fast.tables_ahead && !trace)
            .then(|| early::one_chain(rows))
            .flatten();
        let mut ahead = early::Ahead {
            attn: &mut self.attn,
            mtp: mtp.as_mut().map(|(op, store, _)| (*op, &mut **store)),
            programs: &self.programs,
        };
        let mut meanwhile = || {
            if let Some((conversation, rows)) = look.take() {
                ahead.behind_pass(conversation, rows, &steps, &then);
            }
        };
        let stats = match (self.joint.take(), chain) {
            (Some(first), Some(chain)) => chain.run_before(
                &mut self.gpu,
                &first,
                (&prog.program, &counts, live),
                &mut meanwhile,
            ),
            _ if ready.is_some() => {
                let r = ready.as_ref().ok_or_else(|| Error::Plan("draft".into()))?;
                let behind = behind.ok_or_else(|| Error::Plan("missing draft".into()))?;
                Program::run_joined(
                    &mut self.gpu,
                    (&prog.program, &counts, live),
                    self.behind.recorded(r),
                    (behind.program(), r.counts(), 1),
                    &mut meanwhile,
                )
            }
            _ => prog.program.run_meanwhile(
                &mut self.gpu,
                &counts,
                live,
                self.opts.mode,
                &mut meanwhile,
            ),
        };
        // Also if the pass failed: its own rows may be in the slots of the copies by now.
        let waiting = self.mtp.as_mut().map(|m| &mut m.deferred);
        settle_copies(
            &self.gpu,
            stats.is_ok(),
            &mut self.attn,
            waiting,
            &mut self.damaged,
        );
        let stats = stats?;
        if stage == 2 {
            match stats.seconds.as_slice() {
                _ if ready.is_some() => {}
                [one] if !joined => self.pair_alone_s = Some(*one),
                // Slower than the two by themselves were: apart again.
                [one] if !self.join_untimed && decode_one::retires(*one) => self.join = false,
                [_] => {}
                _ => self.pair_alone_s = None,
            }
        }
        let retire = prog.program.measured_decode()
            && !crate::audit::in_bundled_warmup()
            && stats.seconds.iter().any(|&s| decode_one::retires(s));
        if let Some((base, parts)) = prog.timestamps.clone() {
            let ticks = self.gpu.read_timestamps(base, parts.len() as u32 + 1)?;
            let ns = self.gpu.timestamp_period_ns();
            for (i, part) in parts.iter().enumerate() {
                let s = ticks[i + 1].saturating_sub(ticks[i]) as f64 * ns * 1e-9;
                *counters
                    .gpu_seconds
                    .entry((*part).to_string())
                    .or_insert(0.0) += s;
                *counters
                    .gpu_seconds
                    .entry(format!("rows{stage}/{part}"))
                    .or_insert(0.0) += s;
                self.add_gpu_time(part, Some(stage), s);
            }
            *self
                .gpu_totals
                .entry(format!("passes/rows{stage}"))
                .or_insert(0.0) += 1.0;
            self.write_gpu_totals();
        }
        for (a, keys) in self.attn.iter_mut().zip(coarse_keys) {
            let sieved = a.op.sieved(&self.gpu, &mut a.store, keys)?;
            counters.indexer_bytes += sieved;
            counters.indexer_bytes_expected += sieved;
        }
        counters.add(&stats);
        counters.subpasses += 1;
        counters.trunk_bytes += self.trunk_bytes;
        counters.param_bytes += self.param_bytes;
        let _ = selecting;
        // Results the interface asks for: the hidden states.
        let mut hidden = Vec::with_capacity(rows.len());
        let lean = self.kernels.fast.host_lean;
        let (from, base) = match self.hidden_io {
            Some(io) if lean && stage <= HIDDEN_IO_ROWS && !trace => (io, 0),
            _ => (self.work, u64::from(self.regions.hidden)),
        };
        for r in 0..rows.len() {
            hidden.push(self.gpu.read_f32(from, base + (r * d) as u64, d)?);
        }
        counters.host_read_bytes += (rows.len() * d * 4) as u64;
        // Counters (and traces) from what the kernels left on the device.
        let tracing = self.trace.is_some();
        if let Some(eb) = &self.eb
            && ((self.opts.device_counters && !lean) || tracing)
        {
            for m in &self.moe {
                let rb = m.readback(&self.gpu, eb, live, tracing)?;
                counters.host_read_bytes += 4 * (1 + 2 * u64::from(rb.items));
                counters.expert_items += u64::from(rb.items);
                counters.expert_columns += rb.columns_read;
                counters.expert_bytes += m.expert_bytes(rb.items, rb.columns_read, rb.blocks_read);
                if let Some(t) = &mut self.trace {
                    let q = m.name.trim_start_matches("layers.");
                    t.floats
                        .entry(format!("router_keys.{q}"))
                        .or_default()
                        .extend_from_slice(&rb.keys);
                    t.ints
                        .entry(format!("router_topk.{q}"))
                        .or_default()
                        .extend(rb.chosen.iter().map(|e| *e as i32));
                }
            }
        }
        for a in self
            .attn
            .iter()
            .filter(|_| self.opts.device_counters && !lean)
        {
            let keys = a.op.keys_scored(&self.gpu)?;
            counters.host_read_bytes += 4;
            counters.indexer_bytes += keys * u64::from(a.store.shape().idx_row_words()) * 4;
        }
        if let Some(t) = &mut self.trace {
            let prog = &self.programs[&(stage, trace)];
            if let Some(tb) = prog.trace {
                for c in &prog.captures {
                    for r in 0..rows.len() as u32 {
                        let v = self.gpu.read_f32(
                            tb,
                            u64::from(c.at + r * c.stride),
                            c.width as usize,
                        )?;
                        t.floats.entry(c.name.clone()).or_default().extend(v);
                    }
                }
            }
            // Indexer selection of the rows that selected.
            let topk = self.model.desc.attn.topk as u32;
            for a in &self.attn {
                let p = a.position;
                for (r, rl) in a.store.pass().rows.iter().enumerate() {
                    let n = rl.context();
                    if n <= topk {
                        continue;
                    }
                    let sel = a.op.read_selection(&self.gpu, r as u32, n)?;
                    let mut keep = vec![false; n as usize];
                    for s in &sel {
                        keep[*s as usize] = true;
                    }
                    let excluded: Vec<i32> = (0..n as i32).filter(|i| !keep[*i as usize]).collect();
                    t.ints
                        .entry(format!("indexer_excluded_counts.{p}"))
                        .or_default()
                        .push(excluded.len() as i32);
                    t.ints
                        .entry(format!("indexer_excluded.{p}"))
                        .or_default()
                        .extend(excluded);
                    let scores = a.op.read_scores(&self.gpu, r as u32, n)?;
                    t.floats
                        .entry(format!("indexer_scores_all.{p}"))
                        .or_default()
                        .extend_from_slice(&scores);
                    t.floats.insert(format!("indexer_scores_last.{p}"), scores);
                }
            }
        }
        // MTP outputs (returned when the block computed them) and traces.
        let mut mtp_hidden = Vec::new();
        if let (Some(mr), Some(m)) = (mtp_rows, &self.mtp)
            && !mr.rows.is_empty()
            && (trace || self.opts.mtp_context_output)
        {
            for k in 0..mr.rows.len() as u32 {
                mtp_hidden.push(m.op.read(&self.gpu, MtpRegion::HiddenOut, k)?);
                counters.host_read_bytes += (d * 4) as u64;
                if let Some(t) = &mut self.trace {
                    for (name, region) in [
                        ("mtp.x0", MtpRegion::X0),
                        ("mtp.after_attention", MtpRegion::AfterAttention),
                    ] {
                        let v = m.op.read(&self.gpu, region, k)?;
                        t.floats.entry(name.into()).or_default().extend(v);
                    }
                    let y = m.op.read(&self.gpu, MtpRegion::Routed, k)?;
                    let g = m.op.read(&self.gpu, MtpRegion::Shared, k)?;
                    t.floats
                        .entry("mtp.ffn_out".into())
                        .or_default()
                        .extend(y.iter().zip(&g).map(|(a, b)| a + b));
                }
            }
            if let (Some(t), Some(eb)) = (&mut self.trace, &self.eb) {
                let s = &self.model.moe;
                let tables = s.tables();
                let tb = u64::from(eb.table_base(eb.layers() - 1));
                let k = mr.rows.len();
                let keys = self.gpu.read_f32(
                    eb.tables,
                    tb + u64::from(tables.keys()),
                    k * s.experts as usize,
                )?;
                let chosen = self.gpu.read_u32(
                    eb.tables,
                    tb + u64::from(tables.chosen()),
                    k * s.top_k as usize,
                )?;
                t.floats
                    .entry("mtp.router_keys".into())
                    .or_default()
                    .extend(keys);
                t.ints
                    .entry("mtp.router_topk".into())
                    .or_default()
                    .extend(chosen.iter().map(|e| *e as i32));
            }
        }
        if retire {
            self.decode_pack.revoke(&self.tuning, stage);
            self.drop_decode(stage);
        }
        self.handed(stage, rows.len(), ready.is_some(), joined)?;
        if !joined {
            self.pass_took(rows.len(), &stats.seconds, ready.as_ref());
        }
        if let Some(ready) = ready {
            self.keep_behind(ready, rows, &hidden)?;
        }
        Ok(SubOut {
            hidden,
            stage,
            mtp_hidden,
        })
    }

    /// Runs the commit copies that wait for the next pass now (one
    /// submission), for operations that read or change the stores outside a
    /// pass.
    fn flush_commits(&mut self) -> Result<()> {
        let mut cmds = Vec::new();
        for a in &self.attn {
            cmds.extend(a.store.copy_commands(&a.deferred));
        }
        if let Some(m) = &self.mtp {
            cmds.extend(m.store.copy_commands(&m.deferred));
        }
        if cmds.is_empty() {
            return Ok(());
        }
        let ran = self.gpu.run_once(&[cmds]);
        let waiting = self.mtp.as_mut().map(|m| &mut m.deferred);
        settle_copies(
            &self.gpu,
            ran.is_ok(),
            &mut self.attn,
            waiting,
            &mut self.damaged,
        );
        ran.map(|_| ())
    }

    /// Discards the rows of the last call: provisional store rows are taken
    /// back, private GDP slots return to the pool.
    fn discard(&mut self) -> Result<()> {
        if let Some(a) = self.ahead.take() {
            // Nobody asked for it.
            self.joined_missed += 1;
            self.pending = Some(a.pending);
        }
        self.reclaim();
        let waiting = self.attn.iter().any(|a| !a.deferred.is_empty())
            || self.mtp.as_ref().is_some_and(|m| !m.deferred.is_empty());
        if waiting && self.pending.is_some() {
            self.flush_commits()?;
        }
        let Some(p) = self.pending.take() else {
            return Ok(());
        };
        self.forget_behind();
        for (conv, (len, mtp_len)) in &p.provisional {
            for a in &mut self.attn {
                a.store.truncate(*conv, *len)?;
            }
            if let Some(m) = &mut self.mtp {
                m.store.truncate(*conv, *mtp_len)?;
            }
        }
        for s in p.slots {
            if s != NO_SLOT {
                self.pool.release(s);
            }
        }
        Ok(())
    }

    fn conv(&self, c: ConversationId) -> Result<&Conv> {
        self.convs
            .get(&c)
            .ok_or_else(|| Error::Range(format!("no conversation {c}")))
    }

    /// The forward pass with optional drawing on the device: rows with a
    /// [`SampleSpec`] get their token drawn by the head on the device (only
    /// token and confidence come back; `None` when the head hands the row
    /// back to the host, see [`HeadChoice::fallback`]).
    pub fn forward_draw(
        &mut self,
        requests: &[RowRequest],
        options: &PassOptions,
        draws: &[Option<SampleSpec>],
    ) -> Result<(PassOutput, Vec<Option<HeadChoice>>)> {
        if draws.len() != requests.len() && !draws.is_empty() {
            return Err(Error::Range(
                "forward_draw: one draw entry per row (or none)".into(),
            ));
        }
        self.forward_impl(requests, options, draws)
    }

    fn forward_impl(
        &mut self,
        requests: &[RowRequest],
        options: &PassOptions,
        draws: &[Option<SampleSpec>],
    ) -> Result<(PassOutput, Vec<Option<HeadChoice>>)> {
        let started = Instant::now();
        let end = requests.iter().map(|r| r.row.position + 1).max();
        self.within_proof(end.unwrap_or(0))?;
        if let Some(pass) = self.take_ahead(requests, options, draws)? {
            return Ok(pass);
        }
        self.discard()?;
        let rows: Vec<Row> = requests.iter().map(|r| r.row).collect();
        validate_rows(&rows, |c| self.convs.get(&c).map(|s| s.tokens.len() as u64))
            .map_err(row_err)?;
        let n = rows.len();
        let desc = self.model.desc.clone();
        if n == 0 {
            self.pending = Some(Pending::default());
            return Ok((PassOutput::new(desc.dim, desc.vocab), Vec::new()));
        }
        if !requests.iter().all(|r| self.takes(r.token)) {
            return Err(Error::Range("token outside the vocabulary".into()));
        }
        for r in &rows {
            self.check_idle(r.conversation)?;
        }
        // Long chains of one conversation go through the prefill path, the
        // rest through the recorded programs of the write path.
        let chains = if self.prefill_blocked.is_some() {
            Vec::new()
        } else {
            self.prefill_chains(&rows, options)
        };
        if !chains.is_empty() {
            self.gpu.pace.leave();
        }
        let mut on_prefill = vec![false; n];
        for (_, idx) in &chains {
            for i in idx {
                on_prefill[*i] = true;
            }
        }
        let write_idx: Vec<usize> = (0..n).filter(|i| !on_prefill[*i]).collect();
        if write_idx.len() > self.opts.max_pass_rows as usize {
            return Err(Error::Range(format!(
                "a pass of {} rows exceeds the limit of {} rows; split it",
                write_idx.len(),
                self.opts.max_pass_rows
            )));
        }
        if self.memory.is_some() && !write_idx.is_empty() {
            let ids: Vec<u64> = write_idx.iter().map(|&i| rows[i].conversation).collect();
            self.set_write_reach(&ids, write_idx.len());
            if !self.have_pages(self.pages_for(write_idx.len() as u64))? && !self.in_place {
                return Err(Error::NoRoom("a pass needs a new page".into()));
            }
        }
        let stage_max = MAX_STAGE as usize;
        self.outlook.whole = write_idx.len() == n && n <= stage_max;
        if write_idx.len() > stage_max {
            // Every conversation must be one chain.
            let mut last: HashMap<ConversationId, usize> = HashMap::new();
            for &i in &write_idx {
                let r = &rows[i];
                let want = last.get(&r.conversation).map(|p| *p as u32);
                if r.parent != want {
                    return Err(Error::Range(format!(
                        "a pass of more than {stage_max} rows must hold one chain per conversation (row {i})"
                    )));
                }
                last.insert(r.conversation, i);
            }
        }
        if options.mtp_context {
            let Some(_) = &self.mtp else {
                return Err(Error::Range("the model has no MTP block".into()));
            };
            for r in &rows {
                let c = self.conv(r.conversation)?;
                if c.mtp_len != c.tokens.len().saturating_sub(1) {
                    return Err(Error::Range(
                        "the conversation was not computed with MTP context from its start".into(),
                    ));
                }
            }
        }
        // Slots: one per row of the write path, one per prefill chain (the
        // state after its last row).
        let mut slots = vec![NO_SLOT; n];
        let mut want_slot: Vec<usize> = write_idx.clone();
        for (_, idx) in &chains {
            want_slot.extend(idx.last());
            if self.keeps_states(idx.len()) {
                // States inside the chain, for a commit of its first rows.
                let step = block_head::STATE_STEP as usize;
                let inner = idx.iter().skip(step - 1).step_by(step);
                want_slot.extend(inner.filter(|i| Some(*i) != idx.last()));
            }
        }
        for &i in &want_slot {
            match self.take_state() {
                Ok(s) => slots[i] = s,
                Err(e) => {
                    for s in slots.into_iter().filter(|s| *s != NO_SLOT) {
                        self.pool.release(s);
                    }
                    return Err(e);
                }
            }
        }
        let mut pending = Pending {
            rows: rows.clone(),
            tokens: requests.iter().map(|r| r.token).collect(),
            slots: slots.clone(),
            hidden: vec![Vec::new(); n],
            has_mtp: vec![false; n],
            ..Pending::default()
        };
        let mut counters = PassCounters {
            rows: n as u32,
            ..PassCounters::default()
        };
        let mut logits_out: Vec<Option<Vec<f32>>> = vec![None; n];
        let mut mtp_out: Vec<Option<Vec<f32>>> = vec![None; n];
        let mut choices: Vec<Option<HeadChoice>> = vec![None; if draws.is_empty() { 0 } else { n }];
        let result = (|| -> Result<()> {
            for (conv, idx) in &chains {
                self.prefill_rows(
                    *conv,
                    idx,
                    requests,
                    options,
                    draws,
                    &mut pending,
                    &mut logits_out,
                    &mut choices,
                    &mut counters,
                )?;
            }
            let mut k = 0;
            while k < write_idx.len() {
                let sub_idx: Vec<usize> =
                    write_idx[k..(k + stage_max).min(write_idx.len())].to_vec();
                let local: HashMap<usize, u32> = sub_idx
                    .iter()
                    .enumerate()
                    .map(|(l, i)| (*i, l as u32))
                    .collect();
                let mut sub = Vec::with_capacity(sub_idx.len());
                for &i in &sub_idx {
                    let r = &rows[i];
                    let read_slot = match r.parent {
                        Some(p) => slots[p as usize],
                        None => self.conv(r.conversation)?.slot,
                    };
                    sub.push(SubRow {
                        conversation: r.conversation,
                        token: requests[i].token,
                        parent: r.parent.and_then(|p| local.get(&(p as usize)).copied()),
                        read_slot,
                        write_slot: slots[i],
                    });
                }
                let want_logits = sub_idx.iter().any(|i| requests[*i].logits);
                let want_draw = !draws.is_empty() && sub_idx.iter().any(|i| draws[*i].is_some());
                let specs: Option<Vec<SampleSpec>> = want_draw.then(|| {
                    sub_idx
                        .iter()
                        .map(|i| draws[*i].unwrap_or_else(SampleSpec::greedy))
                        .collect()
                });
                let mtp_rows = if options.mtp_context {
                    Some(self.plan_mtp(&rows, requests, &sub_idx, &pending)?)
                } else {
                    None
                };
                let so = self.run_subpass(
                    &sub,
                    want_logits,
                    specs.as_deref(),
                    mtp_rows.as_ref(),
                    &mut counters,
                )?;
                let live = sub_idx.len() as u32;
                let head = self
                    .heads
                    .get(&so.stage)
                    .ok_or_else(|| Error::Plan("head".into()))?;
                for (r, i) in sub_idx.iter().enumerate() {
                    // Rows the device hands back read their logits too.
                    if requests[*i].logits {
                        logits_out[*i] = Some(head.read_logits(&self.gpu, r as u32)?);
                        counters.host_read_bytes += desc.vocab as u64 * 4;
                    }
                }
                if want_draw {
                    let mut ch = head.read_draws(&self.gpu, live)?;
                    counters.host_read_bytes += u64::from(live) * 32;
                    // A screened head that could not decide: the full head on the same rows.
                    let over = |c: &&HeadChoice| c.fallback.is_some();
                    if !want_logits
                        && let Some(specs) = specs.as_deref()
                        && head.screens(specs)
                    {
                        for c in ch.iter_mut().filter(|c| c.fallback.is_none()) {
                            c.method = HeadMethodVk::Screened;
                        }
                        counters.head_screened_rows += live;
                        counters.head_screen_fallbacks += ch.iter().filter(over).count() as u32;
                    }
                    if !want_logits
                        && ch.iter().any(|c| c.fallback.is_some())
                        && let Some(specs) = specs.as_deref()
                        && (head.screens(specs) || self.behind.full_again)
                    {
                        let head = self
                            .heads
                            .get_mut(&so.stage)
                            .ok_or_else(|| Error::Plan("head".into()))?;
                        (ch, _) = head.sample(
                            &mut self.gpu,
                            HeadMethodVk::Full,
                            specs,
                            &[],
                            self.opts.mode,
                        )?;
                        counters.head_bytes += head.matrix_bytes();
                    }
                    for (r, c) in ch.into_iter().enumerate() {
                        let i = sub_idx[r];
                        if draws[i].is_none() {
                            continue;
                        }
                        // A draw only the host can make: the full head has left the logits.
                        if c.fallback == Some(crate::head::Fallback::LogitsToCpu)
                            && logits_out[i].is_none()
                        {
                            let head = self
                                .heads
                                .get(&so.stage)
                                .ok_or_else(|| Error::Plan("head".into()))?;
                            logits_out[i] = Some(head.read_logits(&self.gpu, r as u32)?);
                            counters.host_read_bytes += desc.vocab as u64 * 4;
                        }
                        choices[i] = Some(c);
                    }
                }
                // MTP context rows.
                pending.last_mtp_rows.clear();
                if let Some(mr) = &mtp_rows {
                    for (k, i) in mr.index.iter().enumerate() {
                        pending.has_mtp[*i] = true;
                        mtp_out[*i] = so.mtp_hidden.get(k).cloned();
                    }
                    pending.last_mtp_rows = mr.index.clone();
                }
                for (r, h) in so.hidden.into_iter().enumerate() {
                    pending.hidden[sub_idx[r]] = h;
                }
                let more = k + sub_idx.len() < write_idx.len();
                if more {
                    // Provisional commit of this sub-pass: the next one sees it.
                    for &i in &sub_idx {
                        let c = rows[i].conversation;
                        if let std::collections::hash_map::Entry::Vacant(e) =
                            pending.provisional.entry(c)
                        {
                            let conv = self.conv(c)?;
                            e.insert((conv.tokens.len() as u64, conv.mtp_len as u64));
                        }
                    }
                    let all: Vec<u32> = (0..sub_idx.len() as u32).collect();
                    for a in &mut self.attn {
                        // Run by the program of the next sub-pass.
                        let copies = a.store.commit_deferred(&mut self.gpu, &all)?;
                        a.deferred.extend(copies);
                    }
                    if let Some(m) = &mut self.mtp {
                        let mrows: Vec<u32> = (0..pending.last_mtp_rows.len() as u32).collect();
                        if !mrows.is_empty() {
                            let copies = m.store.commit_deferred(&mut self.gpu, &mrows)?;
                            m.deferred.extend(copies);
                        }
                    }
                }
                pending.last_rows = sub_idx.clone();
                k += sub_idx.len();
            }
            Ok(())
        })();
        if let Err(e) = result {
            self.pending = Some(pending);
            self.discard()?;
            return Err(e);
        }
        let mut out = PassOutput::new(desc.dim, desc.vocab);
        for i in 0..n {
            out.push_row(
                &pending.hidden[i],
                logits_out[i].as_deref(),
                mtp_out[i].as_deref(),
            );
        }
        self.pending = Some(pending);
        counters.total_s = started.elapsed().as_secs_f64();
        self.last = counters;
        Ok((out, choices))
    }

    /// The MTP rows of a sub-pass (rows `idx` of the call): every row at a
    /// position above 0 pairs its token with the hidden state of the
    /// position before.
    fn plan_mtp(
        &self,
        rows: &[Row],
        requests: &[RowRequest],
        idx: &[usize],
        pending: &Pending,
    ) -> Result<MtpRows> {
        let d = self.model.desc.dim;
        let mut out = MtpRows::default();
        let mut local_of: HashMap<usize, u32> = HashMap::new();
        let sub_of: HashMap<usize, u32> = idx
            .iter()
            .enumerate()
            .map(|(l, i)| (*i, l as u32))
            .collect();
        for &i in idx {
            let r = &rows[i];
            if r.position == 0 {
                continue;
            }
            let k = out.rows.len();
            let parent = r.parent.and_then(|p| local_of.get(&(p as usize)).copied());
            match r.parent {
                Some(p) if sub_of.contains_key(&(p as usize)) => {
                    out.gather.push(sub_of[&(p as usize)]);
                }
                Some(p) => {
                    out.gather.push(u32::MAX);
                    out.preload.push((k, pending.hidden[p as usize].clone()));
                }
                None => {
                    let h = self.conv(r.conversation)?.last_hidden.clone();
                    if h.len() != d {
                        return Err(Error::Range(
                            "MTP: no hidden state of the position before".into(),
                        ));
                    }
                    out.gather.push(u32::MAX);
                    out.preload.push((k, h));
                }
            }
            local_of.insert(i, k as u32);
            out.rows.push(StoreRow {
                conversation: r.conversation,
                parent,
            });
            out.tokens.push(requests[i].token);
            out.index.push(i);
        }
        Ok(out)
    }

    /// Appends the accepted rows to every store. The copies are run by the program of the
    /// next pass, or flushed before anything else reads or changes the store.
    fn commit_stores(&mut self, rows: &[u32], mtp_rows: &[u32]) -> Result<()> {
        self.flush_commits()?;
        for a in &mut self.attn {
            let copies = a.store.commit_deferred(&mut self.gpu, rows)?;
            a.deferred.extend(copies);
        }
        if let Some(m) = &mut self.mtp {
            let copies = m.store.commit_deferred(&mut self.gpu, mtp_rows)?;
            match self.behind.placed.take() {
                None => m.deferred.extend(copies),
                // The draft behind the pass has made the first ones, and its own rows took the
                // first slot; those behind them it may have written over.
                Some(placed) => {
                    let made = copies.len().min(placed.len());
                    if copies[..made] != placed[..made] {
                        return Err(Error::Check("the rows of the pass went elsewhere".into()));
                    }
                    m.deferred.extend_from_slice(&copies[made..]);
                }
            }
        }
        Ok(())
    }

    /// Takes rows back that a store has beyond the tokens of its conversation.
    fn shorten_stores(&mut self) -> Result<()> {
        self.flush_commits()?;
        for (id, c) in &self.convs {
            let (len, mtp_len) = (c.tokens.len() as u64, c.mtp_len as u64);
            for a in &mut self.attn {
                if a.store.len(*id).is_some_and(|l| l > len) {
                    a.store.truncate(*id, len)?;
                }
            }
            if let Some(m) = &mut self.mtp
                && m.store.len(*id).is_some_and(|l| l > mtp_len)
            {
                m.store.truncate(*id, mtp_len)?;
            }
        }
        Ok(())
    }

    fn commit_impl(&mut self, selected: &[u32]) -> Result<()> {
        self.reclaim();
        let Some(p) = self.pending.take() else {
            return Err(Error::Range(
                "commit: there is no pass to commit from".into(),
            ));
        };
        if let Err(e) = validate_commit(&p.rows, selected) {
            self.pending = Some(p);
            self.discard()?;
            return Err(row_err(e));
        }
        // Chains per conversation.
        let mut chains: HashMap<ConversationId, Vec<usize>> = HashMap::new();
        for s in selected {
            let i = *s as usize;
            chains.entry(p.rows[i].conversation).or_default().push(i);
        }
        // Stores: rows of the last write sub-pass by their local index
        // (rows read through the prefill path are in the stores already).
        let locals: Vec<u32> = selected
            .iter()
            .filter_map(|s| {
                p.last_rows
                    .iter()
                    .position(|r| *r == *s as usize)
                    .map(|k| k as u32)
            })
            .collect();
        let mlocals: Vec<u32> = selected
            .iter()
            .filter_map(|s| {
                p.last_mtp_rows
                    .iter()
                    .position(|r| *r == *s as usize)
                    .map(|k| k as u32)
            })
            .collect();
        if let Err(e) = self.commit_stores(&locals, &mlocals) {
            // No memory for a page of one store: the others go back to what the
            // conversations hold, and the pass is dropped.
            self.pending = Some(p);
            self.shorten_stores()?;
            self.discard()?;
            return Err(e);
        }
        // Lengths after the commit; take back provisional rows beyond them.
        let mut keep: Vec<u32> = Vec::new();
        let mut again: Vec<(ConversationId, Vec<TokenId>, bool)> = Vec::new();
        let mut recompute: Vec<Recompute> = Vec::new();
        for (conv, chain) in &chains {
            let c = self
                .convs
                .get_mut(conv)
                .ok_or_else(|| Error::Range(format!("no conversation {conv}")))?;
            let old_len = p
                .provisional
                .get(conv)
                .map_or(c.tokens.len() as u64, |v| v.0);
            let old_mtp = p.provisional.get(conv).map_or(c.mtp_len as u64, |v| v.1);
            // Of a long chain with states inside, the rows up to the last state; the few
            // behind it are computed again below.
            let kept = chain
                .iter()
                .rposition(|i| p.slots[*i] != NO_SLOT)
                .map_or(0, |k| k + 1);
            let few = self.opts.blocks && chain.len() - kept < block_head::STATE_STEP as usize;
            let (chain, rest) = chain.split_at(if few { kept } else { chain.len() });
            if !rest.is_empty() {
                again.push((
                    *conv,
                    rest.iter().map(|i| p.tokens[*i]).collect(),
                    rest.iter().any(|i| p.has_mtp[*i]),
                ));
            }
            let new_len = old_len + chain.len() as u64;
            let new_mtp = old_mtp + chain.iter().filter(|i| p.has_mtp[**i]).count() as u64;
            for a in &mut self.attn {
                if a.store.len(*conv).is_some_and(|l| l > new_len) {
                    a.store.truncate(*conv, new_len)?;
                }
            }
            if let Some(m) = &mut self.mtp
                && m.store.len(*conv).is_some_and(|l| l > new_mtp)
            {
                m.store.truncate(*conv, new_mtp)?;
            }
            let Some(&last) = chain.last() else {
                continue;
            };
            let slot = if p.slots[last] == NO_SLOT {
                // Part of a prefill chain: the state after its last committed
                // row was not kept; read that part again (same bits).
                recompute.push(Recompute {
                    conversation: *conv,
                    tokens: chain.iter().map(|i| p.tokens[*i]).collect(),
                    len: old_len,
                    mtp_len: old_mtp,
                    hidden_before: c.last_hidden.clone(),
                    mtp: chain.iter().any(|i| p.has_mtp[*i]),
                });
                NO_SLOT
            } else {
                p.slots[last]
            };
            for i in chain {
                c.tokens.push(p.tokens[*i]);
            }
            c.mtp_len = new_mtp as usize;
            c.last_hidden = p.hidden[last].clone();
            if slot != NO_SLOT {
                let old = std::mem::replace(&mut c.slot, slot);
                self.pool.release(old);
                keep.push(slot);
            }
        }
        // Conversations extended provisionally without any committed row.
        for (conv, (len, mtp)) in &p.provisional {
            if chains.contains_key(conv) {
                continue;
            }
            for a in &mut self.attn {
                a.store.truncate(*conv, *len)?;
            }
            if let Some(m) = &mut self.mtp {
                m.store.truncate(*conv, *mtp)?;
            }
        }
        for s in p.slots {
            if s != NO_SLOT && !keep.contains(&s) {
                self.pool.release(s);
            }
        }
        let outer = std::mem::replace(&mut self.in_place, true);
        let done = self.compute_again(recompute, again);
        self.in_place = outer;
        done
    }

    /// The rows of a commit whose recurrent state was not kept.
    fn compute_again(
        &mut self,
        recompute: Vec<Recompute>,
        again: Vec<(ConversationId, Vec<TokenId>, bool)>,
    ) -> Result<()> {
        for r in recompute {
            self.prefill_recompute(r)?;
        }
        for (conversation, tokens, mtp_context) in again {
            let start = self.conv(conversation)?.tokens.len() as u64;
            let rows: Vec<RowRequest> = (0u32..)
                .zip(&tokens)
                .map(|(i, &token)| RowRequest {
                    row: Row {
                        conversation,
                        position: start + u64::from(i),
                        parent: i.checked_sub(1),
                    },
                    token,
                    logits: false,
                })
                .collect();
            let counters = self.last.clone();
            self.forward_impl(&rows, &PassOptions { mtp_context }, &[])?;
            self.last = counters;
            self.last.prefill_recomputed_rows += rows.len() as u32;
            self.commit_impl(&(0..rows.len() as u32).collect::<Vec<_>>())?;
        }
        Ok(())
    }

    fn build_draft(&mut self, previous: bool) -> Result<PassProgram> {
        self.ensure_mtp_head()?;
        let store_buffers = self.stores_buffers();
        let VkBackend {
            gpu,
            kernels,
            cost,
            model,
            attn,
            eb,
            mtp: mtp_state,
            mtp_params,
            params,
            opts,
            ..
        } = self;
        let gpu_timestamps = &opts.gpu_timestamps;
        let m = mtp_state
            .as_ref()
            .ok_or_else(|| Error::Range("the model has no MTP block".into()))?;
        let eb = eb
            .as_ref()
            .ok_or_else(|| Error::Plan("expert buffers missing".into()))?;
        let mut counts = CountSources::new();
        let mut stages = Vec::new();
        let mut commits = Vec::new();
        let mut owned: Vec<BufferId> = Vec::new();
        let result = (|| -> Result<(MtpSection, usize, usize)> {
            let stores: Vec<(&KvStore, String)> = attn
                .iter()
                .map(|a| (&a.store, format!("layers.{}", a.position)))
                .chain(std::iter::once((&m.store, "mtp".to_string())))
                .collect();
            for (store, name) in stores {
                let (base, tab) =
                    commit_stages(gpu, kernels, store, &name, &mut counts, &mut stages)?;
                owned.push(tab);
                commits.push((base, tab));
            }
            let first = counts.len();
            let rows_source = counts.reserve(1);
            let tab =
                gpu.create_io_buffer(u64::from(m.op.attention().table_words(&m.store)) * 4)?;
            owned.push(tab);
            let source = if previous {
                HiddenSource::PreviousOutput
            } else {
                HiddenSource::Input
            };
            let (mut ms, src, attn_base) = m.op.pass_stages(
                gpu,
                kernels,
                &model.arena,
                &m.store,
                source,
                tab,
                eb,
                eb.layers() - 1,
                (params.buffer, mtp_params.0, mtp_params.1),
                rows_source,
                &mut counts,
            )?;
            if kernels.fast.draft_chains {
                kernels.ordered_drafts +=
                    u32::from(crate::decode_order::draft_beside_commits(&mut ms));
            }
            stages.extend(ms);
            let head = m
                .head
                .as_ref()
                .ok_or_else(|| Error::Plan("MTP head".into()))?;
            let (mut hs, n) = head.pass_stages();
            let base = counts.reserve(n);
            for st in &mut hs {
                if let Stage::Work(wk) = st {
                    wk.count_source += base;
                    wk.weight_bytes_per_unit = 0;
                }
            }
            // The same head drawing from a short list: a step gives live units to one of the
            // two, so a draw from a list needs no submission of its own. Its count sources
            // follow those of the full head; its stages come first, because the full method
            // begins by clearing the candidate counts the list was written to.
            let (mut ss, sn) = head.short_pass_stages();
            let short_base = counts.reserve(sn);
            if short_base != base + n || sn != n {
                return Err(Error::Plan("draft program: head count sources".into()));
            }
            for st in &mut ss {
                if let Stage::Work(wk) = st {
                    wk.count_source += short_base;
                    wk.weight_bytes_per_unit = 0;
                }
            }
            stages.extend(ss);
            stages.extend(hs);
            Ok((
                MtpSection {
                    src,
                    attn_base,
                    tab,
                    rows_source,
                    sources: first..counts.len(),
                    idle: Vec::new(),
                },
                base,
                n,
            ))
        })();
        let (section, head_base, head_sources) = match result {
            Ok(v) => v,
            Err(e) => {
                for t in owned {
                    gpu.destroy_buffer(t);
                }
                return Err(e);
            }
        };
        let timestamps = if *gpu_timestamps {
            // The whole draft step between two timestamps after the blocks
            // of the four row stages.
            let base = 5 * TS_PER_PROGRAM;
            gpu.enable_timestamps(6 * TS_PER_PROGRAM)?;
            stages.insert(0, Stage::Timestamp { query: base });
            stages.push(Stage::Timestamp { query: base + 1 });
            Some((base, vec!["draft_step"]))
        } else {
            None
        };
        let program = match counts
            .check(&stages, 1, &section.idle)
            .and_then(|()| Program::build_write(gpu, &stages, cost.seconds_per_dispatch))
        {
            Ok(p) => p,
            Err(e) => {
                for t in owned {
                    gpu.destroy_buffer(t);
                }
                return Err(e);
            }
        };
        Ok(PassProgram {
            program,
            counts,
            head_base,
            head_sources,
            attn: Vec::new(),
            commits,
            mtp: Some(section),
            steps: Vec::new(),
            store_buffers,
            captures: Vec::new(),
            trace: None,
            timestamps,
        })
    }

    fn ensure_mtp_head(&mut self) -> Result<()> {
        let need = self.mtp.as_ref().is_some_and(|m| m.head.is_none());
        if need {
            let (buf, base) = self
                .mtp
                .as_ref()
                .ok_or_else(|| Error::Range("no MTP".into()))?
                .op
                .head_input();
            let h = Head::new(
                &mut self.gpu,
                &mut self.kernels,
                &self.model.arena,
                HeadSpec {
                    exact: self.model.output,
                    lowres: None,
                    eps: Vec::new(),
                    stage: 1,
                    cap: DRAFT_SHORTLIST_CAP as u32,
                    strict: self.opts.strict,
                    x: buf,
                    x_base: base,
                    screen: None,
                    rank: false,
                },
                &self.cost,
            )?;
            if let Some(m) = &mut self.mtp {
                m.head = Some(h);
            }
        }
        Ok(())
    }

    /// One draft step as one submission: the MTP block on one row, then the
    /// head (a greedy draw on the device, or the logits for a picker).
    /// Returns the step's hidden state and the token or the logits.
    fn draft_step(
        &mut self,
        conversation: ConversationId,
        token: TokenId,
        hidden: Option<&[f32]>,
        want_logits: bool,
        spec: Option<SampleSpec>,
    ) -> Result<DraftStep> {
        let previous = hidden.is_none();
        self.room_for_draft(conversation, 1)?;
        let now = self.stores_buffers();
        let stale = self
            .mtp
            .as_ref()
            .and_then(|m| m.drafts.get(&previous))
            .is_some_and(|p| p.store_buffers != now);
        if stale && let Some(p) = self.mtp.as_mut().and_then(|m| m.drafts.remove(&previous)) {
            p.free(&mut self.gpu);
        }
        if self
            .mtp
            .as_ref()
            .is_some_and(|m| !m.drafts.contains_key(&previous))
        {
            let p = self.build_draft(previous)?;
            if let Some(m) = &mut self.mtp {
                m.drafts.insert(previous, p);
            }
        }
        let mode = self.opts.mode;
        let m = self
            .mtp
            .as_mut()
            .ok_or_else(|| Error::Range("the model has no MTP block".into()))?;
        let prog = m
            .drafts
            .get(&previous)
            .ok_or_else(|| Error::Plan("draft program".into()))?;
        let mut counts = prog.counts.resolve(1);
        for (a, (base, tab)) in self.attn.iter().zip(&prog.commits) {
            commit_counts(
                &mut self.gpu,
                &a.store,
                &a.deferred,
                *base,
                *tab,
                &mut counts,
            )?;
        }
        let (base, tab) = prog.commits[self.attn.len()];
        commit_counts(&mut self.gpu, &m.store, &m.deferred, base, tab, &mut counts)?;
        let sec = prog
            .mtp
            .as_ref()
            .ok_or_else(|| Error::Plan("draft program".into()))?;
        self.gpu.write_u32(m.op.token_buffer(), 0, &[token])?;
        if let Some(h) = hidden {
            let (wk, hin) = m.op.hidden_input();
            self.gpu.write_f32(wk, u64::from(hin), h)?;
        }
        self.gpu
            .write_u32(self.params.buffer, u64::from(self.mtp_params.1), &[1])?;
        counts[sec.rows_source] = 1;
        let prep = m.op.attention().prepare(
            &mut self.gpu,
            &mut m.store,
            &[StoreRow {
                conversation,
                parent: None,
            }],
            &sec.src,
            sec.tab,
        )?;
        counts[sec.attn_base..sec.attn_base + sec.src.sources].copy_from_slice(&prep.counts);
        let head = m
            .head
            .as_mut()
            .ok_or_else(|| Error::Plan("MTP head".into()))?;
        let draw = [spec.unwrap_or_else(SampleSpec::greedy)];
        // A draw from the short list: the program's head stage does nothing, the head then
        // reads only the rows of the listed tokens.
        let list = self.draft_lists.get(&conversation).filter(|_| !want_logits);
        let hc = head.pass_counts(
            &mut self.gpu,
            1,
            want_logits,
            (!want_logits && list.is_none()).then_some(&draw[..]),
        )?;
        counts[prog.head_base..prog.head_base + prog.head_sources].copy_from_slice(&hc);
        // With a list the head over the listed tokens runs in this submission, unless the
        // device cannot serve the draw (then as a submission of its own below).
        let mut list_in_step = false;
        if let Some(list) = list.filter(|_| self.opts.draft_shortlist_in_step)
            && let Some(sc) = head.short_pass_counts(&mut self.gpu, &draw, list)?
        {
            let at = prog.head_base + prog.head_sources;
            counts[at..at + sc.len()].copy_from_slice(&sc);
            list_in_step = true;
        }
        let ran = prog.program.run(&mut self.gpu, &counts, 1, mode);
        settle_copies(
            &self.gpu,
            ran.is_ok(),
            &mut self.attn,
            Some(&mut m.deferred),
            &mut self.damaged,
        );
        let stats = ran?;
        self.last.add(&stats);
        if let Some((base, _)) = prog.timestamps.clone() {
            let ticks = self.gpu.read_timestamps(base, 2)?;
            let s =
                ticks[1].saturating_sub(ticks[0]) as f64 * self.gpu.timestamp_period_ns() * 1e-9;
            *self
                .last
                .gpu_seconds
                .entry("draft_step".to_string())
                .or_insert(0.0) += s;
            *self
                .gpu_totals
                .entry("draft_step".to_string())
                .or_insert(0.0) += s;
            *self
                .gpu_totals
                .entry("passes/draft_step".to_string())
                .or_insert(0.0) += 1.0;
            write_gpu_totals(&self.opts, &self.gpu_totals);
        }
        let h = m.op.read(&self.gpu, MtpRegion::HiddenOut, 0)?;
        self.last.draft_steps += 1;
        let (choice, logits) = match list {
            Some(list) => {
                let mut choice = None;
                if list_in_step {
                    let drawn = head.read_short_draws(&self.gpu, 1)?.into_iter().next();
                    if drawn.as_ref().is_some_and(|c| c.fallback.is_none()) {
                        let bytes = head.list_bytes(list.len());
                        self.last.head_bytes += bytes;
                        self.last.draft_head_bytes += bytes;
                        choice = drawn;
                    }
                }
                if choice.is_none() {
                    // Not drawn in the step (switched off, or the device handed the row
                    // back): the head over the list as a submission of its own.
                    let (choices, pass) =
                        head.sample(&mut self.gpu, HeadMethodVk::Shortlist, &draw, list, mode)?;
                    self.last.submissions += pass.stats.submissions;
                    self.last.dispatches += pass.stats.dispatches;
                    self.last.seconds.extend_from_slice(&pass.stats.seconds);
                    self.last.head_bytes += pass.exact_bytes;
                    self.last.draft_head_bytes += pass.exact_bytes;
                    choice = choices.into_iter().next();
                }
                self.last.draft_shortlist_steps += 1;
                (choice, None)
            }
            None => {
                let bytes = head.matrix_bytes();
                self.last.head_bytes += bytes;
                self.last.draft_head_bytes += bytes;
                if want_logits {
                    (None, Some(head.read_logits(&self.gpu, 0)?))
                } else {
                    (head.read_draws(&self.gpu, 1)?.into_iter().next(), None)
                }
            }
        };
        // The row joins the block's store for the next step.
        let copies = m.store.commit_deferred(&mut self.gpu, &[0])?;
        m.deferred.extend(copies);
        Ok((h, choice, logits))
    }

    fn draft_impl(
        &mut self,
        conversation: ConversationId,
        first_token: TokenId,
        steps: usize,
        mut picker: Option<&mut dyn DraftPicker>,
    ) -> Result<PickedDraft> {
        self.ahead_s = 0.0;
        self.outlook.draft_of(steps);
        self.check_idle(conversation)?;
        let end = self.conv(conversation)?.tokens.len() + steps;
        self.within_proof(end as u64)?;
        self.discard()?;
        let (len, last_hidden, ok) = {
            let c = self.conv(conversation)?;
            (
                c.tokens.len(),
                c.last_hidden.clone(),
                c.mtp_len == c.tokens.len().saturating_sub(1),
            )
        };
        if self.mtp.is_none() {
            return Err(Error::Range("the model has no MTP block".into()));
        }
        if len == 0 || !ok {
            return Err(Error::Range(
                "a draft needs a conversation computed with MTP context from its start".into(),
            ));
        }
        let before = self
            .mtp
            .as_ref()
            .and_then(|m| m.store.len(conversation))
            .ok_or_else(|| Error::Range("MTP store".into()))?;
        self.last = PassCounters::default();
        if self.join && self.pair_expected && steps == 1 {
            // The pass that may go with the draft is a row longer. What is recorded has to reach
            // that far before anything is written for it; without room the draft goes alone.
            match self.room_for_draft(conversation, 2) {
                Ok(()) | Err(Error::NoRoom(_)) => {}
                Err(e) => return Err(e),
            }
        }
        let mut draft = PickedDraft::default();
        let mut token = first_token;
        let mut result = Ok(());
        self.behind.seconds = 0.0;
        // A picker that draws like the sampler with a key the device knows:
        // the head draws on the device with the same noise, and only token
        // and confidence come back.
        let target = picker.as_ref().and_then(|p| p.sampling(conversation));
        let free = self.kernels.fast.draft_free;
        let device_draw = target
            .as_ref()
            .and_then(|(params, seed)| Some((draft_params(params, free)?, *seed)));
        // A joined pass is drawn with the settings of its draft, so they have to be those of the
        // request.
        let same_draw = device_draw == target;
        if let Some((params, seed)) = &device_draw {
            let draws: Vec<_> = (0..steps)
                .map(|k| sample_spec(params, *seed, (len + 1 + k) as Position))
                .collect();
            if let Some(draft) = self.take_behind(conversation, first_token, &draws, true) {
                return Ok(draft);
            }
        }
        if (picker.is_none() || device_draw.is_some())
            && self.can_chain(conversation, steps)
            && self.chain_fits(conversation, steps)?
        {
            let draws: Vec<_> = (0..steps)
                .map(|k| {
                    device_draw
                        .as_ref()
                        .map_or_else(SampleSpec::greedy, |(params, seed)| {
                            sample_spec(params, *seed, (len + 1 + k) as Position)
                        })
                })
                .collect();
            let result = if self.join && steps == 1 && picker.is_some() && same_draw {
                self.draft_and_pass(
                    conversation,
                    first_token,
                    &last_hidden,
                    &draws,
                    true,
                    before,
                )
            } else {
                self.run_chain(
                    conversation,
                    first_token,
                    &last_hidden,
                    &draws,
                    picker.is_some(),
                )
            };
            if self.ahead.is_some() {
                // The store is where the pass left it.
                return result;
            }
            if let Some(m) = &mut self.mtp {
                m.store.truncate(conversation, before)?;
            }
            return result;
        }
        for k in 0..steps {
            let position = (len + 1 + k) as Position;
            let spec = device_draw
                .as_ref()
                .map(|(params, seed)| sample_spec(params, *seed, position));
            let step = self.draft_step(
                conversation,
                token,
                (k == 0).then_some(&last_hidden[..]),
                picker.is_some() && spec.is_none(),
                spec,
            );
            let (h, choice, logits) = match step {
                Ok(v) => v,
                Err(e) => {
                    result = Err(e);
                    break;
                }
            };
            let pick = match (&mut picker, choice, logits) {
                (Some(p), _, Some(l)) => p.pick(conversation, position, &l),
                (Some(p), Some(c), None) => match c.token {
                    // The probability of the token under the softmax of the
                    // draft logits (what the engine's picker reports for
                    // greedy decoding; for sampling it reports the
                    // probability after the filters, which is a little
                    // higher).
                    Some(t) => Some(DraftPick {
                        token: t,
                        probability: c.confidence.clamp(0.0, 1.0),
                    }),
                    None => {
                        // The device handed the row back: the picker decides
                        // on the logits.
                        let l = self
                            .mtp
                            .as_ref()
                            .and_then(|m| m.head.as_ref())
                            .map(|hd| hd.read_logits(&self.gpu, 0))
                            .transpose()?
                            .unwrap_or_default();
                        p.pick(conversation, position, &l)
                    }
                },
                (None, Some(c), _) => match c.token {
                    Some(t) => Some(DraftPick {
                        token: t,
                        probability: f32::NAN,
                    }),
                    None => {
                        // The device handed the row back: greedy on the host.
                        let l = self
                            .mtp
                            .as_ref()
                            .and_then(|m| m.head.as_ref())
                            .map(|hd| hd.read_logits(&self.gpu, 0))
                            .transpose()?
                            .unwrap_or_default();
                        Some(DraftPick {
                            token: argmax(&l),
                            probability: f32::NAN,
                        })
                    }
                },
                _ => None,
            };
            let Some(pick) = pick else {
                break;
            };
            if pick.token as usize >= self.model.desc.vocab {
                result = Err(Error::Range(format!(
                    "the draft picker chose token {} outside the vocabulary",
                    pick.token
                )));
                break;
            }
            draft.hidden.extend_from_slice(&h);
            draft.tokens.push(pick.token);
            draft.probabilities.push(pick.probability);
            token = pick.token;
        }
        if let Some(m) = &mut self.mtp {
            // The last step's copy is dropped with the rows it would append. If no step ran,
            // the rows of the last pass still wait here.
            m.deferred
                .retain(|c| c.conversation != conversation || c.position < before);
            m.store.truncate(conversation, before)?;
        }
        result.map(|_| draft)
    }
}

/// What a draft step returns: its hidden state, the drawn token (greedy) or
/// the logits (for a picker).
type DraftStep = (Vec<f32>, Option<HeadChoice>, Option<Vec<f32>>);

/// The commit stages of one store (one per pool buffer) at the start of a
/// program; returns the first count source and the table buffer.
fn commit_stages(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    store: &KvStore,
    name: &str,
    counts: &mut CountSources,
    stages: &mut Vec<Stage>,
) -> Result<(usize, BufferId)> {
    let nbuf = store.buffers();
    let tab = gpu.create_io_buffer((nbuf.max(1) * COMMIT_CAP * 4 * 4) as u64)?;
    let base = counts.reserve(nbuf);
    let sh = store.shape();
    let key = if sh.packed() {
        TrunkKey::KvCommitAt {
            kvw: sh.kv_row_words(),
            di: sh.idx_row_words(),
            kv_slot: (sh.pending_kv_words(), sh.pending_kv_record()),
            idx_slot: (sh.pending_idx_words(), sh.pending_idx_record()),
        }
    } else {
        TrunkKey::KvCommit {
            kvw: sh.kv_row_words(),
            di: sh.idx_dim,
        }
    };
    let pipe = match pipeline(gpu, kernels, &key) {
        Ok(p) => p,
        Err(e) => {
            gpu.destroy_buffer(tab);
            return Err(e);
        }
    };
    for b in 0..nbuf {
        let mut pc = [0u32; PC_WORDS];
        pc[1] = (b * COMMIT_CAP * 4) as u32;
        stages.push(Stage::Work(Work {
            label: format!("{name} commit"),
            pipeline: pipe,
            buffers: [
                store.pending_kv(),
                store.pending_idx(),
                store.kv_buffer(b),
                store.idx_buffer(b),
                tab,
            ],
            pc,
            x_groups: 1,
            max_units: COMMIT_CAP as u32,
            seconds_per_unit: 0.0,
            weight_bytes_per_unit: 0,
            barrier_before: false,
            count_source: base + b,
        }));
    }
    Ok((base, tab))
}

/// After a run whose first commands were the copies that waited. What was not handed over still
/// waits. What ran is done with, also if the run failed later: a second copy would take what
/// the run has written into the slots, perhaps the row of another conversation. Where nobody
/// knows whether it ran, the conversation it belongs to is not used any more.
fn settle_copies(
    gpu: &Gpu,
    ok: bool,
    attn: &mut [AttnLayer],
    mtp: Option<&mut Vec<CommitCopy>>,
    damaged: &mut std::collections::HashSet<ConversationId>,
) {
    use crate::device::Front;
    // A walk hands nothing over and succeeds.
    let front = if ok { Front::Done } else { gpu.front() };
    if front == Front::Kept {
        return;
    }
    for copies in attn.iter_mut().map(|a| &mut a.deferred).chain(mtp) {
        if front == Front::Unsure {
            damaged.extend(copies.iter().map(|c| c.conversation));
        }
        copies.clear();
    }
}

/// Writes the commit table of one store and its counts.
fn commit_counts(
    gpu: &mut Gpu,
    store: &KvStore,
    deferred: &[CommitCopy],
    base: usize,
    tab: BufferId,
    counts: &mut [u32],
) -> Result<()> {
    let table = commit_table(store, deferred, base, counts)?;
    if !deferred.is_empty() {
        gpu.write_u32(tab, 0, &table)?;
    }
    Ok(())
}

/// The words of the commit table of one store; sets its counts.
fn commit_table(
    store: &KvStore,
    deferred: &[CommitCopy],
    base: usize,
    counts: &mut [u32],
) -> Result<Vec<u32>> {
    let nbuf = store.buffers();
    let mut table = vec![0u32; nbuf * COMMIT_CAP * 4];
    let mut n = vec![0usize; nbuf];
    for c in deferred {
        let b = c.buffer as usize;
        if b >= nbuf || n[b] >= COMMIT_CAP {
            return Err(Error::Plan("too many deferred commits".into()));
        }
        let at = (b * COMMIT_CAP + n[b]) * 4;
        table[at..at + 3].copy_from_slice(&[c.slot, c.idx_word, c.kv_word]);
        n[b] += 1;
    }
    for (b, count) in n.iter().enumerate() {
        counts[base + b] = *count as u32;
    }
    Ok(table)
}

/// Dispatch stages in a list.
fn count_dispatches(stages: &[Stage]) -> usize {
    stages
        .iter()
        .filter(|s| {
            matches!(
                s,
                Stage::Work(_) | Stage::Indirect { .. } | Stage::Piece { .. }
            )
        })
        .count()
}

/// Largest number of deferred commit copies per pool buffer and pass.
const COMMIT_CAP: usize = MAX_STAGE as usize;

/// Destination of the trace copies until the trace buffer exists.
const TRACE_PLACEHOLDER: BufferId = BufferId(u32::MAX);

/// The committed rows of a store; rows whose commit copy waits for the next
/// pass are still in their pending slots and are read from there.
fn export_rows(
    gpu: &Gpu,
    store: &KvStore,
    deferred: &[CommitCopy],
    conversation: ConversationId,
    rows: &mut AttnRows,
) -> Result<()> {
    let mut e = store.export(gpu, conversation)?;
    let sh = store.shape();
    let (da, di) = (sh.key_dim as usize, sh.idx_dim as usize);
    for c in deferred.iter().filter(|c| c.conversation == conversation) {
        let (k, v, ki) = store.read_pending(gpu, c.slot)?;
        let p = c.position as usize;
        e.k[p * da..(p + 1) * da].copy_from_slice(&k);
        e.v[p * da..(p + 1) * da].copy_from_slice(&v);
        e.ki[p * di..(p + 1) * di].copy_from_slice(&ki);
    }
    rows.k = e.k;
    rows.v = e.v;
    rows.ki = e.ki;
    Ok(())
}

fn to_layer_state(l: GdpLayerData) -> GdpLayerState {
    GdpLayerState {
        z: l.z,
        window: l.window,
    }
}

impl VkBackend {
    /// Whether `token` can be the input of a row: of the vocabulary, or a place in a picture
    /// whose vectors are here.
    fn takes(&self, token: TokenId) -> bool {
        let vocab = self.model.desc.vocab;
        match &self.model.pictures {
            Some(held) => held.knows(token, vocab),
            None => (token as usize) < vocab,
        }
    }
}

impl moe_core::Pictures<Error> for VkBackend {
    fn shape(&self) -> moe_core::PictureShape {
        self.vision.as_ref().map_or(
            moe_core::PictureShape {
                patch: 0,
                merge: 0,
                max_side: 0,
            },
            crate::vision::VisionEncoder::picture_shape,
        )
    }

    fn begin_picture(&mut self, pixels: &[f32], width: usize, height: usize) -> Result<()> {
        self.encoding = None;
        let encoder = self
            .vision
            .as_mut()
            .ok_or_else(|| Error::Missing("the image encoder is not loaded".into()))?;
        self.encoding = Some(encoder.begin(&mut self.gpu, pixels, width, height)?);
        Ok(())
    }

    fn picture_step(&mut self) -> Result<Option<Vec<f32>>> {
        let (Some(encoder), Some(mut running)) = (&self.vision, self.encoding.take()) else {
            return Err(Error::Range("no picture was begun".into()));
        };
        if running.step(&mut self.gpu, &mut self.kernels, encoder)? {
            return encoder.vectors(&self.gpu, &running).map(Some);
        }
        self.encoding = Some(running);
        Ok(None)
    }

    fn hold_picture(&mut self, first: TokenId, vectors: Vec<f32>) -> Result<()> {
        self.model
            .pictures
            .as_mut()
            .ok_or_else(|| Error::Missing("the image encoder is not loaded".into()))?
            .hold(first, vectors)
    }

    fn release_picture(&mut self, first: TokenId) {
        if let Some(held) = &mut self.model.pictures {
            held.release(first);
        }
    }
}

impl Backend for VkBackend {
    type Error = Error;
    type Checkpoint = VkCheckpoint;

    fn pictures(&mut self) -> Option<&mut dyn moe_core::Pictures<Error>> {
        self.vision
            .is_some()
            .then_some(self as &mut dyn moe_core::Pictures<Error>)
    }

    fn desc(&self) -> &ModelDesc {
        &self.model.desc
    }

    fn open(&mut self, conversation: ConversationId) -> Result<()> {
        self.discard()?;
        if self.convs.contains_key(&conversation) {
            return Err(Error::Range(format!(
                "conversation {conversation} is already open"
            )));
        }
        if self.convs.len() >= self.opts.max_conversations as usize {
            return Err(Error::Range(format!(
                "at most {} conversations are open at a time",
                self.opts.max_conversations
            )));
        }
        let slot = self.take_state()?;
        if let Err(e) = self.pool.zero(&mut self.gpu, slot) {
            self.pool.release(slot);
            return Err(e);
        }
        for a in &mut self.attn {
            a.store.open(conversation)?;
        }
        if let Some(m) = &mut self.mtp {
            m.store.open(conversation)?;
        }
        self.convs.insert(
            conversation,
            Conv {
                tokens: Vec::new(),
                slot,
                last_hidden: Vec::new(),
                mtp_len: 0,
            },
        );
        Ok(())
    }

    fn close(&mut self, conversation: ConversationId) -> Result<()> {
        self.check_unread(conversation)?;
        self.discard()?;
        self.flush_commits()?;
        let c = self
            .convs
            .remove(&conversation)
            .ok_or_else(|| Error::Range(format!("no conversation {conversation}")))?;
        self.damaged.remove(&conversation);
        self.draft_lists.remove(&conversation);
        self.pool.release(c.slot);
        for a in &mut self.attn {
            a.store.close(conversation)?;
        }
        if let Some(m) = &mut self.mtp {
            m.store.close(conversation)?;
        }
        Ok(())
    }

    fn committed_len(&self, conversation: ConversationId) -> Option<Position> {
        self.convs
            .get(&conversation)
            .map(|c| c.tokens.len() as Position)
    }

    fn forward(&mut self, rows: &[RowRequest], options: &PassOptions) -> Result<PassOutput> {
        self.asked(false);
        let pass = self.forward_impl(rows, options, &[]).map(|(o, _)| o);
        self.answered(false);
        pass
    }

    fn commit(&mut self, rows: &[u32]) -> Result<()> {
        self.commit_impl(rows)
    }

    fn checkpoint(&mut self, conversation: ConversationId) -> Result<VkCheckpoint> {
        self.check_idle(conversation)?;
        self.reclaim();
        let c = self.conv(conversation)?.clone();
        let slot = self.take_state()?;
        if let Err(e) = self.pool.copy(&mut self.gpu, c.slot, slot) {
            self.pool.release(slot);
            return Err(e);
        }
        Ok(VkCheckpoint {
            len: c.tokens.len(),
            mtp_len: c.mtp_len,
            last_hidden: c.last_hidden,
            slot: Arc::new(SlotGuard {
                slot,
                released: self.released.clone(),
            }),
        })
    }

    fn rollback(&mut self, conversation: ConversationId, cp: &VkCheckpoint) -> Result<()> {
        self.check_idle(conversation)?;
        self.discard()?;
        self.flush_commits()?;
        let c = self.conv(conversation)?.clone();
        if cp.len > c.tokens.len() || cp.mtp_len > c.mtp_len {
            return Err(Error::Range(format!(
                "checkpoint at {} tokens does not precede the current state at {} tokens",
                cp.len,
                c.tokens.len()
            )));
        }
        self.pool.copy(&mut self.gpu, cp.slot.slot, c.slot)?;
        for a in &mut self.attn {
            a.store.truncate(conversation, cp.len as u64)?;
        }
        if let Some(m) = &mut self.mtp {
            m.store.truncate(conversation, cp.mtp_len as u64)?;
        }
        let c = self
            .convs
            .get_mut(&conversation)
            .ok_or_else(|| Error::Range("conversation".into()))?;
        c.tokens.truncate(cp.len);
        c.mtp_len = cp.mtp_len;
        c.last_hidden.clone_from(&cp.last_hidden);
        Ok(())
    }

    fn export_state(&self, conversation: ConversationId) -> Result<ConversationState> {
        self.check_idle(conversation)?;
        let c = self.conv(conversation)?;
        let desc = &self.model.desc;
        let mut state = ConversationState::new(desc);
        state.tokens = c.tokens.clone();
        if !state.gdp.is_empty() {
            state.gdp = self
                .pool
                .export(&self.gpu, c.slot)?
                .into_iter()
                .map(to_layer_state)
                .collect();
        }
        for (rows, a) in state.attn.iter_mut().zip(&self.attn) {
            export_rows(&self.gpu, &a.store, &a.deferred, conversation, rows)?;
        }
        if let (Some(rows), Some(m)) = (&mut state.mtp, &self.mtp) {
            export_rows(&self.gpu, &m.store, &m.deferred, conversation, rows)?;
        }
        state.last_hidden = c.last_hidden.clone();
        Ok(state)
    }

    fn import_state(
        &mut self,
        conversation: ConversationId,
        state: ConversationState,
    ) -> Result<()> {
        state
            .check(&self.model.desc)
            .map_err(|e| Error::Range(e.to_string()))?;
        self.check_idle(conversation)?;
        self.discard()?;
        self.flush_commits()?;
        if self.convs.contains_key(&conversation) {
            self.close(conversation)?;
        }
        self.open(conversation)?;
        let result = (|| -> Result<()> {
            let slot = self.conv(conversation)?.slot;
            if !state.gdp.is_empty() {
                let layers: Vec<GdpLayerData> = state
                    .gdp
                    .iter()
                    .map(|l| GdpLayerData {
                        z: l.z.clone(),
                        window: l.window.clone(),
                    })
                    .collect();
                self.pool.import(&mut self.gpu, slot, &layers)?;
            }
            let rows_of = |r: &AttnRows| crate::kvstore::StoreExport {
                len: r.len() as u64,
                k: r.k.clone(),
                v: r.v.clone(),
                ki: r.ki.clone(),
            };
            for (a, rows) in self.attn.iter_mut().zip(&state.attn) {
                a.store
                    .import(&mut self.gpu, conversation, &rows_of(rows))?;
            }
            let mut mtp_len = 0;
            if let (Some(m), Some(rows)) = (&mut self.mtp, &state.mtp) {
                m.store
                    .import(&mut self.gpu, conversation, &rows_of(rows))?;
                mtp_len = rows.len();
            }
            let c = self
                .convs
                .get_mut(&conversation)
                .ok_or_else(|| Error::Range("conversation".into()))?;
            c.tokens = state.tokens.clone();
            c.last_hidden = state.last_hidden.clone();
            c.mtp_len = mtp_len;
            Ok(())
        })();
        if result.is_err() {
            let _ = self.close(conversation);
        }
        result
    }

    fn forward_picked(
        &mut self,
        rows: &[RowRequest],
        specs: &[Option<PickSpec<'_>>],
        options: &PassOptions,
    ) -> Result<PickedPass> {
        if specs.len() != rows.len() {
            return Err(Error::Range("forward_picked: one entry per row".into()));
        }
        self.asked(false);
        // Rows the device cannot draw for (nucleus filter, logit bias) need
        // their logits on the host.
        // The screened head may draw with a nucleus filter, if few rows have one and no row
        // needs its logits.
        let filtered =
            |p: &moe_sample::SamplerParams| p.temperature != 0.0 && (p.top_k != 0 || p.top_p < 1.0);
        let all = || specs.iter().flatten();
        let ranks = self.ranks()
            && rows.iter().all(|r| !r.logits)
            && all().all(|s| s.params.logit_bias.is_empty())
            && all().filter(|s| filtered(s.params)).count() <= crate::head::RANKED_ROWS;
        let host: Vec<bool> = specs
            .iter()
            .map(|s| {
                s.as_ref()
                    .is_some_and(|s| !ranks && !device_drawable(s.params))
            })
            .collect();
        let draws: Vec<Option<SampleSpec>> = specs
            .iter()
            .zip(&host)
            .map(|(s, h)| match (s, h) {
                (Some(s), false) => Some(sample_spec(s.params, s.seed, s.position)),
                _ => None,
            })
            .collect();
        let requests: Vec<RowRequest> = rows
            .iter()
            .zip(&host)
            .map(|(r, h)| RowRequest {
                logits: r.logits || *h,
                ..*r
            })
            .collect();
        let (mut output, choices) = self.forward_impl(&requests, options, &draws)?;
        let mut picks = Vec::with_capacity(rows.len());
        let mut redo = false;
        for (i, spec) in specs.iter().enumerate() {
            let Some(spec) = spec else {
                picks.push(None);
                continue;
            };
            if host[i] {
                let logits = output
                    .logits(i)
                    .ok_or_else(|| Error::Check("forward_picked: logits missing".into()))?;
                picks.push(Some(moe_core::pick_from_logits(logits, spec)));
                continue;
            }
            match choices.get(i).copied().flatten() {
                Some(HeadChoice {
                    token: Some(token),
                    confidence,
                    method,
                    candidates,
                    ..
                }) => picks.push(Some(Ok(RowPick {
                    token,
                    probability: if spec.params.temperature == 0.0 {
                        1.0
                    } else {
                        confidence
                    },
                    method: match method {
                        crate::head::HeadMethod::Full => HeadMethod::FullLogits,
                        _ => HeadMethod::Candidates {
                            evaluated: candidates,
                        },
                    },
                }))),
                // A draw with a nucleus filter without a proof; its logits are here.
                Some(HeadChoice {
                    fallback: Some(crate::head::Fallback::LogitsToCpu),
                    ..
                }) if output.logits(i).is_some() => {
                    let logits = output.logits(i).unwrap_or_default();
                    picks.push(Some(moe_core::pick_from_logits(logits, spec).map(|p| {
                        RowPick {
                            method: HeadMethod::Fallback,
                            ..p
                        }
                    })));
                }
                _ => {
                    redo = true;
                    picks.push(None);
                }
            }
        }
        if redo {
            // The head handed rows back: the same rows again with their
            // logits (a pass recomputes from the committed state, same bits),
            // drawn on the host.
            let again: Vec<RowRequest> = rows
                .iter()
                .zip(specs)
                .map(|(r, s)| RowRequest {
                    logits: r.logits || s.is_some(),
                    ..*r
                })
                .collect();
            let (full, _) = self.forward_impl(&again, options, &[])?;
            for (i, spec) in specs.iter().enumerate() {
                if let (Some(spec), None) = (spec, &picks[i]) {
                    let logits = full
                        .logits(i)
                        .ok_or_else(|| Error::Check("forward_picked: logits missing".into()))?;
                    picks[i] = Some(moe_core::pick_from_logits(logits, spec).map(|p| RowPick {
                        method: HeadMethod::Fallback,
                        ..p
                    }));
                }
            }
            output = full;
        }
        // Logits go back only to the rows that asked for them.
        let output = strip_logits(output, rows, self.model.desc.dim, self.model.desc.vocab);
        self.answered(false);
        Ok(PickedPass { output, picks })
    }

    fn fork(
        &mut self,
        from: ConversationId,
        to: ConversationId,
        checkpoint: Option<&VkCheckpoint>,
    ) -> Result<()> {
        self.check_idle(from)?;
        self.check_idle(to)?;
        self.discard()?;
        self.flush_commits()?;
        if self.convs.contains_key(&to) {
            return Err(Error::Range(format!("conversation {to} is already open")));
        }
        if self.convs.len() >= self.opts.max_conversations as usize {
            return Err(Error::Range(format!(
                "at most {} conversations are open at a time",
                self.opts.max_conversations
            )));
        }
        let source = self.conv(from)?.clone();
        // The GDP slot is copied on the device; the pages of the stores are
        // shared (the first to append to a shared page copies it).
        let slot = self.take_state()?;
        if let Err(e) = self.pool.copy(&mut self.gpu, source.slot, slot) {
            self.pool.release(slot);
            return Err(e);
        }
        let shared = (|| -> Result<()> {
            for a in &mut self.attn {
                a.store.fork(from, to)?;
            }
            if let Some(m) = &mut self.mtp {
                m.store.fork(from, to)?;
            }
            Ok(())
        })();
        self.convs.insert(to, Conv { slot, ..source });
        let result = shared.and_then(|()| match checkpoint {
            Some(cp) => self.rollback(to, cp),
            None => Ok(()),
        });
        if result.is_err() {
            let _ = self.close(to);
        }
        result
    }

    fn save_image(
        &mut self,
        conversation: ConversationId,
        points: &[&VkCheckpoint],
        known: &[&moe_core::StateImage],
    ) -> Result<Option<moe_core::StateImage>> {
        self.save_image_impl(conversation, points, known)
    }

    fn load_image(
        &mut self,
        conversation: ConversationId,
        image: &moe_core::StateImage,
        point: usize,
    ) -> Result<bool> {
        self.load_image_impl(conversation, image, point)
    }

    fn page_size(&self) -> Option<usize> {
        Some(self.opts.page_tokens as usize)
    }

    fn read_page(&mut self, conversation: ConversationId, page: usize) -> Result<Option<Vec<u32>>> {
        self.read_page_impl(conversation, page).map(Some)
    }

    fn read_state(
        &mut self,
        conversation: ConversationId,
        checkpoint: &VkCheckpoint,
    ) -> Result<Option<Vec<u32>>> {
        self.read_state_impl(conversation, checkpoint).map(Some)
    }

    fn fill_begin(&mut self, conversation: ConversationId, tokens: &[TokenId]) -> Result<bool> {
        self.fill_begin_impl(conversation, tokens)
    }

    fn fill_page(
        &mut self,
        conversation: ConversationId,
        page: usize,
        words: &[u32],
    ) -> Result<()> {
        self.fill_page_impl(conversation, page, words)
    }

    fn fill_end(&mut self, conversation: ConversationId, words: &[u32]) -> Result<()> {
        self.fill_end_impl(conversation, words)
    }

    fn mtp_draft(
        &mut self,
        conversation: ConversationId,
        first_token: TokenId,
        steps: usize,
    ) -> Result<MtpDraft> {
        self.asked(true);
        let draft = self.draft_impl(conversation, first_token, steps, None);
        self.answered(true);
        let draft = draft?;
        Ok(MtpDraft {
            hidden: draft.hidden,
            tokens: draft.tokens,
        })
    }

    fn mtp_draft_with(
        &mut self,
        conversation: ConversationId,
        first_token: TokenId,
        steps: usize,
        picker: &mut dyn DraftPicker,
    ) -> Result<PickedDraft> {
        self.asked(true);
        let draft = self.draft_impl(conversation, first_token, steps, Some(picker));
        self.answered(true);
        draft
    }

    fn drafts_together(&self) -> usize {
        self.group_size()
    }

    fn mtp_draft_group(
        &mut self,
        asks: &[moe_core::DraftAsk],
        picker: &mut dyn DraftPicker,
    ) -> Result<Vec<PickedDraft>> {
        self.asked(true);
        let drafts = match self.draft_together(asks, picker) {
            Ok(Some(all)) => Ok(all),
            Ok(None) => asks
                .iter()
                .map(|a| {
                    self.draft_impl(a.conversation, a.first_token, a.steps, Some(&mut *picker))
                })
                .collect(),
            Err(e) => Err(e),
        };
        self.answered(true);
        drafts
    }

    /// The MTP head draws draft tokens of the conversation from these tokens
    /// only (reading their rows of the output matrix instead of all), when
    /// it draws on the device. A list longer than the head's capacity (4,096
    /// tokens) or an empty one switches the short list off. The verification
    /// is unchanged, so the output is the same either way.
    fn expect_pair(&mut self, next: bool) {
        self.pair_expected = next;
    }

    fn ahead_seconds(&self) -> f64 {
        self.ahead_s
    }

    fn behind_seconds(&self) -> f64 {
        self.behind.seconds
    }

    fn write_times(&self) -> moe_core::WriteTimes {
        self.times()
    }

    fn set_draft_shortlist(&mut self, conversation: ConversationId, tokens: &[TokenId]) {
        let vocab = self.model.desc.vocab;
        if !self.opts.draft_shortlist
            || tokens.is_empty()
            || tokens.len() > DRAFT_SHORTLIST_CAP
            || tokens.iter().any(|t| *t as usize >= vocab)
        {
            self.draft_lists.remove(&conversation);
        } else {
            let mut list = tokens.to_vec();
            list.sort_unstable();
            list.dedup();
            self.draft_lists.insert(conversation, list);
        }
    }

    /// [`VkOptions::prefill_chunk`] while the prefill path is on (every
    /// chunk reads the experts its rows choose once), else
    /// [`VkOptions::max_pass_rows`].
    fn prefill_chunk(&self) -> Option<usize> {
        let path = self.opts.prefill_threshold > 0 && self.prefill_blocked.is_none();
        Some(if path {
            self.opts.prefill_chunk as usize
        } else {
            self.opts.max_pass_rows as usize
        })
    }

    /// A prompt of at least [`VkOptions::prefill_threshold`] tokens goes
    /// through the prefill path, one submission per step (the planner cuts
    /// submissions at half the budget of the device). Only one prompt at a
    /// time can be on that path; another one (and every prompt the path
    /// cannot take: FP8 stores, tracing, short prompts) is read in chunks of
    /// at most [`VkOptions::max_pass_rows`] rows through the write path.
    fn prefill_begin(&mut self, request: PrefillRequest) -> Result<PrefillTask> {
        let _prompt = crate::audit::Prompt::enter();
        self.check_idle(request.conversation)?;
        let base = self.conv(request.conversation)?.tokens.len() as u64;
        self.within_proof(base + request.tokens.len() as u64)?;
        // The rows of a short rest get the bits of a cold read only on the path of the rest.
        let before = if self.opts.reuse { base as usize } else { 0 };
        let native = self.prefill_usable(&request.options)
            && self.prefill_blocked.is_none()
            && !self.reads_prompt()
            && before + request.tokens.len() >= self.opts.prefill_threshold as usize
            && base + request.tokens.len() as u64 <= u64::from(self.opts.max_context);
        if native {
            return self.begin_native(request, false);
        }
        let task = moe_core::prefill::prefill_begin_default(self, request);
        let chunk = task.chunk().min(self.opts.max_pass_rows.max(1) as usize);
        Ok(PrefillTask::new(task.request().clone(), base, chunk))
    }

    fn prefill_step(&mut self, task: &mut PrefillTask) -> Result<PrefillStep<VkCheckpoint>> {
        let _prompt = crate::audit::Prompt::enter();
        if task.is_native() {
            return self.step_native(task).map(|(step, _)| step);
        }
        self.check_idle(task.conversation())?;
        moe_core::prefill::prefill_step_default(self, task)
    }

    /// Prompts that fit one chunk together ([`VkBackend::begin_joint`]).
    fn prefill_begin_joint(
        &mut self,
        requests: &[PrefillRequest],
    ) -> Result<Option<Vec<PrefillTask>>> {
        let _prompt = crate::audit::Prompt::enter();
        if !self.joint_within_proof(requests)? {
            return Ok(None);
        }
        self.begin_joint(requests)
    }

    fn prefill_step_joint(
        &mut self,
        tasks: &mut [PrefillTask],
    ) -> Result<Vec<PrefillStep<VkCheckpoint>>> {
        let _prompt = crate::audit::Prompt::enter();
        self.step_joint(tasks)
    }

    /// Keeps the state of the last checkpoint the prefill handed out.
    fn prefill_abort(&mut self, task: PrefillTask) -> Result<Position> {
        let _prompt = crate::audit::Prompt::enter();
        if self
            .shared_chunk
            .as_ref()
            .is_some_and(|j| j.reads(task.conversation()))
        {
            self.abort_joint()?;
        }
        let running = self
            .stepping
            .as_ref()
            .is_some_and(|s| s.conversation() == task.conversation());
        if task.is_native() && running {
            return self.abort_native(true);
        }
        Ok(self.committed_len(task.conversation()).unwrap_or(0))
    }

    /// The GDP slot and the last hidden state are the conversation's own;
    /// pages of the stores shared after [`Backend::fork`] count with their
    /// share.
    fn state_size(&self, conversation: ConversationId) -> Option<StateSize> {
        let c = self.convs.get(&conversation)?;
        let mut size = StateSize {
            exclusive: self.pool.slot_bytes() + c.last_hidden.len() as u64 * 4,
            shared: 0,
        };
        let stores = self
            .attn
            .iter()
            .map(|a| &a.store)
            .chain(self.mtp.as_ref().map(|m| &m.store));
        for store in stores {
            let shape = store.shape();
            let page = u64::from(shape.kv_page_words() + shape.idx_page_words()) * 4;
            for p in store.pages(conversation).unwrap_or(&[]) {
                match store.page_refs(*p) {
                    0 | 1 => size.exclusive += page,
                    n => size.shared += page / u64::from(n),
                }
            }
        }
        Some(size)
    }

    fn checkpoint_bytes(&self, _checkpoint: &VkCheckpoint) -> Option<u64> {
        Some(self.pool.slot_bytes())
    }

    /// The state pool has room for the open conversations, the rows of one
    /// pass and [`VkOptions::max_checkpoints`] checkpoints.
    fn checkpoint_capacity(&self) -> Option<usize> {
        if self.memory.is_some() {
            return Some(self.checkpoints_by_address());
        }
        // See `VkOptions::hold`.
        let all = (self.opts.max_checkpoints - u32::from(self.opts.reuse)) as usize;
        Some(all.saturating_sub(self.proof_checkpoints()))
    }

    fn tokens_left(&self) -> u64 {
        VkBackend::tokens_left(self, None)
    }

    fn tokens_left_reading(&self) -> u64 {
        VkBackend::tokens_left(self, Some(0))
    }

    fn tokens_left_to_read(&self, end: u64) -> u64 {
        VkBackend::tokens_left(self, Some(end))
    }

    fn make_room(&mut self, tokens: u64) -> Result<bool> {
        self.have_room(tokens)
    }

    /// Not while a prompt is being read, nor where the buffers of the prompt path were given
    /// back for want of memory: a long chain on the write path would exceed its rows.
    fn takes_chain(&mut self, rows: usize) -> Result<bool> {
        let open = self.keeps_states(rows)
            && self.stepping.is_none()
            && self.prefill_busy.is_empty()
            && self.prefill_blocked.is_none()
            && (self.memory.is_none() || self.prefill.is_some());
        Ok(open && self.have_room(rows as u64)? && self.chain_has_buffers(rows))
    }

    fn tend_memory(&mut self, idle: bool) -> Result<bool> {
        self.tend(idle)
    }

    fn proven_len(&self) -> Option<u64> {
        self.proven()
    }

    fn proof_places(&self) -> usize {
        self.proof_room()
    }

    fn prove_longer(&mut self) -> Result<()> {
        self.proof_round()
    }

    fn has_spare_work(&self) -> bool {
        self.spare.is_some()
    }

    fn spare_step(&mut self) -> Result<()> {
        if self.later.is_some() || self.reads_prompt() {
            return Ok(());
        }
        let Some(mut work) = self.spare.take() else {
            return Ok(());
        };
        if !work.step(self)? {
            self.spare = Some(work);
        }
        Ok(())
    }

    fn rest(&mut self, idle: bool) -> Result<()> {
        crate::spare::set_busy(!idle);
        if idle {
            return Ok(());
        }
        let Some(mut work) = self.spare.take() else {
            return Ok(());
        };
        let stopped = work.stop(self);
        self.spare = Some(work);
        stopped
    }

    fn tends_memory(&self) -> bool {
        self.memory.is_some()
    }

    fn dip_into_reserve(&mut self, on: bool) -> bool {
        self.dip(on)
    }

    fn memory_urgent(&self) -> bool {
        self.is_urgent()
    }

    fn memory_stuck(&self) -> bool {
        self.is_stuck()
    }

    fn return_memory(&mut self) -> Result<()> {
        self.give_back_now()
    }

    fn below_reserve(&self) -> bool {
        VkBackend::below_reserve(self)
    }

    fn spare_buffers(&mut self) -> Result<bool> {
        self.spare_prefill()
    }
}

/// One submission of a recorded program, as planned.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SubmissionEstimate {
    /// The planner's estimate in seconds (from its cost model).
    pub seconds: f64,
    /// Weight bytes the dispatches read at capacity.
    pub weight_bytes: u64,
    /// Dispatch commands.
    pub dispatches: usize,
}

impl SubmissionEstimate {
    /// Seconds to read the weight bytes at `bytes_per_s`.
    pub fn seconds_at(&self, bytes_per_s: f64) -> f64 {
        self.weight_bytes as f64 / bytes_per_s
    }
}

/// Writes the GPU seconds per part ([`VkOptions::gpu_times_file`]).
fn write_gpu_totals(opts: &VkOptions, totals: &BTreeMap<String, f64>) {
    if let Some(path) = &opts.gpu_times_file {
        let v = serde_json::json!({
            "note": "GPU seconds per part summed over all passes since the start; passes/<...> counts passes",
            "seconds": totals,
        });
        // A failed write loses a report, not a result.
        let _ = std::fs::write(path, v.to_string());
    }
}

/// Why the prefill path cannot serve a choice of kernels, if it cannot. Its
/// dense and GDP kernels compute in the standard order; its expert kernels
/// in the standard order or in the slices of a `G-slice-<n>` generation, on
/// records of the standard layout or of the T64 up layout (any down layout).
fn prefill_block(generations: &Generations, layout: moe_twin::variant2::Layout) -> Option<String> {
    let expert_ok = generations.expert == "standard" || prefill_expert_slice(generations).is_some();
    if !expert_ok || generations.dense != "standard" || generations.gdp != "standard" {
        Some(format!(
            "the prefill path computes in the standard order or the expert slice generations; kernel generations ({}) read prompts through the write path",
            generations.summary()
        ))
    } else if !matches!(
        layout.up,
        moe_twin::variant2::UpLayout::Std | moe_twin::variant2::UpLayout::T64
    ) {
        Some(format!(
            "the prefill path reads expert records in the layouts ustd and t64, not {}; prompts go through the write path",
            layout.name()
        ))
    } else {
        None
    }
}

/// The slice width of an expert generation `G-slice-<n>` (a multiple of 32),
/// `None` for the standard order and every other generation.
fn prefill_expert_slice(generations: &Generations) -> Option<u32> {
    let n: u32 = generations.expert.strip_prefix("G-slice-")?.parse().ok()?;
    (n > 0 && n.is_multiple_of(32)).then_some(n)
}

/// Checks a kernel tuning against a model: names, exactness, one generation
/// per kind, the row stages the expert variants can run at; returns the
/// generations and the slices of the expert down-projection.
fn check_tuning(
    tuning: &KernelTuning,
    model: &DeviceModel,
    any_generation: bool,
) -> Result<(Generations, u32)> {
    let has_experts = model.moe.hidden > 0 && model.moe.latent > 0;
    let shape = has_experts.then(|| model.moe.experts_shape());
    let generations = tuning.check(shape)?;
    let mut slices = 1;
    if let Some(es) = shape {
        for stage in STAGES {
            let v = tuning.expert_at(stage)?;
            crate::choice_expert::check(v, es, stage)?;
            slices = slices.max(v.slices(es));
        }
    }
    if tuning.expert_layout()? != model.expert_layout {
        return Err(Error::Plan(format!(
            "kernel tuning `{}`: its expert kernels read the layout {} of the expert records, the model was loaded in the layout {} (LoadOptions::expert_layout)",
            tuning.name,
            tuning.expert_layout()?.name(),
            model.expert_layout.name()
        )));
    }
    let allowed = ["standard", "G-slice-128"];
    let slices_only = generations.expert.starts_with("G-slice-")
        && !generations.expert["G-slice-".len()..].contains('-');
    if !allowed.contains(&generations.expert.as_str()) && !(any_generation && slices_only) {
        return Err(Error::Plan(format!(
            "kernel tuning `{}`: the expert kernels form the generation {}, which the model does not have (expert generations: {})",
            tuning.name,
            generations.expert,
            allowed.join(", ")
        )));
    }
    if generations.dense != "standard" || generations.gdp != "standard" {
        return Err(Error::Plan(format!(
            "kernel tuning `{}`: the products form the generations dense {} / gdp {}; the model has only the standard order for its products",
            tuning.name, generations.dense, generations.gdp
        )));
    }
    Ok((generations, slices))
}

/// Per submission of a plan: estimate, weight bytes and dispatches.
pub fn submission_estimates(plan: &crate::seq::Plan) -> Vec<SubmissionEstimate> {
    plan.submissions
        .iter()
        .zip(&plan.est_seconds)
        .map(|(sub, est)| {
            let mut bytes = 0u64;
            let mut dispatches = 0usize;
            for c in sub {
                if let crate::seq::Planned::Dispatch { slot, .. } = c {
                    let s = &plan.slots[*slot as usize];
                    bytes += u64::from(s.cap) * s.weight_bytes_per_unit;
                    dispatches += 1;
                }
            }
            SubmissionEstimate {
                seconds: *est,
                weight_bytes: bytes,
                dispatches,
            }
        })
        .collect()
}

/// The FP16 copies of dense weights the prompt path keeps on the device, if asked for.
fn build_resident(
    gpu: &mut Gpu,
    model: &mut DeviceModel,
    kernels: &mut Kernels,
    opts: &VkOptions,
) -> Result<Option<crate::prefill::f16::resident::Cache>> {
    if !opts.prefill.pdense_resident {
        return Ok(None);
    }
    if opts.prefill.rounding != crate::prefill::f16::PrefillRounding::DeviceF16 {
        return Err(Error::Plan("resident copies require device-f16".into()));
    }
    if opts.prompt_original {
        // Never the packed ones in their place: rows would change without a word.
        return model
            .prompt_copies
            .take()
            .map(Some)
            .ok_or_else(|| Error::Plan("the original weights for prompts were not loaded".into()));
    }
    let blocks = opts.prefill.pdense_blocks;
    crate::prefill::f16::resident::Cache::build(gpu, model, kernels, blocks).map(Some)
}

/// Rows the buffers of the prompt path are made for: a chunk and the rest it may take along.
fn prefill_rows(opts: &VkOptions) -> u32 {
    (opts.prefill_chunk.saturating_add(opts.prefill.tail_rows)).clamp(1, opts.max_context.max(1))
}

/// The buffers of the prompt path for chunks of [`VkOptions::prefill_chunk`] rows and prompts
/// of up to `context` tokens.
fn new_prefill(
    gpu: &mut Gpu,
    model: &DeviceModel,
    opts: &VkOptions,
    context: u32,
    resident: Option<&crate::prefill::f16::resident::Cache>,
) -> Result<Prefill> {
    if opts.prompt_original && resident.is_none() {
        // Never the packed ones in their place: rows would change without a word.
        return Err(Error::Plan(
            "the original weights for prompts are not on the device".into(),
        ));
    }
    let rows = prefill_rows(opts);
    let po = PrefillOptions {
        store: opts.store_precision,
        max_rows: rows,
        max_context: context.max(rows),
        strict: opts.strict,
        ..opts.prefill.clone()
    };
    let mut prefill = Prefill::new(gpu, model, po)?;
    if opts.prefill.pdense_resident {
        prefill.resident = resident.cloned();
    }
    Ok(prefill)
}

/// Recurrent states the pool holds: one per conversation, row of a write pass and checkpoint,
/// and one for the prompt being read, which has a state of its own until it is committed.
fn state_slots(opts: &VkOptions) -> u32 {
    let inside = if opts.blocks { block_head::STATES } else { 0 };
    opts.max_conversations + opts.max_pass_rows + opts.max_checkpoints + 1 + inside
}
/// Whether the stores of the attention layers keep coarse copies of their indexer keys: with the
/// switch, for contexts that can get long enough.
fn sieves(opts: &VkOptions) -> bool {
    let on = opts
        .kernels
        .as_ref()
        .is_some_and(|k| k.fast.get("index_sieve").is_some_and(|n| n == "coarse"));
    let longest = (opts.grow.as_ref())
        .and_then(|g| g.classes.last().copied())
        .unwrap_or(opts.max_context);
    on && opts.store_precision == StorePrecision::F32
        && opts.page_tokens == 256
        && longest > crate::attn::sieve::FROM
}

/// Most recurrent states of a growing pool.
const MOST_STATES: u32 = 1024;

/// Device bytes a [`VkBackend`] needs besides the weights, estimated from
/// the model description and the options before anything is allocated:
/// the GDP state pool, the key/value and indexer stores filled to
/// `max_context` for every conversation, and an allowance for work, head
/// and expert buffers. With growing memory: what a start takes until its
/// warm-up is over; conversations come on top as they grow.
pub fn runtime_estimate(desc: &ModelDesc, opts: &VkOptions) -> Vec<(&'static str, u64)> {
    let gdp = crate::gdp::GdpShape {
        heads: desc.gdp.heads as u32,
        key_dim: desc.gdp.key_dim as u32,
        value_dim: desc.gdp.value_dim as u32,
        steps: desc.gdp.householder as u32,
        taps: desc.gdp.kernel as u32,
    };
    let gdp_layers = desc.count(moe_core::desc::SublayerKind::Gdp) as u64;
    let slots = if opts.grow.is_some() {
        u64::from(memory::first_states(opts))
    } else {
        u64::from(state_slots(opts))
    };
    // Every start goes through the kernels of the longest context, with its buffers.
    let longest = (opts.grow.as_ref())
        .and_then(|g| g.classes.last().copied())
        .unwrap_or(opts.max_context);
    let pool = slots * gdp_layers.max(1) * u64::from(gdp.layer_words()) * 4;
    let stores =
        desc.count(moe_core::desc::SublayerKind::Attention) as u64 + u64::from(desc.mtp.is_some());
    let shape = StoreShape {
        key_dim: desc.attn.head_dim as u32,
        idx_dim: desc.attn.indexer_dim as u32,
        page_tokens: opts.page_tokens,
        pages_per_buffer: opts.pages_per_buffer,
        max_rows: MAX_STAGE,
        precision: opts.store_precision,
    };
    let pages = u64::from(opts.max_context.div_ceil(opts.page_tokens.max(1)))
        * u64::from(opts.max_conversations);
    let pages = pages.next_multiple_of(u64::from(opts.pages_per_buffer.max(1)));
    let per_page = u64::from(shape.kv_page_words() + shape.idx_page_words()) * 4;
    let kv = memory::first_bytes(opts, per_page, stores)
        .unwrap_or(stores * (pages * per_page + 2 * per_page));
    let copies = if sieves(opts) {
        let per_page = KvStore::coarse_page_bytes(opts.page_tokens);
        let stores = stores - u64::from(desc.mtp.is_some());
        memory::first_bytes(opts, per_page, stores).unwrap_or(stores * pages * per_page)
    } else {
        0
    };
    let d = desc.dim as u64;
    let stage = if opts.reuse { image::STAGE_BYTES } else { 0 };
    // The scores of the write path follow the longest context; short ones are in the allowance.
    let scores = if opts.grow.is_some() {
        stores * u64::from(MAX_STAGE) * u64::from(longest) * 4
    } else {
        0
    };
    let other = (512u64 << 20) + stage + scores;
    let head = u64::from(MAX_STAGE) * desc.vocab as u64 * 4 * 4 + d * 4 * 64;
    let mut parts = vec![
        ("gdp_state_pool", pool),
        ("kv_and_indexer_stores", kv + copies),
        ("head_buffers", head),
        ("work_and_other", other),
        (
            "prefill_buffers",
            prefill_glue::prefill_bytes(desc, opts, longest),
        ),
        (
            "draft_panel",
            opts.kernels
                .as_ref()
                .and_then(|k| k.fast.get("draft_panel")?.parse().ok())
                .map_or(0, |n| {
                    let fast = opts.kernels.as_ref().map(|k| &k.fast);
                    let group = fast.and_then(|f| f.get("draft_group"));
                    let shared = group.is_some_and(|g| g == "together");
                    crate::head::panel_bytes(n)
                        + if shared {
                            crate::head::shared_panel_bytes(n)
                        } else {
                            0
                        }
                }),
        ),
    ];
    if let Some(s) = &opts.head_screen {
        parts.push(("head_screen", s.device_bytes()));
    }
    if opts.blocks {
        parts.push(("block_head", block_head::bytes(desc.vocab as u64, d)));
    }
    parts
}

/// What the device draws a draft with; `None`: the host draws it from the logits.
/// A draft is only a proposal, so with `free` it may leave out the nucleus filter, which the
/// draft head has no kernel for. Without, the proposals stay as they are: a short list instead
/// of the full draft head can change them, even for a greedy draw.
fn draft_params(
    params: &moe_sample::SamplerParams,
    free: bool,
) -> Option<moe_sample::SamplerParams> {
    if !params.logit_bias.is_empty() {
        return None;
    }
    let mut draft = params.clone();
    if params.top_p < 1.0 && free && params.validate().is_ok() {
        draft.top_p = 1.0;
    }
    (draft.top_p >= 1.0).then_some(draft)
}

/// The target head chooses a greedy maximum before applying any filters.
/// Invalid parameters still go to the host for the sampler's error.
fn device_drawable(params: &moe_sample::SamplerParams) -> bool {
    params.logit_bias.is_empty()
        && (params.top_p == 1.0 || params.temperature == 0.0)
        && params.validate().is_ok()
}

/// The draw of the head for the sampler, the seed and the position of the
/// token drawn.
fn sample_spec(params: &moe_sample::SamplerParams, seed: u64, position: Position) -> SampleSpec {
    SampleSpec {
        temperature: params.temperature,
        top_k: params.top_k,
        top_p: params.top_p,
        min_p: params.min_p,
        seed,
        position,
    }
}

/// The output with logits only for the rows that asked for them.
fn strip_logits(output: PassOutput, rows: &[RowRequest], dim: usize, vocab: usize) -> PassOutput {
    if rows
        .iter()
        .enumerate()
        .all(|(i, r)| r.logits || output.logits(i).is_none())
    {
        return output;
    }
    let mut out = PassOutput::new(dim, vocab);
    for (i, r) in rows.iter().enumerate() {
        out.push_row(
            output.hidden(i),
            output.logits(i).filter(|_| r.logits),
            output.mtp_hidden(i),
        );
    }
    out
}

/// Index of the largest value; the lowest index wins a tie.
fn argmax(values: &[f32]) -> TokenId {
    let mut best = 0;
    for (i, v) in values.iter().enumerate() {
        if *v > values[best] {
            best = i;
        }
    }
    best as TokenId
}

/// The arena of a loaded model (for tests that inspect placements).
pub fn arena_of(b: &VkBackend) -> &Arena {
    &b.model.arena
}

/// A [`MatRef`] as the trunk products see it.
pub fn matrix_ref(m: MatRef, plan: RowPlan) -> MatrixRef {
    MatrixRef {
        placement: m.placement,
        format: m.format,
        rows: m.rows,
        cols: m.cols,
        plan,
    }
}

#[cfg(test)]
mod draw_tests {
    use super::{device_drawable, draft_params};
    use moe_sample::SamplerParams;

    #[test]
    fn greedy_target_does_not_need_logits_for_a_nucleus_filter() {
        let mut p = SamplerParams {
            top_p: 0.9,
            top_k: 17,
            min_p: 0.1,
            ..SamplerParams::greedy()
        };
        for mass in [0.9, f32::MIN_POSITIVE, 1.0] {
            p.top_p = mass;
            assert!(device_drawable(&p), "top_p={mass}");
            assert_eq!(draft_params(&p, false).is_some(), mass == 1.0);
            // Greedy ties use the lower token id, before any filter.
            let pick = moe_sample::sample(&[0.0, 2.0, 2.0], &p, 4, 17).unwrap();
            assert_eq!(pick.token, 1);
        }
        for mass in [0.0, -0.5, 1.1, f32::NAN] {
            p.top_p = mass;
            assert!(!device_drawable(&p));
        }
        p.top_p = 0.9;
        p.temperature = 1.0;
        assert!(!device_drawable(&p));
        p.temperature = 0.0;
        p.min_p = f32::NAN;
        assert!(!device_drawable(&p));
        p.min_p = 0.1;
        p.logit_bias.push((1, f32::NEG_INFINITY));
        assert!(!device_drawable(&p));
    }

    #[test]
    fn a_free_draft_leaves_out_the_nucleus_and_nothing_else() {
        let p = SamplerParams {
            temperature: 0.7,
            top_k: 17,
            top_p: 0.9,
            min_p: 0.1,
            logit_bias: Vec::new(),
        };
        assert_eq!(draft_params(&p, false), None);
        let whole = SamplerParams {
            top_p: 1.0,
            ..p.clone()
        };
        assert_eq!(draft_params(&p, true), Some(whole.clone()));
        // Without a nucleus nothing changes.
        for free in [false, true] {
            assert_eq!(draft_params(&whole, free), Some(whole.clone()));
        }
        // A forbidden token is not proposed, and what the sampler refuses stays with it.
        let mut banned = p.clone();
        banned.logit_bias.push((1, f32::NEG_INFINITY));
        assert_eq!(draft_params(&banned, true), None);
        for top_p in [0.0, -0.5, f32::NAN] {
            let wrong = SamplerParams { top_p, ..p.clone() };
            assert_eq!(draft_params(&wrong, true), None);
        }
    }
}
