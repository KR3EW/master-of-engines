//! Plain data at the boundary of the engine.

use std::time::Duration;

use moe_draft::Policy;
use moe_sample::SamplerParams;

/// How the writing conversations share the rows of a pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PassRule {
    /// By [`EngineConfig::conversations_per_pass`] and [`EngineConfig::draft_conversations`].
    #[default]
    Limits,
    /// By their number, for a device that computes four rows at a time best and eight in less
    /// time than two times four: up to two all with a draft, three with one draft in turn,
    /// from four on without drafts, up to six with four per pass in turn, from seven on all in
    /// one pass.
    Count,
    /// By the pass times measured so far: as many conversations in one pass as write the most
    /// tokens per second together, and a draft only where its row and its step are worth their
    /// time. What pays follows the device and the text instead of a table.
    Cost,
}

impl PassRule {
    /// Name in a request and on the command line.
    pub fn name(self) -> &'static str {
        match self {
            PassRule::Limits => "limits",
            PassRule::Count => "count",
            PassRule::Cost => "cost",
        }
    }

    /// The rule of a name.
    pub fn from_name(name: &str) -> Option<PassRule> {
        [PassRule::Limits, PassRule::Count, PassRule::Cost]
            .into_iter()
            .find(|rule| rule.name() == name)
    }
}

/// Prompts with more tokens than this are long ([`EngineConfig::read_pause_long`]).
pub const LONG_PROMPT: usize = 2048;

/// Whose answer begins sooner while others write ([`EngineConfig::priority`]). For its first
/// [`FIRST_TOKENS`] tokens, thinking included, it gets two passes for itself for each one it
/// shares. The tokens are the same for everybody, and nobody is left out for longer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Priority {
    /// Everybody writes at the same pace.
    #[default]
    Off,
    /// Requests that ask for it ([`Request::urgent`]).
    Asked,
    /// These, and short conversations beside a long one, whose passes take longer.
    Auto,
}

/// Tokens of an answer that [`Priority`] counts for. Without a limit a long answer would keep the
/// others waiting and still end hardly sooner.
pub const FIRST_TOKENS: u32 = 1000;

/// Settings of an engine.
#[derive(Clone, Debug, PartialEq)]
pub struct EngineConfig {
    /// Name the model is served under.
    pub model_id: String,
    /// Name of the backend, for logs and `/health`.
    pub backend_name: String,
    /// Longest conversation in tokens (prompt plus generated tokens).
    pub context_length: u32,
    /// Tokens that end a turn.
    pub eos: Vec<u32>,
    /// How draft rows are chosen ([`Policy::Off`]: no drafts at all).
    pub draft: Policy,
    /// Draft by continuing earlier occurrences inside the conversation.
    pub lookup: bool,
    /// Draft with the MTP block of the model, if it has one.
    pub mtp: bool,
    /// Draw the MTP draft tokens with the sampler of the conversation, with the same keyed
    /// noise as the verification (coupled). `false`: draft greedily. Either way the output is
    /// the same; coupling only raises how often drafts are accepted when sampling.
    pub mtp_coupled: bool,
    /// Let the backend draw the tokens of writing rows itself ([`moe_core::Backend::forward_picked`]):
    /// no row of logits comes to the host unless log probabilities are asked for. `false`: read
    /// the logits of every row and draw here. The tokens are the same either way.
    pub backend_picks: bool,
    /// The most frequent tokens of the traffic, most frequent first, for the draft short list
    /// ([`crate::DraftShortlist`]); the tokens of each conversation are added to it. Empty: the
    /// first [`EngineConfig::shortlist_builtin`] tokens of the built-in list of the model family
    /// ([`crate::builtin_frequent`]).
    pub shortlist_frequent: Vec<u32>,
    /// Tokens taken from the built-in frequency list when `shortlist_frequent` is empty; `0`:
    /// only the conversation's tokens. Whether a backend reads its drafts from the list at all
    /// is the backend's setting; the output is the same either way.
    pub shortlist_builtin: usize,
    /// Size every short list is filled up to with further tokens of the built-in list, in their
    /// order of frequency, where a conversation has few tokens of its own; `0`: no filling.
    /// The default is the size the draft heads of the backends take.
    pub shortlist_fill: usize,
    /// Share of the generated tokens of a conversation missing from its short list above which
    /// the engine lets the backend draft from the whole vocabulary again
    /// ([`crate::DraftShortlist::pays`]). Only used where the cost profile of the device does
    /// not name the times of both draft steps ([`crate::cost::DeviceCost::shortlist_max_miss`]).
    pub shortlist_max_miss: f64,
    /// How the gate reads the confidence the backend reports for MTP draft tokens
    /// ([`moe_draft::ClaimReading`]). `Binned` (the default) plans with the acceptance measured
    /// per depth in the conversation and uses the confidence only to order the tokens: a token
    /// drawn with the same noise as the target is accepted far more often than its drawn
    /// probability says.
    pub mtp_claims: moe_draft::ClaimReading,
    /// Per-step costs at draft depths one, two and three for chained draws.
    pub mtp_chain_s: Option<[f64; 3]>,
    /// Pass times by row count the draft gate starts from ([`crate::cost`]): by default the
    /// built-in profile of the device named in `backend_name`, if there is one.
    pub cost: crate::cost::CostChoice,
    /// Long verified chains while the output repeats the conversation (edited code, corrected
    /// or quoted text). Off by default. The engine holds them to `max_rows_per_pass`, the
    /// passes a backend computes with the same bits as single rows, so the output is the same
    /// with and without them.
    pub copy: moe_draft::CopyConfig,
    /// Leave out the draft step where the text itself (lookup) knows the next token at least
    /// this surely; 0, the default: never. The output is the same either way.
    pub sure_source: f64,
    /// Never switch a draft short list off. For backends that score a fixed panel of frequent
    /// tokens besides the list: the share of missing tokens knows only the list, so it says
    /// nothing about what the draft head can reach.
    pub shortlist_keep: bool,
    /// Upper limit of rows in a writing pass.
    pub max_rows_per_pass: usize,
    /// Rows a pass with drafts may have, in place of the limit of the device's cost profile.
    pub max_draft_rows: Option<usize>,
    /// How the writing conversations share the rows of a pass.
    pub pass_rule: PassRule,
    /// With [`PassRule::Cost`]: now and then a pass takes all writing conversations although the
    /// times known so far speak for fewer. The full width can be tried again after a slowdown
    /// ([`moe_draft::Gate::probe_width`]). Without probes the starting estimate for a wide pass
    /// may never be corrected. Off by default. Needs a cost profile; the other
    /// rules never probe. With copy blocks a different schedule can change individual tokens.
    pub probe_widths: bool,
    /// With [`PassRule::Cost`], while two to four conversations write: a pass with drafts is
    /// computed now and then although the times known so far speak against it, and who drafts
    /// is decided for all of them together ([`moe_draft::Gate::set_draft_probes`]). Without it
    /// a starting estimate that is too high for a wide pass can keep drafts out for as long as
    /// the engine runs. Off by default. Needs a cost profile and drafts; the other rules never
    /// probe. With copy blocks a different schedule can change individual tokens.
    pub probe_drafts: bool,
    /// With [`PassRule::Limits`]: most conversations in one writing pass; with more, they take
    /// turns.
    pub conversations_per_pass: usize,
    /// With [`PassRule::Limits`]: most writing conversations with which drafts are computed;
    /// with more, every conversation gets one row per pass. A request can ask otherwise
    /// ([`Request::draft`]).
    pub draft_conversations: usize,
    /// An answer that is not done this long after its request was let in gets a row in every
    /// pass, the oldest one if there are several; with more than [`LONG_PLACES`] writing
    /// conversations the others take turns in the places left. A client that waits a fixed time
    /// for a long answer then gets it while others write. Zero: everybody takes turns.
    ///
    /// [`LONG_PLACES`]: crate::LONG_PLACES
    pub long_answer_after: Duration,
    /// Let requests in the background ([`Request::background`]) give way: one of them may be
    /// open beside the others, and it is computed only while no other request is there. Off:
    /// they are requests like any other. The tokens are the same either way. While it is open
    /// one finished conversation less is held, so [`EngineConfig::max_held`] must be above one.
    pub background: bool,
    /// Whose answer begins sooner while others write.
    pub priority: Priority,
    /// With more than one user and [`EngineConfig::exact_reuse`]: a long prompt lets requests
    /// pass that are read much sooner. It stops at the end of a chunk and goes on from there, and
    /// how long it lets others pass is limited by how long it was read. The tokens are the same.
    /// Needs [`EngineConfig::max_held`] of two or more. Off: one prompt after the other.
    pub read_in_turns: bool,
    /// While others are computed for longer than this, the answer in the background gets a
    /// pass of its own, so that its client sees that it goes on.
    pub background_pass_after: Duration,
    /// Read one prompt at a time, in the order of arrival. For a backend whose fast prompt
    /// path holds one prompt: a second one would be read on the write path, slower and with
    /// other rounding. `false`: the prompt with the fewest tokens left goes first.
    pub serial_prompts: bool,
    /// Read up to this many short prompts together that wait at the same time, if the backend
    /// can ([`moe_core::Backend::prefill_begin_joint`]); 0 or 1: one after the other. They get
    /// their first tokens together: later than the first of them alone, much earlier than the
    /// last. The tokens are the same.
    pub join_prompts: usize,
    /// With [`EngineConfig::join_prompts`]: how long the first request waits for others when
    /// nothing runs.
    pub join_wait: Duration,
    /// How long the writing conversations wait at most while prompts are read, before each of
    /// them gets its next row. Several submissions of a prompt, and several short prompts,
    /// then follow each other without a pass between them. A submission is only begun if one
    /// as long as the last still fits; a single one may take longer. Zero: one submission,
    /// one pass.
    pub read_pause: Duration,
    /// The same while a prompt with more than [`LONG_PROMPT`] tokens is read, which would
    /// otherwise slow everybody down for seconds.
    pub read_pause_long: Duration,
    /// While nobody writes: the first answer whose prompt is read gets its first token before the
    /// next prompt is read, not up to [`EngineConfig::read_pause`] later. One pass each time
    /// writing begins, and none while an answer goes on or a request with more
    /// [`EngineConfig::priority`] waits to be read. The tokens are the same.
    pub first_token_first: bool,
    /// How long no request must have come before a finished answer is read again as a prompt
    /// ([`EngineConfig::exact_reuse`]). A request that comes sooner reads the answer itself,
    /// together with what is new, in one piece instead of two.
    pub settle_after: Duration,
    /// How often the client of a request that waits for others hears so.
    pub waiting_every: Duration,
    /// How long no request must have come before the backend proves longer conversations
    /// ([`moe_core::Backend::prove_longer`]). A request that needs one does not wait for this.
    pub prove_after: Duration,
    /// How long no request must have come before the backend goes on with work of its own
    /// ([`moe_core::Backend::spare_step`]).
    pub spare_after: Duration,
    /// Prompt tokens read per chunk; `0` (the default): the backend's preference
    /// ([`moe_core::Backend::prefill_chunk`]), else 64. A prompt is read in steps
    /// ([`moe_core::Backend::prefill_step`]); between two steps the engine runs a writing pass of
    /// the other conversations, reports progress and checks for cancellation.
    pub prefill_chunk: usize,
    /// Conversations that are read or written at the same time.
    pub max_active: usize,
    /// Finished conversations kept for prefix reuse.
    pub max_held: usize,
    /// Upper limit of the bytes the backend holds for finished conversations and their
    /// checkpoints ([`moe_core::Backend::state_size`]); `0`: no limit. Storage shared between
    /// conversations counts once. Above it the least valuable idle conversations are closed
    /// (the same order as for [`EngineConfig::max_held`]); a conversation that is being read or
    /// written is never closed.
    pub max_held_bytes: u64,
    /// A finished conversation of so many tokens that was used lately is closed last, and
    /// before that the backend may use memory it keeps for the rest of the machine
    /// ([`moe_core::Backend::dip_into_reserve`]): reading it again takes minutes.
    pub costly_tokens: usize,
    /// Write finished conversations to disk and take them back from there
    /// ([`crate::DiskOptions`]). Needs [`EngineConfig::exact_reuse`]. `None`: they are gone when
    /// their memory is needed, and nothing is ever written.
    pub disk: Option<crate::DiskOptions>,
    /// With [`EngineConfig::disk`]: while all places are taken, the conversation of the request
    /// that is next comes back from disk already, if there is memory for it beside the running
    /// ones. The order of the requests stays. The caller has to hand over one request more than
    /// [`EngineConfig::max_active`], or there is none to look at. The tokens are the same.
    pub fetch_ahead: bool,
    /// A disk that does not answer for this long hangs: what was to come from there is read as a
    /// prompt, and what was to be written goes without.
    pub disk_silence: Duration,
    /// Requests that may wait for a free place.
    pub max_queue: usize,
    /// A held conversation is only reused if at least this many prompt tokens can be kept.
    pub min_reuse: usize,
    /// A request goes on only from conversations last used under its own
    /// [`Request::cache_key`] and from beginnings the operator gave ([`Request::common`]): in the
    /// backend, in host memory and on disk. One without a key reuses nothing and leaves nothing
    /// behind. So neither [`Summary::cached_tokens`] nor the time to the first token tells what
    /// is in a conversation of another key. How much others ask still shows in how long
    /// everything takes, and a key is only as good as it is hard to guess. Not with
    /// [`EngineConfig::pictures`]. Off: any common beginning is shared.
    pub separate_keys: bool,
    /// Reuse prompts only where the answer keeps the tokens of a cold read
    /// ([`crate::ExactReuse`]). `None`: wherever a held conversation agrees.
    pub exact_reuse: Option<crate::ExactReuse>,
    /// With [`EngineConfig::exact_reuse`]: host bytes for conversations that leave the backend;
    /// a later prompt takes them back ([`moe_core::Backend::load_image`]). `0`: they are gone.
    pub max_parked_bytes: u64,
    /// Host bytes for the computed vectors of pictures. A picture that is here is not
    /// computed again when it is read at another place, for example after the client has
    /// shortened the conversation. Pictures of running requests stay in any case.
    pub max_picture_bytes: u64,
    /// Take prompts with pictures, if the backend has an image encoder. Off by default.
    pub pictures: bool,
    /// Longest side a picture is read with, in pixels, if that is less than the encoder takes.
    /// Time and tokens grow with the area, the time of large pictures faster still.
    pub picture_side: Option<u32>,
    /// Sampler settings to recommend for the model; the HTTP server uses them for fields a
    /// request leaves out. `None`: take the vendor's recommendation from the model description
    /// of the backend ([`moe_core::ModelFamily::recommended_sampling`]).
    pub recommended_sampling: Option<SamplerParams>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        EngineConfig {
            model_id: "moe".to_owned(),
            backend_name: "unnamed backend".to_owned(),
            context_length: 32_768,
            eos: Vec::new(),
            draft: Policy::Gate,
            lookup: true,
            mtp: true,
            mtp_coupled: true,
            backend_picks: true,
            shortlist_frequent: Vec::new(),
            shortlist_builtin: crate::frequent::DEFAULT_BUILTIN_TOKENS,
            shortlist_fill: crate::frequent::DEFAULT_BUILTIN_TOKENS
                + crate::shortlist::DEFAULT_CONTEXT,
            shortlist_max_miss: crate::shortlist::DEFAULT_MAX_MISS_SHARE,
            mtp_claims: moe_draft::ClaimReading::Binned,
            mtp_chain_s: None,
            cost: crate::cost::CostChoice::Builtin,
            copy: moe_draft::CopyConfig::default(),
            sure_source: 0.0,
            shortlist_keep: false,
            max_rows_per_pass: 16,
            max_draft_rows: None,
            pass_rule: PassRule::Limits,
            probe_widths: false,
            probe_drafts: false,
            conversations_per_pass: usize::MAX,
            long_answer_after: Duration::ZERO,
            draft_conversations: usize::MAX,
            background: false,
            priority: Priority::Off,
            read_in_turns: false,
            background_pass_after: Duration::from_secs(10),
            serial_prompts: false,
            join_prompts: 1,
            join_wait: Duration::ZERO,
            read_pause: Duration::ZERO,
            read_pause_long: Duration::ZERO,
            first_token_first: false,
            settle_after: Duration::ZERO,
            waiting_every: Duration::from_secs(10),
            prove_after: Duration::from_secs(3),
            spare_after: Duration::from_secs(20),
            prefill_chunk: 0,
            max_active: 4,
            max_held: 4,
            max_held_bytes: 0,
            costly_tokens: 100_000,
            disk: None,
            fetch_ahead: false,
            disk_silence: Duration::from_secs(30),
            max_queue: 64,
            min_reuse: 4,
            separate_keys: false,
            exact_reuse: None,
            max_parked_bytes: 0,
            max_picture_bytes: 512 << 20,
            pictures: false,
            picture_side: None,
            recommended_sampling: None,
        }
    }
}

/// One generation to run.
#[derive(Clone, Debug, PartialEq)]
pub struct Request {
    /// The whole prompt; generation continues after its last token.
    pub prompt: Vec<u32>,
    /// Temperature and filters.
    pub sampler: SamplerParams,
    /// Seed of the keyed noise; `None` lets the engine choose one (reported in [`Summary`]).
    pub seed: Option<u64>,
    /// Largest number of tokens to generate.
    pub max_tokens: u32,
    /// Token sequences that end the generation once they appear in the output.
    pub stop_sequences: Vec<Vec<u32>>,
    /// Report log probabilities of the model distribution with this many alternatives.
    pub logprobs: Option<u32>,
    /// What the caller expects the output to be (for example the text being edited). It is
    /// used as a draft source only: where it is right the answer comes faster, where it is
    /// wrong nothing changes. Empty: no prediction.
    pub prediction: Vec<u32>,
    /// Texts the output may repeat besides the prompt, for example a file of the prompt without
    /// its line numbers. Copied chains ([`EngineConfig::copy`]) may follow each of them to its
    /// end; without such chains they are not used. The model never reads them, and the output is
    /// the same with and without. At most [`moe_draft::COPY_TEXT_TOKENS`] tokens count, the last
    /// texts first.
    pub copy_texts: Vec<Vec<u32>>,
    /// The token the output most likely begins with, for example the marker a chat model opens its
    /// reasoning with. The first writing pass checks it in a row of its own
    /// ([`moe_draft::Driver::set_opening`]): right, the token behind it comes in the same pass;
    /// wrong, the row was in vain. The output is the same either way.
    pub opening: Option<u32>,
    /// A key the client gave for its conversation (`prompt_cache_key`, or `user`). A held
    /// conversation last used under the same key is reused first; one under another key is
    /// never taken over, only copied. `None`: placement by the longest common prefix alone.
    pub cache_key: Option<u64>,
    /// With [`EngineConfig::separate_keys`]: what this prompt leaves may be the beginning of any
    /// other request, and it has no key. Only for texts of the operator, never for a request
    /// from outside.
    pub common: bool,
    /// Drafts for this request: `Some(true)` also with more writing conversations than
    /// [`EngineConfig::draft_conversations`], as far as the rows fit; `Some(false)` never.
    /// `None`: as the engine is set. The output is the same either way.
    pub draft: Option<bool>,
    /// How to share the rows of a pass while this one writes. It counts only if every writing
    /// request asks for the same; otherwise [`EngineConfig::pass_rule`]. The output is the
    /// same either way.
    pub pass_rule: Option<PassRule>,
    /// Nobody waits for the answer: with [`EngineConfig::background`] it gives way to every
    /// other request. The output is the same either way.
    pub background: bool,
    /// Somebody waits for the answer: with [`EngineConfig::priority`] it begins sooner. The
    /// output is the same either way.
    pub urgent: bool,
    /// The pictures of the prompt, with their places numbered by
    /// [`crate::Engine::picture_numbers`]. All of them, also those a held conversation has
    /// read: only what is missing is computed.
    pub pictures: Vec<moe_core::Picture>,
    /// Which tokens the output may consist of. An end token ([`EngineConfig::eos`]) comes only
    /// where the mask may end; `max_tokens` cuts the output all the same. `None`: every token,
    /// and nothing is computed otherwise than without this field.
    pub mask: Option<moe_sample::OutputMask>,
}

impl Request {
    /// A request with the default sampler, no seed and no stop sequences.
    pub fn new(prompt: Vec<u32>, max_tokens: u32) -> Self {
        Request {
            prompt,
            sampler: SamplerParams::default(),
            seed: None,
            max_tokens,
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
        }
    }
}

/// Log probability of a generated token under the model distribution (softmax of the raw
/// logits), with the most likely alternatives.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenLogprob {
    /// Natural log of the probability of the chosen token.
    pub logprob: f32,
    /// The most likely tokens with their log probabilities.
    pub top: Vec<(u32, f32)>,
}

/// Why a generation ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Finish {
    /// An end token was generated (it is part of the output).
    Eos,
    /// The stop sequence with this index was completed.
    StopSequence(usize),
    /// `max_tokens` was reached.
    Length,
    /// The receiver cancelled.
    Cancelled,
    /// The engine failed.
    Error(String),
}

/// Counters and times of one generation.
#[derive(Clone, Debug, PartialEq)]
pub struct Summary {
    /// Why it ended.
    pub finish: Finish,
    /// Number of prompt tokens.
    pub prompt_tokens: u32,
    /// Prompt tokens that were not computed again because a held conversation began with them.
    pub cached_tokens: u32,
    /// Number of generated tokens.
    pub completion_tokens: u32,
    /// Time from admission until the prompt was read.
    pub prompt_time: Duration,
    /// Time spent writing.
    pub generation_time: Duration,
    /// Time from submitting the request to its first generated token; `None` without one.
    pub first_token_time: Option<Duration>,
    /// Seed that was used (the one of the request or the one the engine chose).
    pub seed: u64,
}

/// One step of a generation.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// Progress while reading the prompt.
    Prompt {
        /// Prompt tokens committed so far, cached ones included.
        processed: u32,
        /// Number of prompt tokens.
        total: u32,
        /// Prompt tokens taken from a held conversation.
        cached: u32,
    },
    /// A generated token.
    Token {
        /// The token id.
        id: u32,
        /// Log probabilities, if the request asked for them.
        logprob: Option<TokenLogprob>,
    },
    /// Always the last event.
    End(Summary),
}
