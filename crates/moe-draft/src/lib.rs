//! Draft sources, cost gate, row planning and the exact acceptance rule.
//!
//! Writing one token costs a pass: a fixed part (dense trunk, head) plus a
//! part per row (expert reads). More than one token per pass is possible by
//! drafting tokens ahead and verifying several rows in the next pass. This
//! crate holds everything around that idea that does not depend on a
//! concrete engine:
//!
//! - [`RowModel`], [`TokenPicker`], [`DraftSource`]: the traits at the
//!   boundary. A pass computes rows; a row is (conversation, position, input
//!   token, preceding row or committed state).
//! - [`Driver`]: the loop for any number of conversations. Proposals are
//!   merged into a tree per conversation, the [`Gate`] chooses the rows, the
//!   longest correct path is accepted and committed.
//! - [`Gate`]: cost table, learned acceptance per source and depth, and the
//!   rule "a row pays off if `P_k > cost_k * R`".
//! - [`LookupSource`]: drafts by continuing the longest earlier occurrence
//!   of the current end of the conversation.
//! - [`SharedLookupSource`]: the same across conversations, with the
//!   frequencies of the continuations as branches of a tree.
//! - [`CopyConfig`]: long chains while the output repeats the conversation (off by default).
//! - [`Gate::set_draft_probes`]: whose drafts pay beside other conversations, by measured times
//!   (off by default).
//! - [`Stats`]: counters for passes, rows, accepted tokens per source and
//!   depth, discarded rows.
//! - [`toy`]: a deterministic toy model, picker and sources for tests.
//! - [`sim`]: the gate simulated against the cost model.
//!
//! # Exactness
//!
//! The picker is a pure function of logits and position (noise is keyed by
//! seed, position and token id). A draft token is accepted if and only if it
//! is the token the picker chooses from the true logits at its position. The
//! generated tokens and the stop position are therefore identical with and
//! without drafts, for any source, any gate setting and any batching. The
//! property tests in `tests/exact.rs` check this against a plain reference
//! loop.
//!
//! # Example
//!
//! ```
//! use moe_draft::toy::{NoisePicker, ToyConfig, ToyModel};
//! use moe_draft::{Driver, DriverConfig, LookupConfig, LookupSource, StopRules};
//!
//! let model = ToyModel::new(ToyConfig::default());
//! let picker = NoisePicker { seed: 7, temperature: 1.0 };
//! let mut driver = Driver::new(model, picker, DriverConfig::default());
//! driver.add_source(Box::new(LookupSource::new(LookupConfig::default()))).unwrap();
//! driver.start(1, &[3, 1, 4, 1, 5], StopRules::max_new_tokens(40)).unwrap();
//! driver.run().unwrap();
//! assert_eq!(driver.generated(1).unwrap().len(), 40);
//! assert!(driver.stats().passes <= 40);
//! ```

mod beside;
mod clock;
mod copy;
mod driver;
mod edits;
mod gate;
mod lookup;
mod model;
mod shared;
pub mod sim;
mod stats;
mod stop;
pub mod toy;

pub use clock::{Clock, ManualClock, MonotonicClock, SharedClock};
pub use copy::{COPY_TEXT_TOKENS, CopyConfig, CopyStats};
pub use driver::{
    Driver, DriverConfig, Error, MAX_CANDIDATES, MAX_PROPOSAL_NODES, MAX_SOURCES, PassReport,
    Policy, generate, next_accepted,
};
pub use gate::{
    AcceptanceEstimate, CLAIM_BINS, ClaimReading, CostProfile, CostTable,
    DEFAULT_CONVERSATION_WEIGHT, DEPTH_BUCKETS, Gate, GateCandidate, GateConfig,
};
pub use lookup::{LookupConfig, LookupIndex, LookupSource, Match};
pub use model::{
    ConversationId, DraftNode, DraftRequest, DraftSource, DraftToken, ModelDraft, Proposal, Row,
    RowModel, Token, TokenPicker,
};
pub use shared::{BOUNDARY, SharedLookupConfig, SharedLookupSource};
pub use stats::{OpeningStats, SourceStats, Stats, WidthProbe};
pub use stop::{ByteStop, FinishReason, StopHook, StopRules, StopState};
