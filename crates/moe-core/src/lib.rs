//! Model description, weight binding, rows, conversation state and the backend interface.
//!
//! This crate holds everything a backend needs to agree on with the rest of the engine, and
//! nothing that computes:
//!
//! - [`desc`]: the model as data, derived from `params.json` (sublayer sequence, kinds, sizes);
//! - [`weights`]: the tensors of a checkpoint bound to their roles, with every shape checked
//!   before anything is computed;
//! - [`row`]: the basic types (token, position, conversation, row) and the rules a pass obeys;
//! - [`state`]: what a conversation carries between passes, as a unit that can be copied and
//!   rolled back;
//! - [`backend`]: the trait every backend implements ("one pass computes R rows", then "commit
//!   rows");
//! - [`prefill`]: reading a prompt step by step, with room for other passes in between;
//! - [`family`]: what the vendor publishes about a model family beyond `params.json` (the
//!   recommended sampling settings).
//!
//! The mathematics lives in the model specification; the scalar reference that evaluates
//! it is the crate `moe-ref`.

pub mod backend;
pub mod desc;
pub mod error;
pub mod family;
pub mod image;
pub mod picture;
pub mod prefill;
pub mod row;
pub mod state;
pub mod weights;

pub use backend::{
    Backend, DraftAsk, DraftPick, DraftPicker, HeadMethod, MtpDraft, PassOptions, PassOutput,
    PickSpec, PickedDraft, PickedPass, RowPick, RowRequest, StateSize, WriteTimes,
    pick_from_logits,
};
pub use desc::{ModelDesc, Sublayer, SublayerKind};
pub use error::{Error, Result};
pub use family::{ModelFamily, VendorSampling};
pub use image::{ImagePoint, StateImage};
pub use picture::{PICTURE_TOKENS, Picture, PictureDigest, PictureIds, PictureShape, Pictures};
pub use prefill::{
    DEFAULT_PREFILL_CHUNK, PrefillOutput, PrefillRequest, PrefillRowOutput, PrefillStep,
    PrefillTask,
};
pub use row::{ConversationId, Position, Row, RowError, TokenId};
pub use state::{AttnRows, ConversationState, GdpLayerState, StateCheckpoint};
pub use weights::ModelWeights;
