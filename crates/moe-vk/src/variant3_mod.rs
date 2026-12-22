//! Kernel variants of the third search round: the dense trunk of the packed
//! tiers (the integer formats of 4, 5, 6 and 8 bits with the 8-bit block
//! scale, and FP8) and the fixed part of the GDP mixer (stream read and
//! state step). Every variant keeps the order of operations of its standard
//! kernel and is checked bit for bit against the existing scalar twins
//! ([`moe_twin::format::dense_reference`], [`moe_twin::trunk::read_ref`],
//! [`moe_twin::trunk::gdp_state_ref`]); none needs a new twin.
//!
//! The timing machinery (measurement modes, replay of buffer indices,
//! memory ledger, calibration) is the one of [`crate::variant::rig`].

#[path = "variant3_dense.rs"]
pub mod dense;
#[path = "variant3_gdp.rs"]
pub mod gdp;
pub mod joined_input;
pub mod mixer_input;
pub mod quad_state;
#[path = "variant3_search.rs"]
pub mod search;
