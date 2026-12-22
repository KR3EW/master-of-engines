//! Measurement helpers and variants of the sixth search round: the attention
//! sublayer at long context stage by stage, the router with a parallel
//! grouping. Every variant keeps the results of its standard kernel.

#[path = "variant7_attn.rs"]
pub mod attn;
