//! Kernel variants and measurement helpers of the fifth search round: the
//! output head of the packed tiers (host twin for packed formats, the
//! presorted method for packed exact matrices, planted synthetic heads,
//! variants of the logit kernel for several rows) and the router with its
//! rows side by side. Every variant keeps the order of operations of its
//! standard kernel.

#[path = "variant5_head.rs"]
pub mod head;
#[path = "variant5_small.rs"]
pub mod small;
