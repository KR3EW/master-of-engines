//! Kernel variants and measurement helpers of the fourth search round: the
//! small kernels of the trunk (paired read, expert mix with norm, router,
//! embedding, the cost of a dispatch), the attention sublayer and the output
//! head of the packed tiers, and 32-lane waves for the dense products of
//! [`crate::variant3`]. Every variant keeps the order of operations of its
//! standard kernel.

#[path = "variant4_big.rs"]
pub mod big;
#[path = "variant4_small.rs"]
pub mod small;
