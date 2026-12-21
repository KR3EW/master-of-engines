//! Second round of the kernel search: expert records in other layouts,
//! up-projections that read whole pieces per wave, down-projections that
//! load several columns per lane, and load-pattern probes. The twins of the
//! layouts and orders are in [`moe_twin::variant2`].

#[path = "variant2_expert.rs"]
pub mod expert;
#[path = "variant2_probe.rs"]
pub mod probe;
#[path = "variant2_search.rs"]
pub mod search;
