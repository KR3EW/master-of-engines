//! The memory plan of the draft measuring tools (`vk_draft_step`, `vk_draft_check`): the
//! sizes they open the backend with, and a check that the plan fits the device's buffer limit
//! for a model, done from its description before any device work (and testable without a
//! device or weights: `tests/tool_plan.rs` checks it for the full model shape).

use moe_core::desc::ModelDesc;
use moe_vk::backend::{VkOptions, runtime_estimate};

/// The largest buffer the backend creates, in bytes: its kernels address 4-byte words with a
/// 32-bit byte offset.
pub const BUFFER_LIMIT: u64 = (u32::MAX / 4) as u64 * 4;

/// The rows of the largest pass of the tools (their passes have at most nine rows; prompts
/// read through the write path go in chunks of eight).
pub const TOOL_PASS_ROWS: u32 = 32;

/// Sets the sizes of the tools: one conversation (and one spare), the largest pass, two
/// checkpoints. Every slot holds the GDP state of all GDP layers, so the slot count decides
/// whether the state pool fits one buffer.
pub fn tool_sizes(opts: &mut VkOptions) {
    opts.max_conversations = 2;
    opts.max_pass_rows = TOOL_PASS_ROWS;
    opts.max_checkpoints = 2;
}

/// Checks the memory plan for a model: every single buffer below [`BUFFER_LIMIT`]; returns
/// the estimate of the runtime buffers (name, bytes).
pub fn check_plan(desc: &ModelDesc, opts: &VkOptions) -> Result<Vec<(&'static str, u64)>, String> {
    let estimate = runtime_estimate(desc, opts);
    let pool = estimate
        .iter()
        .find(|(name, _)| *name == "gdp_state_pool")
        .map_or(0, |e| e.1);
    if pool > BUFFER_LIMIT {
        let slots = opts.max_conversations + opts.max_pass_rows + opts.max_checkpoints;
        return Err(format!(
            "the GDP state pool of {slots} slots needs {pool} bytes, more than one buffer \
             ({BUFFER_LIMIT} bytes)"
        ));
    }
    Ok(estimate)
}

/// The plan check for a model directory, from its `params.json` alone.
// The module is shared by the tools and a test; the test checks a description directly.
#[allow(dead_code)]
pub fn check_plan_of_dir(
    dir: &std::path::Path,
    opts: &VkOptions,
) -> Result<Vec<(&'static str, u64)>, String> {
    let params = moe_format::ModelParams::load(dir.join("params.json"))
        .map_err(|e| format!("params.json: {e}"))?;
    let desc = ModelDesc::from_params(&params).map_err(|e| format!("model: {e}"))?;
    check_plan(&desc, opts)
}
