//! The memory plan of the draft measuring tools for the full shape of the model (from the
//! `params.json` of the format tests: all sublayers, real widths): the plan has to fit the
//! device's buffer limit before any device work. No device and no weights needed.

#[path = "../examples/common/tool_plan.rs"]
mod tool_plan;

use moe_core::desc::{ModelDesc, SublayerKind};
use moe_vk::backend::VkOptions;

fn full_shape() -> ModelDesc {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../moe-format/tests/data/nano-params.json"
    );
    let params = moe_format::ModelParams::load(path).expect("params of the full shape");
    ModelDesc::from_params(&params).expect("description")
}

#[test]
fn the_tools_fit_the_full_model_shape() {
    let desc = full_shape();
    assert!(desc.count(SublayerKind::Gdp) >= 30, "full depth");
    let mut opts = VkOptions {
        max_context: 8192,
        ..VkOptions::default()
    };
    tool_plan::tool_sizes(&mut opts);
    let estimate = tool_plan::check_plan(&desc, &opts).expect("the tools' plan fits");
    let pool = estimate
        .iter()
        .find(|e| e.0 == "gdp_state_pool")
        .map(|e| e.1)
        .unwrap();
    eprintln!(
        "full shape: pool {:.2} GiB of {:.2} GiB per buffer; {estimate:?}",
        pool as f64 / (1u64 << 30) as f64,
        tool_plan::BUFFER_LIMIT as f64 / (1u64 << 30) as f64
    );
    // Headroom: twice the tools' slots would still fit.
    assert!(2 * pool <= tool_plan::BUFFER_LIMIT, "{pool}");
    // And the slot count that would not: the bound the check enforces.
    let mut many = opts.clone();
    many.max_pass_rows = 200;
    assert!(tool_plan::check_plan(&desc, &many).is_err());
}

#[test]
fn the_engine_sizes_fit_the_full_model_shape() {
    // The sizes of the command-line engine (64 rows, 8 conversations, 8 checkpoints).
    let opts = VkOptions {
        max_context: 8192,
        max_pass_rows: 64,
        max_conversations: 8,
        max_checkpoints: 8,
        ..VkOptions::default()
    };
    tool_plan::check_plan(&full_shape(), &opts).expect("the engine's plan fits");
}

#[test]
fn the_backend_defaults_fit_the_full_model_shape() {
    // The tools once opened the backend with defaults of 8 + 128 + 8 slots (4.23 GiB of GDP
    // state in one buffer) and failed on the device; the defaults must fit the full model.
    let desc = full_shape();
    let opts = VkOptions::default();
    let estimate = tool_plan::check_plan(&desc, &opts).expect("the defaults fit");
    eprintln!("defaults: {estimate:?}");
    let mut old = opts.clone();
    old.max_pass_rows = 128;
    assert!(
        tool_plan::check_plan(&desc, &old).is_err(),
        "the old defaults did not fit"
    );
}
