//! A `params.json` with numbers no model has: refused when it is read, not when memory is gone.

use moe_format::ModelParams;
use serde_json::{Value, json};

const TINY: &str = include_str!("data/tiny-params.json");
const NANO: &str = include_str!("data/nano-params.json");

#[test]
fn sizes_no_model_has_are_refused_by_name() {
    for file in [TINY, NANO] {
        assert!(ModelParams::from_json(file).is_ok());
        for path in [
            // Each of these is the length of a list of tensors.
            "/moe/num_experts",
            "/mtp/n_layers",
            "/vision_encoder/num_hidden_layers",
            // These are multiplied with each other.
            "/dim",
            "/hidden_dim",
            "/head_dim",
            "/n_heads",
            "/n_kv_heads",
            "/dsa/n_heads",
            "/dsa/head_dim",
            "/mtp/dsa/n_heads",
            "/mtp/dsa/head_dim",
            "/moe/expert_hidden_dim",
            "/moe/expert_latent_dim",
            "/gdp/n_qk_heads",
            "/gdp/n_v_heads",
            "/gdp/qk_head_dim",
            "/gdp/v_head_dim",
            "/gdp/num_householder",
            "/gdp/conv_kernel_size",
            "/vision_encoder/hidden_size",
            "/vision_encoder/spatial_merge_size",
            "/vision_encoder/patch_size",
            "/residual/wide_residual/num_residuals",
            "/vocab_size",
        ] {
            let mut params: Value = serde_json::from_str(file).unwrap();
            let Some(field) = params.pointer_mut(path) else {
                panic!("{path} is not in the file");
            };
            *field = json!(1u64 << 40);
            let error = match ModelParams::from_json(&params.to_string()) {
                Ok(_) => panic!("{path} = 2^40 is accepted"),
                Err(error) => error.to_string(),
            };
            let name = path[1..].replace('/', ".");
            assert!(error.contains(&name), "{path}: {error}");
        }
    }
}
