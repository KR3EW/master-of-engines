//! One profile selects both paths. No implicit GPU selection or fallback.
use crate::model::{BackendArgs, BackendKind};
use moe_vk::{
    backend::VkOptions,
    prefill::f16::{attn::UnionOptions, pair::Choice},
};
use serde::Deserialize;
use serde_json::Value;

/// Most bytes the profile takes on the device. All buffers are system memory on this class of
/// machine (128 GB), so its free memory is the limit, not the size of a heap: about 103 GB
/// are available after the start of a server system; 16 GB of them stay free for everything
/// else and 2 GB go to the process itself. The load checks what is really free again.
const MAX_DEVICE_BYTES: u64 = 85_000_000_000;

pub const KEYS: &str = include_str!("radeon-8060s.keys");
/// What each of these modules reads and writes, for the check of barriers in `moe kernels`.
pub const ACCESS: &str = include_str!("radeon-8060s.access");
/// How far apart the rows of their matrix operands lie, for the check in `moe kernels`.
pub const ROWS: &str = include_str!("radeon-8060s.rows");
/// Where archives with the listed modules are published, if a version has one.
const RELEASES: &str = concat!(env!("CARGO_PKG_REPOSITORY"), "/releases");

/// Whether an error message is about the kernel cache of a profile.
pub fn is_cache_error(message: &str) -> bool {
    message.starts_with("kernel cache: ")
}

/// The message for an error of opening the backend. For a kernel cache that is
/// absent or does not match it says what to do.
pub fn open_error(e: moe_vk::Error) -> String {
    if !matches!(e, moe_vk::Error::KernelCache(_)) {
        return e.to_string();
    }
    format!(
        "{e}\n\
         The device profile runs only the exact modules this version of moe lists; nothing was \
         sent to the device.\n\
         Pass the directory with --kernel-cache. If a release has a matching cache, it is the \
         attachment moe-kernel-cache-radeon-8060s-*.tar.xz at {RELEASES}\n\
         A cache of another version does not fit, and compiling one yourself gives other bytes \
         with another glslc. Without a cache run moe without --device-profile (needs glslc). \
         See docs/device-profile.md."
    )
}

/// Finished conversations `moe serve` holds with a profile: the last one, and the most
/// valuable of those before it. The device has room for one more, the one in use.
pub const HELD: usize = 2;

/// Most threads of `load_readers`: each takes 16 MiB of memory while it reads.
const MAX_LOAD_READERS: usize = 32;

/// Name of the built-in profile.
pub const NAME: &str = "radeon-8060s";
const PRESET: &str = include_str!("radeon-8060s.json");

/// Row capacities of a prompt chunk the sealed inventory was walked for.
/// Rows of a rest that joins the last chunk with `prefill.sieve`.
const TAIL: u32 = 512;
const CHUNKS: [usize; 4] = [4096, 8192, 10240, 12288];

/// Rows up to which a chunk can have small expert tiles while longer ones do not
/// (`prefill.small_experts_rows`): between the lengths of the prompts `moe tune` reads, and below
/// the smallest chunk. The warm-up proves the kernels of the longer ones by a whole chunk.
pub const SMALL_LIMITS: [u32; 2] = [768, 3072];
/// Contexts the profile accepts.
pub const CONTEXTS: [u32; 7] = [8192, 16384, 20480, 24576, 32768, 49152, 65536];

fn f32_store() -> String {
    "f32".into()
}

/// Contexts the profile accepts with `--grow-context` only.
pub const GROWN: [u32; 4] = [131_072, 262_144, 524_288, 1_048_576];

/// What `write.fast` may name besides the preset, each on its own. All keep the bits but
/// `mul_add`, which gives others, the same at every number of rows.
pub const WRITE_CHOICES: &[(&str, &[&str])] = &[
    ("eight_rows", &["quad4", "quad8"]),
    ("gdp_waves", &["w32"]),
    ("head_scan", &["copy"]),
    ("head_rank", &["free"]),
    ("index_sieve", &["coarse"]),
    ("index_select", &["one"]),
    ("attn_uniform", &["cast"]),
    ("attn_fetch", &["together"]),
    ("mtp_context", &["rows"]),
    ("draft_order", &["chains"]),
    ("draft_group", &["kept", "together"]),
    ("draft_filter", &["free"]),
    ("moe_up", &["first"]),
    ("wave_load", &["ahead"]),
    ("expert_start", &["early", "all"]),
    ("host_read", &["lean"]),
    ("ahead", &["tables", "draft"]),
    ("mul_add", &["fma"]),
    ("weight_loads", &["stream"]),
];

/// The profile of this name, as JSON.
pub fn preset() -> Result<Value, String> {
    serde_json::from_str(PRESET).map_err(|e| e.to_string())
}

/// Name of the settings that [`settings`] lists for `--head-screen`.
pub const SCREENED: &str = "head-screen";
/// Beginning of the names of the settings with the image encoder; its form follows.
pub const SEEING: &str = "vision-";

/// Beginning of the names of the settings that [`settings`] lists for `--accuracy close`.
pub const CLOSE: &str = "close";
/// Names of the settings with the weights of `--accuracy fast` begin with this, and go on with the
/// name of the setting they repeat.
pub const FAST: &str = "accurate-";
/// The same for `--accuracy near`.
pub const NEAR: &str = "near-";

/// Name of the setting with `write.fast.weight_loads`, as a server starts it: with the weights of
/// `--accuracy fast` and the screened head. Other weights and other switches of the write path
/// share some of its kernels and keep the rest as they are ([`moe_vk::weight_loads`]).
pub const STREAM: &str = "accurate-weight-stream";

/// Everything the profile accepts, as name, profile text, context and chunk capacity: what the
/// list of modules must cover (`moe kernels`). The preset with every context and chunk, and every
/// alternative of the prompt path and of the write path once; alternatives whose kernels depend on
/// the context with every context.
pub fn settings() -> Result<Vec<(String, String, u32, usize)>, String> {
    let preset: Value = serde_json::from_str(PRESET).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    let mut add =
        |name: String, v: &Value, contexts: &[u32], chunks: &[usize]| -> Result<(), String> {
            let text = v.to_string();
            Profile::parse(&text).map_err(|e| format!("{name}: {e}"))?;
            for &context in contexts {
                for chunk in chunks.iter().filter(|c| (**c as u32) < context) {
                    if (context, *chunk) == (65536, 12288) && name != "compact" {
                        continue; // Cover this boundary with the smaller expert buffer below.
                    }
                    out.push((
                        format!("{name}/c{context}/p{chunk}"),
                        text.clone(),
                        context,
                        *chunk,
                    ));
                }
            }
            Ok(())
        };
    add("preset".into(), &preset, &CONTEXTS, &CHUNKS)?;
    // The preset without what can be switched off again; the alternatives below start from it.
    let mut plain = preset.clone();
    plain["prefill"]["sieve"] = false.into();
    plain["copy_rows"] = 4.into();
    plain["copy_edits"] = false.into();
    add("plain".into(), &plain, &CONTEXTS, &CHUNKS)?;
    // Growing memory: every start uses the kernels of its shorter classes too.
    // `--conversation-format` can ask for each format, whatever the preset has.
    for format in moe_vk::kvstore::StorePrecision::NAMES {
        let mut v = preset.clone();
        v["long_conversation_format"] = format.into();
        add(format!("grow-{format}"), &v, &GROWN, &CHUNKS[..1])?;
    }
    // `--accuracy close`: other formats, so other kernels, for the products of the trunk. Only with
    // the prompt and write path of the preset ([`BackendArgs::resolve_profile`]).
    add(format!("{CLOSE}-preset"), &preset, &CONTEXTS, &CHUNKS)?;
    // The one switch of the prompt path it goes with. The kernels that depend on the context are
    // those of `even-rows`.
    let mut even = preset.clone();
    even["prefill"]["even_rows"] = true.into();
    add(format!("{CLOSE}-even"), &even, &CONTEXTS[3..4], &CHUNKS)?;
    for format in moe_vk::kvstore::StorePrecision::NAMES {
        let mut v = preset.clone();
        v["long_conversation_format"] = format.into();
        add(format!("{CLOSE}-grow-{format}"), &v, &GROWN, &CHUNKS[..1])?;
    }
    plain["long_conversation_format"] = "f32".into();
    add("grow-plain".into(), &plain, &GROWN, &CHUNKS[..1])?;
    let mut live = preset.clone();
    live["prefill"]["pdense_live"] = true.into();
    live["prefill"]["moe_beside"] = true.into();
    live["prefill"]["gdp_beside"] = true.into();
    add("live".into(), &live, &CONTEXTS[3..4], &CHUNKS[..1])?;
    // The experts beside the mixer: alone, and with the switches that move the same steps.
    let mut early = preset.clone();
    early["prefill"]["experts_beside"] = true.into();
    add("early".into(), &early, &CONTEXTS[3..4], &CHUNKS)?;
    for key in ["pdense_live", "moe_beside", "gdp_beside", "dense_blocks"] {
        early["prefill"][key] = true.into();
    }
    add("early-live".into(), &early, &CONTEXTS[3..4], &CHUNKS)?;
    // Small expert tiles alone and beside what the other switches move.
    live["prefill"]["small_experts"] = true.into();
    add("live-small".into(), &live, &CONTEXTS[3..4], &CHUNKS[..1])?;
    live["prefill"]["even_rows"] = true.into();
    add("even-live".into(), &live, &CONTEXTS[3..4], &CHUNKS[..1])?;
    let mut small = preset.clone();
    small["prefill"]["small_experts"] = true.into();
    add("small".into(), &small, &CONTEXTS, &CHUNKS[..1])?;
    // Small tiles in short chunks only: the kernels of both forms, none of its own.
    let mut limit = preset.clone();
    limit["prefill"]["small_experts_rows"] = SMALL_LIMITS[1].into();
    add("small-limit".into(), &limit, &CONTEXTS[3..4], &CHUNKS[..1])?;
    for key in [
        "expert_space",
        "expert_lean",
        "expert_blocks",
        "even_rows",
        "dense_blocks",
        "pdense_live",
        "gdp_beside",
        "moe_beside",
        "half_gdp",
        "half_streams",
        "half_experts",
    ] {
        limit["prefill"][key] = true.into();
    }
    add(
        "small-limit-all".into(),
        &limit,
        &CONTEXTS[3..4],
        &CHUNKS[2..3],
    )?;
    // Other sources for all products of the prompt path; the attention kernels depend on the context.
    let mut even = preset.clone();
    even["prefill"]["even_rows"] = true.into();
    add("even-rows".into(), &even, &CONTEXTS, &CHUNKS[..1])?;
    even["prefill"]["expert_space"] = true.into();
    add("even-space".into(), &even, &CONTEXTS[3..4], &CHUNKS[..1])?;
    let mut space = preset.clone();
    space["prefill"]["expert_space"] = true.into();
    add("expert-space".into(), &space, &CONTEXTS[3..4], &CHUNKS)?;
    // Records packed from their pages: one kernel more, the same for every context.
    let mut pages = preset.clone();
    pages["prefill"]["direct_kv"] = true.into();
    add("direct-kv".into(), &pages, &CONTEXTS[3..4], &CHUNKS[..1])?;
    pages["long_conversation_format"] = "f32".into();
    add("grow-direct-kv".into(), &pages, &GROWN[..1], &CHUNKS[..1])?;
    // Fewer instructions per weight, and dense products from blocks: alone, with whatever moves the
    // same kernels, and beside the steps that cut a product.
    let mut v = preset.clone();
    v["prefill"]["expert_lean"] = true.into();
    v["prefill"]["dense_blocks"] = true.into();
    add("lean-blocks".into(), &v, &CONTEXTS[3..4], &CHUNKS)?;
    v["prefill"]["expert_space"] = true.into();
    v["prefill"]["even_rows"] = true.into();
    add("lean-even-space".into(), &v, &CONTEXTS[3..4], &CHUNKS[..1])?;
    let mut v = live.clone();
    v["prefill"]["expert_lean"] = true.into();
    v["prefill"]["dense_blocks"] = true.into();
    add("lean-live".into(), &v, &CONTEXTS[3..4], &CHUNKS[..1])?;
    v["prefill"]["even_rows"] = false.into();
    add("lean-live-odd".into(), &v, &CONTEXTS[3..4], &CHUNKS[..1])?;
    // The attention of the write path with fewer waits, on both of its kernels.
    for name in ["std", "cast"] {
        let mut v = preset.clone();
        if name != "std" {
            v["write"]["fast"]["attn_uniform"] = name.into();
        }
        v["write"]["fast"]["attn_fetch"] = "together".into();
        add(format!("fetch-{name}"), &v, &CONTEXTS, &CHUNKS[..1])?;
    }
    // `--head-screen`: other kernels of the head, which depend on how it is read and rounded.
    add(SCREENED.into(), &preset, &CONTEXTS[3..4], &CHUNKS[..1])?;
    for (scan, fused) in [(true, false), (false, true), (true, true)] {
        let mut v = preset.clone();
        if scan {
            v["write"]["fast"]["head_scan"] = "copy".into();
        }
        if fused {
            v["write"]["fast"]["mul_add"] = "fma".into();
        }
        let name = format!("{SCREENED}-{}{}", u8::from(scan), u8::from(fused));
        add(name, &v, &CONTEXTS[3..4], &CHUNKS[..1])?;
    }
    // `top_k` and `top_p` from the screened head: kernels of its own beside all of these.
    let mut v = preset.clone();
    v["write"]["fast"]["head_rank"] = "free".into();
    add(
        format!("{SCREENED}-rank"),
        &v,
        &CONTEXTS[3..4],
        &CHUNKS[..1],
    )?;
    // Switches that shape the same kernels, in every combination: a user may choose any of
    // them. First the dense and the expert products of the prompt path. The two groups have no
    // kernel in common, so one setting serves both.
    let experts: [&[&str]; 6] = [
        &[],
        &["expert_lean"],
        &["expert_space"],
        &["small_experts"],
        &["expert_lean", "expert_space"],
        &["expert_lean", "small_experts"],
    ];
    for bits in 0..16usize {
        let mut v = preset.clone();
        let dense = ["dense_blocks", "pdense_live", "gdp_beside", "even_rows"];
        let on = dense.iter().enumerate().filter(|(i, _)| bits >> i & 1 == 1);
        for key in on.map(|(_, key)| key).chain(experts[bits % 8 % 6]) {
            v["prefill"][key] = true.into();
        }
        let name = format!("prompt-cross-{bits:04b}");
        add(name, &v, &CONTEXTS[3..4], &CHUNKS)?;
    }
    // FP16 between the kernels of the prompt path, with everything that shapes the same dense
    // products. The two switches have no kernel in common, nor with those of the experts, so both
    // at once cover each alone.
    for bits in 0..16usize {
        let mut v = preset.clone();
        let dense = ["dense_blocks", "pdense_live", "gdp_beside", "even_rows"];
        let on = dense.iter().enumerate().filter(|(i, _)| bits >> i & 1 == 1);
        let half = ["half_gdp", "half_streams"];
        for key in on.map(|(_, key)| key).chain(&half) {
            v["prefill"][key] = true.into();
        }
        let name = format!("half-cross-{bits:04b}");
        add(name, &v, &CONTEXTS[3..4], &CHUNKS)?;
    }
    // Activations in blocks, with everything that shapes the first product of the experts.
    for (i, more) in experts.iter().enumerate() {
        for even in [false, true] {
            let mut v = preset.clone();
            for key in more.iter().chain(&["expert_blocks"]) {
                v["prefill"][key] = true.into();
            }
            v["prefill"]["even_rows"] = even.into();
            let name = format!("blocks-cross-{i}{}", u8::from(even));
            add(name, &v, &CONTEXTS[3..4], &CHUNKS[..1])?;
        }
    }
    // The buffer between the expert products without the place nobody uses. Beside the spare values
    // the first product is another one, so with everything that shapes it; without them both
    // are the usual ones.
    let mut v = preset.clone();
    v["prefill"]["compact_experts"] = true.into();
    add("compact".into(), &v, &CONTEXTS[3..4], &CHUNKS)?;
    add("compact".into(), &v, &[65536], &[12288])?;
    v["prefill"]["expert_space"] = true.into();
    for bits in 0..8usize {
        let mut v = v.clone();
        for (i, key) in ["expert_lean", "expert_blocks", "even_rows"]
            .iter()
            .enumerate()
        {
            v["prefill"][*key] = (bits >> i & 1 == 1).into();
        }
        let name = format!("compact-cross-{bits:03b}");
        add(name, &v, &CONTEXTS[3..4], &CHUNKS[..1])?;
    }
    // The same for the outputs of the experts, with everything that shapes their second product.
    for (i, more) in experts.iter().enumerate() {
        let mut v = preset.clone();
        for key in more.iter().chain(&["half_experts"]) {
            v["prefill"][key] = true.into();
        }
        add(
            format!("half-experts-{i}"),
            &v,
            &CONTEXTS[3..4],
            &CHUNKS[..1],
        )?;
        v["prefill"]["even_rows"] = true.into();
        let name = format!("half-experts-{i}-even");
        add(name, &v, &CONTEXTS[3..4], &CHUNKS[..1])?;
    }
    // Then the products of the write path.
    for eight in [None, Some("quad4"), Some("quad8")] {
        for bits in 0..8 {
            let mut v = preset.clone();
            let fast = &mut v["write"]["fast"];
            if let Some(name) = eight {
                fast["eight_rows"] = name.into();
            }
            for (i, (key, name)) in [
                ("moe_up", "first"),
                ("mul_add", "fma"),
                ("mtp_context", "rows"),
            ]
            .into_iter()
            .enumerate()
            {
                if bits >> i & 1 == 1 {
                    fast[key] = name.into();
                }
            }
            let name = format!("write-cross-{}-{bits:03b}", eight.unwrap_or("std"));
            add(name, &v, &CONTEXTS[3..4], &CHUNKS[..1])?;
        }
    }
    // The experts beside the projections, which then have kernels of their own: with everything
    // that shapes those.
    for (i, more) in [
        &[][..],
        &[("eight_rows", "quad4")],
        &[("eight_rows", "quad8"), ("moe_up", "first")],
        &[("gdp_waves", "w32")],
        &[("mul_add", "fma")],
        &[("mul_add", "fma"), ("eight_rows", "quad4")],
        &[("mul_add", "fma"), ("eight_rows", "quad8")],
        &[("mul_add", "fma"), ("gdp_waves", "w32")],
    ]
    .into_iter()
    .enumerate()
    {
        let mut v = preset.clone();
        let fast = &mut v["write"]["fast"];
        fast["expert_start"] = "early".into();
        for (key, name) in more {
            fast[*key] = (*name).into();
        }
        let name = format!("expert-start-{i}");
        add(name, &v, &CONTEXTS[3..4], &CHUNKS[..1])?;
    }
    // The same in passes of two to four rows, with everything that shapes their products.
    for (i, more) in [
        &[][..],
        &[("moe_up", "first"), ("eight_rows", "quad8")],
        &[("wave_load", "ahead")],
        &[("wave_load", "ahead"), ("gdp_waves", "w32")],
        &[("mul_add", "fma")],
        &[("mul_add", "fma"), ("gdp_waves", "w32")],
    ]
    .into_iter()
    .enumerate()
    {
        let mut v = preset.clone();
        let fast = &mut v["write"]["fast"];
        fast["expert_start"] = "all".into();
        for (key, name) in more {
            fast[*key] = (*name).into();
        }
        let name = format!("expert-start-all-{i}");
        add(name, &v, &CONTEXTS[3..4], &CHUNKS[..1])?;
    }
    // The wave tiles that load ahead, with what else shapes them.
    let mut v = preset.clone();
    v["write"]["fast"]["wave_load"] = "ahead".into();
    add("wave-load".into(), &v, &CONTEXTS[3..4], &CHUNKS[..1])?;
    v["write"]["fast"]["moe_up"] = "first".into();
    add("wave-load-up".into(), &v, &CONTEXTS[3..4], &CHUNKS[..1])?;
    // The selection of the indexer in one kernel, which has the context in its text. Longer contexts
    // keep the separate ones.
    let mut v = preset.clone();
    v["write"]["fast"]["index_select"] = "one".into();
    add("index-select".into(), &v, &CONTEXTS, &CHUNKS[..1])?;
    // The sieve of the indexer, which only long contexts in F32 have.
    let mut v = preset.clone();
    v["long_conversation_format"] = "f32".into();
    v["write"]["fast"]["index_sieve"] = "coarse".into();
    add("grow-f32-sieve".into(), &v, &GROWN, &CHUNKS[..1])?;
    // And the attention, whose kernels depend on the context and on the format of growing
    // memory as well.
    for (uniform, fetch) in [(true, false), (false, true), (true, true)] {
        let mut v = preset.clone();
        if uniform {
            v["write"]["fast"]["attn_uniform"] = "cast".into();
        }
        if fetch {
            v["write"]["fast"]["attn_fetch"] = "together".into();
        }
        let flags = format!("{}{}", u8::from(uniform), u8::from(fetch));
        for format in moe_vk::kvstore::StorePrecision::NAMES {
            v["long_conversation_format"] = format.into();
            add(
                format!("grow-{format}-attention-{flags}"),
                &v,
                &GROWN,
                &CHUNKS[..1],
            )?;
        }
    }
    for format in moe_vk::kvstore::StorePrecision::NAMES {
        let mut v = preset.clone();
        v["long_conversation_format"] = format.into();
        v["prefill"]["even_rows"] = true.into();
        add(format!("grow-{format}-even"), &v, &GROWN, &CHUNKS[..1])?;
    }
    // `--vision`: the encoder in both forms, and the two kernels of the text model that read
    // embeddings.
    for form in ["exact", "fast"] {
        add(
            format!("{SEEING}{form}"),
            &preset,
            &CONTEXTS[3..4],
            &CHUNKS[..1],
        )?;
    }
    // The three switches on top of the packed operands: alone and together. The attention kernels
    // of `attn_merged` depend on the context.
    for (wide, merged, fold, contexts) in [
        (true, false, true, &CONTEXTS[..]),
        (false, true, true, &CONTEXTS[3..4]),
        (true, true, false, &CONTEXTS[3..4]),
        (false, false, false, &CONTEXTS[3..4]),
    ] {
        let mut v = plain.clone();
        for (key, on) in [
            ("pdense_wide", wide),
            ("attn_merged", merged),
            ("gdp_fold", fold),
        ] {
            v["prefill"][key] = on.into();
        }
        let on = |b: bool| if b { '1' } else { '0' };
        let flags: String = [wide, merged, fold].map(on).iter().collect();
        add(format!("switches-{flags}"), &v, contexts, &CHUNKS[..1])?;
        v["prefill"]["even_rows"] = true.into();
        add(format!("switches-{flags}-even"), &v, contexts, &CHUNKS[..1])?;
    }
    let mut v = preset.clone();
    v["copy_blocks"] = true.into();
    add("switches-blocks".into(), &v, &CONTEXTS[3..4], &CHUNKS[..1])?;
    for name in ["quad4", "quad8"] {
        let mut v = preset.clone();
        v["write"]["fast"]["eight_rows"] = name.into();
        add(format!("eight-{name}"), &v, &CONTEXTS[3..4], &CHUNKS[..1])?;
        v["write"]["fast"]["gdp_waves"] = "w32".into();
        add(
            format!("eight-{name}-waves"),
            &v,
            &CONTEXTS[3..4],
            &CHUNKS[..1],
        )?;
    }
    let mut v = preset.clone();
    v["write"]["fast"]["head_scan"] = "copy".into();
    v["write"]["fast"]["attn_uniform"] = "cast".into();
    add("load-once".into(), &v, &CONTEXTS, &CHUNKS[..1])?;
    // The draft context by kernels for the rows of the pass.
    let mut v = preset.clone();
    v["write"]["fast"]["mtp_context"] = "rows".into();
    add("context-rows".into(), &v, &CONTEXTS, &CHUNKS[..1])?;
    // The draft step in two chains, and the routed product beside the shared expert.
    for (name, key, value) in [
        ("draft-chains", "draft_order", "chains"),
        ("up-first", "moe_up", "first"),
        ("draft-group", "draft_group", "together"),
        ("gdp-waves", "gdp_waves", "w32"),
    ] {
        let mut v = preset.clone();
        v["write"]["fast"][key] = value.into();
        add(name.into(), &v, &CONTEXTS, &CHUNKS[..1])?;
    }
    // These with the small expert tiles, then with every other switch that moves stages or
    // chooses their kernels, with two roundings per weight and with one.
    let mut v = small.clone();
    v["write"]["fast"]["draft_order"] = "chains".into();
    v["write"]["fast"]["moe_up"] = "first".into();
    add("together".into(), &v, &CONTEXTS[3..4], &CHUNKS)?;
    for key in ["pdense_live", "moe_beside", "gdp_beside"] {
        v["prefill"][key] = true.into();
    }
    v["join"] = true.into();
    for (key, name) in [
        ("mtp_context", "rows"),
        ("head_scan", "copy"),
        ("attn_uniform", "cast"),
        ("eight_rows", "quad8"),
    ] {
        v["write"]["fast"][key] = name.into();
    }
    add("all-on".into(), &v, &CONTEXTS[3..4], &CHUNKS[..1])?;
    v["write"]["fast"]["mul_add"] = "fma".into();
    add("fma-all-on".into(), &v, &CONTEXTS[3..4], &CHUNKS[..1])?;
    // The kernel between a draft and the pass behind it.
    let mut v = preset.clone();
    v["join"] = true.into();
    add("switches-join".into(), &v, &CONTEXTS[3..4], &CHUNKS[..1])?;
    // The two between a pass and the draft behind it.
    let mut v = preset.clone();
    v["write"]["fast"]["ahead"] = "draft".into();
    add("draft-behind".into(), &v, &CONTEXTS[3..4], &CHUNKS[..1])?;
    // The products of the write path with one rounding per weight.
    let mut v = preset.clone();
    v["write"]["fast"]["mul_add"] = "fma".into();
    add("switches-fma".into(), &v, &CONTEXTS[3..4], &CHUNKS[..1])?;
    // The same modules of the GDP input in waves of 32 lanes.
    let mut waves = v.clone();
    waves["write"]["fast"]["gdp_waves"] = "w32".into();
    add("fma-waves".into(), &waves, &CONTEXTS[3..4], &CHUNKS[..1])?;
    v["write"]["fast"]["mtp_context"] = "rows".into();
    add("fma-context".into(), &v, &CONTEXTS[3..4], &CHUNKS[..1])?;
    for name in ["quad4", "quad8"] {
        v["write"]["fast"]["eight_rows"] = name.into();
        add(format!("fma-{name}"), &v, &CONTEXTS[3..4], &CHUNKS[..1])?;
    }
    // The draft step for several conversations with what shapes its kernels.
    for bits in 0..8 {
        let mut v = preset.clone();
        let fast = &mut v["write"]["fast"];
        fast["draft_group"] = "together".into();
        for (i, (key, name)) in [
            ("mul_add", "fma"),
            ("attn_uniform", "cast"),
            ("attn_fetch", "together"),
        ]
        .into_iter()
        .enumerate()
        {
            if bits >> i & 1 == 1 {
                fast[key] = name.into();
            }
        }
        add(
            format!("group-cross-{bits:03b}"),
            &v,
            &CONTEXTS[3..4],
            &CHUNKS[..1],
        )?;
    }
    // Prompt path: pair, packed operands, then ppair, resident, next, pmix. The attention kernels
    // depend on the context and on the packed operands, not on the other choices.
    for (pair, x, [ppair, resident, next, pmix], contexts) in [
        ("h128x", true, [true, true, true, false], &CONTEXTS[3..4]),
        ("h128r", true, [true, true, true, false], &CONTEXTS[3..4]),
        ("h128x", false, [true, true, true, false], &CONTEXTS[..]),
        (
            "h128x",
            false,
            [false, false, false, false],
            &CONTEXTS[3..4],
        ),
        ("h128x", false, [true, false, false, false], &CONTEXTS[3..4]),
        ("h128x", false, [true, true, false, false], &CONTEXTS[3..4]),
        ("h128x", false, [false, true, true, false], &CONTEXTS[3..4]),
        ("s96", false, [false, false, false, false], &CONTEXTS[3..4]),
        ("s96", false, [false, false, false, true], &CONTEXTS[3..4]),
    ] {
        let mut v = plain.clone();
        let p = &mut v["prefill"];
        p["pair"] = pair.into();
        for (key, on) in [
            ("pdense_x", x),
            ("ppair", ppair),
            ("resident", resident),
            ("next", next),
            ("pmix", pmix),
        ] {
            p[key] = on.into();
        }
        if !x {
            for key in ["pdense_wide", "attn_merged", "gdp_fold"] {
                p[key] = false.into();
            }
        }
        let on = |b: bool| if b { '1' } else { '0' };
        let flags: String = [x, ppair, resident, next, pmix].map(on).iter().collect();
        let name = format!("prompt-{pair}-{flags}");
        add(name.clone(), &v, contexts, &CHUNKS[..1])?;
        v["prefill"]["even_rows"] = true.into();
        add(format!("{name}-even"), &v, contexts, &CHUNKS[..1])?;
    }
    // Write path: the preset, whose kernels for wide passes come all together, then without
    // them the kernels for three rows or the expert products of two rows, each in both orders,
    // and the choices that can be left out.
    let two_rows: Value =
        serde_json::from_str(include_str!("radeon-8060s.write.json")).map_err(|e| e.to_string())?;
    let layer = |text: &str| serde_json::from_str::<Value>(text).map_err(|e| e.to_string());
    let rows3 = layer(include_str!("radeon-8060s.rows3.json"))?;
    let wide = layer(include_str!("radeon-8060s.wide.json"))?;
    let experts = [
        ("preset", true),
        ("wide", true),
        ("rows3", true),
        ("rows3", false),
        ("weave", true),
        ("weave", false),
        ("r3", false),
        ("plain", false),
    ];
    for (expert, chains) in experts {
        for panel in [Some("32768"), Some("16384"), None] {
            for [state, input, rows] in [
                [true; 3],
                [false, true, true],
                [true, false, false],
                [false; 3],
            ] {
                if panel.is_some() && !rows {
                    continue; // The panel serves the one-row draft chain only.
                }
                let whole = matches!(expert, "preset" | "wide");
                if whole && !(state && input && rows) {
                    continue;
                }
                let mut v = plain.clone();
                if expert != "preset" {
                    v["write"] = two_rows.clone();
                }
                let layers: &[&Value] = match expert {
                    "wide" => &[&rows3, &wide],
                    "rows3" => &[&rows3],
                    _ => &[],
                };
                for entries in layers.iter().filter_map(|l| l.as_object()).flatten() {
                    if let (Some(into), Some(more)) =
                        (v["write"][entries.0].as_object_mut(), entries.1.as_object())
                    {
                        into.extend(more.clone());
                    }
                }
                if expert == "plain" {
                    v["write"]["expert"]["2"] = "t64+dg2-live-mix".into();
                    v["write"]["expert"]["4"] = "t64+dg2-live-mix".into();
                    if let Some(forms) = v["write"]["dense_by_form"].as_object_mut() {
                        forms.retain(|key, _| !key.contains("/m"));
                    }
                } else if expert == "r3" {
                    v["write"]["expert"]["2"] = "t64+dg2-live-mix-r3".into();
                }
                if let Some(fast) = v["write"]["fast"].as_object_mut() {
                    match chains {
                        _ if whole => None,
                        true => fast.insert("decode_order".into(), "chains".into()),
                        false => fast.remove("decode_order"),
                    };
                    for (key, on) in [
                        ("gdp_state", state),
                        ("gdp_input", input),
                        ("draft_rows", rows),
                    ] {
                        if !on {
                            fast.remove(key);
                        }
                    }
                    match panel {
                        Some(n) => fast.insert("draft_panel".into(), n.into()),
                        None => fast.remove("draft_panel"),
                    };
                }
                if panel.is_none() {
                    // Nothing backs the short list up without the panel.
                    v["keep_shortlist"] = false.into();
                }
                v["chain"] = rows.into();
                let on = |b: bool| if b { '1' } else { '0' };
                let flags: String = [state, input, rows].map(on).iter().collect();
                let order = if chains { "chains" } else { "plain" };
                let name = format!("write-{expert}-{order}-{}-{flags}", panel.unwrap_or("none"));
                // The attention kernel of the narrow passes depends on the context, on no other
                // choice here; the preset has another one.
                let every = (expert, chains, panel) == ("rows3", true, Some("32768"));
                let contexts = if every && state && input {
                    &CONTEXTS[..]
                } else {
                    &CONTEXTS[3..4]
                };
                add(name, &v, contexts, &CHUNKS[..1])?;
            }
        }
    }
    // `--accuracy fast` and `near`: some matrices have another format, whose kernels depend on the
    // switches but not on the context, the chunk or the format of the memory. So every profile
    // above once.
    let mut seen = std::collections::BTreeSet::new();
    let own = [CLOSE, SCREENED, SEEING];
    let base: Vec<_> = out
        .iter()
        .filter(|(name, ..)| !own.iter().any(|p| name.starts_with(p)))
        .filter(|(_, text, ..)| seen.insert(text.clone()))
        .map(|(name, text, ..)| (name.clone(), text.clone()))
        .collect();
    for prefix in [FAST, NEAR] {
        out.extend(base.iter().map(|(name, text)| {
            let name = format!("{prefix}{name}");
            (name, text.clone(), CONTEXTS[3], CHUNKS[0])
        }));
    }
    let mut v = preset.clone();
    v["write"]["fast"]["weight_loads"] = "stream".into();
    let (text, context, chunk) = (v.to_string(), CONTEXTS[3], CHUNKS[0]);
    Profile::parse(&text).map_err(|e| format!("{STREAM}: {e}"))?;
    out.push((
        format!("{STREAM}/c{context}/p{chunk}"),
        text,
        context,
        chunk,
    ));
    Ok(out)
}
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    pub draft: usize,
    /// Choose between one and two draft rows in every pass (with `draft` 2).
    #[serde(default)]
    pub one_or_two: bool,
    /// Rows of a pass that verifies text copied from the conversation; 0: off.
    #[serde(default)]
    pub copy_rows: usize,
    /// Propose a change again where the copied text has the same tokens.
    #[serde(default)]
    pub copy_edits: bool,
    /// Verify long copies in blocks on the prompt path; can change single tokens.
    #[serde(default)]
    pub copy_blocks: bool,
    /// Never switch the draft short list off: the panel of frequent rows backs it up.
    #[serde(default)]
    pub keep_shortlist: bool,
    pub chain: bool,
    /// Hand a draft of one step over together with the pass behind it.
    #[serde(default)]
    pub join: bool,
    pub direct: bool,
    /// Fold write passes into the fewest submissions the admission proves.
    #[serde(default)]
    pub one: bool,
    /// Give a folded plan two clean series in a row and a second round to prove itself.
    #[serde(default)]
    patient_rehearsal: bool,
    /// Make the buffers of the prompt path before the memory of the conversations.
    #[serde(default)]
    prefill_first: bool,
    /// Wake one core for a moment every few milliseconds while the GPU computes.
    #[serde(default)]
    awake: Option<Awake>,
    /// Microseconds before the expected end of a pass from which on the waiting thread asks
    /// instead of sleeping; 0: never.
    #[serde(default)]
    final_stretch_us: u32,
    /// Threads that read the weight files in order ahead of their use; 0: none.
    #[serde(default)]
    load_readers: usize,
    /// `--head-screen` in the default directory.
    #[serde(default)]
    pub head_screen: bool,
    /// Number format of the keys and values of conversations: `f32`, `f16` or `fp8`.
    #[serde(default = "f32_store")]
    conversation_format: String,
    /// The same with `--grow-context`, where conversations get long; without it as above.
    #[serde(default)]
    long_conversation_format: Option<String>,
    prefill: Prompt,
    write: serde_json::Value,
}
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
struct Prompt {
    chunk: usize,
    pair: String,
    ppair: bool,
    resident: bool,
    next: bool,
    pmix: bool,
    #[serde(default)]
    pdense_x: bool,
    /// Taller tiles for the resident dense products.
    #[serde(default)]
    pdense_wide: bool,
    /// Leave out the empty rows of the last tile of a dense product.
    #[serde(default)]
    pdense_live: bool,
    /// Convolution and state of a GDP layer beside its input product, some rows behind.
    #[serde(default)]
    gdp_beside: bool,
    /// The shared expert of a layer beside its routed experts.
    #[serde(default)]
    moe_beside: bool,
    /// The first product of the routed experts beside the mixer in front of them.
    #[serde(default)]
    experts_beside: bool,
    /// Expert tiles of few rows with the arithmetic of the write path.
    #[serde(default)]
    small_experts: bool,
    /// The same in chunks of at most this many rows only, one of [`SMALL_LIMITS`]; longer chunks
    /// have the experts the other switches ask for. 0: as `small_experts` says.
    #[serde(default)]
    small_experts_rows: u32,
    /// Attention with merged weight sums and spaced rows (`p64m` instead of `p64`).
    #[serde(default)]
    attn_merged: bool,
    /// GDP preparation in one pass over the rows.
    #[serde(default)]
    gdp_fold: bool,
    /// Long prompts: indexer scores through the matrix instructions as a sieve with the exact
    /// lists, and a short rest read with the chunk before it. No output bit depends on it.
    #[serde(default)]
    sieve: bool,
    /// Spare values between the packed inner rows of the experts. No output bit depends on it.
    #[serde(default)]
    expert_space: bool,
    /// Only the packed inner rows between expert products. The sums are unchanged for fixed
    /// weights, but the memory saved can make a different recipe fit.
    #[serde(default)]
    compact_experts: bool,
    /// Expert products with fewer instructions per weight. No output bit depends on it.
    #[serde(default)]
    expert_lean: bool,
    /// Activations of the first expert product in blocks of 16 x 16. No output bit depends on it.
    #[serde(default)]
    expert_blocks: bool,
    /// Dense products straight from weights in blocks of 16 x 16. No output bit depends on it.
    #[serde(default)]
    dense_blocks: bool,
    /// Rows of the staged matrix operands a multiple of 16 bytes apart. No output bit depends on it.
    #[serde(default)]
    even_rows: bool,
    /// The projections of the GDP layers between their kernels as FP16. Rounds differently.
    #[serde(default)]
    half_gdp: bool,
    /// The residual streams and what is added to them as FP16. Rounds differently.
    #[serde(default)]
    half_streams: bool,
    /// The outputs of the routed experts as FP16 until they are added. Rounds differently.
    #[serde(default)]
    half_experts: bool,
    /// Keys and values of earlier positions packed straight from their pages. No output bit
    /// depends on it.
    #[serde(default)]
    direct_kv: bool,
}
/// See [`moe_vk::stir::Stir`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
struct Awake {
    awake_us: u32,
    every_us: u32,
}

/// Most of `final_stretch_us`: asking keeps a core busy.
pub const MAX_STRETCH_US: u32 = 5000;

impl Profile {
    /// The final stretch of the profile, in microseconds.
    pub fn final_stretch(&self) -> u32 {
        self.final_stretch_us
    }

    /// The switches of the prompt path that are on and round differently: rows read with one of
    /// them are other rows.
    pub fn rounding_prompts(&self) -> Vec<String> {
        let p = &self.prefill;
        let all = [
            ("small_experts", p.small_experts),
            ("half_gdp", p.half_gdp),
            ("half_streams", p.half_streams),
            ("half_experts", p.half_experts),
        ];
        let on = all.iter().filter(|s| s.1).map(|s| s.0.to_owned());
        // Another limit rounds other rows.
        let limit = Some(p.small_experts_rows).filter(|n| *n > 0);
        on.chain(limit.map(|n| format!("small_experts_rows={n}")))
            .collect()
    }

    /// The draft policy of the profile, by its name.
    pub fn policy(&self) -> String {
        if self.one_or_two {
            "1-2".into()
        } else {
            self.draft.to_string()
        }
    }
    #[cfg(test)]
    pub fn from_value(v: &Value) -> Result<Self, String> {
        Self::parse(&v.to_string())
    }
    fn parse(text: &str) -> Result<Self, String> {
        let v: Self = serde_json::from_str(text).map_err(|e| format!("device profile: {e}"))?;
        let p = &v.prefill;
        if p.small_experts && p.expert_space {
            return Err(
                "device profile: small_experts does not go with expert_space: the small \
                        expert kernels read the rows without the spare values"
                    .into(),
            );
        }
        if p.small_experts && p.compact_experts {
            return Err(
                "device profile: small_experts does not go with compact_experts: the small \
                        expert kernels keep their rows in the place it gives up"
                    .into(),
            );
        }
        for (other, on) in [
            ("small_experts", p.small_experts),
            ("compact_experts", p.compact_experts),
        ] {
            if on && p.small_experts_rows > 0 {
                return Err(format!(
                    "device profile: small_experts_rows does not go with {other}"
                ));
            }
        }
        if !(1..=3).contains(&v.draft)
            || (v.one_or_two && v.draft != 2)
            || !matches!(v.copy_rows, 0 | 2..=4 | 8)
            || ((v.copy_edits || v.copy_blocks) && v.copy_rows == 0)
            || v.final_stretch_us > MAX_STRETCH_US
            // The list has the kernels of the others with growing memory only.
            || v.conversation_format != "f32"
            || (v.keep_shortlist && v.write["fast"].get("draft_panel").is_none())
            || !CHUNKS.contains(&p.chunk)
            || !matches!(p.pair.as_str(), "s96" | "h128x" | "h128r" | "h128v")
            || (matches!(p.pair.as_str(), "h128r" | "h128v") && !p.pdense_x)
            || (p.pdense_x && !(p.pair != "s96" && p.next && p.ppair && !p.pmix))
            || (p.next && !p.resident)
            || ((p.pdense_wide || p.attn_merged || p.gdp_fold) && !p.pdense_x)
            || (p.pdense_live && !p.pdense_wide)
            || (p.dense_blocks && !p.pdense_wide)
            || ((p.expert_lean || p.expert_blocks) && p.pair != "h128v")
            || (p.moe_beside && !p.pdense_x)
            || (p.expert_space && p.pair != "h128v")
            || (p.compact_experts && p.pair != "h128v")
            || ((p.gdp_beside || p.experts_beside) && !(p.pdense_wide && p.gdp_fold))
            || ((p.small_experts || p.small_experts_rows > 0) && !p.pdense_x)
            || (p.small_experts_rows > 0 && !SMALL_LIMITS.contains(&p.small_experts_rows))
            || (p.half_gdp && !(p.pdense_wide && p.gdp_fold))
            || (p.half_streams && !p.pdense_x)
            || (p.half_experts && !(p.pdense_x && p.pair == "h128v" && !p.pmix))
        {
            return Err("unsupported device profile".into());
        }
        // The sealed inventory covers the preset and its measured alternatives,
        // not arbitrary kernels from a user-supplied tuning document.
        // The choices below start from the two-row settings without them.
        let mut allowed: serde_json::Value =
            serde_json::from_str(include_str!("radeon-8060s.write.json"))
                .map_err(|e| e.to_string())?;
        let fast = &v.write["fast"];
        for opt in ["gdp_state", "gdp_input", "draft_rows", "draft_panel"] {
            if fast.get(opt).is_none() {
                allowed["fast"]
                    .as_object_mut()
                    .ok_or("invalid fast profile")?
                    .remove(opt);
            }
        }
        if v.write["expert"]["2"] == "t64+dg2-live-mix" {
            for rows in ["2", "4"] {
                allowed["expert"][rows] = "t64+dg2-live-mix".into();
            }
            allowed["dense_by_form"]
                .as_object_mut()
                .ok_or("invalid dense profile")?
                .retain(|key, _| !key.contains("/m"));
        }
        if v.write["expert"]["2"] == "t64+dg2-live-mix-r3" {
            allowed["expert"]["2"] = "t64+dg2-live-mix-r3".into();
        }
        // The kernels for three rows and what comes with them: all of them or none.
        if v.write["expert"]["4"] == "t64+dg2-live-mix-weave-r3" {
            let more: serde_json::Value =
                serde_json::from_str(include_str!("radeon-8060s.rows3.json"))
                    .map_err(|e| e.to_string())?;
            for part in ["expert", "fast", "dense_by_form"] {
                let into = allowed[part].as_object_mut().ok_or("invalid profile")?;
                for (key, value) in more[part].as_object().ok_or("invalid profile")? {
                    into.insert(key.clone(), value.clone());
                }
            }
        }
        if fast.get("decode_order").is_some_and(|o| o == "chains") {
            allowed["fast"]["decode_order"] = "chains".into();
        }
        // The kernels and the order for passes of up to eight rows: all of them or none, and
        // only on top of those for three.
        if v.write["expert"]["8"] == "t64+dg2-live-mix-weave-wide" {
            for text in [
                include_str!("radeon-8060s.rows3.json"),
                include_str!("radeon-8060s.wide.json"),
            ] {
                let more: serde_json::Value =
                    serde_json::from_str(text).map_err(|e| e.to_string())?;
                for (part, entries) in more.as_object().ok_or("invalid profile")? {
                    let into = allowed[part].as_object_mut().ok_or("invalid profile")?;
                    for (key, value) in entries.as_object().ok_or("invalid profile")? {
                        into.insert(key.clone(), value.clone());
                    }
                }
            }
        }
        for (key, names) in WRITE_CHOICES {
            if let Some(name) = names
                .iter()
                .find(|n| fast.get(key).is_some_and(|o| o == **n))
            {
                allowed["fast"][key] = (*name).into();
            }
        }
        // The kernels that hold the activations for two and three rows as well: all of them,
        // on top of those for up to eight.
        if fast.get("gdp_input").is_some_and(|k| k == "tile-any") {
            let more: serde_json::Value =
                serde_json::from_str(include_str!("radeon-8060s.any.json"))
                    .map_err(|e| e.to_string())?;
            for (part, entries) in more.as_object().ok_or("invalid profile")? {
                let into = allowed[part].as_object_mut().ok_or("invalid profile")?;
                for (key, value) in entries.as_object().ok_or("invalid profile")? {
                    into.insert(key.clone(), value.clone());
                }
            }
        }
        if let Some(panel) = fast.get("draft_panel")
            && (panel == "16384" || panel == "32768")
        {
            allowed["fast"]["draft_panel"] = panel.clone();
        }
        if v.write != allowed || v.chain != fast.get("draft_rows").is_some() {
            return Err("unplanned write settings for the sealed device profile".into());
        }
        Ok(v)
    }
    /// Number format of the conversation stores.
    pub fn conversation_format(&self) -> &str {
        &self.conversation_format
    }

    /// The same for conversations that grow.
    pub fn long_conversation_format(&self) -> &str {
        self.long_conversation_format
            .as_ref()
            .unwrap_or(&self.conversation_format)
    }

    pub fn configure(&self, o: &mut VkOptions) -> Result<(), String> {
        let tuning = moe_vk::kernel_choice::KernelTuning::from_json(&self.write)
            .map_err(|e| e.to_string())?;
        o.kernels = Some(tuning);
        // Price the write path separately from prefill. Keep a full bundle
        // below the byte capacity of the generic request planner.
        o.cost.weight_bytes_per_s = 26e9;
        // A release cache may be mounted read-only. Do not mix driver-private
        // pipeline blobs with the portable verified modules.
        o.device.pipeline_cache_file = None;
        o.patient_rehearsal = self.patient_rehearsal;
        o.prefill_first = self.prefill_first;
        o.device.stir = self.awake.map(|a| moe_vk::stir::Stir {
            awake_us: a.awake_us,
            every_us: a.every_us,
        });
        o.device.final_stretch_us = self.final_stretch_us;
        o.load.readers = self.load_readers.min(MAX_LOAD_READERS);
        o.store_precision = moe_vk::kvstore::StorePrecision::from_name(&self.conversation_format)
            .ok_or("device profile: conversation_format")?;
        o.max_conversations = HELD as u32 + 1;
        // All their pages in one buffer, as large as the memory plan counts them: the write
        // path attends directly to one or two buffers only.
        o.pages_per_buffer = o.max_context.div_ceil(o.page_tokens.max(1)) * o.max_conversations;
        let p = &mut o.prefill;
        p.attn_union = Some(UnionOptions::parse(if self.prefill.attn_merged {
            "4,256,p64m"
        } else {
            "4,256,p64"
        })?);
        p.pdense_wide = self.prefill.pdense_wide;
        p.pdense_live = self.prefill.pdense_live;
        p.moe_beside = self.prefill.moe_beside;
        p.experts_beside = self.prefill.experts_beside;
        p.gdp_beside = self.prefill.gdp_beside;
        p.small_experts = self.prefill.small_experts;
        p.small_experts_rows = self.prefill.small_experts_rows;
        p.pgdp_fold = self.prefill.gdp_fold;
        p.index_coop = self.prefill.sieve;
        p.expert_space = self.prefill.expert_space;
        p.compact_experts = self.prefill.compact_experts;
        p.expert_lean = self.prefill.expert_lean;
        p.expert_blocks = self.prefill.expert_blocks;
        p.pdense_blocks = self.prefill.dense_blocks;
        p.even_rows = self.prefill.even_rows;
        p.half_gdp = self.prefill.half_gdp;
        p.half_streams = self.prefill.half_streams;
        p.half_experts = self.prefill.half_experts;
        p.direct_kv = self.prefill.direct_kv;
        p.tail_rows = if self.prefill.sieve { TAIL } else { 0 };
        p.pdense_x = self.prefill.pdense_x;
        p.pair = Some(match self.prefill.pair.as_str() {
            "s96" => Choice::S96,
            "h128r" => Choice::H128r,
            "h128v" => Choice::H128v,
            _ => Choice::H128x,
        });
        p.pdense = Some("mixed");
        p.pdense_pair = true;
        p.pstream = true;
        p.ppair = self.prefill.ppair;
        p.pdense_resident = self.prefill.resident;
        p.pdense_next = self.prefill.next;
        p.pmix = self.prefill.pmix;
        p.last_only = true;
        p.reuse_full = true;
        Ok(())
    }
}
/// The FP8 products `--accuracy close` has in the write path, and the kernel of one row: by waves
/// of 32 lanes for two and more rows. The other recipe has no such matrix.
const FP8_FORMS: [(&str, &str); 4] = [
    ("fp8-e8m0/c3072/m4096", "mirror"),
    ("fp8-e8m0/c3072/m12288", "mirror"),
    ("fp8-e8m0/c4096/m3072", "std"),
    ("fp8-e8m0/c12288/m3072", "mirror"),
];

/// The two projections around the routed experts in 8 bits, as `--accuracy fast` and `close` have
/// them, by the kernels their forms in 5 bits have. The usual weights have no such matrix.
const LATENT_FORMS: [(&str, [&str; 4]); 2] = [
    ("i8-e4m4/c3072/m768", ["std", "wave2", "wave2", "wave2"]),
    ("i8-e4m4/c768/m3072", ["mirror", "wave2", "wave4", "wave2"]),
];

/// The output of the recurrent mixer in 8 bits, as `--accuracy near` has it, by the kernels it has
/// in 6 bits.
const OUTPUT_FORM: (&str, [&str; 4]) = (
    "i8-e4m4/c1536/l32/m3072/narrow-write",
    ["tile4-bfe", "wave2", "wave2", "wave2"],
);

impl BackendArgs {
    /// Why this start has the separate kernels although the profile asks for the selection of the
    /// attention in one (`write.fast.index_select`); nothing where it is off or in use.
    pub fn index_select_unused(&self) -> Option<String> {
        let profile = self.profile.as_ref()?;
        if profile.write["fast"]["index_select"] != "one" {
            return None;
        }
        let most = moe_vk::indexer::one::MOST;
        if self.grow_context {
            // Nor with the packed formats, which need that option.
            Some("it does not go with --grow-context".into())
        } else if self.max_context > most {
            Some(format!(
                "it goes up to --max-context {most}, and this is {}",
                self.max_context
            ))
        } else {
            None
        }
    }

    pub fn resolve_profile(&mut self) -> Result<(), String> {
        let named = self.head_screen.take();
        let off = named.as_deref() == Some(std::path::Path::new("off"));
        self.head_screen = named.filter(|_| !off);
        let original = self.prompt_weights == crate::model::PromptWeights::Original;
        if original && self.grow_context {
            // Its copies are given back when the server is idle and made again from what is loaded.
            return Err("--prompt-weights original does not go with --grow-context".into());
        }
        let Some(name) = &self.device_profile else {
            if self.accuracy.is_some() {
                return Err("--accuracy needs --device-profile".into());
            }
            if original {
                return Err("--prompt-weights original needs --device-profile".into());
            }
            return Ok(());
        };
        let mut profile = if name == NAME {
            // With what `moe tune` found on this machine, if the server was asked to use it.
            Profile::parse(self.tuned.as_deref().unwrap_or(PRESET))?
        } else {
            Profile::parse(&std::fs::read_to_string(name).map_err(|e| format!("{name}: {e}"))?)?
        };
        // Without the option too: the kernels belong to the weights a start has, named or not.
        let accuracy = crate::calibrate::effective(self);
        if accuracy == Some(crate::calibrate::Accuracy::Close) {
            let mut preset = Profile::parse(PRESET)?;
            // The same products with other distances in workgroup memory.
            preset.prefill.even_rows = profile.prefill.even_rows;
            let same = (&profile.prefill, &profile.write) == (&preset.prefill, &preset.write);
            if !same {
                return Err(format!(
                    "--accuracy close goes with the kernels of the profile {NAME}; leave `prefill` \
                     and `write` of the profile file as they are there, except for \
                     `prefill.even_rows`"
                ));
            }
            for (form, one) in FP8_FORMS {
                profile.write["dense_by_form"][form] =
                    serde_json::json!({"1": one, "2": "wave2", "4": "wave2", "8": "wave2"});
            }
        }
        use crate::calibrate::Accuracy::{Close, Fast, Near};
        if accuracy == Some(Near) {
            let (form, [one, two, four, eight]) = OUTPUT_FORM;
            profile.write["dense_by_form"][form] =
                serde_json::json!({"1": one, "2": two, "4": four, "8": eight});
        }
        if matches!(accuracy, Some(Fast | Near | Close)) {
            for (form, [one, two, four, eight]) in LATENT_FORMS {
                profile.write["dense_by_form"][form] =
                    serde_json::json!({"1": one, "2": two, "4": four, "8": eight});
            }
        }
        if self.tier != "fast-v0"
            || self.prefill_rounding != "device-f16"
            || !matches!(self.draft_shortlist.as_str(), "auto" | "on")
            || self.backend == BackendKind::Reference
            || self.kernel_tuning != "device"
            || self.prefill_standard_experts
            || self.prefill_gdp_plan != "auto"
            || self.prefill_tflops.is_some()
            || self.prefill_gbps.is_some()
            || self.prefill_gdp_us.is_some()
            || self.prefill_profile
            || self.prefill_even_rows
            || self.max_pass_rows < 8
            || !(CONTEXTS.contains(&self.max_context)
                || self.grow_context && GROWN.contains(&self.max_context))
            || !self.budget.is_finite()
            || self.max_checkpoints < 8
            || self.gpu_timestamps.is_some()
        {
            return Err("incompatible device profile options".into());
        }
        let chunk = self.prefill_chunk.unwrap_or(if self.max_context == 8192 {
            4096
        } else {
            profile.prefill.chunk
        });
        if !CHUNKS.contains(&chunk) {
            return Err(format!("profile chunk must be one of {CHUNKS:?}"));
        }
        let p = &profile.prefill;
        let supported = match (p.pair.as_str(), chunk) {
            ("s96", 4096) => !p.ppair && !p.resident && !p.next,
            ("h128x", 4096) => !p.pmix && (!p.resident || p.ppair || p.next),
            ("h128r" | "h128v", _) => p.pdense_x,
            ("h128x", 8192..) => !p.pmix && p.resident && p.ppair && p.next,
            _ => false,
        };
        if !supported {
            return Err("unplanned prompt settings for the sealed device profile".into());
        }
        if original && !p.resident {
            return Err("--prompt-weights original needs `prefill.resident` in the profile".into());
        }
        self.prefill_chunk = Some(chunk);
        self.max_pass_rows = self.max_pass_rows.min(32);
        self.max_checkpoints = self
            .max_checkpoints
            .min((self.max_context.div_ceil(chunk as u32) + 2).max(8));
        if self.max_context as usize <= chunk {
            return Err("the profile needs room for a full prompt chunk and writing".into());
        }
        if self.kernel_cache.is_none() {
            self.kernel_cache = std::env::current_exe()
                .ok()
                .and_then(|path| Some(path.parent()?.parent()?.join("kernel-cache")))
                .filter(|d| d.is_dir());
        }
        self.backend = BackendKind::Vulkan;
        self.max_gpu_bytes = Some(
            self.max_gpu_bytes
                .unwrap_or(MAX_DEVICE_BYTES)
                .min(MAX_DEVICE_BYTES),
        );
        self.budget = self.budget.min(0.2);
        if profile.head_screen && !off && self.head_screen.is_none() {
            self.head_screen = Some("auto".into());
        }
        self.profile = Some(profile);
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    /// The engine never has more conversations open than the device has room for, and their
    /// pages fill one buffer.
    #[test]
    fn held_conversations_fit_the_device() {
        let profile = Profile::parse(PRESET).unwrap();
        for context in CONTEXTS {
            let mut o = VkOptions {
                max_context: context,
                ..VkOptions::default()
            };
            profile.configure(&mut o).unwrap();
            assert_eq!(o.max_conversations as usize, HELD + 1);
            assert!(
                o.pages_per_buffer * o.page_tokens >= o.max_context * o.max_conversations,
                "context {context}"
            );
        }
    }
    /// The kernels follow the weights a start has, whether they were asked for or are the default.
    #[test]
    fn the_default_weights_bring_their_kernels() {
        use clap::Parser as _;
        #[derive(clap::Parser)]
        struct Line {
            #[command(flatten)]
            backend: BackendArgs,
        }
        let write = |words: &[&str]| {
            let line = [&["moe", "--device-profile", NAME][..], words].concat();
            let mut args = Line::try_parse_from(line).unwrap().backend;
            args.resolve_profile().unwrap();
            args.profile.unwrap().write
        };
        let usual = write(&[]);
        assert_eq!(usual, write(&["--accuracy", "fast"]));
        for (form, [_, two, ..]) in LATENT_FORMS {
            assert_eq!(usual["dense_by_form"][form]["2"], two, "{form}");
            assert!(write(&["--accuracy", "plain"])["dense_by_form"][form].is_null());
        }
    }
    /// Of the switches of the prompt path only the one that changes no product.
    #[test]
    fn close_weights_go_with_even_rows_alone() {
        use clap::Parser as _;
        #[derive(clap::Parser)]
        struct Line {
            #[command(flatten)]
            backend: BackendArgs,
        }
        let dir = moe_format::testing::TempDir::new("close-even").unwrap();
        let file = dir.path().join("profile.json");
        let start = |keys: &[&str]| {
            let mut v = preset().unwrap();
            for key in keys {
                v["prefill"][*key] = true.into();
            }
            std::fs::write(&file, v.to_string()).unwrap();
            let line = ["moe", "--accuracy", "close", "--device-profile"].map(OsStr::new);
            let line = line.into_iter().chain([file.as_os_str()]);
            let mut args = Line::try_parse_from(line).unwrap().backend;
            args.resolve_profile()
                .map(|()| args.profile.unwrap().prefill.even_rows)
        };
        use std::ffi::OsStr;
        assert_eq!(start(&[]), Ok(false));
        assert_eq!(start(&["even_rows"]), Ok(true));
        for more in ["gdp_beside", "expert_lean"] {
            assert!(start(&["even_rows", more]).is_err_and(|e| e.contains("--accuracy close")));
        }
    }
    /// The file `scripts/serve.sh` starts `--accuracy close` with: the preset and this one switch,
    /// or the start would be refused.
    #[test]
    fn the_script_for_close_weights_has_even_rows_and_nothing_else() {
        let file = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../scripts/radeon-8060s-close-0.3.2.json"
        );
        let text = std::fs::read_to_string(file).unwrap();
        let mut want = preset().unwrap();
        want["prefill"]["even_rows"] = true.into();
        let has: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(has, want);
        use clap::Parser as _;
        #[derive(clap::Parser)]
        struct Line {
            #[command(flatten)]
            backend: BackendArgs,
        }
        for more in [&[][..], &["--grow-context", "--max-context", "262144"]] {
            let line = ["moe", "--accuracy", "close", "--device-profile", file];
            let line = line.iter().chain(more);
            let mut args = Line::try_parse_from(line).unwrap().backend;
            args.resolve_profile().unwrap();
            assert!(args.profile.unwrap().prefill.even_rows);
        }
    }
    #[test]
    fn integrated_prompt_choices() {
        let mut v: serde_json::Value =
            serde_json::from_str(include_str!("radeon-8060s.json")).unwrap();
        for (pair, expected) in [
            ("h128x", Choice::H128x),
            ("h128r", Choice::H128r),
            ("h128v", Choice::H128v),
        ] {
            v["prefill"]["pair"] = pair.into();
            v["prefill"]["pdense_x"] = true.into();
            let a = Profile::parse(&v.to_string()).unwrap();
            let mut opts = VkOptions::default();
            a.configure(&mut opts).unwrap();
            assert!(opts.prefill.pdense_x && opts.prefill.pair == Some(expected));
            let mut plain = v.clone();
            plain["prefill"]["pdense_x"] = false.into();
            assert!(Profile::parse(&plain.to_string()).is_err());
            for key in ["pdense_wide", "attn_merged", "gdp_fold"] {
                plain["prefill"][key] = false.into();
            }
            assert_eq!(Profile::parse(&plain.to_string()).is_ok(), pair == "h128x");
        }
        v["prefill"]["pdense_x"] = true.into();
        v["prefill"]["next"] = false.into();
        assert!(Profile::parse(&v.to_string()).is_err());
    }
    /// Reading ahead is off unless a profile asks for it, and never takes more than its limit.
    #[test]
    fn readers_of_the_weight_files_are_asked_for() {
        let readers = |n: Option<u64>| {
            let mut v: Value = serde_json::from_str(PRESET).unwrap();
            match n {
                Some(n) => v["load_readers"] = n.into(),
                None => drop(v.as_object_mut().unwrap().remove("load_readers")),
            }
            let mut o = VkOptions::default();
            let profile = Profile::parse(&v.to_string()).unwrap();
            profile.configure(&mut o).unwrap();
            o.load.readers
        };
        assert_eq!(readers(None), 0);
        assert_eq!(readers(Some(8)), 8);
        assert_eq!(readers(Some(5000)), MAX_LOAD_READERS);
    }

    /// The smaller buffer between the expert products is off unless a profile asks for it, and
    /// refused beside everything that uses the place it gives up.
    #[test]
    fn compact_experts_are_asked_for_and_refused_where_they_do_not_fit() {
        let with = |keys: &[(&str, Value)]| {
            let mut v: Value = serde_json::from_str(PRESET).unwrap();
            for (key, value) in keys {
                v["prefill"][*key] = value.clone();
            }
            let mut o = VkOptions::default();
            Profile::parse(&v.to_string())?.configure(&mut o)?;
            Ok::<_, String>(o.prefill)
        };
        let on = || ("compact_experts", Value::from(true));
        assert!(!with(&[]).unwrap().compact_experts);
        let p = with(&[on()]).unwrap();
        assert!(p.compact_experts && !p.expert_space);
        let p = with(&[on(), ("expert_space", true.into())]).unwrap();
        assert!(p.compact_experts && p.expert_space);
        let e = with(&[on(), ("small_experts", true.into())]).unwrap_err();
        assert!(
            e.contains("small_experts does not go with compact_experts"),
            "{e}"
        );
        for pair in ["h128x", "h128r"] {
            assert!(with(&[("pair", pair.into())]).is_ok(), "{pair}");
            let e = with(&[on(), ("pair", pair.into())]).unwrap_err();
            assert!(e.contains("unsupported device profile"), "{pair}: {e}");
        }
    }

    /// A limit for the small expert tiles goes with the spare values, which longer chunks have
    /// then, and with nothing that contradicts it. Rows read with another limit are other rows.
    #[test]
    fn small_experts_can_end_at_a_number_of_rows() {
        let with = |keys: &[(&str, Value)]| {
            let mut v: Value = serde_json::from_str(PRESET).unwrap();
            for (key, value) in keys {
                v["prefill"][*key] = value.clone();
            }
            let profile = Profile::parse(&v.to_string())?;
            let mut o = VkOptions::default();
            profile.configure(&mut o)?;
            Ok::<_, String>((o.prefill, profile.rounding_prompts()))
        };
        let limit = |n: u32| ("small_experts_rows", Value::from(n));
        let (p, rounds) = with(&[]).unwrap();
        assert_eq!((p.small_experts_rows, rounds.len()), (0, 0));
        let mut seen = std::collections::BTreeSet::new();
        for n in SMALL_LIMITS {
            let (p, rounds) = with(&[limit(n), ("expert_space", true.into())]).unwrap();
            assert!(p.small_experts_rows == n && p.expert_space && !p.small_experts);
            assert_eq!(rounds.len(), 1);
            assert!(seen.insert(rounds));
        }
        for other in ["small_experts", "compact_experts"] {
            let e = with(&[limit(768), (other, true.into())]).unwrap_err();
            let want = format!("small_experts_rows does not go with {other}");
            assert!(e.contains(&want), "{e}");
        }
        assert!(with(&[limit(1000)]).is_err());
        assert!(SMALL_LIMITS.iter().all(|n| (*n as usize) < CHUNKS[0]));
        let narrow = [("pdense_x", false.into()), ("pair", "h128x".into())];
        let wide = ["pdense_wide", "attn_merged", "gdp_fold"].map(|k| (k, false.into()));
        let narrow = [&narrow[..], &wide].concat();
        assert!(with(&narrow).is_ok());
        assert!(with(&[&narrow[..], &[limit(768)]].concat()).is_err());
    }

    /// The screen comes with the profile, in the default directory; the command line can name
    /// another one or switch it off, also in the second process, which gets the same words.
    #[test]
    fn the_command_line_decides_about_the_screen() {
        use clap::Parser as _;
        #[derive(clap::Parser)]
        struct Line {
            #[command(flatten)]
            backend: BackendArgs,
        }
        let screen = |words: &[&str]| {
            let line = [&["moe", "--max-pass-rows", "32"], words].concat();
            let mut args = Line::try_parse_from(line).unwrap().backend;
            args.resolve_profile().unwrap();
            args.head_screen
        };
        let profile = ["--device-profile", NAME];
        assert_eq!(screen(&profile), Some("auto".into()));
        for (word, want) in [("off", None), ("/d", Some("/d".into()))] {
            assert_eq!(
                screen(&[&profile[..], &["--head-screen", word]].concat()),
                want
            );
            assert_eq!(screen(&["--head-screen", word]), want);
        }
        assert_eq!(screen(&[]), None);
    }

    #[test]
    fn profile_is_complete() {
        let a = Profile::parse(include_str!("radeon-8060s.json")).unwrap();
        let mut o = VkOptions::default();
        a.configure(&mut o).unwrap();
        assert_eq!((a.policy().as_str(), a.copy_rows), ("1-2", 8));
        assert!(a.keep_shortlist && a.copy_edits && !a.copy_blocks);
        assert!(a.head_screen && a.awake.is_some() && !a.join);
        assert!(o.prefill.index_coop && o.load.readers == 8);
        assert!(a.chain && a.direct);
        assert_eq!(a.write["fast"]["gdp_state"], "quad-wide");
        assert_eq!(a.write["fast"]["gdp_input"], "tile-any");
        assert_eq!(a.write["fast"]["draft_rows"], "one");
        assert!(
            o.prefill.pair.is_some()
                && o.prefill.pstream
                && o.prefill.reuse_full
                && o.kernels.is_some()
        );
        let mut v: serde_json::Value =
            serde_json::from_str(include_str!("radeon-8060s.json")).unwrap();
        // The preset has the kernels for up to eight rows; without them it is the preset with
        // those for three, which the rest of this test starts from.
        assert_eq!(a.write["expert"]["8"], "t64+dg2-live-mix-weave-wide");
        assert_eq!(a.write["fast"]["decode_order"], "wide");
        let wide: serde_json::Value =
            serde_json::from_str(include_str!("radeon-8060s.wide.json")).unwrap();
        // Those that hold the activations for two and three rows come on top, all or none.
        let any: serde_json::Value =
            serde_json::from_str(include_str!("radeon-8060s.any.json")).unwrap();
        for (part, entries) in any.as_object().unwrap() {
            for (key, value) in entries.as_object().unwrap() {
                assert_eq!(&v["write"][part][key], value, "{part} {key}");
                let mut partial = v.clone();
                partial["write"][part][key] = "std".into();
                assert!(
                    Profile::parse(&partial.to_string()).is_err(),
                    "{part} {key}"
                );
            }
        }
        for (key, bad) in [("copy_rows", 1), ("copy_rows", 5)] {
            let mut wrong = v.clone();
            wrong[key] = bad.into();
            assert!(Profile::parse(&wrong.to_string()).is_err(), "{key} {bad}");
        }
        let mut edits = v.clone();
        edits["copy_rows"] = 0.into();
        assert!(Profile::parse(&edits.to_string()).is_err());
        for (part, entries) in wide.as_object().unwrap() {
            for key in entries.as_object().unwrap().keys() {
                let mut partial = v.clone();
                partial["write"][part][key] = "std".into();
                assert!(
                    Profile::parse(&partial.to_string()).is_err(),
                    "{part} {key}"
                );
            }
        }
        v["write"] = serde_json::from_str(include_str!("radeon-8060s.write.json")).unwrap();
        v["draft"] = 1.into();
        v["one_or_two"] = false.into();
        v["copy_rows"] = 0.into();
        v["copy_edits"] = false.into();
        v["keep_shortlist"] = false.into();
        v["write"]["fast"]["decode_order"] = "chains".into();
        let rows3: serde_json::Value =
            serde_json::from_str(include_str!("radeon-8060s.rows3.json")).unwrap();
        for (part, entries) in rows3.as_object().unwrap() {
            for (key, value) in entries.as_object().unwrap() {
                v["write"][part][key] = value.clone();
            }
        }
        let a = Profile::parse(&v.to_string()).unwrap();
        assert!(a.one);
        assert!(a.prefill.pdense_x && o.prefill.pair == Some(Choice::H128v));
        assert!(o.prefill.pdense_wide && o.prefill.pgdp_fold);
        assert_eq!(
            o.prefill.attn_union,
            Some(UnionOptions::parse("4,256,p64m").unwrap())
        );
        // Each of the three is a switch of its own, on top of `pdense_x`.
        for key in ["pdense_wide", "attn_merged", "gdp_fold"] {
            let mut one = v.clone();
            one["prefill"][key] = false.into();
            assert!(Profile::parse(&one.to_string()).is_ok(), "{key}");
        }
        assert_eq!(a.write["expert"]["2"], "t64+dg2-live-mix-weave");
        assert_eq!(a.write["fast"]["draft_panel"], "32768");
        let mut plain = v.clone();
        plain["one"] = false.into();
        plain["write"]["expert"]["2"] = "t64+dg2-live-mix-r3".into();
        plain["write"]["fast"]
            .as_object_mut()
            .unwrap()
            .remove("draft_panel");
        assert!(!Profile::parse(&plain.to_string()).unwrap().one);
        let mut sized = v.clone();
        for panel in ["16384", "32768"] {
            sized["write"]["fast"]["draft_panel"] = panel.into();
            let p = Profile::parse(&sized.to_string()).unwrap();
            p.configure(&mut VkOptions::default()).unwrap();
        }
        for panel in ["4096", "40960"] {
            sized["write"]["fast"]["draft_panel"] = panel.into();
            assert!(Profile::parse(&sized.to_string()).is_err(), "{panel}");
        }
        let mut lean = v.clone();
        lean["write"]["fast"]["host_read"] = "lean".into();
        assert!(Profile::parse(&lean.to_string()).is_ok());
        lean["write"]["fast"]["host_read"] = "none".into();
        assert!(Profile::parse(&lean.to_string()).is_err());
        // The same kernels at depth one, without copied chains.
        assert!(!a.one_or_two && a.policy() == "1" && a.write["fast"]["decode_order"] == "chains");
        assert_eq!(a.write["expert"]["4"], "t64+dg2-live-mix-weave-r3");
        let more: serde_json::Value =
            serde_json::from_str(include_str!("radeon-8060s.rows3.json")).unwrap();
        let mut all = v.clone();
        all["write"] = serde_json::from_str(include_str!("radeon-8060s.write.json")).unwrap();
        assert!(Profile::parse(&all.to_string()).is_ok(), "neither");
        all["draft"] = 2.into();
        all["one_or_two"] = true.into();
        all["write"]["fast"]["decode_order"] = "chains".into();
        assert!(Profile::parse(&all.to_string()).is_ok(), "order alone");
        for part in ["expert", "fast", "dense_by_form"] {
            for (key, value) in more[part].as_object().unwrap() {
                all["write"][part][key] = value.clone();
            }
        }
        assert_eq!(all["write"], v["write"]);
        let p = Profile::parse(&all.to_string()).unwrap();
        p.configure(&mut VkOptions::default()).unwrap();
        assert_eq!(p.policy(), "1-2");
        for (part, key) in [
            ("fast", "router_next"),
            ("dense_by_form", "i5-e4m4/c3072/m768"),
        ] {
            let mut partial = all.clone();
            partial["write"][part].as_object_mut().unwrap().remove(key);
            assert!(Profile::parse(&partial.to_string()).is_err(), "{key}");
        }
        all["draft"] = 1.into();
        assert!(Profile::parse(&all.to_string()).is_err());
        let mut unplanned = v.clone();
        unplanned["write"]["dense"]["1"] = "tile2".into();
        assert!(Profile::parse(&unplanned.to_string()).is_err());
        v["unknown"] = true.into();
        assert!(Profile::parse(&v.to_string()).is_err());
    }
    #[derive(clap::Parser)]
    struct TestArgs {
        #[command(flatten)]
        options: BackendArgs,
    }
    fn parse(extra: &[&str]) -> Result<BackendArgs, String> {
        use clap::Parser;
        let mut options = TestArgs::try_parse_from(
            ["test", "--device-profile", "radeon-8060s"]
                .into_iter()
                .chain(extra.iter().copied()),
        )
        .map_err(|e| e.to_string())?
        .options;
        options.resolve_profile()?;
        Ok(options)
    }
    #[test]
    fn defaults_and_context_fallback() {
        let a = parse(&[]).unwrap();
        assert_eq!((a.max_context, a.prefill_chunk), (24576, Some(10240)));
        for chunk in ["8192", "10240", "12288"] {
            let a = parse(&["--prefill-chunk", chunk]).unwrap();
            assert_eq!(a.prefill_chunk.unwrap().to_string(), chunk);
        }
        assert!(parse(&["--prefill-chunk", "16384"]).is_err());
        // The attention joins four rows at a time. Chunks that end elsewhere round differently.
        assert!(CHUNKS.iter().all(|c| c % 4 == 0));
        assert_eq!(
            parse(&["--max-context", "8192"]).unwrap().prefill_chunk,
            Some(4096)
        );
        assert_eq!(
            parse(&["--prefill-chunk", "4096"]).unwrap().prefill_chunk,
            Some(4096)
        );
        assert!(parse(&["--prefill-chunk", "2048"]).is_err());
    }
    #[test]
    fn users_size_the_backend() {
        let sized = |extra: &[&str]| {
            let a = parse(extra).unwrap();
            let mut o = VkOptions {
                max_context: a.max_context,
                max_pass_rows: a.max_pass_rows,
                max_checkpoints: a.max_checkpoints,
                prefill_chunk: a.prefill_chunk.unwrap() as u32,
                ..VkOptions::default()
            };
            a.profile.as_ref().unwrap().configure(&mut o).unwrap();
            o.for_users(a.users.unwrap_or(1));
            o
        };
        let one = sized(&[]);
        assert_eq!(
            (
                one.max_conversations,
                one.max_checkpoints,
                one.pages_per_buffer
            ),
            (3, 8, 288)
        );
        assert!(!one.reserve_pages);
        assert_eq!(sized(&["--users", "1"]).max_conversations, 3);
        let eight = sized(&["--users", "8", "--max-context", "16384"]);
        // Four points for each of eight users and one finished conversation, and one spare.
        assert_eq!((eight.max_conversations, eight.max_checkpoints), (10, 37));
        assert_eq!(eight.pages_per_buffer, 640);
        assert!(eight.reserve_pages);
        for bad in ["0", "3", "16"] {
            assert!(parse(&["--users", bad]).is_err());
        }
    }
    #[test]
    fn holding_conversations_sizes_the_backend_and_is_off_by_default() {
        let sized = |hold: Option<u32>, users: u32| {
            let a = parse(&[]).unwrap();
            let mut o = VkOptions {
                max_context: a.max_context,
                max_pass_rows: a.max_pass_rows,
                max_checkpoints: a.max_checkpoints,
                ..VkOptions::default()
            };
            a.profile.as_ref().unwrap().configure(&mut o).unwrap();
            if let Some(n) = hold {
                o.hold(n, users);
            }
            let sizes = (o.max_conversations, o.max_checkpoints, o.pages_per_buffer);
            (sizes, o.reuse)
        };
        assert_eq!(sized(None, 1), ((3, 8, 288), false));
        // Two held ones fit into the conversations the profile has room for anyway.
        assert_eq!(sized(Some(1), 1), ((3, 9, 288), true));
        assert_eq!(sized(Some(2), 1), ((3, 17, 288), true));
        assert_eq!(sized(Some(4), 1), ((5, 21, 480), true));
        assert_eq!(sized(Some(2), 8), ((10, 41, 960), true));
    }
    #[test]
    fn incompatible_settings_are_not_silently_overridden() {
        for (k, v) in [
            ("--tier", "exact"),
            ("--prefill-rounding", "exact"),
            ("--draft-shortlist", "off"),
            ("--backend", "reference"),
            ("--max-context", "10000"),
        ] {
            assert!(parse(&[k, v]).is_err(), "{k}");
        }
    }
}
