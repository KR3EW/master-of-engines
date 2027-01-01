//! `moe rehearse`: everything `moe serve` does with the device profile before it opens, on a
//! driver that computes nothing. No GPU, no weights and no modules are needed.
//!
//! The walk of `moe kernels` asks which kernels a setting uses. A server does more: it takes
//! only the modules of the list, refuses those that ask for something unknown, compares the
//! device, counts places for its users and goes through all rounds of the warm-up, and what a
//! process does only once it does with the switches of this start. So every start here is a
//! process of its own and goes through [`crate::serve::run`]; stand-ins with the capabilities
//! of the listed modules take their place. Nothing is computed, so this says nothing about
//! values, speed or the driver.

use std::path::{Path, PathBuf};

use clap::Parser as _;
use serde_json::{Value, json};

use crate::profile;

/// Arguments of `moe rehearse`.
#[derive(clap::Args)]
pub struct Args {
    /// Print the starts to go through, one per line: users, switches joined by `+`, and what a
    /// start that has to be refused says. With `--tune`: what it goes through, one per line.
    #[arg(long)]
    list: bool,
    /// Names of the switches of this start, joined by `+`; none: the profile as it is.
    #[arg(long, default_value = "", hide_default_value = true)]
    with: String,
    /// Users of this start.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..=8))]
    users: u32,
    /// With `grow` among the switches: the longest conversation, in tokens.
    #[arg(long, conflicts_with = "tune")]
    context: Option<u32>,
    /// Write logits with these switches (`moe logits`) instead of opening a server.
    #[arg(long, conflicts_with = "tune")]
    logits: bool,
    /// Count the memory the start asks the device for and compare it with the memory plan. Large
    /// buffers are numbers only.
    #[arg(long, conflicts_with_all = ["tune", "logits"])]
    memory: bool,
    /// Go through what `moe tune` does between its measurements instead.
    #[arg(long, conflicts_with = "with")]
    tune: bool,
    /// With `--tune`: only piece K of N of what it goes through. The pieces have nothing in
    /// common and are together all of it.
    #[arg(long, value_name = "K/N", value_parser = crate::kernels::parse_part, requires = "tune")]
    part: Option<crate::kernels::Part>,
    /// With `--tune`: the weights that read prompts.
    #[arg(long, value_enum, default_value = "packed", requires = "tune")]
    prompt_weights: crate::model::PromptWeights,
    /// A `tekken.json`, of any model.
    #[arg(long)]
    tekken: Option<PathBuf>,
}

/// Where a switch is set.
enum Place {
    Prefill(&'static str),
    /// The same with a number.
    PrefillRows(&'static str, u32),
    /// In `write.fast`.
    Write(&'static str, &'static str),
    Profile(&'static str, fn() -> Value),
    /// On the command line.
    Line(&'static [&'static str]),
}
use Place::{Line, Prefill, PrefillRows, Profile, Write};

/// Every switch that is off in the preset, and the options that change what a start prepares.
/// A test compares this with what a profile accepts.
const SWITCHES: &[(&str, Place)] = &[
    ("pdense_live", Prefill("pdense_live")),
    ("moe_beside", Prefill("moe_beside")),
    ("experts_beside", Prefill("experts_beside")),
    ("gdp_beside", Prefill("gdp_beside")),
    ("small_experts", Prefill("small_experts")),
    (
        "small_experts_rows",
        PrefillRows("small_experts_rows", profile::SMALL_LIMITS[1]),
    ),
    ("expert_space", Prefill("expert_space")),
    ("compact_experts", Prefill("compact_experts")),
    ("expert_lean", Prefill("expert_lean")),
    ("expert_blocks", Prefill("expert_blocks")),
    ("dense_blocks", Prefill("dense_blocks")),
    ("even_rows", Prefill("even_rows")),
    ("half_gdp", Prefill("half_gdp")),
    ("half_streams", Prefill("half_streams")),
    ("half_experts", Prefill("half_experts")),
    ("direct_kv", Prefill("direct_kv")),
    ("eight_rows=quad4", Write("eight_rows", "quad4")),
    ("eight_rows=quad8", Write("eight_rows", "quad8")),
    ("gdp_waves", Write("gdp_waves", "w32")),
    ("head_scan", Write("head_scan", "copy")),
    ("head_rank", Write("head_rank", "free")),
    ("index_sieve", Write("index_sieve", "coarse")),
    ("index_select", Write("index_select", "one")),
    ("attn_uniform", Write("attn_uniform", "cast")),
    ("attn_fetch", Write("attn_fetch", "together")),
    ("mtp_context", Write("mtp_context", "rows")),
    ("draft_order", Write("draft_order", "chains")),
    ("draft_group=kept", Write("draft_group", "kept")),
    ("draft_group=together", Write("draft_group", "together")),
    ("draft_filter", Write("draft_filter", "free")),
    ("moe_up", Write("moe_up", "first")),
    ("wave_load", Write("wave_load", "ahead")),
    ("expert_start=early", Write("expert_start", "early")),
    ("expert_start=all", Write("expert_start", "all")),
    ("host_read", Write("host_read", "lean")),
    ("ahead=tables", Write("ahead", "tables")),
    ("ahead=draft", Write("ahead", "draft")),
    ("mul_add", Write("mul_add", "fma")),
    ("weight_loads", Write("weight_loads", "stream")),
    ("join", Profile("join", || true.into())),
    (
        "final_stretch_us",
        Profile("final_stretch_us", || 300.into()),
    ),
    ("copy_blocks", Profile("copy_blocks", || true.into())),
    (
        "conversation_format=f16",
        Profile("conversation_format", || "f16".into()),
    ),
    (
        "conversation_format=fp8",
        Profile("conversation_format", || "fp8".into()),
    ),
    // What the first start has, before the weights of the default are packed.
    ("accuracy=plain", Line(&["--accuracy", "plain"])),
    // The default; asked for by name it stays also where it does not fit ([`DEFAULTS`]).
    ("accuracy=fast", Line(&["--accuracy", "fast"])),
    ("accuracy=near", Line(&["--accuracy", "near"])),
    ("accuracy=close", Line(&["--accuracy", "close"])),
    (
        "prompt_weights=original",
        Line(&["--prompt-weights", "original"]),
    ),
    ("head_screen=off", Line(&["--head-screen", "off"])),
    ("open_at", Line(&["--open-at", "8192"])),
    ("pass_rule=cost", Line(&["--pass-rule", "cost"])),
    ("join_prompts", Line(&["--join-prompts", "8"])),
    ("background", Line(&["--background", "auto"])),
    (
        "grow=f32",
        Line(&["--grow-context", "--conversation-format", "f32"]),
    ),
    (
        "grow=f16",
        Line(&["--grow-context", "--conversation-format", "f16"]),
    ),
    (
        "grow=fp8",
        Line(&["--grow-context", "--conversation-format", "fp8"]),
    ),
    ("vision", Line(&["--vision"])),
];

/// Switches that name what a start has anyway: no pairs, they would be those of the others.
const DEFAULTS: [&str; 1] = ["accuracy=fast"];

fn place(name: &str) -> Option<&'static Place> {
    SWITCHES.iter().find(|s| s.0 == name).map(|s| &s.1)
}

/// What a start with these switches is refused with, where it has to be; the only reasons that
/// are no fault.
fn refusal(users: u32, with: &[&str]) -> Option<&'static str> {
    let has = |name: &str| with.iter().any(|w| w.split('=').next() == Some(name));
    if has("grow") && users > 1 && has("copy_blocks") {
        return Some("--copy-blocks does not go with --grow-context");
    }
    if has("conversation_format") {
        return Some("unsupported device profile");
    }
    if has("vision") {
        // Its kernels are not in the list before they ran on the device.
        return Some("unplanned replay module");
    }
    if has("small_experts") && has("expert_space") {
        return Some("small_experts does not go with expert_space");
    }
    if has("small_experts") && has("compact_experts") {
        return Some("small_experts does not go with compact_experts");
    }
    if has("small_experts_rows") && has("small_experts") {
        return Some("small_experts_rows does not go with small_experts");
    }
    if has("small_experts_rows") && has("compact_experts") {
        return Some("small_experts_rows does not go with compact_experts");
    }
    let kernels = |w: &&str| {
        *w != "even_rows" && matches!(place(w), Some(Prefill(_) | PrefillRows(..) | Write(..)))
    };
    if with.contains(&"accuracy=close") && with.iter().any(kernels) {
        return Some("--accuracy close goes with the kernels of the profile");
    }
    if has("grow") && has("prompt_weights") {
        return Some("--prompt-weights original does not go with --grow-context");
    }
    if has("grow") && has("open_at") {
        return Some("--open-at");
    }
    None
}

/// Everything that goes together at once: a pair shows what two switches make of a kernel, this
/// what all of them do.
fn whole_sets() -> Vec<Vec<&'static str>> {
    let mut out: Vec<Vec<&str>> = Vec::new();
    for bits in 0..16 {
        let one = |i: u32, a: &'static str, b: &'static str| if bits >> i & 1 == 0 { b } else { a };
        // Small tiles everywhere, or in short chunks beside the spare values in long ones, or
        // the smaller buffer.
        let [no_small, no_limit, no_space, no_compact] = match bits & 3 {
            0 => ["-", "small_experts_rows", "expert_space", "compact_experts"],
            2 => ["small_experts", "-", "-", "compact_experts"],
            _ => ["small_experts", "small_experts_rows", "-", "-"],
        };
        let left_out = [
            no_small,
            no_limit,
            no_space,
            no_compact,
            one(1, "eight_rows=quad4", "eight_rows=quad8"),
            one(2, "mul_add", "-"),
            one(3, "draft_group=together", "draft_group=kept"),
            // The wider one in the first set, which the sets with growing memory repeat.
            one(0, "expert_start=all", "expert_start=early"),
            one(3, "ahead=tables", "ahead=draft"),
        ];
        out.push(
            SWITCHES
                .iter()
                .filter(|s| !matches!(s.1, Line(_)) && !left_out.contains(&s.0))
                .filter(|s| refusal(1, &[s.0]).is_none())
                .map(|s| s.0)
                .collect(),
        );
    }
    let growing = ["grow=f32", "grow=f16", "grow=fp8"].map(|g| {
        let mut set: Vec<&str> = out[0].clone();
        set.push(g);
        set
    });
    out.extend(growing);
    out
}

/// What several switches are worth together was computed for these: first those that keep every
/// token, then also those that round differently (`moe tune --allow-rounding`).
const EQUAL: [&str; 5] = [
    "eight_rows=quad8",
    "mtp_context",
    "draft_group=together",
    "pass_rule=cost",
    "join_prompts",
];
const ROUNDING: [&str; 2] = ["copy_blocks", "mul_add"];

/// What `moe serve --ready-switches on` has ([`crate::ready::LIST`]), by the names here.
const READY: [&str; 2] = ["join_prompts", "draft_group=kept"];

/// [`EQUAL`] alone and with [`ROUNDING`], [`READY`], and then everything `moe tune` can switch on at once
/// with the options of a server that go with it.
fn combinations() -> Vec<Vec<&'static str>> {
    let with = |more: &[&'static str]| [&EQUAL[..], more].concat();
    // Two memory plans that do not fit where the pair in front does (docs/several-users.md).
    let tight = |more| vec!["copy_blocks", "half_streams", more];
    let mut out = vec![with(&[]), with(&ROUNDING), READY.to_vec()];
    out.extend(["accuracy=fast", "draft_group=together"].map(tight));
    let rounds = |name: &str| {
        let of = name.split('=').next().unwrap_or(name);
        crate::tune_rules::SWITCHES
            .iter()
            .any(|s| s.rounds && s.name == of)
    };
    let whole = whole_sets();
    for set in [&whole[0], &whole[15]] {
        let equal = set.iter().copied().filter(|n| !rounds(n));
        for (names, lines) in [
            (equal.collect::<Vec<_>>(), &EQUAL[3..]),
            (
                set.clone(),
                &[
                    "pass_rule=cost",
                    "join_prompts",
                    "accuracy=fast",
                    "prompt_weights=original",
                ][..],
            ),
        ] {
            out.push([&names[..], lines].concat());
        }
        for weights in ["accuracy=plain", "accuracy=near"] {
            out.push([&set[..], &[weights]].concat());
        }
    }
    out
}

/// All starts: the preset, every switch, every pair, [`whole_sets`] and [`combinations`], for each
/// number of users.
fn starts() -> Vec<(u32, Vec<&'static str>)> {
    let mut names: Vec<&str> = SWITCHES.iter().map(|s| s.0).collect();
    let mut sets = vec![Vec::new()];
    sets.extend(names.iter().map(|n| vec![*n]));
    names.retain(|n| !DEFAULTS.contains(n));
    for (i, a) in names.iter().enumerate() {
        for b in &names[i + 1..] {
            // Two values of one switch.
            if a.split('=').next() != b.split('=').next() {
                sets.push(vec![*a, *b]);
            }
        }
    }
    sets.extend(whole_sets());
    sets.extend(combinations());
    let mut out = Vec::new();
    for users in [1, 2, 4, 8] {
        out.extend(sets.iter().map(|s| (users, s.clone())));
    }
    out
}

#[derive(clap::Parser)]
struct Line_ {
    #[command(flatten)]
    serve: crate::serve::Args,
}

/// The arguments of a server with these switches. Writes the profile to `file`.
fn arguments(
    model: &Path,
    file: &Path,
    users: u32,
    with: &[&str],
) -> Result<crate::serve::Args, String> {
    let mut v = profile::preset()?;
    let mut line: Vec<&str> = Vec::new();
    for name in with {
        match place(name).ok_or_else(|| format!("unknown switch `{name}`"))? {
            Prefill(key) => v["prefill"][key] = true.into(),
            PrefillRows(key, rows) => v["prefill"][key] = (*rows).into(),
            Write(key, value) => v["write"]["fast"][key] = (*value).into(),
            Profile(key, value) => v[key] = value(),
            Line(more) => line.extend(*more),
        }
    }
    std::fs::write(file, v.to_string()).map_err(|e| format!("{}: {e}", file.display()))?;
    let users = users.to_string();
    let context = if line.contains(&"--grow-context") {
        profile::GROWN[0]
    } else {
        24576
    };
    let context = context.to_string();
    let fixed = [
        "serve".as_ref(),
        "--model".as_ref(),
        model.as_os_str(),
        "--device-profile".as_ref(),
        file.as_os_str(),
        "--max-context".as_ref(),
        context.as_ref(),
        "--users".as_ref(),
        users.as_ref(),
    ];
    let line = fixed.into_iter().chain(line.iter().map(AsRef::as_ref));
    let mut args = Line_::try_parse_from(line)
        .map_err(|e| e.to_string())?
        .serve;
    args.backend.rehearsal = true;
    args.backend.all_rounds = true;
    args.backend.cache_walk = Some(moe_vk::device::WalkDevice::Named(
        moe_vk::device::WALK_DEVICES[0].name.to_owned(),
    ));
    Ok(args)
}

pub fn run(args: &Args) -> Result<String, String> {
    if args.list && args.tune {
        return Ok(crate::tune::rehearsed(args.users).join("\n"));
    }
    if args.list {
        let line = |(users, with): &(u32, Vec<&str>)| {
            let refused = refusal(*users, with).unwrap_or_default();
            format!("{users}\t{}\t{refused}", with.join("+"))
        };
        return Ok(starts().iter().map(line).collect::<Vec<_>>().join("\n"));
    }
    let with: Vec<&str> = args.with.split('+').filter(|w| !w.is_empty()).collect();
    let scratch = crate::kernels::Scratch::new("moe-rehearse");
    moe_vk::null_driver::enable(moe_vk::device::WALK_DEVICES[0]);
    if args.memory {
        moe_vk::null_driver::count_memory();
    }
    let model = scratch.0.join("model");
    std::fs::create_dir(&scratch.0).map_err(|e| format!("{}: {e}", scratch.0.display()))?;
    crate::kernels::write_headers(&model)?;
    let tekken = args.tekken.as_deref().ok_or("--tekken is missing")?;
    std::fs::copy(tekken, model.join("tekken.json"))
        .map_err(|e| format!("{}: {e}", tekken.display()))?;
    if args.tune {
        return crate::tune::rehearse(&model, args.users, args.prompt_weights, args.part);
    }
    let file = scratch.0.join("profile.json");
    let mut serve = arguments(&model, &file, args.users, &with)?;
    if let Some(context) = args.context {
        serve.backend.max_context = context;
    }
    if args.logits {
        // A prompt of the prompt path and one too short for it.
        let input = scratch.0.join("input.json");
        let ids: Vec<u32> = (0..600).map(|i| 1000 + i).collect();
        let text = json!([{"ids": ids, "positions": [590, 591, 600]}, {"ids": ids[..9]}]);
        std::fs::write(&input, text.to_string()).map_err(|e| e.to_string())?;
        for rows in [1, 4, 8] {
            crate::logits::run(&crate::logits::Args {
                model: model.clone(),
                input: input.clone(),
                out: scratch.0.join(format!("logits-{rows}")),
                rows,
                backend: serve.backend.clone(),
            })?;
        }
        return Ok(json!({"event": "rehearsed_logits", "with": with}).to_string());
    }
    crate::serve::run(&serve)?;
    let contexts = contexts_that_fit(serve)?;
    Ok(
        json!({"event": "rehearsed", "users": args.users, "with": with, "contexts": contexts})
            .to_string(),
    )
}

/// The memory plan of the same start with every other context of the profile, with the fewest
/// finished conversations: the contexts that fit.
fn contexts_that_fit(serve: crate::serve::Args) -> Result<Vec<u32>, String> {
    let mut fit = Vec::new();
    if serve.backend.grow_context {
        return Ok(fit);
    }
    let checkpoint = crate::model::open_headers(serve.model())?;
    for context in profile::CONTEXTS {
        let mut b = serve.backend.clone();
        b.max_context = context;
        b.hold = Some(1);
        b.resolve_profile()?;
        // Those asked for by name, not what a start takes where they have no room.
        b.packed = if b.accuracy.is_some() {
            crate::calibrate::planned(&b)?
        } else {
            crate::calibrate::planned_for(serve.model(), &b)?
        };
        let plan = crate::model::plan_with(serve.model(), &checkpoint, &b)?;
        if plan["fits_max_device_bytes"] == true {
            fit.push(context);
        }
    }
    Ok(fit)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A switch somebody adds to the profile has to be rehearsed as well.
    #[test]
    fn every_switch_of_the_profile_is_here() {
        for (key, names) in profile::WRITE_CHOICES {
            for name in *names {
                let there =
                    |s: &(&str, Place)| matches!(s.1, Write(k, n) if (k, n) == (*key, *name));
                assert!(SWITCHES.iter().any(there), "write.fast.{key} = {name}");
            }
        }
        // The fields with a default are those a profile may leave out.
        let source = include_str!("profile.rs");
        let fields = |of: &str| -> Vec<&str> {
            let from = source.find(of).unwrap();
            let text = &source[from..][..source[from..].find("\n}").unwrap()];
            let mut lines = text.lines();
            let mut out = Vec::new();
            while let Some(l) = lines.next() {
                if l.trim() == "#[serde(default)]" {
                    let field = lines.next().unwrap().trim().trim_start_matches("pub ");
                    out.push(field.split(':').next().unwrap());
                }
            }
            out
        };
        let preset = profile::preset().unwrap();
        let prompt = fields("struct Prompt {");
        assert!(prompt.contains(&"even_rows"), "{prompt:?}");
        for key in prompt {
            let on = preset["prefill"][key] == true;
            let here = SWITCHES
                .iter()
                .any(|s| matches!(s.1, Prefill(k) | PrefillRows(k, _) if k == key));
            assert!(
                on != here,
                "prefill.{key}: on in the preset or a switch here"
            );
        }
        // Outside of `prefill` and `write`: what changes kernels, memory or the warm-up.
        // `--conversation-format` sets this one, with `--grow-context` above.
        const OTHERWISE: [&str; 1] = ["long_conversation_format"];
        for key in fields("pub struct Profile {") {
            let here = SWITCHES
                .iter()
                .any(|s| matches!(s.1, Profile(k, _) if k == key));
            let set = !preset[key].is_null();
            assert!(here || set || OTHERWISE.contains(&key), "{key}");
        }
    }

    /// The set a server can have without a measurement is rehearsed as a whole.
    #[test]
    fn the_ready_switches_are_rehearsed_together() {
        let dir = moe_format::testing::TempDir::new("ready-set").unwrap();
        let file = dir.path().join("p.json");
        let args = arguments(Path::new("m"), &file, 8, &READY).unwrap();
        let written: Value =
            serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        let mut want = profile::preset().unwrap();
        crate::tune_rules::apply(&mut want, crate::ready::LIST);
        assert_eq!(written, want);
        assert_eq!(
            args.sharing(),
            crate::serve::Sharing::of(crate::ready::LIST)
        );
        assert!(combinations().iter().any(|s| s == &READY));
    }

    #[test]
    fn every_pair_is_there_for_every_number_of_users() {
        let all = starts();
        assert_eq!(all.iter().filter(|s| s.1.is_empty()).count(), 4);
        assert!(all.contains(&(8, vec!["small_experts", "even_rows"])));
        assert!(
            !all.iter()
                .any(|s| s.1 == ["eight_rows=quad4", "eight_rows=quad8"])
        );
        let whole = whole_sets();
        assert_eq!(whole.len(), 19);
        let kernels = |s: &&(&str, Place)| !matches!(s.1, Line(_)) && refusal(1, &[s.0]).is_none();
        for s in SWITCHES.iter().filter(kernels) {
            assert!(whole.iter().any(|w| w.contains(&s.0)), "{}", s.0);
        }
        assert!(whole[..16].iter().all(|w| refusal(8, w).is_none()));
        // No set has two values of one switch.
        for set in whole.iter().chain(&combinations()) {
            let of = |n: &&str| n.split('=').next().unwrap().to_owned();
            let keys: std::collections::BTreeSet<String> = set.iter().map(of).collect();
            assert_eq!(keys.len(), set.len(), "{set:?}");
        }
        // Which of them round differently.
        let changes = |s: &Vec<&str>| s.contains(&"copy_blocks");
        let changes: Vec<bool> = combinations().iter().map(changes).collect();
        assert_eq!(
            changes,
            [
                false, true, false, true, true, false, true, true, true, false, true, true, true
            ]
        );
        // The weights of `--accuracy fast` meet every way to shape the products of a pass:
        // loading ahead does nothing beside `mul_add`, so it takes a set without.
        for (a, b) in [("wave_load", true), ("mul_add", false)] {
            let meets = |s: &Vec<&str>| {
                let has = |n: &str| s.contains(&n);
                has("accuracy=fast") && has(a) && has("gdp_waves") && !(b && has("mul_add"))
            };
            assert!(combinations().iter().any(meets), "{a}");
        }
    }
}
