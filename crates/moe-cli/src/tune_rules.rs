//! What `moe tune` tries and when a switch counts as faster. Nothing here touches a device.
//!
//! A switch wins only if all of this holds; a gain in both pairs alone happens in one of six
//! cases without any effect:
//!
//! 1. every answer has the tokens it has without the switch;
//! 2. the gain reaches the threshold of the switch, and at least [`LEAST`] percent;
//! 3. both measurements with it are better than both without;
//! 4. the gain is larger than what the spread between equal measurements explains, as measured
//!    in this run ([`Noise`]);
//! 5. nothing else that was measured beside it got slower by the same standard.
//!
//! A switch that rounds differently ([`Switch::rounds`], only with `--allow-rounding`) cannot
//! keep the first rule. In its place: the answers repeat, and wherever one parts from the answer
//! without the switch, the two words were nearly equal there and that happens seldom
//! ([`Likeness`]). For the fifth: no task loses more than [`MOST_LOSS`] percent, since another
//! text takes another time.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Smallest gain in percent that counts, whatever the threshold of a switch says.
pub const LEAST: f64 = 1.0;

/// Percent a task may lose to a switch that rounds differently.
pub const MOST_LOSS: f64 = 4.0;

/// How far apart in log probability the best word and another one may be where a switch that
/// rounds differently changed the choice, both without the switch, answers written without
/// chance. Between the ways of one recipe to round, 0.4 was the most in 15,236 places of real text
/// (99 of 100: 0.3).
pub const NEAR: f64 = 0.5;
/// Such places per hundred words, from three places on. Other rounding alone: 0.4 to 0.8.
pub const OFTEN: f64 = 3.0;

/// Which part of the work a switch changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Part {
    Prompts,
    Writing,
    /// Writing with one user, by the tasks for switches that round differently.
    Rounding,
    /// Writing with `top_p` or `top_k`, measured only with `--sampling`.
    Sampling,
    /// Only with several users.
    Together,
    /// Writing in very long conversations, measured only with `--long`.
    Long,
}

/// Where a switch is set.
#[derive(Clone, Copy, Debug)]
pub enum Set {
    /// In `prefill` of the profile.
    Prefill(&'static str),
    /// The same with a number.
    PrefillRows(&'static str, u32),
    /// In `write.fast`.
    Write(&'static str, &'static str),
    /// At the top of the profile.
    Top(&'static str, Setting),
    /// Several of them as one switch.
    Writes(&'static [(&'static str, &'static str)]),
    /// An option of `moe serve`.
    Option(&'static str, &'static str),
}

#[derive(Clone, Copy, Debug)]
pub enum Setting {
    On,
    Number(u32),
}

/// A gain that is asked for: of this measure, in percent or in its unit.
#[derive(Clone, Copy, Debug)]
pub enum Need {
    Percent(&'static str, f64),
    Amount(&'static str, f64),
}

#[derive(Clone, Copy)]
pub struct Switch {
    pub name: &'static str,
    pub part: Part,
    pub set: Set,
    /// One of these is enough.
    pub needs: &'static [Need],
    /// Part of `--quick`.
    pub quick: bool,
    /// Rounds differently, so its answers may have other tokens.
    pub rounds: bool,
    /// Measured with those of these on that have won, in both arms: they fill the same gap, so
    /// a gain without them would be counted twice. They come before it in [`SWITCHES`].
    pub upon: &'static [&'static str],
}

const fn switch(name: &'static str, part: Part, set: Set, needs: &'static [Need]) -> Switch {
    Switch {
        name,
        part,
        set,
        needs,
        quick: false,
        rounds: false,
        upon: &[],
    }
}

const fn quick(s: Switch) -> Switch {
    Switch { quick: true, ..s }
}

const fn upon(s: Switch, upon: &'static [&'static str]) -> Switch {
    Switch { upon, ..s }
}

const fn rounds(s: Switch) -> Switch {
    Switch { rounds: true, ..s }
}

pub const READ_SHORT: &str = "read_short_ms";
pub const READ_MIDDLE: &str = "read_middle_ms";
pub const READ_LONG: &str = "read_long_ms";
pub const WRITE: &str = "write_tokens_per_s";
pub const EDIT: &str = "edit_tokens_per_s";
pub const TOP_P: &str = "top_p_tokens_per_s";
pub const TOP_K: &str = "top_k_tokens_per_s";
pub const PASS: [(&str, u64); 4] = [
    ("pass_1_row_ms", 1),
    ("pass_2_rows_ms", 2),
    ("pass_4_rows_ms", 4),
    ("pass_8_rows_ms", 8),
];
/// The tasks for switches that round differently: a file given back with a small change, and
/// prose, where nothing is copied, as the check against losses.
pub const FILE_EN: &str = "file_english_tokens_per_s";
pub const FILE_DE: &str = "file_german_tokens_per_s";
pub const PROSE_EN: &str = "prose_english_tokens_per_s";
pub const PROSE_DE: &str = "prose_german_tokens_per_s";
/// Mean of the two files.
pub const FILES: &str = "files_tokens_per_s";
/// Several users who all write English, and who all write German: drafts are accepted at other
/// rates, so a switch can help one and not the other.
pub const TOGETHER_EN: &str = "together_english_tokens_per_s";
pub const TOGETHER_DE: &str = "together_german_tokens_per_s";
pub const LAST_FIRST: &str = "last_first_token_ms";
/// Writing behind so many tokens.
pub const LONG_250: &str = "write_at_250k_tokens_per_s";
pub const LONG_500: &str = "write_at_500k_tokens_per_s";

use Need::{Amount, Percent};
use Part::{Long, Prompts, Rounding, Sampling, Together, Writing};
use Set::{Option as Line, Prefill, PrefillRows, Top, Write, Writes};

/// All switches that are off in the profile and can change while the weights stay, in the order
/// they are measured: by the gain counted or computed for them, not measured.
pub const SWITCHES: &[Switch] = &[
    quick(switch(
        "gdp_beside",
        Prompts,
        Prefill("gdp_beside"),
        &[Percent(READ_LONG, 1.5)],
    )),
    quick(switch(
        "final_stretch_us",
        Writing,
        Top("final_stretch_us", Setting::Number(300)),
        &[Percent(WRITE, 1.0)],
    )),
    quick(switch(
        "pdense_live",
        Prompts,
        Prefill("pdense_live"),
        &[Percent(READ_SHORT, 2.0)],
    )),
    quick(switch(
        "head_scan",
        Writing,
        Write("head_scan", "copy"),
        &[Percent(WRITE, 1.0)],
    )),
    quick(switch(
        "expert_lean",
        Prompts,
        Prefill("expert_lean"),
        &[Percent(READ_LONG, 1.3)],
    )),
    quick(switch(
        "attn_fetch",
        Writing,
        Write("attn_fetch", "together"),
        &[Amount(PASS[0].0, 0.1), Amount(PASS[1].0, 0.1)],
    )),
    Switch {
        rounds: true,
        ..switch(
            "small_experts",
            Prompts,
            Prefill("small_experts"),
            &[Amount(READ_SHORT, 25.0)],
        )
    },
    // The same up to a number of rows, so that long prompts keep their kernels: first between the
    // short and the middle prompt, then between the middle and the long one. The second has to win
    // by the middle prompt, which only it changes.
    rounds(switch(
        "small_experts_768",
        Prompts,
        PrefillRows("small_experts_rows", 768),
        &[Amount(READ_SHORT, 25.0)],
    )),
    rounds(switch(
        "small_experts_3072",
        Prompts,
        PrefillRows("small_experts_rows", 3072),
        &[Amount(READ_MIDDLE, 25.0)],
    )),
    switch(
        "dense_blocks",
        Prompts,
        Prefill("dense_blocks"),
        // Prompts of every length have these products, as those of the two further below.
        &[
            Percent(READ_LONG, 1.3),
            Percent(READ_SHORT, 2.0),
            Percent(READ_MIDDLE, 2.0),
        ],
    ),
    switch(
        "expert_blocks",
        Prompts,
        Prefill("expert_blocks"),
        &[Percent(READ_LONG, 1.3)],
    ),
    switch(
        "join",
        Writing,
        Top("join", Setting::On),
        &[Percent(WRITE, 1.0)],
    ),
    switch(
        "expert_space",
        Prompts,
        Prefill("expert_space"),
        &[Percent(READ_LONG, 1.0)],
    ),
    switch(
        "moe_up",
        Writing,
        Write("moe_up", "first"),
        &[Percent(WRITE, 1.0)],
    ),
    // Passes of two to four rows, too: what one user writes with drafts.
    switch(
        "expert_start_all",
        Writing,
        Write("expert_start", "all"),
        &[Percent(WRITE, 1.0)],
    ),
    switch(
        "wave_load",
        Writing,
        Write("wave_load", "ahead"),
        &[Percent(WRITE, 1.0)],
    ),
    switch(
        "weight_loads",
        Writing,
        Write("weight_loads", "stream"),
        &[Percent(WRITE, 1.0)],
    ),
    // For one user only: with several, most passes begin with other rows than the last.
    switch(
        "ahead_tables",
        Writing,
        Write("ahead", "tables"),
        &[Percent(WRITE, 1.0)],
    ),
    switch(
        "ahead_draft",
        Writing,
        Write("ahead", "draft"),
        &[Percent(WRITE, 1.0)],
    ),
    // The state of a GDP layer runs beside its input product or beside the experts, and with the
    // second the shared expert has only half of the routed ones beside it. So each of the three is
    // measured on top of those before it.
    upon(
        switch(
            "experts_beside",
            Prompts,
            Prefill("experts_beside"),
            &[
                Percent(READ_LONG, 1.0),
                Percent(READ_SHORT, 2.0),
                Percent(READ_MIDDLE, 2.0),
            ],
        ),
        &["gdp_beside"],
    ),
    upon(
        switch(
            "moe_beside",
            Prompts,
            Prefill("moe_beside"),
            &[
                Percent(READ_LONG, 1.0),
                Percent(READ_SHORT, 2.0),
                Percent(READ_MIDDLE, 2.0),
            ],
        ),
        &["gdp_beside", "experts_beside"],
    ),
    switch(
        "draft_order",
        Writing,
        Write("draft_order", "chains"),
        &[Percent(WRITE, 1.0)],
    ),
    switch(
        "even_rows",
        Prompts,
        Prefill("even_rows"),
        &[Percent(READ_LONG, 1.0)],
    ),
    Switch {
        rounds: true,
        ..switch(
            "half_gdp",
            Prompts,
            Prefill("half_gdp"),
            &[Percent(READ_LONG, 1.0)],
        )
    },
    Switch {
        rounds: true,
        ..switch(
            "half_streams",
            Prompts,
            Prefill("half_streams"),
            &[Percent(READ_LONG, 1.0)],
        )
    },
    Switch {
        rounds: true,
        ..switch(
            "half_experts",
            Prompts,
            Prefill("half_experts"),
            &[Percent(READ_LONG, 1.0)],
        )
    },
    switch(
        "attn_uniform",
        Writing,
        Write("attn_uniform", "cast"),
        &[Percent(WRITE, 1.0)],
    ),
    // Drafts make the passes of one user two and three rows wide.
    switch(
        "gdp_waves",
        Writing,
        Write("gdp_waves", "w32"),
        &[Percent(WRITE, 1.0)],
    ),
    quick(rounds(switch(
        "copy_blocks",
        Rounding,
        Top("copy_blocks", Setting::On),
        &[Percent(FILES, 10.0)],
    ))),
    quick(rounds(switch(
        "mul_add",
        Rounding,
        Write("mul_add", "fma"),
        &[Amount(PASS[1].0, 0.4), Amount(PASS[3].0, 3.0)],
    ))),
    // Both shorten the arithmetic of the GDP input, and what is left of it with one depends on the
    // other.
    rounds(switch(
        "mul_add_waves",
        Rounding,
        Writes(MUL_ADD_WAVES),
        &[Amount(PASS[1].0, 0.4), Amount(PASS[3].0, 3.0)],
    )),
    quick(rounds(switch(
        "mul_add_users",
        Together,
        Write("mul_add", "fma"),
        &[Amount(PASS[2].0, 0.6), Amount(PASS[3].0, 3.0)],
    ))),
    // As many as there are users: the option takes no more than that.
    quick(switch(
        "join_prompts",
        Together,
        Line("join_prompts", "8"),
        &[Percent(LAST_FIRST, 1.0)],
    )),
    quick(switch(
        "pass_rule",
        Together,
        Line("pass_rule", "cost"),
        &[Percent(TOGETHER_EN, 2.0), Percent(TOGETHER_DE, 2.0)],
    )),
    quick(switch(
        "draft_group_together",
        Together,
        Write("draft_group", "together"),
        &[Percent(TOGETHER_EN, 3.0), Percent(TOGETHER_DE, 3.0)],
    )),
    quick(switch(
        "draft_group_kept",
        Together,
        Write("draft_group", "kept"),
        &[Percent(TOGETHER_EN, 1.5), Percent(TOGETHER_DE, 1.5)],
    )),
    quick(switch(
        "eight_rows_quad8",
        Together,
        Write("eight_rows", "quad8"),
        &[Amount(PASS[3].0, 1.0)],
    )),
    // Only passes of five and more rows change.
    switch(
        "expert_start",
        Together,
        Write("expert_start", "early"),
        &[Amount(PASS[3].0, 1.0)],
    ),
    switch(
        "expert_start_all_users",
        Together,
        Write("expert_start", "all"),
        &[Percent(TOGETHER_EN, 1.0), Percent(TOGETHER_DE, 1.0)],
    ),
    switch(
        "attn_fetch_users",
        Together,
        Write("attn_fetch", "together"),
        &[Percent(TOGETHER_EN, 1.0), Percent(TOGETHER_DE, 1.0)],
    ),
    switch(
        "attn_uniform_users",
        Together,
        Write("attn_uniform", "cast"),
        &[Percent(TOGETHER_EN, 1.0), Percent(TOGETHER_DE, 1.0)],
    ),
    switch(
        "weight_loads_users",
        Together,
        Write("weight_loads", "stream"),
        &[Percent(TOGETHER_EN, 1.0), Percent(TOGETHER_DE, 1.0)],
    ),
    // The time between two passes: waking up, and reading what the last one left.
    switch(
        "final_stretch_users",
        Together,
        Top("final_stretch_us", Setting::Number(300)),
        &[Percent(TOGETHER_EN, 1.0), Percent(TOGETHER_DE, 1.0)],
    ),
    // Too little each to be seen alone.
    switch(
        "small_ones_users",
        Together,
        Writes(SMALL_ONES),
        &[Percent(TOGETHER_EN, 1.0), Percent(TOGETHER_DE, 1.0)],
    ),
    switch(
        "eight_rows_quad4",
        Together,
        Write("eight_rows", "quad4"),
        &[Amount(PASS[3].0, 1.0)],
    ),
    switch(
        "gdp_waves_users",
        Together,
        Write("gdp_waves", "w32"),
        &[Amount(PASS[2].0, 0.3), Amount(PASS[3].0, 1.0)],
    ),
    switch(
        "mtp_context",
        Together,
        Write("mtp_context", "rows"),
        &[Amount(PASS[2].0, 0.3), Amount(PASS[3].0, 0.3)],
    ),
    switch(
        "draft_order_users",
        Together,
        Write("draft_order", "chains"),
        &[Percent(TOGETHER_EN, 1.0), Percent(TOGETHER_DE, 1.0)],
    ),
    // Behind the others: what rounds differently shares no measurement with its neighbours.
    rounds(switch(
        "mul_add_waves_users",
        Together,
        Writes(MUL_ADD_WAVES),
        &[Amount(PASS[2].0, 0.6), Amount(PASS[3].0, 3.0)],
    )),
    switch(
        "head_rank",
        Sampling,
        Write("head_rank", "free"),
        &[Percent(TOP_P, 1.0), Percent(TOP_K, 1.0)],
    ),
    switch(
        "draft_filter",
        Sampling,
        Write("draft_filter", "free"),
        &[Percent(TOP_P, 1.0)],
    ),
    switch(
        "index_sieve",
        Long,
        Write("index_sieve", "coarse"),
        &[Percent(LONG_250, 1.0), Percent(LONG_500, 1.0)],
    ),
];

const MUL_ADD_WAVES: &[(&str, &str)] = &[("mul_add", "fma"), ("gdp_waves", "w32")];

const SMALL_ONES: &[(&str, &str)] = &[
    ("host_read", "lean"),
    ("head_scan", "copy"),
    ("moe_up", "first"),
];

/// Switches that are two others at once, and those two.
const BOTH: [(&str, [&str; 2]); 2] = [
    ("mul_add_waves", ["mul_add", "gdp_waves"]),
    ("mul_add_waves_users", ["mul_add_users", "gdp_waves_users"]),
];

/// Switches that exclude each other: the one that gains more stays.
const EITHER: [[&str; 2]; 6] = [
    ["ahead_tables", "ahead_draft"],
    ["draft_group_kept", "draft_group_together"],
    ["small_experts", "expert_space"],
    ["eight_rows_quad4", "eight_rows_quad8"],
    ["expert_start", "expert_start_all_users"],
    // Of one user and of several, so never both; two values of one key all the same.
    ["expert_start", "expert_start_all"],
];

/// Whether only one of the two can be on.
pub fn exclude_each_other(a: &str, b: &str) -> bool {
    let in_it = |both: &str, one: &str| BOTH.iter().any(|(b, of)| *b == both && of.contains(&one));
    EITHER.iter().any(|p| p.contains(&a) && p.contains(&b))
        || a != b && TILES.contains(&a) && TILES.contains(&b)
        || in_it(a, b)
        || in_it(b, a)
}

/// Small expert tiles everywhere, up to the narrower and up to the wider limit: one of them.
const TILES: [&str; 3] = ["small_experts", "small_experts_768", "small_experts_3072"];

/// Which of [`TILES`] stays, by what has won. Everywhere takes the place of the wider limit,
/// unless long prompts have the spare values then. Where only the narrower limit won, the middle
/// prompt gained nothing by them, and they end before it.
fn tiles(won: impl Fn(&str) -> bool) -> Option<&'static str> {
    let [all, near, far] = TILES;
    if won(all) && won(far) && !won("expert_space") {
        return Some(all);
    }
    [far, near, all].into_iter().find(|n| won(n))
}

/// Switches that are measured only with `--allow-rounding`, and what each may change.
pub const ASKED_FOR: &[(&str, &str)] = &[
    (
        "copy_blocks",
        "long passages that an answer copies are checked on the path that reads prompts, which \
         rounds differently from the one that writes; only with one user who writes alone",
    ),
    (
        "mul_add",
        "the products of the write path round once per weight instead of twice, in every answer",
    ),
    (
        "mul_add_users",
        "the products of the write path round once per weight instead of twice, in every answer",
    ),
    (
        "mul_add_waves",
        "the same as mul_add; the waves of the GDP input change no bit",
    ),
    (
        "mul_add_waves_users",
        "the same as mul_add_users; the waves of the GDP input change no bit",
    ),
    (
        "small_experts_768",
        "short groups of rows go through other expert kernels, in prompts or rests of prompts of at \
         most 768 tokens",
    ),
    (
        "small_experts_3072",
        "the same in prompts or rests of prompts of at most 3072 tokens",
    ),
    (
        "half_gdp",
        "the inputs of the GDP layers are rounded to 16 bits between two kernels that read prompts",
    ),
    (
        "half_streams",
        "the residual streams are rounded to 16 bits between two kernels that read prompts",
    ),
    (
        "half_experts",
        "the outputs of the experts are rounded to 16 bits between two kernels that read prompts",
    ),
];

/// Whether this call measures the switch.
pub fn asked_for(name: &str, allow_rounding: bool) -> bool {
    allow_rounding || !ASKED_FOR.iter().any(|(n, _)| *n == name)
}

/// Whether a switch sets this key of `write.fast`, alone or with others.
pub fn writes(switch: &str, key: &str) -> bool {
    match find(switch).map(|s| s.set) {
        Some(Write(k, _)) => k == key,
        Some(Writes(list)) => list.iter().any(|(k, _)| *k == key),
        _ => false,
    }
}

pub fn find(name: &str) -> Option<&'static Switch> {
    SWITCHES.iter().find(|s| s.name == name)
}

/// Sets these switches in a profile. Options of the command line are left out.
pub fn apply(profile: &mut Value, names: &[&str]) {
    for s in names.iter().filter_map(|n| find(n)) {
        match s.set {
            Prefill(key) => profile["prefill"][key] = true.into(),
            PrefillRows(key, rows) => profile["prefill"][key] = rows.into(),
            Write(key, value) => profile["write"]["fast"][key] = value.into(),
            Writes(list) => {
                for (key, value) in list {
                    profile["write"]["fast"][key] = (*value).into();
                }
            }
            Top(key, Setting::On) => profile[key] = true.into(),
            Top(key, Setting::Number(n)) => profile[key] = n.into(),
            Line(..) => {}
        }
    }
}

/// Passes of so many rows a reading needs before their mean time says anything.
pub const ENOUGH: u64 = 20;

/// What one set of runs gave.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Reading {
    pub values: BTreeMap<String, f64>,
    /// Digest of the tokens of every answer.
    pub answers: BTreeMap<String, String>,
    /// How many write passes had so many rows, and the milliseconds of one on average.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub rows: BTreeMap<u64, (u64, f64)>,
    /// With one user: what all of the writing took.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub whole: Option<Whole>,
}

/// Milliseconds of all writing of a reading.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Whole {
    /// From the end of each prompt to the end of its answer.
    pub wall: f64,
    /// Of it in drafts of the MTP layer.
    pub drafts: f64,
}

impl Reading {
    /// Four decimals, so that the file gives back the same number. What is no number stays out:
    /// the file could not be read with it.
    pub fn put(&mut self, measure: &str, value: f64) {
        if value.is_finite() {
            self.values
                .insert(measure.into(), (value * 1e4).round() / 1e4);
        }
    }
}

/// The four readings of one switch: without, with, with, without.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Block {
    pub before: Reading,
    pub first: Reading,
    pub second: Reading,
    pub after: Reading,
    /// For switches that round differently: where the answers part.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub likeness: Option<Likeness>,
    /// Switches that were on in all four ([`Switch::upon`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub upon: Vec<String>,
}

/// Answers without and with a switch, compared up to the first word that differs. Behind it they
/// are answers to different texts, and a comparison says nothing about the switch.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Likeness {
    pub answers: usize,
    /// Words compared, the differing ones included.
    pub compared: usize,
    /// For each differing word: how far the less likely of the two lies behind the most likely
    /// one, in log probability without the switch.
    #[serde(deserialize_with = "gaps")]
    pub gaps: Vec<f64>,
}

/// JSON has no word for a distance that is no number and writes `null`. Read as an error it would
/// take every other measurement with it; as what it was, it locks its switch.
fn gaps<'de, D: serde::Deserializer<'de>>(from: D) -> Result<Vec<f64>, D::Error> {
    let list = Vec::<Option<f64>>::deserialize(from)?;
    Ok(list.into_iter().map(|g| g.unwrap_or(f64::NAN)).collect())
}

impl Likeness {
    /// Whether other rounding explains the differences; if not, why.
    pub fn check(&self) -> Result<(), String> {
        if let Some(gap) = self.gaps.iter().copied().find(|g| *g > NEAR || g.is_nan()) {
            return Err(format!(
                "a clear choice came out differently (distance {gap:.2}, rounding explains {NEAR})"
            ));
        }
        let places = self.gaps.len();
        if places >= 3 && places as f64 * 100.0 > OFTEN * self.compared as f64 {
            return Err(format!(
                "{places} differences in {} words are more than rounding explains",
                self.compared
            ));
        }
        Ok(())
    }

    /// For people.
    pub fn text(&self) -> String {
        let far = self.gaps.iter().copied().fold(0.0, f64::max);
        match self.gaps.len() {
            0 => format!("all {} answers have the same words", self.answers),
            n => format!(
                "{n} of {} answers part from those without it, each between two words nearly as \
                 likely (distance at most {far:.2})",
                self.answers
            ),
        }
    }
}

impl Block {
    fn four(&self, measure: &str) -> Option<[f64; 4]> {
        if measure == WIDE {
            return self.wide();
        }
        if measure == EVEN {
            return self.even();
        }
        let v = |r: &Reading| r.values.get(measure).copied().filter(|v| *v > 0.0);
        Some([
            v(&self.before)?,
            v(&self.after)?,
            v(&self.first)?,
            v(&self.second)?,
        ])
    }

    /// Gain in percent and in the unit of the measure, and whether all four comparisons agree.
    fn gain(&self, measure: &str) -> Option<(f64, f64, bool)> {
        let [a, b, x, y] = self.four(measure)?;
        let sign = if higher_is_better(measure) { 1.0 } else { -1.0 };
        let (without, with) = ((a + b) / 2.0, (x + y) / 2.0);
        let amount = sign * (with - without);
        let agree = [a, b]
            .iter()
            .all(|p| [x, y].iter().all(|q| sign * (q - p) * amount > 0.0));
        Some((100.0 * amount / without, amount, agree))
    }

    /// Whether the gain is larger than equal measurements of this block lie apart. Over a whole
    /// run a single jump of the clock is lost among the others, here it is half of a gain.
    fn steady(&self, measure: &str) -> bool {
        self.four(measure).is_some_and(|[a, b, x, y]| {
            let gain = ((x + y) - (a + b)).abs() / 2.0;
            gain > (a - b).abs().max((x - y).abs())
        })
    }
}

pub fn higher_is_better(measure: &str) -> bool {
    measure.ends_with("_per_s")
}

/// How far equal measurements lie apart: standard deviation in percent of one, over all pairs
/// of a run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Noise {
    pub percent: f64,
    pub pairs: usize,
}

impl Noise {
    pub fn of<'a>(blocks: impl Iterator<Item = &'a Block>, measure: &str) -> Option<Noise> {
        let mut squares = Vec::new();
        for [a, b, x, y] in blocks.filter_map(|b| b.four(measure)) {
            for (p, q) in [(a, b), (x, y)] {
                squares.push((200.0 * (p - q) / (p + q)).powi(2) / 2.0);
            }
        }
        let pairs = squares.len();
        (pairs > 0).then(|| Noise {
            percent: (squares.iter().sum::<f64>() / pairs as f64).sqrt(),
            pairs,
        })
    }

    /// The gain in percent that chance reaches in one of twenty cases, or with `choices`
    /// measures to win by in one of twenty over all of them.
    fn bar(self, choices: usize) -> f64 {
        // Student's t for one side, by the number of pairs.
        const ONE: [f64; 10] = [6.31, 2.92, 2.35, 2.13, 2.02, 1.94, 1.89, 1.86, 1.83, 1.81];
        const TWO: [f64; 10] = [12.7, 4.30, 3.18, 2.78, 2.57, 2.45, 2.36, 2.31, 2.26, 2.23];
        const THREE: [f64; 10] = [19.1, 5.34, 3.74, 3.19, 2.91, 2.75, 2.64, 2.57, 2.51, 2.47];
        let table = match choices {
            0 | 1 => ONE,
            2 => TWO,
            _ => THREE,
        };
        table[self.pairs.clamp(1, 10) - 1] * self.percent
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// Faster by this many percent.
    Faster(f64),
    /// Not faster, or by less than asked for.
    NotFaster,
    /// Better on average, but not beyond the spread of equal measurements.
    WithinNoise,
    /// Faster by this many percent, but not when it was measured again (`--repeat`).
    NotAgain(f64),
    /// Faster or, beside a gain in something else, slower, but in passes of other rows, which
    /// chance can do as well.
    OtherRows(String),
    /// Faster in one thing and slower in another.
    SlowerElsewhere(String),
    /// Answers with other tokens.
    OtherTokens,
    /// A switch that rounds differently changed more than rounding explains.
    MoreThanRounding(String),
    /// Faster, but rounds differently and nobody asked for that (`--allow-rounding`).
    RoundsDifferently(f64),
    NotMeasured(String),
}

impl Verdict {
    /// For people.
    pub fn text(&self) -> String {
        match self {
            Verdict::Faster(g) => format!("faster by {g:.1} %"),
            Verdict::NotFaster => "not faster, or by too little".into(),
            Verdict::WithinNoise => "unclear: within the spread of equal measurements".into(),
            Verdict::NotAgain(g) => {
                format!("unclear: faster by {g:.1} % at first, but not when measured again")
            }
            Verdict::SlowerElsewhere(m) => format!("faster, but {m} got worse"),
            Verdict::OtherRows(rows) => format!(
                "unclear: the passes had other rows, which alone changes the speed ({rows})"
            ),
            Verdict::OtherTokens => "LOCKED: other tokens".into(),
            Verdict::MoreThanRounding(why) => format!("LOCKED: {why}"),
            Verdict::RoundsDifferently(g) => {
                format!("faster by {g:.1} %, but rounds differently (--allow-rounding)")
            }
            Verdict::NotMeasured(why) => format!("not measured: {why}"),
        }
    }
}

/// The verdict on one switch. `blocks`: all of this run, for the spread.
pub fn judge(s: &Switch, block: &Block, blocks: &[&Block], allow_rounding: bool) -> Verdict {
    let same = |a: &Reading, b: &Reading| a.answers == b.answers && !a.answers.is_empty();
    if !same(&block.before, &block.after) || !same(&block.first, &block.second) {
        return Verdict::OtherTokens;
    }
    if !same(&block.before, &block.first) {
        match &block.likeness {
            Some(l) if s.rounds => {
                if let Err(why) = l.check() {
                    return Verdict::MoreThanRounding(why);
                }
            }
            _ => return Verdict::OtherTokens,
        }
    }
    let noise = |m: &str| Noise::of(blocks.iter().copied(), m);
    let (mut best, mut unclear, mut seen) = (None::<f64>, false, false);
    let uneven = block.uneven(rows_with(&[s.name]));
    let mut by_rows = false;
    for need in s.needs {
        let (Percent(measure, least) | Amount(measure, least)) = *need;
        let measure = block.at_equal_rows(&[s.name], measure);
        let Some((percent, amount, agree)) = block.gain(measure) else {
            continue;
        };
        seen = true;
        let gained = if matches!(need, Percent(..)) {
            percent
        } else {
            amount
        };
        if gained < least || percent < LEAST {
            continue;
        }
        match noise(measure) {
            Some(n) if agree && block.steady(measure) && percent > n.bar(s.needs.len()) => {
                // The time of a pass is one of equal rows.
                if uneven && by_speed(measure) {
                    by_rows = true;
                    continue;
                }
                best = Some(best.map_or(percent, |b| b.max(percent)));
            }
            _ => unclear = true,
        }
    }
    let Some(best) = best else {
        return if !seen {
            Verdict::NotMeasured("the passes it changes did not occur".into())
        } else if by_rows {
            Verdict::OtherRows(block.rows_text().unwrap_or_default())
        } else if unclear {
            Verdict::WithinNoise
        } else {
            Verdict::NotFaster
        };
    };
    if let Some(loss) = slower(block, blocks, s.rounds, uneven) {
        return loss;
    }
    if s.rounds && !allow_rounding {
        return Verdict::RoundsDifferently(best);
    }
    Verdict::Faster(best)
}

/// The verdict on a switch that was faster and was measured `again`. Of many switches without
/// any effect one of twenty is faster by chance; that it is once more is rare. The second gain
/// alone has to reach half of what chance explains, and both on average the threshold.
pub fn judge_again(
    s: &Switch,
    first: &Block,
    again: &Block,
    blocks: &[&Block],
    allow_rounding: bool,
) -> Verdict {
    let once = judge(s, first, blocks, allow_rounding);
    let Verdict::Faster(best) = once else {
        return once;
    };
    let second = judge(s, again, blocks, allow_rounding);
    if matches!(
        second,
        Verdict::OtherTokens
            | Verdict::MoreThanRounding(_)
            | Verdict::OtherRows(_)
            | Verdict::SlowerElsewhere(_)
    ) {
        return second;
    }
    let means = s.needs.iter().filter_map(|need| {
        let (Percent(measure, least) | Amount(measure, least)) = *need;
        let even = first.at_equal_rows(&[s.name], measure);
        let measure = match again.at_equal_rows(&[s.name], measure) == even {
            true => even,
            false => measure,
        };
        let (p, a, _) = first.gain(measure)?;
        let (q, b, _) = again.gain(measure)?;
        let bar = Noise::of(blocks.iter().copied(), measure)?.bar(s.needs.len());
        let mean = (p + q) / 2.0;
        let reached = match need {
            Percent(..) => mean,
            Amount(..) => (a + b) / 2.0,
        };
        (reached >= least && mean >= LEAST && q > bar / 2.0).then_some(mean)
    });
    means
        .reduce(f64::max)
        .map_or(Verdict::NotAgain(best), Verdict::Faster)
}

/// Whether the number of rows of the passes changes this measure.
fn by_speed(measure: &str) -> bool {
    measure.ends_with("_per_s")
}

/// Whether a user notices this measure. The time of a pass is none: a switch that shares passes
/// differently changes what a pass of so many rows holds.
fn counts(measure: &str) -> bool {
    !measure.starts_with("pass_")
}

/// A measure that got clearly worse; with other rounding, one that lost more than [`MOST_LOSS`].
/// Where the passes have other rows (`uneven`), fewer tokens per second are unclear, no loss.
fn slower(block: &Block, blocks: &[&Block], rounds: bool, uneven: bool) -> Option<Verdict> {
    let clearly = |m: &&String| {
        if rounds {
            return block.gain(m).is_some_and(|(p, ..)| p < -MOST_LOSS);
        }
        let noise = Noise::of(blocks.iter().copied(), m);
        matches!((block.gain(m), noise), (Some((percent, _, true)), Some(n))
            if -percent >= LEAST && -percent > n.bar(1))
    };
    let measures = block.before.values.keys().filter(|m| counts(m));
    let (by_rows, lost): (Vec<&String>, Vec<_>) = measures
        .filter(clearly)
        .partition(|m| uneven && by_speed(m));
    // At equal rows it can be told after all.
    let even = uneven && !rounds && block.even().is_some();
    let even_name = EVEN.to_owned();
    match lost.first() {
        Some(m) => Some(Verdict::SlowerElsewhere((*m).clone())),
        None if even && clearly(&&even_name) => Some(Verdict::SlowerElsewhere(even_name)),
        None if by_rows.is_empty() || even => None,
        None => Some(Verdict::OtherRows(block.rows_text().unwrap_or_default())),
    }
}

/// The switches for writing that did not win alone, as one switch: together they may reach what
/// none of them does.
pub const SMALL: Switch = switch("small_ones", Writing, Line("", ""), &[Percent(WRITE, 1.0)]);

/// The members of [`SMALL`]: measured, with the same tokens, and neither faster on their own nor
/// slower in anything. One whose two measurements both lie below both without it stays out.
///
/// They are chosen by their own measurements and judged by a new one, so a set without any effect
/// wins no more often than a single switch.
pub fn small(
    blocks: &BTreeMap<String, Block>,
    verdicts: &BTreeMap<String, Verdict>,
) -> Vec<&'static str> {
    let member = |s: &&Switch| {
        let undecided = matches!(
            verdicts.get(s.name),
            Some(Verdict::NotFaster | Verdict::WithinNoise | Verdict::NotAgain(_))
        );
        let gain = blocks.get(s.name);
        let gain = gain.and_then(|b| b.gain(b.at_equal_rows(&[s.name], WRITE)));
        let worse = |(percent, _, agree): (f64, f64, bool)| agree && percent < 0.0;
        s.part == Writing && !s.rounds && undecided && gain.is_some_and(|g| !worse(g))
    };
    let names: Vec<_> = SWITCHES.iter().filter(member).map(|s| s.name).collect();
    // One alone has had its chance.
    if names.len() > 1 { names } else { Vec::new() }
}

/// The winners that can be on together. Of a switch that is two others at once and of those two,
/// what gained most stays: where both at once were measured and are not the best, the better one
/// of the two is on alone.
pub fn together(verdicts: &BTreeMap<String, Verdict>) -> Vec<&'static str> {
    let faster = |name: &str| match verdicts.get(name) {
        Some(Verdict::Faster(g)) => Some(*g),
        _ => None,
    };
    let stays = tiles(|name| faster(name).is_some());
    let gain = |name: &str| {
        let goes = TILES.contains(&name) && stays != Some(name);
        faster(name).filter(|_| !goes)
    };
    let loses = |name: &str| {
        EITHER.iter().any(|pair| {
            let [a, b] = pair.map(|n| gain(n).unwrap_or(f64::MIN));
            name == pair[if a >= b { 1 } else { 0 }] && a.min(b) > f64::MIN
        })
    };
    let beaten = |name: &str| {
        BOTH.iter().any(|(both, [a, b])| {
            let of = |n: &str| gain(n).unwrap_or(f64::MIN);
            let (one, better) = if of(a) >= of(b) { (b, a) } else { (a, b) };
            let measured = !matches!(verdicts.get(*both), None | Some(Verdict::NotMeasured(_)));
            if of(both) > of(better) {
                name == *a || name == *b
            } else {
                name == *both || measured && name == *one
            }
        })
    };
    let names = SWITCHES.iter().map(|s| s.name);
    names
        .filter(|n| gain(n).is_some() && !loses(n) && !beaten(n))
        .collect()
}

/// Those of [`Switch::upon`] that have won, and of two that exclude each other the better one.
pub fn won(s: &Switch, verdicts: &BTreeMap<String, Verdict>) -> Vec<&'static str> {
    let gain = |n: &str| match verdicts.get(n) {
        Some(Verdict::Faster(g)) => Some(*g),
        _ => None,
    };
    let beaten = |n: &str| {
        let other = |pair: &[&'static str; 2]| match pair {
            [a, b] if *a == n => Some(*b),
            [a, b] if *b == n => Some(*a),
            _ => None,
        };
        let others = EITHER.iter().filter_map(other);
        let mut others = others.filter(|o| s.upon.contains(o));
        others.any(|o| gain(o) > gain(n))
    };
    let has = |n: &&&str| gain(n).is_some() && !beaten(n);
    s.upon.iter().filter(has).copied().collect()
}

/// Whether all winners at once are as good as they were one by one: the same tokens, nothing
/// clearly slower, something clearly faster, and no gain clearly smaller than that of one of them
/// `alone`.
pub fn judge_together(
    block: &Block,
    blocks: &[&Block],
    names: &[&str],
    alone: &BTreeMap<String, Block>,
) -> Result<(), String> {
    let rounds = names.iter().any(|n| find(n).is_some_and(|s| s.rounds));
    if block.before.answers != block.after.answers || block.first.answers != block.second.answers {
        return Err("answers are not repeatable".into());
    }
    if block.before.answers != block.first.answers {
        match &block.likeness {
            Some(l) if rounds => l.check()?,
            _ => return Err("other tokens than without them".into()),
        }
    }
    let uneven = block.uneven(rows_with(names));
    match slower(block, blocks, rounds, uneven) {
        Some(Verdict::SlowerElsewhere(measure)) => return Err(format!("{measure} got worse")),
        Some(unclear) => return Err(unclear.text()),
        None => {}
    }
    let clear = |b: &Block, m: &str| {
        let bar = Noise::of(blocks.iter().copied(), m)?.bar(1);
        let (percent, _, agree) = b.gain(m)?;
        let clear = agree && b.steady(m) && percent >= LEAST && percent > bar;
        clear.then_some((percent, bar))
    };
    let gains = |m: &&String| clear(block, m).is_some();
    for (name, one) in names.iter().filter_map(|n| alone.get_key_value(*n)) {
        let measures = one.before.values.keys().filter(|m| counts(m));
        let other = uneven || one.uneven(rows_with(&[name.as_str()]));
        for m in measures {
            let mut m = m.as_str();
            if other && by_speed(m) {
                m = block.at_equal_rows(names, m);
                if by_speed(m) || one.even().is_none() {
                    continue;
                }
            }
            let (Some((most, bar)), Some((all, ..))) = (clear(one, m), block.gain(m)) else {
                continue;
            };
            // Both gains spread, so their difference does by the root of two.
            if one.upon.is_empty() && most - all > (bar * std::f64::consts::SQRT_2).max(LEAST) {
                return Err(format!(
                    "{m} gains {all:.1} %, and {most:.1} % with {name} alone"
                ));
            }
        }
    }
    let measures = block.before.values.keys().filter(|m| counts(m));
    let faster: Vec<&String> = measures.filter(gains).collect();
    let even = uneven && clear(block, block.at_equal_rows(names, WRITE)).is_some();
    if even && block.even().is_some() || faster.iter().any(|m| !(uneven && by_speed(m))) {
        Ok(())
    } else if !faster.is_empty() {
        Err(Verdict::OtherRows(block.rows_text().unwrap_or_default()).text())
    } else {
        Err("no gain beyond the noise".into())
    }
}

const RULE: &str = "pass_rule";

/// A switch as it is measured with this many users. With two and four the rule that shares the
/// passes comes first, and what depends on them is measured with the rule that won.
pub fn here(s: &Switch, users: u32) -> Switch {
    let (needs, upon): (&[Need], &[&str]) = match (users, s.name) {
        // Both make drafts beside others pay.
        (2, RULE) => (s.needs, &["draft_group_together"]),
        (2 | 4, "draft_order_users") => {
            (s.needs, &[RULE, "draft_group_together", "draft_group_kept"])
        }
        (4, "eight_rows_quad8" | "eight_rows_quad4" | "expert_start") => {
            (&[Amount(WIDE, 1.0)], &[RULE])
        }
        (4, "draft_group_together" | "draft_group_kept" | "expert_start_all_users") => {
            (s.needs, &[RULE])
        }
        // It takes the GDP input from the kernels for eight rows.
        (4, "gdp_waves_users") => (
            &[Amount(PASS[2].0, 0.3), Amount(WIDE, 1.0)],
            &[RULE, "eight_rows_quad8", "eight_rows_quad4"],
        ),
        _ => (s.needs, s.upon),
    };
    Switch { needs, upon, ..*s }
}

/// Fewest rows of the passes a switch changes, where only [`RULE`] makes passes so wide: with
/// four users no other rule drafts while all of them write.
fn least_rows(name: &str, users: u32) -> Option<u64> {
    match (users, name) {
        (4, "eight_rows_quad8" | "eight_rows_quad4" | "expert_start" | "draft_order_users") => {
            Some(5)
        }
        // Two drafts are the smallest group.
        (4, "draft_group_together" | "draft_group_kept") => Some(6),
        _ => None,
    }
}

/// Whether a switch does nothing without `--pass-rule cost`.
pub fn needs_rule(name: &str, users: u32) -> bool {
    least_rows(name, users).is_some()
}

/// Whether the passes a switch changes can occur with this many users under any rule.
pub fn possible(s: &Switch, users: u32) -> bool {
    match s.name {
        // At most four rows with two users, drafts included.
        "eight_rows_quad8" | "eight_rows_quad4" | "expert_start" => users > 2,
        // Eight users fill a pass without drafts. Nearly every pass has eight rows then, where
        // both values of `expert_start` do the same.
        "draft_group_together"
        | "draft_group_kept"
        | "draft_order_users"
        | "expert_start_all_users" => users < 8,
        _ => true,
    }
}

/// Whether they do occur. `rule`: the measurement of `pass_rule`, if that has won. Both readings
/// with it must have had such passes: the rule makes them only where they pay.
pub fn occurs(s: &Switch, users: u32, rule: Option<&Block>) -> bool {
    let seen = |least: u64, r: &Reading| {
        let passes: u64 = r.rows.range(least..).map(|(_, (n, _))| n).sum();
        passes >= ENOUGH
    };
    possible(s, users)
        && least_rows(s.name, users).is_none_or(|least| {
            rule.is_some_and(|b| seen(least, &b.first) && seen(least, &b.second))
        })
}

/// These switches when one of them goes: what does nothing without it goes too.
pub fn without(names: &[&'static str], goes: &str, users: u32) -> Vec<&'static str> {
    let stays = |n: &&str| *n != goes && !(goes == RULE && needs_rule(n, users));
    names.iter().copied().filter(stays).collect()
}

/// Mean time of the passes of five to eight rows, which go through the same kernels. Every number
/// of rows weighs the same in all four readings, so more short passes are no gain.
pub const WIDE: &str = "pass_5_to_8_rows_ms";

/// Mean time of a pass with one user, with its drafts and what lies between two passes, as if all
/// four readings had had the same passes. Between two runs of the same answer it differed half as
/// much as the tokens per second.
pub const EVEN: &str = "pass_at_equal_rows_ms";
/// Share of its passes that a reading has to have in common with the others for that.
const COMMON: f64 = 0.75;

/// What a switch does to the number of rows of the passes.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Rows {
    /// Nothing: other rows are chance.
    Same,
    /// It makes drafts or their beginning cheaper, so there may be more of them in both readings.
    Moved,
    /// Other rows are what it is for, or its answers have other words.
    Chosen,
}

fn rows_with(names: &[&str]) -> Rows {
    let of = |n: &&str| match *n {
        RULE => Rows::Chosen,
        n if find(n).is_some_and(|s| s.rounds) => Rows::Chosen,
        "draft_group_together" | "draft_group_kept" | "join_prompts" => Rows::Moved,
        _ => Rows::Same,
    };
    names.iter().map(of).max().unwrap_or(Rows::Same)
}

/// Share of the passes that may have other rows between two readings. The same answer in passes
/// of other rows takes another time without any switch; so few of them are worth less than
/// [`LEAST`].
const OTHER_ROWS: f64 = 0.1;

impl Reading {
    /// The share of every number of rows.
    fn shares(&self) -> BTreeMap<u64, f64> {
        let all: u64 = self.rows.values().map(|(n, _)| n).sum();
        let share = |(rows, (n, _)): (&u64, &(u64, f64))| (*rows, *n as f64 / all.max(1) as f64);
        self.rows.iter().map(share).collect()
    }

    /// How many rows a pass had on average.
    pub fn mean_rows(&self) -> f64 {
        self.shares().iter().map(|(n, s)| *n as f64 * s).sum()
    }

    /// For people: `4 rows 90 %, 8 rows 10 %`.
    pub fn rows_text(&self) -> String {
        let shares = self.shares();
        let list = shares.iter().filter(|(_, s)| **s >= 0.005);
        let text = |(rows, s): (&u64, &f64)| {
            let many = if *rows == 1 { "" } else { "s" };
            format!("{rows} row{many} {:.0} %", s * 100.0)
        };
        list.map(text).collect::<Vec<_>>().join(", ")
    }
}

/// The share of the passes that have other rows in the one than in the other; none where nobody
/// counted.
fn other_rows(a: &Reading, b: &Reading) -> f64 {
    if a.rows.is_empty() || b.rows.is_empty() {
        return 0.0;
    }
    let (a, b) = (a.shares(), b.shares());
    let of = |m: &BTreeMap<u64, f64>, n: &u64| m.get(n).copied().unwrap_or(0.0);
    let all: std::collections::BTreeSet<&u64> = a.keys().chain(b.keys()).collect();
    all.iter()
        .map(|n| (of(&a, n) - of(&b, n)).abs())
        .sum::<f64>()
        / 2.0
}

impl Block {
    /// Whether the readings differ in the rows of their passes by more than these switches
    /// explain.
    fn uneven(&self, rows: Rows) -> bool {
        let equal = [(&self.before, &self.after), (&self.first, &self.second)];
        let arms = [&self.before, &self.after];
        let arms = arms.map(|a| [(a, &self.first), (a, &self.second)]);
        let pairs: Vec<_> = match rows {
            Rows::Chosen => Vec::new(),
            Rows::Moved => equal.into(),
            Rows::Same => equal
                .into_iter()
                .chain(arms.into_iter().flatten())
                .collect(),
        };
        pairs.iter().any(|(a, b)| other_rows(a, b) > OTHER_ROWS)
    }

    /// Whether all four readings say how many rows their passes had.
    pub fn counted(&self) -> bool {
        let four = [&self.before, &self.first, &self.second, &self.after];
        four.iter().all(|r| !r.rows.is_empty())
    }

    /// The rows of the passes in all four readings, if they are not alike, whatever the reason.
    pub fn rows_text(&self) -> Option<String> {
        self.uneven(Rows::Same).then(|| {
            format!(
                "without {}; with {}; with {}; without {}",
                self.before.rows_text(),
                self.first.rows_text(),
                self.second.rows_text(),
                self.after.rows_text()
            )
        })
    }

    /// What to compare for this measure: tokens per second of one user as [`EVEN`], if these
    /// switches are not there to change the rows and everything for it was counted.
    fn at_equal_rows<'a>(&self, names: &[&str], measure: &'a str) -> &'a str {
        let even = measure == WRITE && rows_with(names) == Rows::Same && self.even().is_some();
        if even { EVEN } else { measure }
    }

    /// [`EVEN`] of before, after, first and second. A draft step belongs to each row beyond the
    /// first, so deeper drafts are longer as well; the rest belongs to the pass.
    fn even(&self) -> Option<[f64; 4]> {
        let four = [&self.before, &self.after, &self.first, &self.second];
        let enough = |r: &Reading, n: &u64| r.rows.get(n).is_some_and(|p| p.0 >= ENOUGH);
        let all = self.before.rows.keys().copied();
        let common: Vec<u64> = all.filter(|n| four.iter().all(|r| enough(r, n))).collect();
        let passes = |r: &Reading, n: &u64| r.rows.get(n).map_or(0.0, |p| p.0 as f64);
        let weight = |n: &u64| four.iter().map(|r| passes(r, n)).sum::<f64>();
        let weights: f64 = common.iter().map(weight).sum();
        let mut out = [0.0; 4];
        for (to, r) in out.iter_mut().zip(four) {
            let whole = r.whole?;
            let (mut count, mut own, mut drafted) = (0.0, 0.0, 0.0);
            for (n, (passes, ms)) in &r.rows {
                count += *passes as f64;
                own += *passes as f64 * ms;
                drafted += *passes as f64 * n.saturating_sub(1) as f64;
            }
            if common.iter().map(|n| passes(r, n)).sum::<f64>() < COMMON * count {
                return None;
            }
            let draft = whole.drafts / drafted.max(1.0);
            let rest = (whole.wall - own - whole.drafts) / count;
            for n in &common {
                let (_, ms) = r.rows.get(n)?;
                *to += weight(n) * (ms + draft * n.saturating_sub(1) as f64 + rest);
            }
            *to /= weights;
        }
        out.iter().all(|v| *v > 0.0).then_some(out)
    }

    /// [`WIDE`] of before, after, first and second, over the numbers of rows all four have.
    fn wide(&self) -> Option<[f64; 4]> {
        let four = [&self.before, &self.after, &self.first, &self.second];
        let (mut sums, mut weights) = ([0.0; 4], 0.0);
        for rows in 5..=8 {
            let all = four.map(|r| r.rows.get(&rows).filter(|p| p.0 >= ENOUGH));
            if let [Some(a), Some(b), Some(x), Some(y)] = all {
                let of = [a, b, x, y];
                let weight = of.iter().map(|p| p.0).sum::<u64>() as f64;
                weights += weight;
                for (sum, (_, ms)) in sums.iter_mut().zip(of) {
                    *sum += weight * ms;
                }
            }
        }
        (weights > 0.0).then(|| sums.map(|s| s / weights))
    }
}

/// A measure that got clearly worse with these switches, by this block alone.
pub fn got_worse(block: &Block, names: &[&str]) -> Option<String> {
    match slower(block, &[block], false, block.uneven(rows_with(names))) {
        Some(Verdict::SlowerElsewhere(measure)) => Some(measure),
        _ => None,
    }
}

/// The gains of a block for people: every measure without, with, and the change in percent.
pub fn table(block: &Block) -> Value {
    let more = [WIDE.to_owned(), EVEN.to_owned()];
    let rows = block.before.values.keys().chain(&more).filter_map(|m| {
        let [a, b, x, y] = block.four(m)?;
        let (percent, ..) = block.gain(m)?;
        let round = |v: f64, by: f64| (v * by).round() / by;
        Some((
            m.clone(),
            json!({"without": round((a + b) / 2.0, 100.0), "with": round((x + y) / 2.0, 100.0),
                   "gain_percent": round(percent, 10.0)}),
        ))
    });
    Value::Object(rows.collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reading(values: &[(&str, f64)], tokens: &str) -> Reading {
        Reading {
            values: values.iter().map(|(m, v)| ((*m).into(), *v)).collect(),
            answers: [("a".to_owned(), tokens.to_owned())].into(),
            rows: BTreeMap::new(),
            whole: None,
        }
    }
    /// Without: 100 and `100 + spread`; with: `v` and `v + spread`.
    fn block(measure: &str, v: f64, spread: f64) -> Block {
        Block {
            before: reading(&[(measure, 100.0)], "t"),
            first: reading(&[(measure, v)], "t"),
            second: reading(&[(measure, v + spread)], "t"),
            after: reading(&[(measure, 100.0 + spread)], "t"),
            likeness: None,
            upon: Vec::new(),
        }
    }
    fn verdict(name: &str, b: &Block) -> Verdict {
        judge(find(name).unwrap(), b, &[b, b, b], false)
    }

    /// No switch can win by less than one percent, however quiet the machine is.
    #[test]
    fn no_switch_wins_below_the_least_gain() {
        for s in SWITCHES {
            for need in s.needs {
                let (Percent(m, _) | Amount(m, _)) = *need;
                let sign = if higher_is_better(m) { 1.0 } else { -1.0 };
                let b = block(m, 100.0 + sign * 0.9, 0.0);
                assert_ne!(verdict(s.name, &b), Verdict::Faster(0.9), "{}", s.name);
                assert!(
                    !matches!(verdict(s.name, &b), Verdict::Faster(_)),
                    "{}",
                    s.name
                );
            }
        }
    }

    #[test]
    fn a_clear_gain_wins_and_an_unclear_one_does_not() {
        assert!(
            matches!(verdict("join", &block(WRITE, 103.0, 0.1)), Verdict::Faster(g) if g > 2.0)
        );
        // Better in both, by less than equal measurements differ.
        assert_eq!(
            verdict("join", &block(WRITE, 103.0, 2.9)),
            Verdict::WithinNoise
        );
        assert_eq!(
            verdict("join", &block(WRITE, 97.0, 0.1)),
            Verdict::NotFaster
        );
        // Fewer milliseconds are better.
        assert!(matches!(
            verdict("gdp_beside", &block(READ_LONG, 97.0, 0.1)),
            Verdict::Faster(_)
        ));
        // Below the threshold of the switch, above one percent.
        assert_eq!(
            verdict("gdp_beside", &block(READ_LONG, 98.7, 0.0)),
            Verdict::NotFaster
        );
    }

    /// A clock that jumps once within a measurement gives half of the jump as a gain. Among many
    /// quiet measurements the spread of the run does not show it.
    #[test]
    fn a_jump_of_the_clock_is_no_gain() {
        let quiet = block(WRITE, 100.0, 0.2);
        let mut all = vec![&quiet; 12];
        let mut jump = block(WRITE, 104.05, 0.1);
        jump.after = jump.first.clone();
        jump.after.values.insert(WRITE.into(), 104.0);
        all.push(&jump);
        let v = judge(find("join").unwrap(), &jump, &all, false);
        assert_eq!(v, Verdict::WithinNoise);
        assert!(judge_together(&jump, &all, &["join"], &BTreeMap::new()).is_err());
    }

    /// Two that get in each other's way are worse together than the better one alone.
    #[test]
    fn a_set_is_no_worse_than_one_of_it_alone() {
        let one = |v| block(WRITE, v, 0.1);
        let alone = BTreeMap::from([("join".into(), one(106.0)), ("moe_up".into(), one(102.0))]);
        let of = |v: f64| {
            let b = one(v);
            judge_together(&b, &[&b, &b, &b], &["join", "moe_up"], &alone)
        };
        assert!(of(108.0).is_ok());
        // Smaller by less than one percent is no difference.
        assert!(of(105.5).is_ok());
        assert!(of(103.0).unwrap_err().contains("with join alone"));
        let noisy = block(WRITE, 104.0, 2.0);
        assert!(judge_together(&noisy, &[&noisy], &["join", "moe_up"], &alone).is_err());
    }

    /// A distance that is no number locks its switch, also after it was written and read, and
    /// takes nothing else with it.
    #[test]
    fn a_distance_that_is_no_number_can_be_read_back() {
        let mut b = block(FILES, 130.0, 0.1);
        for gap in [f64::NAN, f64::INFINITY] {
            b.likeness = Some(Likeness {
                answers: 2,
                compared: 100,
                gaps: vec![0.1, gap],
            });
            let text = serde_json::to_string(&b).unwrap();
            let back: Block = serde_json::from_str(&text).expect("the state can be read");
            assert_eq!(back.first, b.first);
            assert!(back.likeness.unwrap().check().is_err());
        }
        let mut r = Reading::default();
        r.put(WRITE, f64::INFINITY);
        assert!(r.values.is_empty());
    }

    /// The same answer twice, 4.4 percent apart only because the drafts were deeper. Times in
    /// passes of one row. At equal rows the two are nearly the same.
    fn seen(deep: bool, faster: f64) -> Reading {
        type Rows = [(u64, u64, f64); 4];
        let (rows, draft, rest, speed): (Rows, f64, f64, f64) = match deep {
            false => (
                [(1, 2, 1.0), (2, 504, 1.111), (3, 109, 1.26), (4, 14, 1.486)],
                0.072,
                0.0062,
                100.0,
            ),
            true => (
                [
                    (1, 2, 0.994),
                    (2, 40, 1.122),
                    (3, 477, 1.261),
                    (4, 13, 1.508),
                ],
                0.0708,
                0.0083,
                104.4,
            ),
        };
        let by = 1.0 - faster / 100.0;
        let mut r = reading(&[(WRITE, speed / by)], "t");
        let (mut own, mut drafted, mut passes) = (0.0, 0.0, 0.0);
        for (n, count, ms) in rows {
            r.rows.insert(n, (count, ms * by));
            own += count as f64 * ms * by;
            drafted += (count * (n - 1)) as f64;
            passes += count as f64;
        }
        let drafts = draft * by * drafted;
        let wall = own + drafts + rest * by * passes;
        r.whole = Some(Whole { wall, drafts });
        r
    }

    /// A reading with deeper drafts neither hides the gain of a switch nor makes one.
    #[test]
    fn other_rows_are_compared_at_equal_ones() {
        let of = |deep: [bool; 4], gain: f64| {
            let [a, x, y, b] = deep;
            let block = Block {
                before: seen(a, 0.0),
                first: seen(x, gain),
                second: seen(y, gain - 0.1),
                after: seen(b, 0.1),
                likeness: None,
                upon: Vec::new(),
            };
            let all = [&block; 12];
            let set = judge_together(&block, &all, &["join"], &BTreeMap::new());
            (verdict("join", &block), set.is_ok())
        };
        for i in 0..16 {
            let deep = [i & 1 > 0, i & 2 > 0, i & 4 > 0, i & 8 > 0];
            let (v, set) = of(deep, 5.0);
            assert!(
                matches!(v, Verdict::Faster(g) if (3.0..7.0).contains(&g)),
                "{deep:?} {v:?}"
            );
            assert!(set, "{deep:?}");
            for gain in [0.0, -5.0] {
                let (v, set) = of(deep, gain);
                assert!(!matches!(v, Verdict::Faster(_)) && !set, "{deep:?} {v:?}");
            }
        }
        // A switch that is there to change the rows is judged by what a user sees.
        let b = Block {
            before: seen(false, 0.0),
            first: seen(true, 0.0),
            second: seen(true, 0.0),
            after: seen(false, 0.0),
            likeness: None,
            upon: Vec::new(),
        };
        assert_eq!(b.at_equal_rows(&["pass_rule"], WRITE), WRITE);
        assert_eq!(b.at_equal_rows(&["join"], WRITE), EVEN);
        assert_eq!(b.at_equal_rows(&["join"], EDIT), EDIT);
        // Too few passes in common, or nobody counted.
        let mut few = b.clone();
        few.first.rows = [(3, (500, 23.0))].into();
        assert_eq!(few.at_equal_rows(&["join"], WRITE), WRITE);
        few = b;
        few.after.whole = None;
        assert_eq!(few.at_equal_rows(&["join"], WRITE), WRITE);
    }

    /// Short prompts are enough to win, for the switches that work there; a loss with long ones
    /// still counts.
    #[test]
    fn a_gain_with_short_prompts_only_is_one() {
        let of = |name: &str, measure: &str, long: f64| {
            let mut b = block(measure, 95.0, 0.1);
            let other = block(READ_LONG, long, 0.1);
            for (r, o) in [
                (&mut b.before, other.before),
                (&mut b.first, other.first),
                (&mut b.second, other.second),
                (&mut b.after, other.after),
            ] {
                r.values.extend(o.values);
            }
            verdict(name, &b)
        };
        for name in ["moe_beside", "experts_beside", "dense_blocks"] {
            for measure in [READ_SHORT, READ_MIDDLE] {
                assert!(
                    matches!(of(name, measure, 100.0), Verdict::Faster(_)),
                    "{name}"
                );
                let lost = Verdict::SlowerElsewhere(READ_LONG.into());
                assert_eq!(of(name, measure, 104.0), lost, "{name}");
            }
        }
    }

    /// Measured again: what is there once more stays, chance does not.
    #[test]
    fn a_second_measurement_takes_back_what_was_chance() {
        let s = find("join").unwrap();
        let first = block(WRITE, 103.0, 0.5);
        let of = |again: &Block| judge_again(s, &first, again, &[&first, again, &first], false);
        assert!(matches!(of(&block(WRITE, 102.6, 0.5)), Verdict::Faster(g) if g < 3.0));
        assert!(matches!(
            of(&block(WRITE, 100.1, 0.5)),
            Verdict::NotAgain(_)
        ));
        assert!(matches!(of(&block(WRITE, 97.0, 0.5)), Verdict::NotAgain(_)));
        let mut other = block(WRITE, 103.0, 0.5);
        other.second.answers.insert("a".into(), "x".into());
        assert_eq!(of(&other), Verdict::OtherTokens);
    }

    #[test]
    fn other_tokens_end_it() {
        let mut b = block(WRITE, 120.0, 0.1);
        b.second.answers.insert("a".into(), "x".into());
        assert_eq!(verdict("join", &b), Verdict::OtherTokens);
        b.first.answers = b.second.answers.clone();
        assert_eq!(verdict("join", &b), Verdict::OtherTokens);
        let empty = Block {
            before: Reading::default(),
            first: Reading::default(),
            second: Reading::default(),
            after: Reading::default(),
            likeness: None,
            upon: Vec::new(),
        };
        assert_eq!(verdict("join", &empty), Verdict::OtherTokens);
    }

    /// Rounding is a decision of the user, and even then the answers have to repeat.
    #[test]
    fn other_rounding_needs_a_word() {
        let mut b = block(READ_SHORT, 70.0, 0.1);
        for r in [&mut b.first, &mut b.second] {
            r.answers.insert("a".into(), "x".into());
        }
        let s = find("small_experts").unwrap();
        // Nobody looked where the answers part: that is no permission.
        assert_eq!(judge(s, &b, &[&b], true), Verdict::OtherTokens);
        b.likeness = Some(Likeness {
            answers: 9,
            compared: 400,
            gaps: vec![0.02, 0.31],
        });
        assert!(matches!(
            judge(s, &b, &[&b], false),
            Verdict::RoundsDifferently(_)
        ));
        assert!(matches!(judge(s, &b, &[&b], true), Verdict::Faster(_)));
        // The same differences are none of a switch that keeps the bits.
        let mut kept = block(WRITE, 120.0, 0.1);
        kept.first.answers = b.first.answers.clone();
        kept.second.answers = b.first.answers.clone();
        kept.likeness = b.likeness.clone();
        assert_eq!(verdict("join", &kept), Verdict::OtherTokens);
        assert!(judge_together(&kept, &[&kept], &["join"], &BTreeMap::new()).is_err());
        assert!(judge_together(&kept, &[&kept], &["mul_add"], &BTreeMap::new()).is_ok());
        b.second.answers.insert("a".into(), "y".into());
        assert_eq!(judge(s, &b, &[&b], true), Verdict::OtherTokens);
        let list: Vec<&str> = SWITCHES
            .iter()
            .filter(|s| s.rounds)
            .map(|s| s.name)
            .collect();
        assert_eq!(list.len(), 11);
        for name in list {
            assert_eq!(asked_for(name, false), name == "small_experts");
            assert!(asked_for(name, true));
        }
    }

    /// Other rounding changes a choice between two words that are nearly equal, and seldom.
    #[test]
    fn rounding_explains_near_and_seldom_only() {
        let l = |compared, gaps: &[f64]| Likeness {
            answers: 8,
            compared,
            gaps: gaps.to_vec(),
        };
        assert!(l(2000, &[]).check().is_ok());
        assert!(l(900, &[0.01, 0.1, 0.37, 0.2]).check().is_ok());
        assert!(l(2000, &[0.01, 0.6]).check().is_err());
        assert!(l(2000, &[f64::NAN]).check().is_err());
        // Two early ones are chance, eight are not.
        assert!(l(20, &[0.1, 0.1]).check().is_ok());
        assert!(l(120, &[0.1; 8]).check().is_err());
        let mut b = block(FILES, 130.0, 0.1);
        for r in [&mut b.first, &mut b.second] {
            r.answers.insert("a".into(), "x".into());
        }
        b.likeness = Some(l(2000, &[0.9]));
        let s = find("copy_blocks").unwrap();
        assert!(matches!(
            judge(s, &b, &[&b], true),
            Verdict::MoreThanRounding(_)
        ));
        assert!(judge_together(&b, &[&b], &["copy_blocks"], &BTreeMap::new()).is_err());
        // It pays for no loss above four percent in another task.
        b.likeness = Some(l(2000, &[0.1]));
        for (lost, wins) in [(97.0, true), (95.0, false)] {
            for r in [&mut b.before, &mut b.after] {
                r.values.insert(PROSE_DE.into(), 100.0);
            }
            for r in [&mut b.first, &mut b.second] {
                r.values.insert(PROSE_DE.into(), lost);
            }
            let v = judge(s, &b, &[&b], true);
            assert_eq!(matches!(v, Verdict::Faster(_)), wins, "{v:?}");
        }
    }

    #[test]
    fn a_gain_does_not_pay_for_a_loss() {
        let mut b = block(READ_LONG, 95.0, 0.1);
        for (r, v) in [
            (&mut b.before, 50.0),
            (&mut b.after, 50.1),
            (&mut b.first, 55.0),
            (&mut b.second, 55.1),
        ] {
            r.values.insert(READ_SHORT.into(), v);
        }
        assert_eq!(
            verdict("gdp_beside", &b),
            Verdict::SlowerElsewhere(READ_SHORT.into())
        );
        assert!(judge_together(&b, &[&b], &["gdp_beside"], &BTreeMap::new()).is_err());
    }

    /// One language is enough to win, unless the other one gets clearly slower.
    #[test]
    fn each_language_has_a_say() {
        let both = |en: f64, de: f64, spread: f64| {
            let mut b = block(TOGETHER_EN, en, spread);
            let german = block(TOGETHER_DE, de, spread);
            for (r, g) in [
                (&mut b.before, german.before),
                (&mut b.first, german.first),
                (&mut b.second, german.second),
                (&mut b.after, german.after),
            ] {
                r.values.extend(g.values);
            }
            verdict("pass_rule", &b)
        };
        assert!(matches!(both(100.0, 113.0, 0.1), Verdict::Faster(g) if g > 12.0));
        assert!(matches!(both(104.0, 100.0, 0.1), Verdict::Faster(g) if g > 3.0));
        // Worse by less than counts as worse.
        assert!(matches!(both(99.5, 113.0, 0.1), Verdict::Faster(_)));
        assert_eq!(
            both(96.0, 113.0, 0.1),
            Verdict::SlowerElsewhere(TOGETHER_EN.into())
        );
        assert_eq!(
            both(113.0, 96.0, 0.1),
            Verdict::SlowerElsewhere(TOGETHER_DE.into())
        );
        // Neither reaches the threshold, although both gain.
        assert_eq!(both(101.5, 101.5, 0.0), Verdict::NotFaster);
        assert_eq!(both(103.0, 103.0, 2.9), Verdict::WithinNoise);
    }

    #[test]
    fn of_two_that_exclude_each_other_the_better_one_stays() {
        let verdicts = |a: f64, b: f64| {
            let list = [("small_experts", a), ("expert_space", b), ("join", 2.0)];
            let list = list.map(|(n, g)| (n.to_owned(), Verdict::Faster(g)));
            list.into_iter().collect::<BTreeMap<_, _>>()
        };
        assert_eq!(together(&verdicts(5.0, 2.0)), ["small_experts", "join"]);
        assert_eq!(together(&verdicts(2.0, 5.0)), ["join", "expert_space"]);
        let mut one = verdicts(2.0, 5.0);
        one.insert("expert_space".into(), Verdict::NotFaster);
        assert_eq!(together(&one), ["small_experts", "join"]);
    }

    /// Small tiles go as far as they have been seen to pay: everywhere, unless the spare values
    /// have won for long prompts; else up to the widest limit that won. Percent do not decide,
    /// because the limits are measured by other prompts.
    #[test]
    fn small_tiles_go_as_far_as_they_pay() {
        let of = |list: &[&str]| {
            let gains = list.iter().zip([9.0, 2.0, 8.0, 3.0]);
            let one = |(n, g): (&&str, f64)| ((*n).to_owned(), Verdict::Faster(g));
            together(&gains.map(one).collect())
        };
        let [all, near, far] = ["small_experts", "small_experts_768", "small_experts_3072"];
        let space = "expert_space";
        assert_eq!(of(&[all, space]), [all]);
        assert_eq!(of(&[all, near, far]), [all]);
        assert_eq!(of(&[all, far, near, space]), [far, space]);
        assert_eq!(of(&[near, far]), [far]);
        assert_eq!(of(&[near, far, space]), [far, space]);
        // It paid for the short prompt, but not for the middle one.
        assert_eq!(of(&[all, near]), [near]);
        assert_eq!(of(&[all, near, space]), [near, space]);
    }

    /// The limit is measured on both of its sides: each by a prompt it changes, and the prompts
    /// around it by the same measurement.
    #[test]
    fn a_limit_lies_between_two_prompts() {
        let long = |m: &str| crate::tune::prompt_tokens(m).unwrap();
        for (name, inside, outside) in [
            ("small_experts_768", READ_SHORT, READ_MIDDLE),
            ("small_experts_3072", READ_MIDDLE, READ_LONG),
        ] {
            let s = find(name).unwrap();
            let PrefillRows("small_experts_rows", rows) = s.set else {
                panic!("{name}")
            };
            assert!(crate::profile::SMALL_LIMITS.contains(&rows));
            assert!(matches!(s.needs, [Amount(m, _)] if *m == inside));
            assert!(long(inside) < rows as usize && (rows as usize) < long(outside));
        }
    }

    /// Two switches and both at once: whatever gained most, and never two of them that were
    /// measured to be worse together.
    #[test]
    fn of_two_switches_and_both_at_once_the_best_stays() {
        for (both, [a, b]) in BOTH {
            let of = |x: Option<f64>, y: Option<f64>, z: Verdict| {
                let one = |g: Option<f64>| g.map_or(Verdict::NotFaster, Verdict::Faster);
                let list = [(a, one(x)), (b, one(y)), (both, z)];
                together(&list.map(|(n, v)| (n.to_owned(), v)).into())
            };
            let not_yet = || Verdict::NotMeasured("not yet".into());
            let set = |names: &[&str]| -> Vec<&str> {
                let list = SWITCHES.iter().map(|s| s.name);
                list.filter(|n| names.contains(n)).collect()
            };
            assert_eq!(of(Some(4.0), Some(3.0), Verdict::Faster(6.0)), [both]);
            assert_eq!(of(None, None, Verdict::Faster(1.5)), [both]);
            assert_eq!(of(Some(4.0), Some(3.0), Verdict::Faster(3.5)), [a]);
            assert_eq!(of(Some(3.0), Some(4.0), Verdict::WithinNoise), [b]);
            assert_eq!(of(None, Some(4.0), Verdict::OtherTokens), [b]);
            // Nobody knows yet: the winners are measured together anyway.
            assert_eq!(of(Some(4.0), Some(3.0), not_yet()), set(&[a, b]));
        }
    }

    /// Both arms of a measurement: passes of so many rows, how many and how long, before, first,
    /// second and after.
    fn with_rows(mut b: Block, rows: [&[(u64, u64, f64)]; 4]) -> Block {
        for (r, of) in [&mut b.before, &mut b.first, &mut b.second, &mut b.after]
            .into_iter()
            .zip(rows)
        {
            r.rows = of
                .iter()
                .map(|(n, count, ms)| (*n, (*count, *ms)))
                .collect();
        }
        b
    }

    /// With two users no pass has more than four rows, whatever the rule. With four it takes the
    /// rule, and passes that were seen.
    #[test]
    fn wide_passes_take_four_users_and_the_rule() {
        let rule = |wide: u64, rows: u64| {
            let (a, b) = ([(4, 1000, 26.0)], [(4, 900, 26.0), (rows, wide, 40.0)]);
            with_rows(block(TOGETHER_EN, 105.0, 0.1), [&a, &b, &b, &a])
        };
        let of = |users, rule: Option<&Block>| -> Vec<&str> {
            let names = [
                "eight_rows_quad8",
                "eight_rows_quad4",
                "expert_start",
                "draft_group_together",
                "draft_group_kept",
                "draft_order_users",
            ];
            let can = |n: &&str| occurs(find(n).unwrap(), users, rule);
            names.into_iter().filter(can).collect()
        };
        let (seen, few) = (rule(100, 8), rule(19, 8));
        let drafts = [
            "draft_group_together",
            "draft_group_kept",
            "draft_order_users",
        ];
        for r in [None, Some(&seen), Some(&few)] {
            assert_eq!(of(2, r), drafts);
        }
        assert!(of(4, None).is_empty());
        assert!(of(4, Some(&few)).is_empty());
        assert_eq!(of(4, Some(&seen)).len(), 6);
        // Five rows are one draft: no group.
        let one = of(4, Some(&rule(100, 5)));
        assert!(one.contains(&"eight_rows_quad8") && one.contains(&"draft_order_users"));
        assert!(!one.iter().any(|n| n.starts_with("draft_group")), "{one:?}");
        // A measurement in which only one reading had them is none of what the rule does.
        let mut once = seen.clone();
        once.second.rows.remove(&8);
        assert!(of(4, Some(&once)).is_empty());
        // With eight as ever.
        let eight = ["eight_rows_quad8", "eight_rows_quad4", "expert_start"];
        assert_eq!(of(8, None), eight);
        assert_eq!(of(8, Some(&seen)), eight);
    }

    /// Passes of five to eight rows go through the same kernels, but take different times. More
    /// short ones among them are no gain.
    #[test]
    fn wide_passes_are_compared_at_equal_rows() {
        let s = here(find("eight_rows_quad8").unwrap(), 4);
        let judged = |without: [f64; 2], with: [f64; 2], share: [u64; 2]| {
            let a = [(5, share[0], without[0]), (8, 400 - share[0], without[1])];
            let b = [(5, share[1], with[0]), (8, 400 - share[1], with[1])];
            let plain = block(TOGETHER_EN, 100.0, 0.0);
            let b = with_rows(plain, [&a, &b, &b, &a]);
            judge(&s, &b, &[&b, &b, &b], false)
        };
        assert!(!matches!(
            judged([40.0, 48.0], [40.0, 48.0], [100, 300]),
            Verdict::Faster(_)
        ));
        assert!(matches!(
            judged([40.0, 48.0], [38.0, 46.0], [100, 300]),
            Verdict::Faster(g) if g > 3.0 && g < 6.0
        ));
        // A gain that more long passes would hide.
        assert!(matches!(
            judged([40.0, 48.0], [38.0, 46.0], [300, 100]),
            Verdict::Faster(_)
        ));
        // The threshold is that of eight users: one millisecond.
        assert_eq!(
            judged([40.0, 48.0], [39.2, 47.2], [200, 200]),
            Verdict::NotFaster
        );
        // No number of rows that all four readings have.
        let (a, b) = ([(5, 300, 40.0)], [(8, 300, 20.0)]);
        let b = with_rows(block(TOGETHER_EN, 100.0, 0.0), [&a, &b, &b, &a]);
        assert!(matches!(
            judge(&s, &b, &[&b], false),
            Verdict::NotMeasured(_)
        ));
        // With eight users nothing is different.
        assert!(matches!(
            here(find("eight_rows_quad8").unwrap(), 8).needs,
            [Amount(m, l)] if *m == PASS[3].0 && *l == 1.0
        ));
    }

    /// The same tokens in passes of other rows take another time without any switch.
    #[test]
    fn a_gain_from_other_rows_is_none() {
        let (a, b) = (
            [(4, 900, 26.0), (8, 100, 44.0)],
            [(4, 400, 26.0), (8, 600, 44.0)],
        );
        let near = [(4, 860, 26.0), (8, 140, 44.0)];
        let of = |name: &str, rows: [&[(u64, u64, f64)]; 4]| {
            let b = with_rows(block(TOGETHER_EN, 105.0, 0.1), rows);
            verdict(name, &b)
        };
        let faster = |v: &Verdict| matches!(v, Verdict::Faster(_));
        assert!(faster(&of("attn_fetch_users", [&a, &a, &a, &a])));
        assert!(faster(&of("attn_fetch_users", [&a, &near, &near, &a])));
        for rows in [[&a[..], &b, &b, &a], [&a, &b, &a, &a], [&a, &a, &a, &b]] {
            let v = of("attn_fetch_users", rows);
            let text = v.text();
            assert!(matches!(v, Verdict::OtherRows(_)), "{text}");
            for part in ["4 rows 90 %", "8 rows 60 %", "without", "with"] {
                assert!(text.contains(part), "{text}");
            }
        }
        // The rule is there to change them. Cheaper drafts change them as well, but then in both
        // readings.
        assert!(faster(&of("pass_rule", [&a, &b, &b, &a])));
        assert!(faster(&of("draft_group_kept", [&a, &b, &b, &a])));
        assert!(!faster(&of("draft_group_kept", [&a, &b, &a, &a])));
        // What is no gain stays that, and the time until the first token knows no rows.
        let b1 = with_rows(block(TOGETHER_EN, 100.2, 0.1), [&a, &b, &b, &a]);
        assert_eq!(verdict("attn_fetch_users", &b1), Verdict::NotFaster);
        let b2 = with_rows(block(LAST_FIRST, 80.0, 0.1), [&a, &b, &b, &a]);
        assert!(faster(&verdict("join_prompts", &b2)));
        // All winners at once by the same rule.
        let all = with_rows(block(TOGETHER_EN, 105.0, 0.1), [&a, &b, &b, &a]);
        assert!(judge_together(&all, &[&all], &["attn_fetch_users"], &BTreeMap::new()).is_err());
        assert!(
            judge_together(
                &all,
                &[&all],
                &["attn_fetch_users", "pass_rule"],
                &BTreeMap::new()
            )
            .is_ok()
        );
        let one = with_rows(block(TOGETHER_EN, 105.0, 0.1), [&a, &b, &a, &a]);
        assert!(judge_together(&one, &[&one], &["draft_group_kept"], &BTreeMap::new()).is_err());
    }

    /// Fewer tokens per second in passes of other rows are no more a loss than more of them are a
    /// gain: beside a gain in something else that is unclear, and not on either.
    #[test]
    fn a_loss_from_other_rows_is_unclear() {
        let (a, b) = (
            [(4, 900, 26.0), (8, 100, 44.0)],
            [(4, 400, 26.0), (8, 600, 44.0)],
        );
        let of = |rows: [&[(u64, u64, f64)]; 4], first_token: f64, tokens: f64| {
            let mut b = block(LAST_FIRST, first_token, 0.1);
            let speed = block(TOGETHER_EN, tokens, 0.1);
            for (r, s) in [
                (&mut b.before, speed.before),
                (&mut b.first, speed.first),
                (&mut b.second, speed.second),
                (&mut b.after, speed.after),
            ] {
                r.values.extend(s.values);
            }
            with_rows(b, rows)
        };
        let uneven = of([&a, &b, &a, &a], 80.0, 95.0);
        let v = verdict("join_prompts", &uneven);
        assert!(matches!(v, Verdict::OtherRows(_)), "{v:?}");
        let all =
            judge_together(&uneven, &[&uneven], &["join_prompts"], &BTreeMap::new()).unwrap_err();
        assert!(all.starts_with("unclear"), "{all}");
        // Equal rows, or a switch that is there to change them: a loss.
        let lost = Verdict::SlowerElsewhere(TOGETHER_EN.into());
        let even = of([&a, &a, &a, &a], 80.0, 95.0);
        assert_eq!(verdict("join_prompts", &even), lost);
        let all = judge_together(&even, &[&even], &["join_prompts"], &BTreeMap::new()).unwrap_err();
        assert!(all.contains("got worse"), "{all}");
        let chosen = judge_together(
            &uneven,
            &[&uneven],
            &["join_prompts", "pass_rule"],
            &BTreeMap::new(),
        );
        assert!(chosen.unwrap_err().contains("got worse"));
        // The time until the first token knows no rows: worse there is a loss, whatever else is.
        let mut late = of([&a, &b, &a, &a], 120.0, 95.0);
        for (r, v) in [
            (&mut late.before, 100.0),
            (&mut late.first, 90.0),
            (&mut late.second, 90.0),
            (&mut late.after, 100.0),
        ] {
            r.values.insert(PASS[2].0.into(), v);
        }
        let lost = Verdict::SlowerElsewhere(LAST_FIRST.into());
        assert_eq!(verdict("mtp_context", &late), lost);
        // No gain at all stays that.
        let none = of([&a, &b, &a, &a], 100.0, 95.0);
        assert_eq!(verdict("join_prompts", &none), Verdict::NotFaster);
    }

    /// Of two that exclude each other only the better one can be on beneath a third.
    #[test]
    fn a_switch_stands_on_one_of_two_values() {
        let s = here(find("gdp_waves_users").unwrap(), 4);
        let list = |a, b| {
            let list = [
                ("pass_rule", 3.0),
                ("eight_rows_quad8", a),
                ("eight_rows_quad4", b),
            ];
            let list = list.map(|(n, g)| (n.to_owned(), Verdict::Faster(g)));
            won(&s, &list.into())
        };
        assert_eq!(list(4.0, 2.0), ["pass_rule", "eight_rows_quad8"]);
        assert_eq!(list(2.0, 4.0), ["pass_rule", "eight_rows_quad4"]);
        for users in [1, 2, 4, 8] {
            for s in SWITCHES {
                let h = here(s, users);
                assert_eq!(h.name, s.name);
                // Nobody gets an easier threshold by the number of users.
                assert_eq!(h.needs.len(), s.needs.len(), "{}", s.name);
                for (a, b) in h.needs.iter().zip(s.needs) {
                    let of = |n: &Need| match *n {
                        Percent(_, l) => (0, l),
                        Amount(_, l) => (1, l),
                    };
                    assert_eq!(of(a), of(b), "{}", s.name);
                }
                if users == 8 {
                    assert_eq!(h.upon, s.upon);
                }
            }
        }
    }

    /// Normal numbers, the same in every run.
    fn normals() -> impl FnMut() -> f64 {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut unit = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        move || (-2.0 * (unit() + 1e-300).ln()).sqrt() * (std::f64::consts::TAU * unit()).cos()
    }

    #[test]
    fn a_switch_says_which_keys_it_sets() {
        assert!(writes("moe_up", "moe_up") && writes("small_ones_users", "moe_up"));
        assert!(writes("expert_start", "expert_start"));
        assert!(!writes("expert_start", "moe_up") && !writes("no such switch", "moe_up"));
    }

    #[test]
    fn the_small_ones_are_those_that_neither_won_nor_lost() {
        let of = |list: &[(&str, f64, f64)]| {
            let blocks: BTreeMap<String, Block> = list
                .iter()
                .map(|(n, v, spread)| ((*n).to_owned(), block(WRITE, *v, *spread)))
                .collect();
            let all: Vec<&Block> = blocks.values().collect();
            let verdict =
                |(n, b): (&String, &Block)| (n.clone(), judge(find(n).unwrap(), b, &all, false));
            let verdicts = blocks.iter().map(verdict).collect();
            small(&blocks, &verdicts)
        };
        // A winner, two with too little, one that is worse in both, one that is worse by chance.
        let names = of(&[
            ("join", 104.0, 0.1),
            ("head_scan", 100.5, 0.1),
            ("moe_up", 100.6, 0.1),
            ("draft_order", 99.0, 0.1),
            ("attn_uniform", 99.95, 0.1),
        ]);
        assert_eq!(names, ["head_scan", "moe_up", "attn_uniform"]);
        assert!(of(&[("join", 104.0, 0.1), ("moe_up", 100.6, 0.1)]).is_empty());
        // Other tokens, prompts, several users and rounding never get in.
        let mut b = block(WRITE, 100.5, 0.1);
        b.second.answers.insert("a".into(), "x".into());
        let blocks = [
            "join",
            "moe_up",
            "small_experts",
            "mtp_context",
            "expert_lean",
        ];
        let blocks = blocks.map(|n| (n.to_owned(), b.clone())).into();
        let locked = [
            ("join", Verdict::OtherTokens),
            ("moe_up", Verdict::NotFaster),
        ];
        let rest = ["small_experts", "mtp_context", "expert_lean"].map(|n| (n, Verdict::NotFaster));
        let verdicts = locked.into_iter().chain(rest);
        let verdicts = verdicts.map(|(n, v)| (n.to_owned(), v)).collect();
        assert!(small(&blocks, &verdicts).is_empty());
    }

    /// A whole run with the switches for writing: neighbours share the measurement without, the
    /// small ones get one of their own. Without any effect they win in at most one of twenty
    /// runs; with half a percent each, mostly.
    #[test]
    fn chance_rarely_wins_for_the_small_ones() {
        let mut normal = normals();
        let writing: Vec<&Switch> = SWITCHES.iter().filter(|s| s.part == Writing).collect();
        for (each, sigma) in [(0.0, 0.2), (0.0, 0.5), (0.0, 1.0), (0.0, 2.0), (0.5, 0.5)] {
            let mut wins = 0;
            for _ in 0..4000 {
                let mut v = |gain: f64| {
                    let mut r = Reading::default();
                    r.put(WRITE, 100.0 + gain + sigma * normal());
                    r.put(PASS[1].0, 100.0);
                    r.answers.insert("a".into(), "t".into());
                    r
                };
                let mut before = v(0.0);
                let mut blocks = BTreeMap::new();
                for s in &writing {
                    let (first, second, after) = (v(each), v(each), v(0.0));
                    let b = Block {
                        before,
                        first,
                        second,
                        after,
                        likeness: None,
                        upon: Vec::new(),
                    };
                    before = b.after.clone();
                    blocks.insert(s.name.to_owned(), b);
                }
                let all: Vec<&Block> = blocks.values().collect();
                let verdict =
                    |s: &&Switch| (s.name.to_owned(), judge(s, &blocks[s.name], &all, false));
                let names = small(&blocks, &writing.iter().map(verdict).collect());
                if names.is_empty() {
                    continue;
                }
                let gain = each * names.len() as f64;
                let own = Block {
                    before: v(0.0),
                    first: v(gain),
                    second: v(gain),
                    after: v(0.0),
                    likeness: None,
                    upon: Vec::new(),
                };
                let all: Vec<&Block> = blocks.values().chain([&own]).collect();
                let won = judge(&SMALL, &own, &all, false);
                wins += u32::from(matches!(won, Verdict::Faster(_)));
            }
            println!(
                "gain {each} %, spread {sigma} %: {:.1} %",
                f64::from(wins) / 40.0
            );
            if each == 0.0 {
                assert!(wins <= 200, "{sigma}: {wins} of 4000");
            } else {
                assert!(wins > 3200, "{sigma}: {wins} of 4000");
            }
        }
    }

    /// Without any effect a switch wins in at most about one of twenty runs.
    #[test]
    fn chance_rarely_wins() {
        let mut normal = normals();
        for sigma in [0.2, 0.5, 1.0, 2.0] {
            let mut wins = 0;
            for _ in 0..4000 {
                let blocks: Vec<Block> = (0..5)
                    .map(|_| {
                        let mut v = || reading(&[(WRITE, 100.0 + sigma * normal())], "t");
                        Block {
                            before: v(),
                            first: v(),
                            second: v(),
                            after: v(),
                            likeness: None,
                            upon: Vec::new(),
                        }
                    })
                    .collect();
                let all: Vec<&Block> = blocks.iter().collect();
                let won = judge(find("join").unwrap(), &blocks[0], &all, false);
                wins += u32::from(matches!(won, Verdict::Faster(_)));
            }
            println!(
                "spread {sigma} %: {:.1} % of switches without effect win",
                f64::from(wins) / 40.0
            );
            assert!(wins < 240, "{sigma}: {wins} of 4000");
        }
    }
}
