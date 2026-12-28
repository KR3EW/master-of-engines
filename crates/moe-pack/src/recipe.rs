//! Precision recipes: which tensor gets which format.
//!
//! A recipe is plain data. It is a list of rules, each a selector and a target format; the
//! first rule that matches a tensor decides, and a tensor that no rule matches is kept as it is
//! in the checkpoint. Recipes are distributed, weights never are: the cache is built locally
//! from the original checkpoint and a recipe.
//!
//! The [`Recipe::hash`] covers everything that influences the packed bytes (rules, scale search,
//! codec revision) and nothing else (name, description and measured quality are free text).

use moe_format::mistral::{LayerPart, Stack, TensorKey};
use moe_format::params::{LayerPlan, MixerKind};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use crate::codec::{CODEC_REVISION, ScaleSearch};
use crate::digest::Digest;
use crate::error::{Error, Result};
use crate::format::PackFormat;

/// Class of a tensor for the purpose of choosing a precision.
///
/// Finer than the accounting groups of `moe-format`: the classes separate tensors that are
/// expected to react differently to a lower bit width.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TensorClass {
    /// Token embedding table (one row is read per token).
    Embedding,
    /// Output head (read completely for every token).
    OutputHead,
    /// GDP mixer matrices that read the residual width: `wq`, `wk`, `wv`, `wo_gate`, `w_decay`,
    /// `w_beta`.
    GdpInput,
    /// GDP mixer output projection `wo`.
    GdpOutput,
    /// Small GDP tensors: convolutions and decay parameters.
    GdpSmall,
    /// Sparse attention projections `wq`, `wk`, `wv`, `wo` (trunk and MTP block).
    Attention,
    /// Indexer projections `wq_b`, `wk`, `weights_proj`.
    Indexer,
    /// Dense feed-forward matrices.
    DenseFfn,
    /// Router matrix `gate`.
    Router,
    /// Latent projections of the routed experts (`routed_expert_down_proj`, `..._up_proj`).
    LatentProjection,
    /// Shared expert matrices.
    SharedExpert,
    /// Routed expert matrices (MXFP4 as shipped).
    RoutedExpert,
    /// Norm gains, stream gates, biases: small vectors.
    Small,
    /// `mtp_linear`: input projection of the MTP head.
    MtpLinear,
    /// Image branch.
    Vision,
    /// Tensors outside the naming scheme.
    Other,
}

impl TensorClass {
    /// Every class.
    pub const ALL: [TensorClass; 16] = [
        TensorClass::Embedding,
        TensorClass::OutputHead,
        TensorClass::GdpInput,
        TensorClass::GdpOutput,
        TensorClass::GdpSmall,
        TensorClass::Attention,
        TensorClass::Indexer,
        TensorClass::DenseFfn,
        TensorClass::Router,
        TensorClass::LatentProjection,
        TensorClass::SharedExpert,
        TensorClass::RoutedExpert,
        TensorClass::Small,
        TensorClass::MtpLinear,
        TensorClass::Vision,
        TensorClass::Other,
    ];

    /// Stable label (the serialised name).
    pub fn label(self) -> &'static str {
        match self {
            TensorClass::Embedding => "embedding",
            TensorClass::OutputHead => "output-head",
            TensorClass::GdpInput => "gdp-input",
            TensorClass::GdpOutput => "gdp-output",
            TensorClass::GdpSmall => "gdp-small",
            TensorClass::Attention => "attention",
            TensorClass::Indexer => "indexer",
            TensorClass::DenseFfn => "dense-ffn",
            TensorClass::Router => "router",
            TensorClass::LatentProjection => "latent-projection",
            TensorClass::SharedExpert => "shared-expert",
            TensorClass::RoutedExpert => "routed-expert",
            TensorClass::Small => "small",
            TensorClass::MtpLinear => "mtp-linear",
            TensorClass::Vision => "vision",
            TensorClass::Other => "other",
        }
    }

    /// The class of a tensor. The plan decides whether `attention.wq` and friends belong to a
    /// GDP mixer or to a sparse attention.
    pub fn of(key: &TensorKey, plan: &LayerPlan) -> TensorClass {
        use LayerPart::*;
        match *key {
            TensorKey::TokenEmbedding => TensorClass::Embedding,
            TensorKey::OutputHead => TensorClass::OutputHead,
            TensorKey::FinalNorm
            | TensorKey::ReadoutLogit
            | TensorKey::MtpNorm
            | TensorKey::MtpNormE
            | TensorKey::MtpNormH => TensorClass::Small,
            TensorKey::MtpLinear => TensorClass::MtpLinear,
            TensorKey::Expert { .. } => TensorClass::RoutedExpert,
            TensorKey::Vision(_) => TensorClass::Vision,
            TensorKey::Layer { stack, index, part } => match part {
                MixerNorm | MixerReadLogit | MixerWriteLogit | MixerRetentionLogit | FfnNorm
                | FfnReadLogit | FfnWriteLogit | FfnRetentionLogit | MoeShortcutNorm
                | MoeShortcutReadLogit | GdpOutputNorm | IndexerQNormWeight | IndexerQNormBias
                | IndexerKNormWeight | IndexerKNormBias | RouterBias | ExpertNorm => {
                    TensorClass::Small
                }
                GdpOutputGate | GdpDecayProj | GdpBetaProj => TensorClass::GdpInput,
                GdpConvQ | GdpConvK | GdpConvV | GdpDecayALog | GdpDecayDtBias => {
                    TensorClass::GdpSmall
                }
                IndexerWqB | IndexerWk | IndexerWeightsProj => TensorClass::Indexer,
                DenseFfnW1 | DenseFfnW2 => TensorClass::DenseFfn,
                RouterGate => TensorClass::Router,
                ExpertDownProj | ExpertUpProj => TensorClass::LatentProjection,
                SharedExpertW1 | SharedExpertW2 => TensorClass::SharedExpert,
                MixerWq | MixerWk | MixerWv | MixerWo => {
                    let kind = match stack {
                        // The MTP block is an attention block.
                        Stack::Mtp => Some(MixerKind::SparseAttention),
                        Stack::Main => plan.mixer_kind(index),
                    };
                    match (kind, part) {
                        (Some(MixerKind::SparseAttention), _) => TensorClass::Attention,
                        (Some(MixerKind::Gdp), MixerWo) => TensorClass::GdpOutput,
                        (Some(MixerKind::Gdp), _) => TensorClass::GdpInput,
                        (None, _) => TensorClass::Other,
                    }
                }
            },
        }
    }
}

impl std::fmt::Display for TensorClass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

/// What a rule looks at.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Selector {
    /// Every tensor of a class: `{"class": "gdp-input"}`.
    Class(TensorClass),
    /// Tensor names matching a pattern in which `*` stands for any run of characters:
    /// `{"name": "layers.*.attention.wo.weight"}`.
    Name(String),
    /// Every tensor that ships with FP8 block scales (`qscale_weight`): `"fp8-scales"`.
    Fp8Scales,
    /// Every tensor: `"any"`.
    Any,
}

/// One rule of a recipe.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Rule {
    /// Which tensors the rule applies to.
    pub select: Selector,
    /// The format they get.
    pub format: PackFormat,
}

impl Rule {
    /// A rule for a tensor class.
    pub fn class(class: TensorClass, format: PackFormat) -> Self {
        Rule {
            select: Selector::Class(class),
            format,
        }
    }
}

/// Quality of a recipe measured on a real model. Informational; not part of the hash.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Measured {
    /// Mean Kullback-Leibler divergence against the `exact` recipe, in nats per token.
    pub kld_mean: f64,
    /// Share of positions with the same top-1 token as `exact`, 0 to 1.
    pub top1_agreement: f64,
    /// Number of token positions the measurement covers.
    pub tokens: u64,
    /// Free text: model, text, date.
    #[serde(default)]
    pub note: String,
}

/// What the recipe needs to know about a tensor to choose its format.
#[derive(Clone, Copy, Debug)]
pub struct TensorTraits<'a> {
    /// Name of the weight tensor.
    pub name: &'a str,
    /// Its class.
    pub class: TensorClass,
    /// Whether the checkpoint has FP8 block scales for it.
    pub has_fp8_scales: bool,
}

/// A precision recipe.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Recipe {
    /// Short name, used in cache file names: lower-case letters, digits, `-`, `_`, `.`.
    pub name: String,
    /// What the recipe is for.
    #[serde(default)]
    pub description: String,
    /// How block scales are chosen for the lossy formats.
    #[serde(default)]
    pub scale_search: ScaleSearch,
    /// The rules; the first match decides. Unmatched tensors are kept.
    pub rules: Vec<Rule>,
    /// Measured quality, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured: Option<Measured>,
}

/// Closer to `exact` than `fast-v0`, for about an eighth more bytes per token. Its formats were
/// chosen layer by layer, so it is written down as data.
const CLOSE_V0: &str = include_str!("../recipes/close-v0.json");

/// `fast-v0` with 8 bits instead of 5 for the two projections around the routed experts: what
/// `moe serve --accuracy fast` packs.
const FAST_V1: &str = include_str!("../recipes/fast-v1.json");

/// `fast-v1` with one bit more for the inputs of every recurrent layer and 8 bits for their
/// outputs: what `moe serve --accuracy near` packs.
const NEAR_V0: &str = include_str!("../recipes/near-v0.json");

/// `true` if `name` matches `pattern`, in which `*` stands for any (possibly empty) run of
/// characters. Every other character stands for itself.
pub fn name_matches(pattern: &str, name: &str) -> bool {
    let (pattern, name) = (pattern.as_bytes(), name.as_bytes());
    // Classic two-pointer matching with backtracking to the last star.
    let (mut p, mut n) = (0, 0);
    let mut star: Option<(usize, usize)> = None;
    while n < name.len() {
        if p < pattern.len() && pattern[p] == b'*' {
            star = Some((p, n));
            p += 1;
        } else if p < pattern.len() && pattern[p] == name[n] {
            p += 1;
            n += 1;
        } else if let Some((star_p, star_n)) = star {
            p = star_p + 1;
            n = star_n + 1;
            star = Some((star_p, star_n + 1));
        } else {
            return false;
        }
    }
    pattern[p..].iter().all(|&b| b == b'*')
}

impl Recipe {
    /// Names of the recipes that ship with the crate.
    pub const BUILTIN: [&'static str; 6] = [
        "exact",
        "dense8-v0",
        "close-v0",
        "near-v0",
        "fast-v1",
        "fast-v0",
    ];

    /// A built-in recipe by name.
    pub fn builtin(name: &str) -> Option<Recipe> {
        match name {
            "exact" => Some(Recipe::exact()),
            "dense8-v0" => Some(Recipe::dense8_v0()),
            "close-v0" => Recipe::from_json(CLOSE_V0).ok(),
            "near-v0" => Recipe::from_json(NEAR_V0).ok(),
            "fast-v1" => Recipe::from_json(FAST_V1).ok(),
            "fast-v0" => Some(Recipe::fast_v0()),
            _ => None,
        }
    }

    /// Tier `exact`: what the vendor reference computes with.
    ///
    /// Every weight that ships with FP8 block scales is rounded to its FP8 grid exactly as the
    /// vendor does at load time and stored in one byte per weight. Everything else, routed
    /// experts included, stays as it is in the checkpoint.
    pub fn exact() -> Recipe {
        Recipe {
            name: "exact".to_string(),
            description: "Vendor behaviour: weights with FP8 block scales on their FP8 grid, \
                          everything else as stored."
                .to_string(),
            scale_search: ScaleSearch::MinSquaredError,
            rules: vec![Rule {
                select: Selector::Fp8Scales,
                format: PackFormat::Fp8E4m3,
            }],
            measured: None,
        }
    }

    /// The whole dense trunk and the output head in 8 bits: the vendor FP8 grid where scales
    /// exist, `int8` elsewhere. A reference point between `exact` and `fast`.
    pub fn dense8_v0() -> Recipe {
        use TensorClass::*;
        let mut rules = vec![Rule {
            select: Selector::Fp8Scales,
            format: PackFormat::Fp8E4m3,
        }];
        for class in [
            GdpInput,
            GdpOutput,
            Attention,
            Indexer,
            DenseFfn,
            Router,
            LatentProjection,
            SharedExpert,
            OutputHead,
            MtpLinear,
        ] {
            rules.push(Rule::class(class, PackFormat::Int8));
        }
        Recipe {
            name: "dense8-v0".to_string(),
            description: "Dense trunk and output head in 8 bits: vendor FP8 grid where scales \
                          exist, int8 elsewhere."
                .to_string(),
            scale_search: ScaleSearch::MinSquaredError,
            rules,
            measured: None,
        }
    }

    /// Tier `fast`, first proposal. Mixed bit widths per tensor class, chosen from the share of
    /// each class in the bytes read per token; to be revised after the KLD measurement on the
    /// real model.
    ///
    /// - GDP inputs (about half of the dense trunk): 4 bits;
    /// - dense feed-forward, shared experts, latent projections: 5 bits;
    /// - GDP output projections, sparse attention, output head: 6 bits;
    /// - router, indexer, `mtp_linear` (small, and they steer discrete choices): 8 bits;
    /// - routed experts, embedding, norms, gates: unchanged.
    pub fn fast_v0() -> Recipe {
        use TensorClass::*;
        let rules = vec![
            Rule::class(RoutedExpert, PackFormat::Keep),
            Rule::class(Embedding, PackFormat::Keep),
            Rule::class(GdpInput, PackFormat::Int4),
            Rule::class(DenseFfn, PackFormat::Int5),
            Rule::class(SharedExpert, PackFormat::Int5),
            Rule::class(LatentProjection, PackFormat::Int5),
            Rule::class(GdpOutput, PackFormat::Int6),
            Rule::class(Attention, PackFormat::Int6),
            Rule::class(OutputHead, PackFormat::Int6),
            Rule::class(Router, PackFormat::Int8),
            Rule::class(Indexer, PackFormat::Int8),
            Rule::class(MtpLinear, PackFormat::Int8),
        ];
        Recipe {
            name: "fast-v0".to_string(),
            description: "The fast tier: 4 to 8 bits per tensor class, \
                          routed experts unchanged. Deviation from `exact`: see docs/accuracy.md."
                .to_string(),
            scale_search: ScaleSearch::MinSquaredError,
            rules,
            measured: None,
        }
    }

    /// Parses a recipe from JSON and validates it.
    pub fn from_json(json: &str) -> Result<Recipe> {
        let recipe: Recipe =
            serde_json::from_str(json).map_err(|e| Error::Recipe(format!("invalid JSON: {e}")))?;
        recipe.validate()?;
        Ok(recipe)
    }

    /// The recipe as pretty-printed JSON.
    pub fn to_json(&self) -> String {
        // Serialising plain data with string keys cannot fail.
        serde_json::to_string_pretty(self).unwrap_or_default()
    }

    /// Checks the name and the patterns.
    pub fn validate(&self) -> Result<()> {
        let name_ok = !self.name.is_empty()
            && self.name.len() <= 48
            && self
                .name
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"-_.".contains(&b))
            && !self.name.starts_with('.');
        if !name_ok {
            return Err(Error::Recipe(format!(
                "name `{}` must be 1 to 48 characters of a-z, 0-9, `-`, `_`, `.` and not start \
                 with a dot",
                self.name
            )));
        }
        for (index, rule) in self.rules.iter().enumerate() {
            if let Selector::Name(pattern) = &rule.select
                && (pattern.is_empty() || pattern.contains(['\n', '\r']))
            {
                return Err(Error::Recipe(format!(
                    "rule {index}: a name pattern must be non-empty and on one line"
                )));
            }
        }
        Ok(())
    }

    /// The format of a tensor: the first matching rule decides, `keep` if none matches.
    pub fn format_for(&self, tensor: &TensorTraits<'_>) -> PackFormat {
        for rule in &self.rules {
            let matches = match &rule.select {
                Selector::Class(class) => *class == tensor.class,
                Selector::Name(pattern) => name_matches(pattern, tensor.name),
                Selector::Fp8Scales => tensor.has_fp8_scales,
                Selector::Any => true,
            };
            if matches {
                return rule.format;
            }
        }
        PackFormat::Keep
    }

    /// The canonical text the hash is computed over. One line per item, in rule order.
    pub fn canonical_text(&self) -> String {
        let mut text = String::from("moe-pack recipe v1\n");
        text.push_str(&format!("codec {CODEC_REVISION}\n"));
        text.push_str(&format!("scale-search {}\n", self.scale_search.label()));
        for rule in &self.rules {
            let select = match &rule.select {
                Selector::Class(class) => format!("class {}", class.label()),
                Selector::Name(pattern) => format!("name {pattern}"),
                Selector::Fp8Scales => "fp8-scales".to_string(),
                Selector::Any => "any".to_string(),
            };
            text.push_str(&format!("rule {} -> {}\n", select, rule.format.label()));
        }
        text
    }

    /// Stable hash of everything that influences the packed bytes: SHA-256 of
    /// [`Recipe::canonical_text`]. Name, description and measured quality do not enter.
    pub fn hash(&self) -> Digest {
        Digest(Sha256::digest(self.canonical_text().as_bytes()).into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn name_patterns() {
        assert!(name_matches("output.weight", "output.weight"));
        assert!(!name_matches("output.weight", "output.weights"));
        assert!(name_matches("*", ""));
        assert!(name_matches("*", "anything.at.all"));
        assert!(name_matches(
            "layers.*.attention.wo.weight",
            "layers.12.attention.wo.weight"
        ));
        assert!(!name_matches(
            "layers.*.attention.wo.weight",
            "layers.12.attention.wq.weight"
        ));
        assert!(name_matches("*wo*", "layers.1.attention.wo.weight"));
        assert!(name_matches("layers.3.*", "layers.3.gate.weight"));
        assert!(!name_matches("layers.3.*", "layers.30.gate.weight"));
        assert!(name_matches("a*b*c", "a-b-b-c"));
        assert!(!name_matches("a*b*c", "a-b-b-d"));
        assert!(name_matches("**a**", "a"));
        assert!(!name_matches("", "a"));
        assert!(name_matches("", ""));
    }

    #[test]
    fn builtin_recipes_are_valid_and_distinct() {
        let mut hashes = Vec::new();
        for name in Recipe::BUILTIN {
            let recipe = Recipe::builtin(name).unwrap();
            assert_eq!(recipe.name, name);
            recipe.validate().unwrap();
            hashes.push(recipe.hash());
        }
        hashes.sort();
        hashes.dedup();
        assert_eq!(hashes.len(), Recipe::BUILTIN.len());
        assert!(Recipe::builtin("nope").is_none());
    }

    /// The hashes of the shipped recipes are part of every cache key. If this test fails, a
    /// recipe or the canonical text changed: bump the recipe name or the codec revision on
    /// purpose, then update the values.
    #[test]
    fn hash_is_stable() {
        let exact = Recipe::exact();
        assert_eq!(
            exact.canonical_text(),
            "moe-pack recipe v1\ncodec 2\nscale-search mse\nrule fp8-scales -> fp8-e4m3\n"
        );
        // SHA-256 of the text above, computed independently with `shasum -a 256`.
        assert_eq!(
            exact.hash().to_string(),
            "ac40ee95f8edab506a9590ebfa275df51874f5c6e55c0ebde34e8bb145722131"
        );
    }

    /// The recipe files that ship with the crate are the built-in recipes, as data.
    #[test]
    fn shipped_recipe_files_are_the_builtin_recipes() {
        let files = [
            ("exact", include_str!("../recipes/exact.json")),
            ("dense8-v0", include_str!("../recipes/dense8-v0.json")),
            ("close-v0", CLOSE_V0),
            ("near-v0", NEAR_V0),
            ("fast-v1", FAST_V1),
            ("fast-v0", include_str!("../recipes/fast-v0.json")),
        ];
        assert_eq!(files.len(), Recipe::BUILTIN.len());
        for (name, json) in files {
            let recipe = Recipe::from_json(json).unwrap();
            assert_eq!(Some(&recipe), Recipe::builtin(name).as_ref(), "{name}");
        }
    }

    /// `fast-v1` is `fast-v0` but for the two projections around the routed experts of the trunk.
    #[test]
    fn fast_v1_differs_in_the_latent_projections_only() {
        let (old, new) = (Recipe::fast_v0(), Recipe::builtin("fast-v1").unwrap());
        let of = |r: &Recipe, name, class| {
            r.format_for(&TensorTraits {
                name,
                class,
                has_fp8_scales: false,
            })
        };
        for class in TensorClass::ALL {
            for name in [
                "layers.7.routed_expert_down_proj.weight",
                "layers.7.routed_expert_up_proj.weight",
                "mtp_layers.0.routed_expert_up_proj.weight",
            ] {
                // The draft head keeps its kernels.
                let trunk = class == TensorClass::LatentProjection && !name.starts_with("mtp_");
                let mtp = class != TensorClass::LatentProjection && name.starts_with("mtp_");
                if mtp {
                    continue; // No other class has such a name.
                }
                let want = if trunk {
                    PackFormat::Int8
                } else {
                    of(&old, name, class)
                };
                assert_eq!(of(&new, name, class), want, "{name} {class:?}");
            }
        }
    }

    /// `near-v0` is `fast-v1` with more bits in two classes, and the draft head of all the others.
    #[test]
    fn near_v0_has_more_bits_in_two_classes() {
        let (old, new) = (
            Recipe::builtin("fast-v1").unwrap(),
            Recipe::builtin("near-v0").unwrap(),
        );
        for class in TensorClass::ALL {
            for name in [
                "layers.36.attention.wq.weight",
                "layers.7.routed_expert_down_proj.weight",
                "mtp_layers.0.routed_expert_up_proj.weight",
            ] {
                let of = |r: &Recipe| {
                    r.format_for(&TensorTraits {
                        name,
                        class,
                        has_fp8_scales: false,
                    })
                };
                let want = match class {
                    // The draft head has rules of its own, which come first.
                    _ if name.starts_with("mtp_") => of(&old),
                    TensorClass::GdpInput => PackFormat::Int5,
                    TensorClass::GdpOutput => PackFormat::Int8,
                    _ => of(&old),
                };
                assert_eq!(of(&new), want, "{name} {class:?}");
            }
        }
    }

    #[test]
    fn hash_covers_rules_but_not_free_text() {
        let base = Recipe::fast_v0();
        let mut renamed = base.clone();
        renamed.name = "other".to_string();
        renamed.description = "something else".to_string();
        renamed.measured = Some(Measured {
            kld_mean: 0.01,
            top1_agreement: 0.97,
            tokens: 16384,
            note: String::new(),
        });
        assert_eq!(base.hash(), renamed.hash());

        let mut changed = base.clone();
        changed.rules[2].format = PackFormat::Mxfp4;
        assert_ne!(base.hash(), changed.hash());
        let mut reordered = base.clone();
        reordered.rules.swap(2, 3);
        assert_ne!(base.hash(), reordered.hash());
        let mut search = base.clone();
        search.scale_search = ScaleSearch::Max;
        assert_ne!(base.hash(), search.hash());
        let mut extra = base.clone();
        extra.rules.push(Rule {
            select: Selector::Name("layers.0.*".to_string()),
            format: PackFormat::Int8,
        });
        assert_ne!(base.hash(), extra.hash());
    }

    #[test]
    fn json_round_trip_and_format() {
        for name in Recipe::BUILTIN {
            let recipe = Recipe::builtin(name).unwrap();
            let parsed = Recipe::from_json(&recipe.to_json()).unwrap();
            assert_eq!(parsed, recipe);
            assert_eq!(parsed.hash(), recipe.hash());
        }
        let json = r#"{
            "name": "mine",
            "rules": [
                {"select": {"name": "layers.*.attention.wo.weight"}, "format": "int6"},
                {"select": {"class": "gdp-input"}, "format": "mxfp4"},
                {"select": "fp8-scales", "format": "fp8-e4m3"},
                {"select": "any", "format": "keep"}
            ]
        }"#;
        let recipe = Recipe::from_json(json).unwrap();
        assert_eq!(recipe.scale_search, ScaleSearch::MinSquaredError);
        assert_eq!(recipe.rules.len(), 4);
        assert_eq!(
            recipe.rules[1],
            Rule::class(TensorClass::GdpInput, PackFormat::Mxfp4)
        );
    }

    #[test]
    fn rejects_bad_recipes() {
        for json in [
            "",
            "{}",
            r#"{"name": "", "rules": []}"#,
            r#"{"name": "Has Space", "rules": []}"#,
            r#"{"name": "../up", "rules": []}"#,
            r#"{"name": ".hidden", "rules": []}"#,
            r#"{"name": "x", "rules": [{"select": {"class": "nope"}, "format": "int4"}]}"#,
            r#"{"name": "x", "rules": [{"select": "any", "format": "int7"}]}"#,
            r#"{"name": "x", "rules": [{"select": {"name": ""}, "format": "int4"}]}"#,
            r#"{"name": "x", "scale_search": "best", "rules": []}"#,
        ] {
            assert!(Recipe::from_json(json).is_err(), "{json}");
        }
    }

    #[test]
    fn first_match_wins_and_default_is_keep() {
        let recipe = Recipe::from_json(
            r#"{"name": "t", "rules": [
                {"select": {"name": "layers.0.*"}, "format": "int8"},
                {"select": {"class": "dense-ffn"}, "format": "int5"},
                {"select": "fp8-scales", "format": "fp8-e4m3"}
            ]}"#,
        )
        .unwrap();
        let traits = |name, class, has_fp8_scales| TensorTraits {
            name,
            class,
            has_fp8_scales,
        };
        let dense = TensorClass::DenseFfn;
        assert_eq!(
            recipe.format_for(&traits("layers.0.ffn.ffn.w1.weight", dense, true)),
            PackFormat::Int8
        );
        assert_eq!(
            recipe.format_for(&traits("layers.1.ffn.ffn.w1.weight", dense, true)),
            PackFormat::Int5
        );
        assert_eq!(
            recipe.format_for(&traits(
                "layers.3.attention.wq.weight",
                TensorClass::Attention,
                true
            )),
            PackFormat::Fp8E4m3
        );
        assert_eq!(
            recipe.format_for(&traits(
                "layers.2.attention.wq.weight",
                TensorClass::GdpInput,
                false
            )),
            PackFormat::Keep
        );
    }

    #[test]
    fn classes_follow_the_plan() {
        let plan = LayerPlan::parse("M-M*EMEM-").unwrap();
        let class = |name: &str| TensorClass::of(&TensorKey::parse(name).unwrap(), &plan);
        assert_eq!(class("layers.0.attention.wq.weight"), TensorClass::GdpInput);
        assert_eq!(
            class("layers.0.attention.wo.weight"),
            TensorClass::GdpOutput
        );
        assert_eq!(
            class("layers.0.attention.wo_gate.weight"),
            TensorClass::GdpInput
        );
        assert_eq!(
            class("layers.0.attention.q_conv1d.weight"),
            TensorClass::GdpSmall
        );
        assert_eq!(
            class("layers.0.attention.o_norm.weight"),
            TensorClass::Small
        );
        assert_eq!(
            class("layers.3.attention.wq.weight"),
            TensorClass::Attention
        );
        assert_eq!(
            class("layers.3.attention.wo.weight"),
            TensorClass::Attention
        );
        assert_eq!(
            class("layers.3.attention.indexer.wq_b.weight"),
            TensorClass::Indexer
        );
        assert_eq!(class("layers.1.ffn.ffn.w2.weight"), TensorClass::DenseFfn);
        assert_eq!(class("layers.3.gate.weight"), TensorClass::Router);
        assert_eq!(class("layers.3.router_biases"), TensorClass::Small);
        assert_eq!(
            class("layers.3.routed_expert_up_proj.weight"),
            TensorClass::LatentProjection
        );
        assert_eq!(
            class("layers.3.shared_experts.w1.weight"),
            TensorClass::SharedExpert
        );
        assert_eq!(
            class("layers.3.experts.7.w2.weight"),
            TensorClass::RoutedExpert
        );
        assert_eq!(
            class("mtp_layers.0.attention.wv.weight"),
            TensorClass::Attention
        );
        assert_eq!(
            class("mtp_layers.0.experts.1.w1.weight"),
            TensorClass::RoutedExpert
        );
        assert_eq!(class("mtp_linear.weight"), TensorClass::MtpLinear);
        assert_eq!(class("output.weight"), TensorClass::OutputHead);
        assert_eq!(class("tok_embeddings.weight"), TensorClass::Embedding);
        assert_eq!(class("norm.weight"), TensorClass::Small);
        for class in TensorClass::ALL {
            let json = serde_json::to_string(&class).unwrap();
            assert_eq!(json, format!("\"{}\"", class.label()));
        }
    }
}
