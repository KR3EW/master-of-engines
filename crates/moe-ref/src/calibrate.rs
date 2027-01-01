//! Packs the trunk with error feedback on the machine of the user: the inputs of every matrix
//! come from an exact pass over texts, computed on the CPU ([`crate::blocks`]).
//!
//! The same checkpoint, recipe, texts and version of this code give the same bytes on every
//! machine; `docs/accuracy.md` numbers can only be repeated that way.
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use moe_core::{ModelDesc, TokenId};
use moe_format::{MistralCheckpoint, WeightView};
use moe_pack::sources::tensor_digest;
use moe_pack::{
    Digest, Feedback, PackFormat, PackOptions, PackOutcome, Planes, Ready, Recipe, ScaleSearch,
    feedback, pack_checkpoint_with, recipe_format,
};

use crate::Result;
use crate::blocks::{Blocks, exact};

/// Share of the mean second moment added to the diagonal: keeps directions the texts do not
/// show from being rounded without care.
const DAMPING: f64 = 0.1;
/// Columns that see each other's errors. The second matrices of the feed-forwards are wider;
/// going further costs a multiple of the time.
const RUN: usize = 3072;

/// Packs matrices right when their inputs are known.
pub struct Calibrator<'a> {
    checkpoint: &'a MistralCheckpoint,
    recipe: &'a Recipe,
    recent: Vec<(u8, Arc<Feedback>)>,
    /// What is packed so far, by the name of the tensor, with the checksum of its source.
    pub planes: BTreeMap<String, (Planes, Digest)>,
}

impl<'a> Calibrator<'a> {
    /// Nothing packed yet.
    pub fn new(checkpoint: &'a MistralCheckpoint, recipe: &'a Recipe) -> Self {
        Calibrator {
            checkpoint,
            recipe,
            recent: Vec::new(),
            planes: BTreeMap::new(),
        }
    }

    /// Call before every block: the numbers of the inputs start again.
    pub fn next_block(&mut self) {
        self.recent.clear();
    }

    /// Packs `view` for the inputs `x` if its format rounds, and returns its exact values.
    pub fn matrix(&mut self, view: &WeightView<'_>, x: &[f32], input: u8) -> Result<Vec<f32>> {
        let values = exact(view)?;
        let format = recipe_format(self.checkpoint, self.recipe, view);
        let cols = view.shape()[1];
        if format.int_bits().is_none() || !cols.is_multiple_of(32) {
            return Ok(values);
        }
        let known = self.recent.iter().find(|(i, _)| *i == input);
        let own = match known {
            Some((_, f)) => f.clone(),
            None => {
                let f = Arc::new(Feedback::from_inputs(x, cols, DAMPING, RUN)?);
                self.recent.push((input, f.clone()));
                f
            }
        };
        let planes = feedback::pack_values(&values, view.shape(), format, &own)?;
        // Now, while the bytes are in memory: by the end they would have to be read again.
        let source = tensor_digest(view);
        self.planes.insert(view.name().to_owned(), (planes, source));
        Ok(values)
    }
}

/// Runs `work` on `cores` threads of its own, each of which calls `start` first.
pub fn on_cores<T: Send>(
    cores: usize,
    start: fn(),
    work: impl FnOnce() -> T + Send,
) -> std::io::Result<T> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(cores)
        .thread_name(|i| format!("moe-texts-{i}"))
        .start_handler(move |_| start())
        .build()
        .map_err(std::io::Error::other)?;
    Ok(pool.install(work))
}

/// The recipe with plain rounding, which is what to fall back to.
pub fn plain(recipe: &Recipe) -> Recipe {
    Recipe {
        scale_search: ScaleSearch::MinSquaredError,
        ..recipe.clone()
    }
}

/// Writes the pack cache of `recipe`, which asks for [`ScaleSearch::Feedback`], into `out`.
/// `progress` hears of every finished block and can end the work with an error. Also returns
/// the final states of all tokens, one after the other: what `--head-screen` is made from.
pub fn pack_with_texts(
    checkpoint: &MistralCheckpoint,
    recipe: &Recipe,
    out: &Path,
    texts: &[Vec<TokenId>],
    progress: &mut dyn FnMut(usize, usize) -> std::result::Result<(), String>,
) -> Result<(PackOutcome, Vec<f32>)> {
    if recipe.scale_search != ScaleSearch::Feedback {
        return Err(crate::Error::Weights("the recipe rounds plainly".into()));
    }
    let desc = ModelDesc::from_params(checkpoint.params())?;
    let blocks = Blocks::new(checkpoint, &desc)?;
    let mut lane = blocks.start(texts)?;
    let mut calibrator = Calibrator::new(checkpoint, recipe);
    for i in 0..blocks.len() {
        calibrator.next_block();
        blocks.step(i, &mut lane, &mut |v, x, input| {
            calibrator.matrix(v, x, input)
        })?;
        progress(i + 1, blocks.len()).map_err(crate::Error::Weights)?;
    }
    if calibrator.planes.is_empty() {
        return Err(crate::Error::Weights("no matrix was packed".into()));
    }
    let states = blocks.finish(&lane)?;
    drop(lane);
    let options = PackOptions {
        measure: false,
        ..PackOptions::default()
    };
    let made = pack_checkpoint_with(checkpoint, recipe, out, &options, &|name| {
        let (planes, source) = calibrator.planes.get(name)?;
        Some(Ready {
            planes,
            source: *source,
        })
    })?;
    Ok((made, states))
}

/// The final states [`pack_with_texts`] returns, without packing anything.
pub fn final_states(
    checkpoint: &MistralCheckpoint,
    texts: &[Vec<TokenId>],
    progress: &mut dyn FnMut(usize, usize) -> std::result::Result<(), String>,
) -> Result<Vec<f32>> {
    let desc = ModelDesc::from_params(checkpoint.params())?;
    let blocks = Blocks::new(checkpoint, &desc)?;
    let mut lane = blocks.start(texts)?;
    for i in 0..blocks.len() {
        blocks.step(i, &mut lane, &mut |view, _, _| exact(view))?;
        progress(i + 1, blocks.len()).map_err(crate::Error::Weights)?;
    }
    blocks.finish(&lane)
}

/// The values of packed planes.
pub fn decode(planes: &Planes) -> Result<Vec<f32>> {
    Ok(moe_pack::codec::decode_tensor(
        &planes.layout,
        &planes.codes,
        &planes.scales,
    )?)
}

/// The values a matrix has under a recipe with plain rounding.
pub fn plainly(
    checkpoint: &MistralCheckpoint,
    recipe: &Recipe,
    view: &WeightView<'_>,
) -> Result<Vec<f32>> {
    let format: PackFormat = recipe_format(checkpoint, recipe, view);
    Ok(moe_pack::effective_weights(
        view,
        format,
        ScaleSearch::MinSquaredError,
    )?)
}
