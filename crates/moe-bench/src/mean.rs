//! The mean over the writing tasks. Tasks that copy stay out of it and are named.

use crate::runner::ScenarioResult;
use crate::suite::{Kind, Lang, Suite};

/// Mean generation rate over the tasks behind the long system text (kind `agent`) in one
/// language.
#[derive(Debug, Clone, PartialEq)]
pub struct WritingMean {
    /// Arithmetic mean of the medians.
    pub tok_s: f64,
    /// Scenarios in the mean.
    pub included: Vec<String>,
    /// Scenarios left out, with the reason: `copying-task` or `mostly-lookup`.
    pub excluded: Vec<(String, &'static str)>,
    /// Scenarios in the mean for which the endpoint does not say how much was copied.
    pub unchecked: Vec<String>,
}

/// The mean of the writing tasks; `None` if no such task was measured.
#[must_use]
pub fn writing_mean(results: &[ScenarioResult], suite: &Suite, lang: Lang) -> Option<WritingMean> {
    let mut mean = WritingMean {
        tok_s: 0.0,
        included: Vec::new(),
        excluded: Vec::new(),
        unchecked: Vec::new(),
    };
    let mut rates = Vec::new();
    for result in results
        .iter()
        .filter(|r| r.lang == lang && r.def.kind == Kind::Agent)
    {
        let Some(rate) = result.summaries(suite).remove("decode_tok_s") else {
            continue;
        };
        let id = result.def.id.clone();
        if let Some(reason) = result.copying() {
            mean.excluded.push((id, reason));
            continue;
        }
        if result.origin().is_none() {
            mean.unchecked.push(id.clone());
        }
        mean.included.push(id);
        rates.push(rate.median);
    }
    if rates.is_empty() {
        return None;
    }
    #[allow(clippy::cast_precision_loss)]
    {
        mean.tok_s = rates.iter().sum::<f64>() / rates.len() as f64;
    }
    Some(mean)
}
