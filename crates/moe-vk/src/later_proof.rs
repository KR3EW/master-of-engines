//! A proof of the kernels that goes on while the server is open: conversations up to a length
//! are served, longer ones wait until the work of their length has run alone twice.
//!
//! Everything here is called by the one thread that owns the backend, so the rounds of the
//! proof and the passes of requests never submit at the same time. The backend itself refuses
//! every row beyond the proven length, whatever its caller does.

use super::VkBackend;
use crate::error::{Error, Result};
use moe_core::prefill::PrefillRequest;

/// The proof reads at least as many tokens as were asked for less these: it writes behind its
/// prompt.
const SPARE: u64 = 160;
/// Checkpoints kept free for the rounds.
const CHECKPOINTS: usize = 4;

/// What proves the longer conversations. One value goes through all rounds.
pub trait LaterProof: Send {
    /// The next round. `true`: it was the last one.
    fn round(&mut self, vk: &mut VkBackend) -> Result<bool>;
    /// Puts the backend back to serving, after any round.
    fn serve(&mut self, vk: &mut VkBackend) -> Result<()>;
}

pub(super) struct Later {
    /// `None` while a round runs.
    proof: Option<Box<dyn LaterProof>>,
    proven: u64,
    /// Conversations the rounds open.
    places: usize,
    /// A round has run since the last request.
    away: bool,
    /// Memory the rounds will need, kept free of conversations until then
    /// ([`VkBackend::proof_bytes`]).
    bytes: u64,
}

impl VkBackend {
    /// Serves conversations of up to `proven` tokens from now on; `proof` proves the rest,
    /// one round per call of [`moe_core::Backend::prove_longer`], and opens at most `places`
    /// conversations.
    ///
    /// Where memory grows, what the rounds need is kept free until they are over. If other
    /// programs took it, a round ends with [`Error::NoRoom`] and is due again.
    pub fn prove_later(&mut self, proven: u64, places: usize, proof: Box<dyn LaterProof>) {
        let bytes = self.proof_bytes();
        self.later = Some(Later {
            proof: Some(proof),
            proven,
            places,
            away: false,
            bytes,
        });
    }

    /// Memory that waits for the rounds. Nothing while one runs.
    pub(super) fn kept_for_proof(&self) -> u64 {
        (self.later.as_ref())
            .filter(|l| l.proof.is_some())
            .map_or(0, |l| l.bytes)
    }

    /// Whether a proof is not over yet, also while one of its rounds runs.
    pub(super) fn proves_later(&self) -> bool {
        self.later.is_some()
    }

    /// [`crate::device::Gpu::begin_proof`].
    pub fn begin_proof(&mut self) {
        self.gpu.begin_proof();
    }

    /// [`crate::device::Gpu::end_proof`].
    pub fn end_proof(&mut self) {
        self.gpu.end_proof();
    }

    pub(super) fn proven(&self) -> Option<u64> {
        self.later.as_ref().map(|l| l.proven)
    }

    pub(super) fn proof_room(&self) -> usize {
        self.later.as_ref().map_or(0, |l| l.places)
    }

    pub(super) fn proof_checkpoints(&self) -> usize {
        self.later.as_ref().map_or(0, |_| CHECKPOINTS)
    }

    /// Before every pass, draft and prompt that reaches `end` tokens: refuses what is not
    /// proven yet, and ends the state a round left.
    pub(super) fn within_proof(&mut self, end: u64) -> Result<()> {
        let Some(later) = &mut self.later else {
            return Ok(());
        };
        if later.proof.is_none() {
            return Ok(());
        }
        if end > later.proven {
            return Err(Error::Plan(format!(
                "{end} tokens, but only {} are proven yet",
                later.proven
            )));
        }
        if !later.away {
            return Ok(());
        }
        later.away = false;
        let Some(mut proof) = later.proof.take() else {
            return Ok(());
        };
        let served = proof.serve(self);
        if let Some(later) = &mut self.later {
            later.proof = Some(proof);
        }
        served
    }

    /// The same for prompts read in one chunk. `false`: together they have more rows than the
    /// longest chunk that was proven; each alone may be read.
    pub(super) fn joint_within_proof(&mut self, requests: &[PrefillRequest]) -> Result<bool> {
        let Some(proven) = self.proven() else {
            return Ok(true);
        };
        let mut end = 0;
        for r in requests {
            let from = self.conv(r.conversation)?.tokens.len();
            end = end.max(from + r.tokens.len());
        }
        self.within_proof(end as u64)?;
        let rows: usize = requests.iter().map(|r| r.tokens.len()).sum();
        Ok(rows as u64 + SPARE <= proven)
    }

    pub(super) fn proof_round(&mut self) -> Result<()> {
        if self.later.is_none() {
            return Ok(());
        }
        if self.reads_prompt() {
            return Err(Error::Plan("a proof while a prompt is read".into()));
        }
        self.discard()?;
        self.room_for_proof()?;
        let Some(mut proof) = self.later.as_mut().and_then(|l| l.proof.take()) else {
            return Err(Error::Plan("a proof inside a proof".into()));
        };
        let round = match proof.round(self) {
            Ok(true) => {
                self.later = None;
                return proof.serve(self);
            }
            Ok(false) => Ok(()),
            // Others were faster than the look before the round. It comes once more, as a whole.
            Err(e @ Error::NoRoom(_)) => Err(e),
            Err(e) => return Err(e),
        };
        if let Some(later) = &mut self.later {
            later.away = true;
            later.proof = Some(proof);
        }
        round
    }
}
