//! [`moe_server::Engine`] for [`Engine`].

use moe_sample::SamplerParams;
use moe_server::{
    Capabilities, EngineError, EventSender, EventStream, GenerateRequest, ModelInfo,
    RecommendedSampling,
};

use crate::engine::{Engine, SubmitError};
use crate::types::{Event, Finish, PassRule, Request};
use crate::worker::Sink;

/// Events a request can have besides one per prompt and per answer token.
const OTHER_EVENTS: usize = 16;

/// Bound of the channel, above any context.
const MAX_EVENTS: usize = 1 << 24;

/// Largest number of alternatives reported per token.
const MAX_TOP_LOGPROBS: u32 = 20;

struct ServerSink(EventSender);

impl Sink for ServerSink {
    fn send(&mut self, event: Event) -> bool {
        let event = match event {
            Event::Prompt {
                processed,
                total,
                cached,
            } => moe_server::Event::PromptProgress {
                processed,
                total,
                cached,
            },
            Event::Token { id, logprob } => moe_server::Event::Token {
                id,
                logprob: logprob.map(|l| moe_server::TokenLogprob {
                    logprob: l.logprob,
                    top: l.top,
                }),
            },
            Event::End(summary) => {
                let reason = match summary.finish {
                    Finish::Eos | Finish::StopSequence(_) => moe_server::FinishReason::Stop,
                    Finish::Length => moe_server::FinishReason::Length,
                    // The stream is gone; nobody reads this.
                    Finish::Cancelled => return false,
                    Finish::Error(message) => moe_server::FinishReason::Error(message),
                };
                moe_server::Event::End(moe_server::Finish {
                    reason,
                    prompt_tokens: summary.prompt_tokens,
                    cached_tokens: summary.cached_tokens,
                    completion_tokens: summary.completion_tokens,
                    prompt_time: summary.prompt_time,
                    generation_time: summary.generation_time,
                })
            }
        };
        self.0.blocking_send(event).is_ok()
    }

    fn cancelled(&self) -> bool {
        self.0.is_cancelled()
    }

    fn waiting(&mut self) {
        // Whoever has gone is found by `cancelled`.
        self.0.sign_of_life();
    }
}

impl moe_server::Engine for Engine {
    fn models(&self) -> Vec<ModelInfo> {
        vec![ModelInfo {
            id: self.config().model_id.clone(),
            context_length: self.config().context_length,
            capabilities: Capabilities {
                // The output has to be able to end.
                grammar: !self.config().eos.is_empty(),
                logprobs: true,
                max_top_logprobs: MAX_TOP_LOGPROBS,
                pictures: self.picture_shape().map(|s| moe_server::PictureShape {
                    patch: s.patch,
                    merge: s.merge,
                    max_side: s.max_side,
                }),
            },
        }]
    }

    fn recommended_sampling(&self, model: &str) -> Option<RecommendedSampling> {
        if model != self.config().model_id {
            return None;
        }
        let sampler = Engine::recommended_sampling(self)?;
        Some(RecommendedSampling {
            temperature: Some(sampler.temperature),
            top_p: Some(sampler.top_p),
            top_k: Some(sampler.top_k),
            min_p: Some(sampler.min_p),
        })
    }

    fn recommended_sampling_origin(&self, model: &str) -> Option<String> {
        if model != self.config().model_id {
            return None;
        }
        self.recommended_sampling_source().map(str::to_owned)
    }

    fn picture_numbers(&self, digest: [u8; 32], places: u32) -> Option<u32> {
        Engine::picture_numbers(self, digest, places)
    }

    fn stats(&self) -> Option<serde_json::Value> {
        Some(Engine::stats(self).to_json())
    }

    fn ready_up_to(&self) -> Option<u64> {
        Engine::stats(self).ready_up_to_tokens
    }

    fn describe(&self) -> Option<serde_json::Value> {
        let config = self.config();
        Some(serde_json::json!({
            "backend": self.backend_name(),
            "draft": format!("{:?}", config.draft),
            "lookup": config.lookup,
            "mtp": config.mtp,
            "mtp_coupled": config.mtp_coupled,
            "max_active": config.max_active,
            "max_held": config.max_held,
            "max_held_bytes": config.max_held_bytes,
            "exact_reuse": config.exact_reuse.is_some(),
            "max_parked_bytes": config.max_parked_bytes,
            "max_rows_per_pass": config.max_rows_per_pass,
            "max_draft_rows": config.max_draft_rows,
            "pass_rule": config.pass_rule.name(),
            "background": config.background,
            "conversations_per_pass": (config.conversations_per_pass != usize::MAX)
                .then_some(config.conversations_per_pass),
            "draft_conversations": (config.draft_conversations != usize::MAX)
                .then_some(config.draft_conversations),
            "serial_prompts": config.serial_prompts,
            "join_prompts": config.join_prompts,
            "read_pause_ms": [
                config.read_pause.as_secs_f64() * 1e3,
                config.read_pause_long.as_secs_f64() * 1e3
            ],
            "first_token_first": config.first_token_first,
            "copy_rows": config
                .copy
                .max_rows
                .max(config.copy.wide_rows)
                .min(config.max_rows_per_pass),
            "copy_edits": config.copy.edits,
            "copy_blocks": config.copy.blocks,
            "sure_source": config.sure_source,
            "prefill_chunk": self.prefill_chunk(),
        }))
    }

    fn generate(&self, request: GenerateRequest) -> Result<EventStream, EngineError> {
        if request.model != self.config().model_id {
            return Err(EngineError::UnknownModel(request.model));
        }
        if request.grammar.is_some() && request.mask.is_none() {
            return Err(EngineError::Invalid(
                "this engine keeps to a grammar only with a mask for it".to_owned(),
            ));
        }
        let sampling = request.sampling;
        // Room for every event of the request: the worker serves all conversations and must
        // never wait for one client that does not read. The channel grows as it fills.
        let capacity = request
            .prompt
            .len()
            .saturating_add(sampling.max_tokens as usize)
            .saturating_add(OTHER_EVENTS)
            .min(MAX_EVENTS);
        let engine_request = Request {
            prompt: request.prompt,
            sampler: SamplerParams {
                temperature: sampling.temperature,
                top_k: sampling.top_k,
                top_p: sampling.top_p,
                min_p: sampling.min_p,
                logit_bias: Vec::new(),
            },
            seed: sampling.seed,
            max_tokens: sampling.max_tokens,
            // Stop strings are enforced by the server on the text.
            stop_sequences: Vec::new(),
            logprobs: request.logprobs.map(|n| n.min(MAX_TOP_LOGPROBS)),
            prediction: request.prediction,
            copy_texts: request.copy_texts,
            opening: request.opening,
            cache_key: request.conversation,
            common: false,
            draft: request.draft,
            pass_rule: request.pass_rule.as_deref().and_then(PassRule::from_name),
            background: request.background,
            urgent: request.urgent,
            pictures: request
                .pictures
                .into_iter()
                .map(|p| moe_core::Picture {
                    first: p.first,
                    places: p.places,
                    width: p.width,
                    height: p.height,
                    pixels: p.pixels,
                })
                .collect(),
            mask: request.mask,
        };
        let (tx, stream) = EventStream::channel(capacity);
        self.submit(engine_request, Box::new(ServerSink(tx)))
            .map_err(|error| match error {
                SubmitError::Invalid(m) => EngineError::Invalid(m),
                SubmitError::Busy(m) => EngineError::Busy(m),
                SubmitError::Stopped => EngineError::Internal("the engine has stopped".to_owned()),
            })?;
        Ok(stream)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The worker serves everybody: a sign of life for a client that does not read must not hold
    /// it up, however many there were before.
    #[test]
    fn a_sign_of_life_waits_for_nobody() {
        let (tx, stream) = EventStream::channel(2);
        let (done, finished) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut sink = ServerSink(tx);
            for _ in 0..5 {
                sink.waiting();
            }
            // The room for what was asked for is still there.
            sink.send(Event::Token {
                id: 1,
                logprob: None,
            });
            let _ = done.send(sink.cancelled());
        });
        let cancelled = finished.recv_timeout(std::time::Duration::from_secs(5));
        assert_eq!(cancelled, Ok(false), "it waits");
        drop(stream);
    }
}
