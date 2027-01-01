//! The masks of `moe-grammar` for the server.

use std::sync::Arc;

use moe_grammar::{Grammar, GrammarMask, TokenMask, Vocabulary};
use moe_server::MaskSource;
use moe_tokenizer::Tekken;

/// JSON over the text tokens of a tokenizer.
pub struct JsonMasks {
    vocabulary: Arc<Vocabulary>,
}

impl JsonMasks {
    pub fn new(tokenizer: &Tekken) -> Result<Self, String> {
        let texts = (0..tokenizer.vocab_size()).map(|id| tokenizer.token_bytes(id));
        let vocabulary = Vocabulary::new(texts).map_err(|e| e.to_string())?;
        Ok(JsonMasks {
            vocabulary: Arc::new(vocabulary),
        })
    }

    fn mask(&self, grammar: Grammar) -> Box<dyn TokenMask> {
        Box::new(GrammarMask::new(Arc::new(grammar), self.vocabulary.clone()))
    }
}

impl MaskSource for JsonMasks {
    fn json(&self) -> Result<Box<dyn TokenMask>, String> {
        Ok(self.mask(Grammar::json_object()))
    }

    fn schema(&self, schema: &str) -> Result<Box<dyn TokenMask>, String> {
        let grammar = Grammar::json_schema(schema).map_err(|e| e.to_string())?;
        Ok(self.mask(grammar))
    }
}

#[cfg(test)]
mod tests {
    use moe_engine::SamplerParams;
    use moe_server::{ChatCodec, Grammar, OutputShape, TekkenCodec, ToolShape};
    use serde_json::Value;

    use super::*;

    /// Random logits over the whole vocabulary, held to a schema: every answer that ends is one.
    #[test]
    fn random_answers_keep_the_form() {
        let Some(dir) = std::env::var_os("MOE_TINY_MODEL_DIR") else {
            eprintln!("SKIP: MOE_TINY_MODEL_DIR is not set");
            return;
        };
        let file = std::path::Path::new(&dir).join("tekken.json");
        let codec = TekkenCodec::from_file(file).unwrap();
        let masks = JsonMasks::new(codec.tokenizer()).unwrap();
        let codec = codec.with_masks(Arc::new(masks)).unwrap();
        let schema = r#"{"type":"object","properties":{"place":{"type":"string","maxLength":9},
            "count":{"type":"integer","minimum":3,"maximum":40},"kind":{"enum":["ä","b"]}},
            "required":["place","count","kind"],"additionalProperties":false}"#;
        let json = OutputShape {
            grammar: Some(Grammar::JsonSchema(schema.to_owned())),
            ..OutputShape::default()
        };
        let call = OutputShape {
            tools: vec![ToolShape::new(
                "read_file",
                true,
                Some(schema),
                String::new(),
            )],
            must_call: true,
            one_call: true,
            ..OutputShape::default()
        };
        let vocab = codec.tokenizer().vocab_size() as usize;
        let eos = codec.tokenizer().eos_id().unwrap();
        let think = codec.output_tokens().unwrap().think.unwrap().0;
        let params = SamplerParams::default().with_logit_bias([(think, f32::NEG_INFINITY)]);
        let (mut steps, mut seconds) = (0, 0.0);
        for (shape, calls) in [(&json, false), (&call, true)] {
            for seed in 0..30u64 {
                let mut output = shape.mask(&codec, false).unwrap().follow(vocab, &[eos]);
                let mut answer = Vec::new();
                loop {
                    let position = answer.len() as u64;
                    let mut x = (seed << 32 | position).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
                    let logits: Vec<f32> = std::iter::repeat_with(|| {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        (x >> 40) as f32 / (1u64 << 24) as f32
                    })
                    .take(vocab)
                    .collect();
                    let started = std::time::Instant::now();
                    output.allowed();
                    seconds += started.elapsed().as_secs_f64();
                    steps += 1;
                    let token = output.draw(&logits, &params, seed, position).unwrap().token;
                    if token == eos {
                        break;
                    }
                    output.accept(token).unwrap();
                    // As a draft that is not accepted.
                    output.rollback(answer.len()).unwrap();
                    output.accept(token).unwrap();
                    answer.push(token);
                    assert!(answer.len() < 900);
                }
                let mut splitter = codec.splitter(false);
                let mut events = Vec::new();
                for token in answer {
                    splitter.push(token, &mut events).unwrap();
                }
                splitter.finish(&mut events);
                let mut parsed = moe_tokenizer::ParsedOutput::default();
                events.drain(..).for_each(|e| parsed.apply(e));
                let text = if calls {
                    assert_eq!(parsed.tool_calls.len(), 1);
                    assert_eq!(parsed.tool_calls[0].name, "read_file");
                    parsed.tool_calls[0].arguments.clone()
                } else {
                    parsed.text.clone()
                };
                let value: Value = serde_json::from_str(&text).unwrap();
                assert!(
                    (3..=40).contains(&value["count"].as_i64().unwrap()),
                    "{text}"
                );
                assert!(
                    value["place"].as_str().unwrap().chars().count() <= 9,
                    "{text}"
                );
                assert!(
                    ["ä", "b"].contains(&value["kind"].as_str().unwrap()),
                    "{text}"
                );
            }
        }
        eprintln!(
            "{steps} masks, {:.1} us each",
            seconds / f64::from(steps) * 1e6
        );
    }
}
