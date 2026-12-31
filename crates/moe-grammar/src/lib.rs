//! Token masks for JSON and JSON Schema output.
//!
//! A [`Grammar`] says what the output has to look like, a [`Vocabulary`]
//! holds the tokens of the model. A [`GrammarMask`] made of both follows one
//! generation and tells before each token which ones may come next. It works
//! on bytes: tokens may cross the borders of JSON's own tokens, and may begin
//! or end in the middle of a UTF-8 character. [`TokenMask`] is the interface
//! that the sampler sees.
//!
//! ```
//! use std::sync::Arc;
//! use moe_grammar::{Grammar, GrammarMask, TokenMask, Vocabulary};
//!
//! let texts: Vec<Vec<u8>> = (0..=255u8).map(|byte| vec![byte]).chain([b"true".to_vec()]).collect();
//! let vocabulary = Arc::new(Vocabulary::new(texts.iter().map(|text| Some(text.as_slice())))?);
//! let grammar = Arc::new(Grammar::json_schema(r#"{"type": "boolean"}"#)?);
//!
//! let mut mask = GrammarMask::new(grammar, vocabulary.clone());
//! let mut allowed = vec![0; vocabulary.words()];
//! mask.fill(&mut allowed);
//! let tokens: Vec<u32> = (0..257).filter(|t| allowed[t / 64] >> (t % 64) & 1 == 1).map(|t| t as u32).collect();
//! assert_eq!(tokens, [u32::from(b'f'), u32::from(b't'), 256]);
//!
//! mask.accept(256)?;
//! assert!(mask.may_end());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Supported JSON Schema
//!
//! * `true`, `false` and `{}`
//! * `type`, one or several of `object`, `array`, `string`, `integer`,
//!   `number`, `boolean`, `null`. Without it, the types that the other
//!   keywords belong to; without any keyword, every value.
//! * `properties`, `required`, `additionalProperties`
//! * `items` (one schema), `minItems`, `maxItems`
//! * `minLength`, `maxLength`, in characters
//! * `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`
//! * `enum`, `const`, both also with `type`
//! * `anyOf` and `$ref` without other keywords beside them. References stay
//!   inside the schema and may be recursive.
//! * `title`, `description`, `default`, `examples`, `deprecated`, `readOnly`,
//!   `writeOnly`, `$comment`, `$schema`, `$id` at the root, `$defs`,
//!   `definitions` and names that begin with `x-` have no effect.
//!
//! Every other keyword is an error that names its place, among them `oneOf`,
//! `allOf`, `not`, `pattern`, `format`, `multipleOf` and `uniqueItems`.
//!
//! # What is generated
//!
//! Every complete output is valid JSON in UTF-8 and follows the schema. Not
//! everything that follows the schema can be generated:
//!
//! * Declared members come in the order of `properties`, then members that
//!   are only `required`, then any others. The name of a declared member
//!   never comes back among the others, but another name may repeat.
//! * Names of declared members and the values of `enum` and `const` are
//!   written with the shortest escapes, numbers among them as in the schema.
//!   Other names in an object with declared ones have no escapes.
//! * Between two parts there are at most 64 bytes of whitespace, before and
//!   after the whole value none.
//! * Arrays and objects are nested at most 100 levels deep.
//! * Numbers have at most 20 digits before the decimal point, 30 after it and
//!   2 in the exponent. With limits on the value they have at most 15 digits
//!   after the decimal point and no exponent. The type `integer` is written
//!   without a decimal point or exponent.
//! * If more than 128 readings of the output are possible at once, the later
//!   alternatives of the schema are dropped.

#![warn(missing_docs)]
#![forbid(unsafe_code)]

mod grammar;
mod json;
mod machine;
mod mask;
mod number;
mod schema;
mod state;
mod string;
mod trie;
mod vocabulary;

pub use grammar::Grammar;
pub use mask::{MaskError, TokenMask};
pub use schema::SchemaError;
pub use state::{GrammarMask, ROLLBACK_TOKENS};
pub use vocabulary::{Vocabulary, VocabularyError};
