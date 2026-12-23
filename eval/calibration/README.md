# Calibration texts

`moe --calibrate` computes these texts exactly on the processor and packs the weights for the
inputs the matrices get from them (`crates/moe-cli/src/calibrate.rs`). They are built into the
program.

- **Licence:** everything here is dedicated to the public domain under
  [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/). All texts were
  written for this project; people, places, companies and numbers are invented.
- **Balance:** four texts each of English, German, code and tool calls or structured data, and
  eight conversations in the full chat format (system message, reasoning, tool results), four
  in each language. 8,574 tokens with the tokenizer of the model, at most 384 of each text.
- **Not for measuring:** accuracy is never measured on these texts. The evaluation corpus is in
  `eval/corpus/`.
- **Changing a text changes the weights of everybody.** Raise the revision of
  `ScaleSearch::Feedback` in `crates/moe-pack/src/codec.rs` with it; a test checks this.
