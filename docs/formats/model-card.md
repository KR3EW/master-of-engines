# Model card format, version 0.1

A model card says what a model is and where it comes from, as data and nothing else: no code, no weights. The
engine's building blocks, the backend for a class of devices and the [device profile](device-profile.md) are
described elsewhere; a new model changes its card and, only where it brings a new kind of layer, the building
blocks.

- Schema: [leaderboard/schema/model-card-0.1.schema.json](../../leaderboard/schema/model-card-0.1.schema.json)
  (JSON Schema 2020-12, unknown fields are rejected).
- Validator: `python3 leaderboard/tools/validate_formats.py <file>` (Python standard library only).
- Cards live in [leaderboard/models/](../../leaderboard/models/) as `<name>.json`, where `<name>` is the `model.name`
  of result files. The leaderboard page reads them for the bandwidth bound (see
  [methodology](../methodology.md#the-three-numbers-next-to-the-long-generation-rate)).
- Example: [leaderboard/models/mistral5-nano.json](../../leaderboard/models/mistral5-nano.json).

A card holds **facts from the published files and from the publisher's description only**. What the engine
measures about a model (the deviation of a recipe) has a place in the card, but stays empty until it is measured.

## Fields

| Field | Mandatory | Content |
|---|---|---|
| `format`, `format_version` | yes | `moe-model-card`, `0.1` |
| `name` | yes | Identifier, equal to `model.name` in result files, for example `mistral5-nano` |
| `display_name` | yes | Name for people |
| `license` | yes | `id` (SPDX identifier, or `other`), `name`, optionally `file` (one of the listed files) |
| `source` | yes | `hub` (`huggingface`), `repo` (`owner/name`), `revision` (full commit hash), optionally `published_utc` |
| `files` | yes | Every published file: `name` (no directory), `role` (`weights`, `weights-index`, `config`, `tokenizer`, `chat-template`, `license`, `readme`, `other`), `bytes` and `sha256`. Size and checksum may be `null` while they are not recorded; the page computes a bound only if every weight file has its checksum. |
| `parameters` | no | `total`, optionally `active_per_token`, and the `basis`: `publisher` or `file-headers` |
| `architecture` | yes | `family`; optionally `layer_pattern`, the publisher's own string for the order of the blocks, copied unchanged; `sizes` that hold for the whole model; `blocks`: the model from input to output as a sequence of **building blocks**, each with its `block` name, a `count` for consecutive identical blocks and its `sizes` (name and integer value) |
| `formats_as_published` | yes | Per tensor `role`: the number `format` in the published files (for example `bf16`, `f32`, `mxfp4`, `bf16-on-fp8-grid` for 16-bit values that lie on an 8-bit grid with block scales) and the `block` size of the scales if any |
| `bytes_per_token` | no | `value`: bytes of weights read to generate one token in one conversation without drafting, with the files as published; `basis`: `file-headers`; `covers`: what is counted |
| `language` | yes | `tokenizer` (`kind`, `file`, `vocab_size`), `chat_template` (`source`: `tokenizer-file`, `template-file` or `engine`, and the `file` unless the engine builds the prompt format), optionally `reasoning_levels`, `default_reasoning`, `recommended_sampling` and the `languages` the publisher names |
| `capabilities` | yes | `draft_head` (`present`, `depth`), `vision`, `tool_calls`, optionally `external_tables` (tables outside the weight files) and `max_context` |
| `recipes` | yes | The precision recipes of the engine for this model: `name`, `tier` (`exact` or `fast`), `description`, `bytes_per_token` (or `null`) and `deviation`: `null` until measured, then `reference_id`, `measured_utc` and the deviation on the reading and the generating path in the fields of the result format (`positions`, `kld_mean`, `top1_agreement_pct`, optionally `kld_p99`, `ppl_ratio`). The deviation sits next to the recipe and does not change it. |
| `notes` | no | Short plain text |

## Building block names

Names are lower case and describe a kind of layer, not a model: the same name in two cards means the engine computes
both with the same building block. In use so far: `embedding`, `gdp-mixer` (recurrent mixer), `sparse-attention`
(attention with an indexer that picks the positions), `dense-ffn`, `moe-ffn` (mixture of experts with router and
shared experts), `output-head`, `mtp-head` (draft head for multi-token prediction). A new kind of layer gets a new
name together with its building block in the engine.

## Rules the validator checks beyond the schema

- File names and checksums are unique; at least one file has the role `weights`.
- The license file, the tokenizer file and a template file are among the listed files; a prompt format built into
  the engine has no file.
- The default reasoning level is one of the listed levels; active parameters do not exceed the total.
- Consecutive identical blocks are merged into one entry with a count; size names are unique per block.
- `bytes_per_token` does not exceed the size of all weight files together.
- Recipe names are unique; a recipe of tier `exact` does not show a large deviation.
- No string looks like private data (the same patterns as for result files), and a card under `leaderboard/models/`
  is named after its model.
