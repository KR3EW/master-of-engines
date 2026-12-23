# Golden values

Reference results that implementations are tested against. All files are raw
little-endian arrays in C order: `.f32` (IEEE binary32) or `.i32` (signed
32-bit). Each directory has an `index.json` with name, file, dtype, shape and
SHA-256 of every array, the token sequences, and a short report of the run
that produced them.

## `mistral5-nano/`

Golden values for the forward pass of Mistral 5 Nano, computed with a reference
implementation on the public test checkpoint and confirmed by an independent
recomputation.

| Directory | Checkpoint | SHA-256 of `consolidated.safetensors` |
|---|---|---|
| `tiny/` | `tiny-random/nemochonk-nano-95b-a7b-preview` as published | `1ff2454824fc342a23ba96cebb31fcfa5f2c391b79bddb1891fbb212e0a0b7f8` |
| `tiny-x32/` | the same file with rescaled weights (rule: `crates/moe-ref/tests/common/mod.rs`) | `45418834fe3608d5a3240c643edbaf9b1ab1c75de273e5b1a43a9ff64af81f5a` |

Use both. The published checkpoint has near-zero norm gains; its activations
are tiny and several mistakes (a wrong activation clamp, a wrong norm
grouping, a wrong attention scale) are invisible on it. `tiny-x32` makes them
visible but hides others that only show at tiny magnitudes (the role of the
norm epsilons and of the router weight renormalisation).

### Names

`<weight mode>.<sequence>.<quantity>[.<pattern position>]`

* Weight mode `fp8`: linear weights with a `qscale_weight` sidecar rounded to
  their FP8-E4M3 grid (normative). `bf16`: stored BF16 values used directly
  (logits only, sequences `s8` and `s64`).
* Sequences: `s3`, `s8`, `s64`, `s2304`; token IDs in `<sequence>.tokens.i32`.
* Pattern position: index of the sublayer in `hybrid_layer_pattern`
  (`M-M*EMEM-` for the tiny checkpoints: 0 GDP, 1 dense, 2 GDP, 3 attention,
  4 MoE, 5 GDP, 6 MoE, 7 GDP, 8 dense).

### Quantities

Every sequence, both weight modes where present:

| Quantity | Shape | Meaning |
|---|---|---|
| `hidden` | [T, d] | final normed hidden state `h`; logits are `output.weight · h` |
| `logsumexp` | (T) | log of the sum of exp(logits) over the whole vocabulary |
| `logits_cols` | [rows, 512] | logits at the vocabulary IDs listed in `vocab_cols.i32` |
| `top16_ids`, `top16_logits` | [rows, 16] | the 16 largest logits and their token IDs |
| `logits_positions` | (rows) | only for `s2304`: the positions of the rows above (first 16, 2024..2087, last 48); other sequences have one row per position |

`s64`, mode `fp8` (everything inside the model, T = 64):

| Quantity | Shape | Meaning |
|---|---|---|
| `embedding` | [T, d] | embedding rows = initial value of every stream |
| `read.p` | [T, d] | normed stream read that feeds sublayer `p` |
| `shortcut_read.p` | [T, d] | MoE sublayers: normed shortcut read (router and routed-expert input) |
| `update.p` | [T, d] | output of sublayer `p` before it is written |
| `streams.p` | [T, S, d] | residual streams after the write of sublayer `p` |
| `router_keys.p` | [T, E] | `sigmoid(gate · z) + router_biases` (also for `s3`, `s8`) |
| `router_topk.p` | [T, k_e] | chosen experts, descending key, ties to the lower index (also for `s3`, `s8`) |
| `routed_latent_normed.p` | [T, L] | routed sum after its RMSNorm, before the up-projection |
| `gdp_state.p` | [H, Dv, Dk] | GDP matrix state after the last token |
| `gdp_conv.p` | [K-1, C] | last K-1 raw `[q0 | k0 | v0]` rows, oldest first (also for `s3`) |
| `at40.gdp_state.p`, `at40.gdp_conv.p` | as above | the same after the first 40 tokens (continuation test) |
| `kv_k.p`, `kv_v.p`, `indexer_k.p` | [T, Da], [T, Da], [T, Di] | attention rows of all tokens |

`s2304`, mode `fp8` (indexer selection; query positions 2048..2303):

| Quantity | Shape | Meaning |
|---|---|---|
| `indexer_excluded_counts.p` | (256) | number of context positions not selected, per query position |
| `indexer_excluded.p` | (32896) | the excluded positions, ascending, concatenated over query positions |
| `indexer_boundary_gap.p` | (256) | `(score of rank k − score of rank k+1) / rms(scores)`; 0 means an exact tie decided by the tie rule, a tiny positive value means the selection depends on rounding |
| `indexer_scores_last.p` | (2304) | indexer scores of the last query position |

MTP block, mode `fp8`, sequences `s3`, `s8`, `s64` (marked `"derived": true`:
they come from a harness around the reference implementation's modules):

| Quantity | Shape | Meaning |
|---|---|---|
| `mtp.context_hidden` | [T-1, d] | MTP output for the pairs `(embedding[x[i+1]], h[i])` |
| `mtp.draft_tokens` | (4) | greedy token after the last position, then the three greedy draft tokens |
| `mtp.draft_hidden` | [3, d] | MTP output of the three draft steps |
| `mtp.x0`, `mtp.after_attention`, `mtp.ffn_out`, `mtp.router_keys`, `mtp.router_topk` | | `s64` only: inside the MTP block for the context pairs |

### Continuation

`index.json` lists split points per sequence (`continuation_splits`). Feeding
the tokens in those parts with the state carried over must reproduce the same
golden values as one pass.

### Pictures (`vision/`)

Values of the image branch on both checkpoints. The input is always the picture
of `moe_image::testing::picture`, computed in whole numbers; sizes in the names
are those of the picture before it is resized.

| Name | Shape | Meaning |
|---|---|---|
| `grid` | [n, 4] | width and height of a picture, image tokens per row, rows |
| `pixels.<size>.row`, `.col` | [3, width], [3, height] | middle row and column after resizing and normalisation, from the vendor's preprocessing library |
| `pixels.<size>.mean` | (3) | mean per channel |
| `prompts.json` | | conversations with the pictures `A` (56 x 28) and `B` (30 x 57) and their tokens, from the same library |
| `<checkpoint>.84x56.<stage>` | [patches or tokens, width] | every stage of the encoder for a small picture; `out` are the input vectors of the text model |
| `<checkpoint>.<size>.out` | [rows, d] | vectors of the image tokens listed in `<checkpoint>.<size>.rows` |
| `<checkpoint>.two.out` | [tokens, d] | the pictures 84 x 56 and 30 x 57, each computed alone |
| `<checkpoint>.prompt.*` | | a prompt with these two pictures: tokens, final hidden states, output of the MTP block |

### Checking an implementation

`crates/moe-ref/tests/golden.rs` shows how every quantity is compared and with
which tolerance.

The complete logits of the short sequences (1 MiB per position) are not
stored here.
