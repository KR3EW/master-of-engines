# Roadmap

This is the plan as of today. It will change as measurements come in; numbers decide.

## The idea in three sentences

Token generation on unified-memory machines is limited by memory bandwidth: tokens per second is bandwidth divided by
the bytes read per token. For current MoE models most of those bytes are *not* the experts but the dense trunk and the
output head. MoE therefore keeps experts lossless, packs the trunk locally into a cached fast tier, and gets the rest
from producing more than one token per pass.

## Principles

- **Load the public checkpoint.** No engine-specific repacks to download. Derived data (for example a packed trunk)
  is built locally on first start and cached next to the model.
- **Precision tiers with measured deviation.** `exact` uses the weights as shipped, is the yardstick and the default
  without a device profile. `fast` is what the profile uses. Its deviation from `exact` belongs next to every speed number.
- **A scalar reference backend is the ground truth.** Every other backend is tested against it.
- **Backend interface from day one.** First GPU target is the AMD Radeon 8060S class (Strix Halo); the interface must
  not leak anything backend-specific.

## Milestones to 0.1.0

| | Content | Done when | State |
|---|---|---|---|
| M1 | Foundations: checkpoint readers (safetensors, MXFP4 / FP8 / BF16), tokenizer and prompt format, model specification, CI, leaderboard schema | tests green; tokenizer matches the vendor library | done |
| M2 | Reference: scalar forward pass, single-conversation state, sampler | a tiny model of the same architecture matches golden logits | done |
| M3 | Device measurements: memory bandwidth, GPU kernel prototypes | numbers published, first GPU backend chosen | prototypes built, Vulkan chosen; no numbers published yet |
| M4 | GPU backend, tier `exact` | matches the reference within tolerance | built; bit-equal to the kernel twins on macOS (MoltenVK) and on an AMD Radeon 8060S (RADV); with the published weights on the Radeon every discrete decision equals the scalar reference; no speed numbers published |
| M5 | Tier `fast`: mixed-precision trunk with local cache and measured deviation, exact pre-sorted output head | deviation published, speed within the cost model | recipes, pack cache and the presorted head built; deviation on the real model not published yet |
| M6 | Drafting: multi-token prediction with exact multi-row verification and state rollback, keyed sampling, cost gate, prompt lookup | faster than the fastest engine we can measure on the same device, same script, same night, compared on English tasks | built and tested on the tiny test models; no numbers from the device published |
| M7 | OpenAI-compatible server, `moe-bench`, leaderboard page, release | **0.1.0** | server, `moe-bench` and the page built; released as 0.1.0 for one model and one device class |

First model: Mistral 5 Nano. First device class: AMD Strix Halo, 128 GB.

## Design rules that are fixed now

- A pass runs over *rows*; a row is (conversation, position, predecessor row). Chains, trees and several conversations
  are the same shape.
- Conversation state is one copyable unit; unconfirmed rows write to private areas and committing is a pointer swap.
- Every draft source (model head, lookup, grammar) offers proposals with a probability and a cost. One cost gate,
  fed by measured cost tables, decides how many rows a pass gets, across all conversations.
- Precision is chosen per tensor. The recipe and its measured deviation are part of the cache key.
- Sampling noise is a function of seed, position and token id. Output does not depend on drafting or batching.
- Few large kernels per block instead of many small ones.
- The engine counts what it does: bytes read, kernel launches, rows, acceptance per draft source.

## After 0.1.0

- **0.2** Further draft sources behind the same interface (block drafters), tree-shaped drafts, per-tensor bit
  allocation chosen automatically from measured sensitivity.
- **0.3** Several conversations per pass, prefix cache, conversation state on disk, fast prompt ingestion.
- **0.4** GGUF as a second source, tool calls with schema enforcement, vision.
- **0.5** Qwen4 family including its n-gram table.

## Leaderboard

Results are JSON files produced by `moe-bench`, submitted by pull request and shown on a page built from this
repository. A result counts as *confirmed* only after independent reproduction by other accounts on the same hardware
class. Accuracy is a mandatory field. Rankings use English tasks, so that numbers compare with those of other
engines; the same tasks in German are measured as an additional series. Next to each speed the page shows the
bandwidth bound of the device and the best known value. Details: [docs/methodology.md](docs/methodology.md) and
[leaderboard/README.md](leaderboard/README.md). The data formats behind it, model card and device profile, are in
[docs/formats/](docs/formats/).
