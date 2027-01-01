# Roadmap

The plan as of December 30, 2026. It changes as measurements come in; numbers decide. There are no dates here, and nothing on this
page is a promise.

## Where we are

| | State |
|---|---|
| Loading the published checkpoint, tokenizer and prompt format | done |
| Scalar reference that every other backend is tested against | done |
| Vulkan backend for the Radeon 8060S, exact and fast mode | done; measured up to 0.2.0 |
| Drafting with the model's own draft head and from the context, every token verified | done |
| OpenAI-compatible server with tools, reasoning and streaming | done |
| Up to eight users at once, reuse of finished conversations | done; measured with several users in 0.1.2 only |
| Conversations that grow up to a million tokens, and go to disk and back | built, never run on a device |
| `moe tune`: finds out which switches help on your machine | built, never run on a device |
| Pictures | the engine reads them, the device profile not yet |
| Benchmark tool, rules and page of the leaderboard | done; no results submitted yet |
| Being the fastest engine on this device | **not reached**, see the [comparison](docs/comparison.md) |

## Next

1. **Measure.** Everything new in 0.2.2 and later has been tested, but not on a device. Until our own machine is replaced,
   [your measurements](docs/help-us-test.md) are the fastest way there. What does not help goes out again. For the two
   switches for prompts that came with 0.3.1, `compact_experts` and `direct_kv`, equal output comes first and time second.
   [What is open](docs/verification-0.3.2.md).
2. **Read prompts faster, and serve several users faster.** There we are clearly behind.
3. **More versions of the driver.** Today only Mesa 26.3.2 is accepted. Others follow once they have been checked on the device.

## More models

**We plan to support further Mixture-of-Experts models in the near future.** The engine is laid out for that: server, drafting,
sampling and benchmark are kept apart from the model.

The first candidate is the **Qwen4 family**. It has kinds of layers MoE does not have yet, among them a large table of n-grams, so it
is more than a new file name. It is a candidate; we may find that another model makes more sense first.

What a new model has to pass before we call it supported, the same as the first one:

- its published files load without conversion, and the prompt format matches the vendor's;
- a scalar reference matches the vendor's code, and the GPU kernels match the reference;
- the deviation of the fast mode is measured and published;
- its speed is measured on a device.

**Which model would you like to see?** Open an [idea](https://github.com/KR3EW/master-of-engines/issues/new?template=idea.yml) and say
what you would use it for. Models with openly published weights and a public description have the best chances.

## Later

In no particular order:

- answers that follow a JSON schema, for tools too;
- pictures with the device profile;
- further sources of drafts and tree-shaped drafts, behind the same interface;
- bits per matrix chosen automatically from measured sensitivity;
- GGUF as a second source of weights;
- other devices. The interface of the backend is kept free of anything that belongs to one device.

## The idea in three sentences

Token generation on unified-memory machines is limited by memory bandwidth: tokens per second is bandwidth divided by the bytes
read per token. For current MoE models most of those bytes are *not* the experts but the dense trunk and the output head. MoE
therefore keeps experts lossless, packs the trunk locally into a cached fast tier, and gets the rest from producing more than one
token per pass.

## Principles

- **Load the public checkpoint.** No engine-specific repacks to download. Derived data is built locally and cached.
- **Precision tiers with measured deviation.** `exact` uses the weights as shipped, is the yardstick and the default without a device
  profile. `fast` is what the profile uses. Its deviation from `exact` belongs next to every speed number.
- **A scalar reference backend is the ground truth.** Every other backend is tested against it.
- **One interface for all backends.** First GPU target is the AMD Radeon 8060S class (Strix Halo); the interface must not leak
  anything backend-specific.

## Design rules that are fixed

- A pass runs over *rows*; a row is (conversation, position, predecessor row). Chains, trees and several conversations are the same
  shape.
- Conversation state is one copyable unit; unconfirmed rows write to private areas and committing is a pointer swap.
- Every draft source (model head, lookup, grammar) offers proposals with a probability and a cost. One cost gate, fed by measured cost
  tables, decides how many rows a pass gets, across all conversations.
- Precision is chosen per tensor. The recipe and its measured deviation are part of the cache key.
- Sampling noise is a function of seed, position and token id. Output does not depend on drafting or batching.
- Few large kernels per block instead of many small ones.
- The engine counts what it does: bytes read, kernel launches, rows, acceptance per draft source.

## Leaderboard

Results are JSON files produced by `moe-bench`, submitted by pull request and shown on a page built from this repository. A result counts
as *confirmed* only after independent reproduction by other accounts on the same hardware class. Accuracy is a mandatory field.
Rankings use English tasks, so that numbers compare with those of other engines; the same tasks in German are measured as an
additional series. Next to each speed the page shows the bandwidth bound of the device and the best known value. Details:
[docs/methodology.md](docs/methodology.md) and [leaderboard/README.md](leaderboard/README.md). The data formats behind it, model card
and device profile, are in [docs/formats/](docs/formats/).
