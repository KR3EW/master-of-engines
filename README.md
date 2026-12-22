# MoE - Master of Engines

An inference engine built for one thing: running Mixture-of-Experts language models as fast as the hardware allows.

> **Status: pre-alpha.** Work in progress. Version 0.1 has not been released yet, and there are **no published speed
> numbers** for this engine yet. Read the [status](#status) before you rely on anything here.

See the [Radeon 8060S guide](docs/device-profile.md) for running the HTTP server or a batch with the fast profile.

## Goals

- **Speed first.** Every design decision is judged by tokens per second on real hardware.
- **MoE only.** No dense models. The engine is shaped around expert routing and what that means for memory traffic.
- **Bring the public checkpoint.** MoE loads the weights the model vendor (or the community) already publishes.
  Nobody should have to host or download an engine-specific repack.
- **Honest numbers.** The fastest mode is the default, and its deviation from the reference model is always measured
  and reported next to the speed. A community-verified leaderboard lives in this repository.
- **Start narrow, stay open.** First target: AMD Strix / Strix Halo / Gorgon class machines with unified memory.
  First model: Mistral 5 Nano. The backend and model interfaces are kept open for more hardware and models.

## Status

What exists, as source code in `crates/`:

| Part | Crates | Tested how |
|---|---|---|
| Checkpoint readers, number formats, tokenizer and prompt format | `moe-format`, `moe-tokenizer` | unit tests; tokenizer against golden cases; checkpoint readers against the headers of the published Mistral 5 Nano files (a CI job that is not blocking) |
| Scalar reference forward pass, sampler, drafting with exact acceptance | `moe-core`, `moe-ref`, `moe-sample`, `moe-draft` | golden values of a tiny public test model with random weights and of a variant derived from it |
| Precision recipes and the local pack cache | `moe-pack` | unit tests and the tiny test models |
| Vulkan backend: generated kernels, the whole forward pass on the GPU, and the scalar twins of every kernel | `moe-vk`, `moe-twin` | bit-equal to the twins on macOS (MoltenVK) and on an AMD Radeon 8060S (RADV); matching the golden values of the tiny test models on macOS; with the published Mistral 5 Nano weights on the Radeon, every discrete decision (expert routing, chosen tokens) equals the scalar reference; in CI the kernel and backend tests also run on software Vulkan (lavapipe) with the tiny test models |
| Engine, OpenAI-compatible server, command line (`moe generate`, `moe serve`) | `moe-engine`, `moe-server`, `moe-cli` | unit and HTTP tests with toy engines and the tiny test models |
| Accuracy measurement | `moe-eval` | against the scalar reference on the tiny test models |
| Benchmark tool | `moe-bench` | against its built-in toy server |

What does not exist yet:

- **No speed number of this engine is published**, and the [leaderboard](leaderboard/README.md) has no results. The
  first numbers will appear there, measured with `moe-bench` under the [methodology](docs/methodology.md): English
  tasks for the ranking, German as an additional series, always with the accuracy next to the speed.
- No published deviation of the fast precision recipes on the real model; the numbers from the tiny test models say
  nothing about it.
- No release, no binaries.

Run the tests:

```sh
cargo test --workspace --locked                                       # Rust; tests that need a model skip and say so
bash .github/scripts/fetch-tiny-model.sh /path/to/tiny-model          # optional: the tiny public test model
MOE_TINY_MODEL_DIR=/path/to/tiny-model cargo test --workspace --locked
python3 -m unittest discover -s leaderboard/tools/tests -t leaderboard/tools   # leaderboard tools
```

The GPU tests of `moe-vk` need a Vulkan driver and `glslc`; see [crates/moe-vk/README.md](crates/moe-vk/README.md).
What the CI checks is listed in [CONTRIBUTING.md](CONTRIBUTING.md#before-you-open-a-pull-request).

## Clean-room policy

MoE is written from scratch. Other engines are a source of ideas, not of code. Contributions must not contain code
copied from other projects, regardless of their license. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Apache-2.0, see [LICENSE](LICENSE).
