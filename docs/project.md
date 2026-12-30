# About the project

Why MoE exists, what it promises, what is tested and how, and what it does not do well.

## Why MoE

**Mixture-of-Experts models at full speed on a machine you own, loaded from the files the vendor published, with numbers you
can check yourself.**

- **Built only for Mixture-of-Experts.** Such a model is large, but each token uses only a small part of it. Kernels, memory
  layout and scheduling are designed around that one fact. There is no code path for dense models that would force a
  compromise.
- **Accuracy stands next to speed.** We measure how far the fast mode is from our own exact mode, which computes with the
  published weights, and publish what we find, the worse values too: mean `KL(exact ‖ fast)` of 0.013 to 0.020 nats for reading
  English, 0.016 for reading German, 0.028 for generating English. That was measured with the weights of 0.1.0 to 0.2.0, now
  `--accuracy plain`; those of the default since 0.2.6, `fast`, are closer, but only by
  [computation](accuracy.md#computed-fast-near-and-close). Answers in the chat format, the most common use, are not measured yet. These are our own measurements with small samples, not confirmed by others.
  [All values, method and limits](accuracy.md#measured-the-fast-mode).
- **The exact mode is checked against the vendor.** Run on the CPU, it matches the model code the vendor published, computed in
  FP32: all 40 blocks with the original weights, on three short texts with 128 positions, mean KL below 1e-9. Longer texts,
  drafting and the vendor's own server are not checked that way.
- **What the fast mode approximates is named:** every weight matrix except the routed experts and the token embedding in 4 to 8
  bits, FP16 products when reading, and another order of sums in the experts when generating. No expert the model selects is left
  out and no layer is skipped, for drafted tokens either. The faster kernels added since 0.1.0 change no output bit, unless you
  turn on a switch that says so.
- **No repacked download.** You load the files the vendor published. Nobody has to wait for a converted version, trust one or host
  one. While loading, the fast profile turns every weight matrix except the routed experts and the token embedding into 4 to 8
  bits in memory. Those two keep their published format.
- **Drafting never decides.** The engine guesses tokens ahead to be faster, but the model itself verifies every single one before
  you see it. A wrong guess costs a little time and changes no word.
- **Numbers you can repeat.** They come from the benchmark tool and the rules in this repository. Each table says which program it was
  measured with. We publish medians, not best runs, and name what is not measured. On the [leaderboard](../leaderboard/README.md) a
  result counts as confirmed only after two other people have reproduced it.
- **Kernels you can repeat.** Every kernel source comes from the generator in this repository, CI checks the sources (not yet the
  translated bytes), and [one command](device-profile.md#building-the-modules-yourself) builds all modules from source code and
  compares them with the list, byte by byte.
- **Careful with your machine.** The memory plan is checked before any weights are uploaded. With the device profile every kernel is
  checked by SHA-256 before the GPU is opened. Work is cut into submissions planned far below 0.3 seconds, and one that takes longer
  stops the engine. If something does not fit, the engine says so and stops instead of trying its luck.
- **Follow-up questions are cheap.** The server keeps the state of a conversation, so the next turn reads only what is new.
- **Made for very long conversations too,** for example of several agents. With `--grow-context` a conversation takes memory only as it
  gets longer, and with `--disk-dir` those that do not fit go to disk and come back. Computed, not measured: two conversations of
  500,000 tokens fit into 128 GB with 16 GB left for everything else, and one comes back from a hard disk in about 40 seconds
  instead of about 8 minutes of reading. New, off by default, and never run on a device:
  [an example](server.md#example-agents-with-long-conversations).
- **Open and written from scratch.** Apache-2.0, no code taken from other engines.

What we do not claim: that MoE is the fastest engine today. It is not, see the [comparison](comparison.md). That is the goal, and
the leaderboard is where it has to be shown, under the same rules for everyone.

## Goals

- **Speed first.** Every design decision is judged by tokens per second on real hardware.
- **Accuracy next to speed.** The deviation of the fast mode from the exact mode belongs next to every speed figure.
- **Start narrow, stay open.** First target: AMD Strix, Strix Halo and Gorgon class machines with unified memory. First model: Mistral
  5 Nano. The interfaces of backend and model are kept open for more hardware and [more models](../ROADMAP.md#more-models).

## Known limits

- **Reading long prompts and serving many users are not its strengths.** Prompts of 8k and 18k tokens are read at about 1,680 tokens
  per second with one user (0.2.0). In 0.1.2 eight users together got hardly more than four: 122.1 against 119.0 tokens per
  second from the first word to the last. 0.2.0 is not measured with several users.
- **The first start is long.** With the model files not in memory the server of 0.1.2 was ready after 3.1 and 5.0 minutes in the two
  starts we measured.
- **Text only.** With the device profile it reads no images.
- **No newer version is measured.** Nothing new in 0.2.2 or later has run on a device. The programs attached to 0.2.0 and later
  have not run on the device either. For the current version: [what was checked, and what is open](verification-0.3.1.md).
- **Linux 7.3 to 7.3.10 and the release candidates of 7.4 can hang the GPU of this chip**
  ([ROCm/amdgpu#251](https://github.com/ROCm/amdgpu/issues/251)). We know of no such report with MoE, but cannot rule it out.

What each version could and could not do is in the [changelog](../CHANGELOG.md).

## What exists, and how it is tested

| Part | Crates | Tested how |
|---|---|---|
| Checkpoint readers, number formats, tokenizer and prompt format | `moe-format`, `moe-tokenizer` | unit tests; tokenizer against golden cases; checkpoint readers against the headers of the published Mistral 5 Nano files (a CI job that is not blocking) |
| Scalar reference forward pass, sampler, drafting with exact acceptance | `moe-core`, `moe-ref`, `moe-sample`, `moe-draft` | golden values of a tiny public test model with random weights and of a variant derived from it |
| Precision recipes and the local pack cache | `moe-pack` | unit tests and the tiny test models |
| Vulkan backend: generated kernels, the whole forward pass on the GPU, and the scalar twins of every kernel | `moe-vk`, `moe-twin` | bit-equal to the twins on macOS (MoltenVK) and on an AMD Radeon 8060S (RADV); matching the golden values of the tiny test models on macOS; with the published Mistral 5 Nano weights on the Radeon, in exact arithmetic, the discrete decisions (expert routing, chosen tokens) equal the scalar reference except where two candidates are tied within rounding; in CI the kernel and backend tests also run on software Vulkan (lavapipe) with the tiny test models |
| Engine, OpenAI-compatible server, command line (`moe generate`, `moe serve`) | `moe-engine`, `moe-server`, `moe-cli` | unit and HTTP tests with toy engines and the tiny test models |
| Accuracy measurement | `moe-eval` | against the scalar reference on the tiny test models |
| Benchmark tool | `moe-bench` | against its built-in toy server |

The tests on the Radeon were made before 0.2.2. The [leaderboard](../leaderboard/README.md) has no results yet.
How to run the tests: [CONTRIBUTING](../CONTRIBUTING.md#before-you-open-a-pull-request).

## Clean room

MoE is written from scratch. Other engines are a source of ideas, not of code. Contributions must not contain code copied from
other projects, regardless of their license. See [CONTRIBUTING](../CONTRIBUTING.md#clean-room).
