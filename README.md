# MoE - Master of Engines

An inference engine built for one thing: running Mixture-of-Experts language models as fast as the hardware allows.

> **Status: 0.1.2, an early version.** It runs one model (Mistral 5 Nano) on one class of machine (AMD Radeon 8060S,
> Strix Halo, 128 GB) for one to eight users at the same time. What it can and cannot do is listed in the [changelog](CHANGELOG.md).

## Why MoE

**Mixture-of-Experts models at full speed on a machine you own, straight from the original checkpoint, with numbers you
can check yourself.**

- **Built only for Mixture-of-Experts.** Such a model is large, but each token uses only a small part of it. Kernels,
  memory layout and scheduling are designed around that one fact. There is no code path for dense models that would
  force a compromise.
- **Accuracy stands next to speed.** We measure how far the fast mode is from the original model and publish what we
  find, the worse values too. Mean `KL(exact ‖ fast)` in nats: 0.013 to 0.020 for reading English, 0.016 for reading
  German, 0.028 for generating English. Answers in the chat format, the most common use, are not measured yet. These
  are our own measurements with small samples, not confirmed by others yet. No expert the model selects is left out and
  no layer is skipped, for drafted tokens either.
  What the fast mode does approximate is named: part of the weights in 4 to 8 bits, FP16 products when reading, and
  another order of sums in the experts when generating. The faster kernels added since 0.1.0 change no output bit.
  [All values, method and limits](docs/accuracy.md#measured-the-fast-mode).
- **No repacked download.** You load the files the model vendor published. Nobody has to wait for a converted version,
  trust one, or host one. Weights are prepared in memory while they load.
- **Drafting never decides.** The engine guesses tokens ahead to be faster, but the model itself verifies every single
  one before you see it. A wrong guess costs a little time, not a wrong word.
- **Numbers you can repeat.** The figures below come from exactly the files attached to the release, with the benchmark
  tool and the rules in this repository. We publish medians, not best runs, and we name what is not measured yet. On the
  [leaderboard](leaderboard/README.md) a result counts as confirmed only after two other people have reproduced it.
  The GPU kernels can be repeated too: every kernel source comes from the generator in this repository, CI checks the
  sources (not yet the translated bytes), and [one command](docs/device-profile.md#building-the-modules-yourself) builds
  all modules from source code and compares them with the list, byte by byte.
- **Careful with your machine.** The memory plan is checked before any weights are uploaded. With the device profile
  every kernel is checked by SHA-256 before the GPU is opened. Work is cut into submissions planned far below 0.3
  seconds, and one that takes longer stops the engine. If something does not fit, the engine says so and stops instead
  of trying its luck.
- **Follow-up questions are cheap.** The server keeps the state of a conversation, so the next turn reads only what is
  new. The device profile keeps finished conversations until their place is needed.
- **Open and written from scratch.** Apache-2.0, no code taken from other engines.

What we do not claim: that MoE is the fastest engine today. That is the goal, and the leaderboard is where it has to be
shown, under the same rules for everyone.

## Install and run

You need Linux on x86-64 with glibc 2.34 or newer, an AMD Radeon 8060S with the Vulkan driver RADV of Mesa 26.3.2,
about 75 GB of memory the GPU can use, and the published checkpoint
[mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (63 GB).

Download the attachments of the [release](https://github.com/KR3EW/master-of-engines/releases) `v0.1.2` into one
directory (the kernel cache of an earlier version does not fit), then:

```sh
sha256sum --check SHA256SUMS
chmod +x moe moe-bench
tar -xf moe-kernel-cache-radeon-8060s-*.tar.xz
CACHE="$PWD/moe-kernel-cache-radeon-8060s/kernel-cache"
MODEL=/path/to/checkpoint

./moe serve --model "$MODEL" --device-profile radeon-8060s --plan-only              # memory plan, nothing is loaded
./moe serve --model "$MODEL" --device-profile radeon-8060s --kernel-cache "$CACHE" --port 8080
```

Loading takes minutes. The server then answers OpenAI-compatible requests on `127.0.0.1`:

```sh
curl -sN http://127.0.0.1:8080/v1/chat/completions \
  -d '{"messages":[{"role":"user","content":"Hello"}],"stream":true}'
```

At the default context of 24576 tokens the profile needs at least 70.5 GB of GPU memory, at 65536 tokens 73.5 GB. It takes
more where the machine has it, up to 85 GB, to keep finished conversations; `--hold 1` keeps it small. A start leaves
16 GB of system memory for everything else on the machine. Details: [device profile](docs/device-profile.md),
[server](docs/server.md).

## Measurements

> **Placeholder:** the tables of speed below still show 0.1.1. The values of 0.1.2 follow after its measurement.

Measured over HTTP with `moe-bench` under the [methodology](docs/methodology.md), one user, with exactly the files
attached to the release.

| | Value |
|---|---|
| Device | Ryzen AI Max+ 395, Radeon 8060S, 128 GB, RADV (Mesa 26.3.2) |
| Power limit | about 90 W; 90 W package power while generating, 87 W while reading (medians; highest reading 90 W, driver sensor) |
| GPU clock | 2,539 MHz while generating, 2,391 MHz while reading (medians) |
| Program version | 0.1.1, commit `147a298db029` |

| Generation, tokens per second | English | German (additional series) |
|---|---:|---:|
| `decode-short` | 73.3 | 74.6 |
| `decode-long` | 69.4 | 69.1 |
| `agent-prose` | 63.5 | 61.8 |
| `agent-code` | 68.2 | 67.8 |
| `agent-extract` | 68.6 | 68.8 |
| **Mean** | **68.6** | **68.4** |

| Reading a prompt, tokens per second | `prefill-2k` | `prefill-8k` | `prefill-18k` |
|---|---:|---:|---:|
| English | 1,347 | 1,418 | 1,403 |

Medians of 5 runs (`decode-short`, `decode-long`, `prefill-8k`) or 3 runs (the others), after one warm-up run each.
Between the slowest and the fastest run of a task lay at most 13.0 % of its median. The release was tagged after the measurement: `moe` and the
kernel cache are the measured bytes, `moe-bench` differs only in the commit it names. Reading speed varies more than
that from start to start, with the memory clock the system chooses: see the [device profile](docs/device-profile.md).

Deviation of the fast mode from the reference model, mean `KL(exact ‖ fast)` in nats with 95 % intervals, all from our
own measurements:

| | Texts | Positions | Mean | Same most likely token |
|---|---:|---:|---:|---:|
| Reading, English, our corpus | 27 | 2,160 | 0.020 (0.013 to 0.028) | 93.2 % |
| **Generating, English, our corpus** | 27 | 1,728 | **0.028** (0.013 to 0.051) | 93.4 % |
| Reading, English, longer prompts | 10 | 320 | 0.013 (0.010 to 0.016) | 92.5 % |
| Reading, German, longer prompts | 10 | 320 | 0.016 (0.008 to 0.023) | 94.4 % |

The first two rows were computed on the CPU with the same weights, the last two with the prompt kernels of the profile.
Generating with the kernels of the profile, and generating German, are not measured. No reference is published yet, so
result files still say `not-measured`. Method and limits: [accuracy](docs/accuracy.md#measured-the-fast-mode).

## Goals

- **Speed first.** Every design decision is judged by tokens per second on real hardware.
- **Accuracy next to speed.** The device profile runs the fast mode; without a profile the weights are exact. The
  deviation of the fast mode from the reference model belongs next to every speed figure. What is measured so far, and
  what is not, is stated under Measurements.
- **Start narrow, stay open.** First target: AMD Strix / Strix Halo / Gorgon class machines with unified memory.
  First model: Mistral 5 Nano. The backend and model interfaces are kept open for more hardware and models.

## Status

What exists, as source code in `crates/`:

| Part | Crates | Tested how |
|---|---|---|
| Checkpoint readers, number formats, tokenizer and prompt format | `moe-format`, `moe-tokenizer` | unit tests; tokenizer against golden cases; checkpoint readers against the headers of the published Mistral 5 Nano files (a CI job that is not blocking) |
| Scalar reference forward pass, sampler, drafting with exact acceptance | `moe-core`, `moe-ref`, `moe-sample`, `moe-draft` | golden values of a tiny public test model with random weights and of a variant derived from it |
| Precision recipes and the local pack cache | `moe-pack` | unit tests and the tiny test models |
| Vulkan backend: generated kernels, the whole forward pass on the GPU, and the scalar twins of every kernel | `moe-vk`, `moe-twin` | bit-equal to the twins on macOS (MoltenVK) and on an AMD Radeon 8060S (RADV); matching the golden values of the tiny test models on macOS; with the published Mistral 5 Nano weights on the Radeon, in exact arithmetic, the discrete decisions (expert routing, chosen tokens) equal the scalar reference except where two candidates are tied within rounding; in CI the kernel and backend tests also run on software Vulkan (lavapipe) with the tiny test models |
| Engine, OpenAI-compatible server, command line (`moe generate`, `moe serve`) | `moe-engine`, `moe-server`, `moe-cli` | unit and HTTP tests with toy engines and the tiny test models |
| Accuracy measurement | `moe-eval` | against the scalar reference on the tiny test models |
| Benchmark tool | `moe-bench` | against its built-in toy server |

The [leaderboard](leaderboard/README.md) has no results yet. Its ranking uses English tasks, with German as an
additional series and the accuracy next to the speed.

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
