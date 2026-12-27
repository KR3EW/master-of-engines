# MoE - Master of Engines

An inference engine built for one thing: running Mixture-of-Experts language models as fast as the hardware allows.

> **Status: 0.2.5, an early version. Nothing new in it has ever run on a device, and its speed is not measured.** The last
> version with measured speed is [0.2.0](https://github.com/KR3EW/master-of-engines/releases/tag/v0.2.0); every speed value
> of MoE on this page is of 0.2.0 or older, except the [forecast](#what-we-expect-of-025) for 0.2.5. MoE runs one model (Mistral 5 Nano) on one class of machine (AMD Radeon 8060S,
> Strix Halo, 128 GB) for one to eight users at the same time. What it can and cannot do is listed in the [changelog](CHANGELOG.md).

## How it compares

Seven engines on the same machine with the same model and prompts, each with its own packing of the weights, on December
23, 2026. Tokens per second, higher is better, unless the row says otherwise. **Bold** is the best ranked value of a row.
**0.2.2 to 0.2.5 are not in this table: their speed is not measured.**

| | MoE 0.2.0 † | MoE 0.1.2 | Crucible | faf | Loom | Gufo | libosmos | Super Roc \* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Writing, one user | – | 77.6 | **79.7** | 76.9 ‡ | 76.3 | 68.6 | 53.8 | 78.0 |
| Writing a short answer | – | **91.0** | 83.1 | 108.8 ‡ | 80.7 | 73.4 | 59.5 | 83.8 |
| Writing a long answer | **≈ 82 (+8 %)** | 75.9 | 80.9 | 73.4 ‡ | 74.8 | 68.8 | 56.2 | 78.8 |
| Copying a text | – | 111.0 | 96.5 | 98.6 | **114.9** | 101.6 | 68.4 | 86.6 |
| Editing a file | ≈ 140 (+10 %) | 126.7 | 107.0 | 128.7 | **159.8** | 141.9 | 76.5 | 95.6 |
| Reading 8k tokens | ≈ 1,710 (+17 %) | 1,454 | 1,871 | 1,630 | **2,388** | 1,733 | 1,763 | 1,843 |
| 4 users, together | – | 119.0 | 152.8 | 128.9 ‡ | **163.6** | 108.4 | 105.9 | 80.2 |
| 8 users, together | – | 122.1 | **178.2** | 147.2 ‡ | – | 135.6 | 125.3 | 78.1 |
| First word of a chat, ms (lower is better) | – | 991 | 903 | 1,000 | **568** | 729 | 908 | 792 |
| Deviation from the original weights, mean KL (lower is better) | – | 0.0156 | **0.0138** | 0.0183 | – | – | – | – |

- **0.2.0 is faster than 0.1.2 in every task we measured with one user:** 8 % on a long answer, 10 % on an edited file,
  17 % on long prompts. On the long answer that puts it level with the best.
- **† The values of 0.2.0 are calculated, not measured here.** It did not run in this comparison. We measured its gain
  over 0.1.2 on the same day and machine, both on the same texts, and applied it to the value of 0.1.2 in this table.
  A new measurement has to confirm them. The measured values are [below](#measurements). The release build of
  0.2.0 itself has not run on the device yet.
- **The others have moved on too.** Crucible was measured in version 0.52.0. Its author reports 13 to 27 % faster writing
  since 0.53.0; we have not measured that.
- **Where 0.1.2 stands:** level with the leaders when one or two users write and when it copies, clearly behind when
  reading prompts, editing files and serving four or more users. Of 21 tasks it was behind nobody in 8, clearly behind
  at least one engine in 13, and never alone in front.
- \* Super Roc skips part of the model's work by default and is not ranked. ‡ Our short length limits made faf insert a
  fixed sentence, so these values are not ranked. "–": not measured or not measurable. The KL values of Crucible, MoE and
  faf have overlapping 95 % ranges.

All speed rows, accuracy, versions, settings and how to repeat it: **[the full comparison](docs/comparison.md)**.

### What we expect of 0.2.5

**Calculated, not measured.** One AMD Radeon 8060S with 128 GB. In brackets: the range we think possible.

| Tokens per second | Out of the box | Best switches, same tokens | Plus switches that can change single tokens |
|---|---:|---:|---:|
| Writing a long answer, one user (mostly reasoning) | 82 | 82 | no value |
| Writing free English prose, one user | 66 to 69 | 66 to 69 | no value |
| Writing free German prose, one user | 60 to 65 | 60 to 65 | no value |
| Editing a file, one user | 141 | 148 (144 to 151) | **193 (188 to 198)** |
| Reading 8k tokens, one user | 1,710 | 1,750 to 1,800 | 1,970 (1,760 to 2,260) |
| 2 users, together | no value | 114 (107 to 116) | no value |
| 4 users, together | 121 | 144 (136 to 145) | 147 (144 to 155) |
| 8 users, together | 127 | **170 (150 to 176)** | 179 (164 to 191) |
| Writing in a conversation of 250,000 tokens | 59 | 64 | not calculated |
| Writing in a conversation of 533,000 tokens | 47 | 51 to 55 | not calculated |

- **How we got there:** from times measured on the device with 0.1.x and 0.2.0, and from counting what the new parts
  save. The tasks are those of the [comparison](docs/comparison.md). Unless a row says otherwise, English text.
- **These are the values of 0.2.4, with one new row.** The two switches that are new in 0.2.5 are not in it: we do not
  know what they bring.
- **New: two users.** For 0.2.4 we gave no value because our calculation did not fit what we had measured. It used
  texts that were harder to predict than those of the comparison. With texts as easy to predict as those, it gives 109
  for 0.1.2 where we measured 111, while both were writing. Like the rows below it, this row counts from the first
  word of the first user, when the second one may still be waiting for its own; counted like that, 0.1.2 reached 106.7
  (measured). In German it is about 100.
- **"Out of the box" is about the speed of 0.2.0.** The gains need switches that are off by default. `moe tune`
  measures them on your machine and keeps only what helps; those of the last column need `--allow-rounding`, the last
  two rows `--long`.
- **Four and eight users gain mostly because all of them begin to write sooner,** not because each one writes faster.
- **It can turn out lower.** Before, some parts that looked good in a calculation brought nothing on the device. We
  will replace this table with measured values, whatever they are.

## Why MoE

**Mixture-of-Experts models at full speed on a machine you own, loaded from the files the vendor
published, with numbers you can check yourself.**

- **Built only for Mixture-of-Experts.** Such a model is large, but each token uses only a small part of it. Kernels,
  memory layout and scheduling are designed around that one fact. There is no code path for dense models that would
  force a compromise.
- **Accuracy stands next to speed.** We measure how far the fast mode is from our own exact mode, which computes with
  the published weights, and publish what we find, the worse values too. The exact mode itself, run on the CPU,
  matches the model code the vendor published, computed in FP32: all 40 blocks with the original weights, on three
  short texts with 128 positions, mean KL below 1e-9. Longer texts, drafting and the vendor's own server are not
  checked that way. Mean `KL(exact ‖ fast)` in nats: 0.013 to 0.020 for reading English, 0.016 for reading German,
  0.028 for generating English. Answers in the chat format, the most common use, are not measured yet. These are our
  own measurements with small samples, not confirmed by others yet. No expert the model selects is left out and no
  layer is skipped, for drafted tokens either.
  What the fast mode does approximate is named: every weight matrix except the routed experts and the token embedding
  in 4 to 8 bits, FP16 products when reading, and another order of sums in the experts when generating. The faster
  kernels added since 0.1.0 change no output bit, unless you turn on a switch that says so.
  [All values, method and limits](docs/accuracy.md#measured-the-fast-mode).
- **No repacked download.** You load the files the model vendor published. Nobody has to wait for a converted version,
  trust one, or host one. The conversion happens on your machine: while loading, the fast profile turns every weight
  matrix except the routed experts and the token embedding into 4 to 8 bits in memory. Those two keep their published
  format.
- **Drafting never decides.** The engine guesses tokens ahead to be faster, but the model itself verifies every single
  one before you see it. A wrong guess costs a little time, not a wrong word.
- **Numbers you can repeat.** The figures below come from the benchmark tool and the rules in this repository. Each
  table says which program it was measured with; the programs attached to 0.2.0 and later have not run on the device
  yet. We publish medians, not best runs, and we name what is not measured yet. On the
  [leaderboard](leaderboard/README.md) a result counts as confirmed only after two other people have reproduced it. The
  GPU kernels can be repeated too: every kernel source comes from the generator in this repository, CI checks the
  sources (not yet the translated bytes), and [one command](docs/device-profile.md#building-the-modules-yourself) builds
  all modules from source code and compares them with the list, byte by byte.
- **Careful with your machine.** The memory plan is checked before any weights are uploaded. With the device profile
  every kernel is checked by SHA-256 before the GPU is opened. Work is cut into submissions planned far below 0.3
  seconds, and one that takes longer stops the engine. If something does not fit, the engine says so and stops instead
  of trying its luck.
- **Follow-up questions are cheap.** The server keeps the state of a conversation, so the next turn reads only what is
  new. The device profile keeps finished conversations until their place is needed.
- **Made for very long conversations too,** for example of several agents. With `--grow-context` a conversation takes memory
  only as it gets longer, and with `--disk-dir` those that do not fit go to disk and come back. Computed, not measured: two
  conversations of 500,000 tokens fit into 128 GB with 16 GB left for everything else, and one comes back from a hard disk
  in about 40 seconds instead of about 8 minutes of reading. New, off by default, and never run on a device:
  [an example](docs/server.md#example-agents-with-long-conversations).
- **Open and written from scratch.** Apache-2.0, no code taken from other engines.

What we do not claim: that MoE is the fastest engine today. It is not: see the [comparison](docs/comparison.md). That is
the goal, and the leaderboard is where it has to be shown, under the same rules for everyone.

**Known limits of this version.** Reading long prompts and serving many users are not its strengths: prompts of 8k and
18k tokens are read at about 1,680 tokens per second with one user, and in 0.1.2 eight users together got hardly more
than four (122.1 against 119.0 tokens per second while writing); 0.2.0 is not measured with several users. The first
start is long: with the model files not in memory the server of 0.1.2 was ready after 3.1 and 5.0 minutes in the two
starts we measured. With the device profile it reads text only, no images.

**Linux 7.3 to 7.3.10 and the release candidates of 7.4 can hang the GPU of this chip**
([ROCm/amdgpu#251](https://github.com/ROCm/amdgpu/issues/251)). Use 7.3.11 or later, or 7.4; `moe doctor` says what is known about yours.
We know of no such report with MoE, but cannot rule it out.

## Install and run

> **Which version?** `v0.2.5` has the repairs and the new options, but nothing new in it has run on a device. **If you only
> want what was measured on the device, take [v0.2.0](https://github.com/KR3EW/master-of-engines/releases/tag/v0.2.0).** Its speed was
> measured with the build before its last changes. The last version whose attached program itself was measured is
> [v0.1.2](https://github.com/KR3EW/master-of-engines/releases/tag/v0.1.2). Follow the README of the version you take.

You need Linux on x86-64 with glibc 2.34 or newer, an AMD Radeon 8060S with the Vulkan driver RADV of Mesa 26.3.2,
about 75 GB of memory the GPU can use, and the published checkpoint
[mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (63 GB).

Download all attachments of the release [`v0.2.5`](https://github.com/KR3EW/master-of-engines/releases/tag/v0.2.5) into one
directory, then follow the lines below. The kernel cache of an earlier version does not fit. If you have one already, read first
what the [changelog](CHANGELOG.md) says about updating.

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

At the default context of 24576 tokens the profile needs at least 71.4 GB of GPU memory, at 65536 tokens 74.4 GB. It takes
more where the machine has it, up to 85 GB, to keep finished conversations; `--hold 1` keeps it small. A start leaves
16 GB of system memory for everything else on the machine. While the server is idle for the first
time it makes a file with which it writes faster from the next start on; `--head-screen off` does without. Details: [device profile](docs/device-profile.md),
[server](docs/server.md). `moe tune` finds out which further switches help on your machine:
[tuning](docs/tuning.md).

## Measurements

The device for all speed values: Ryzen AI Max+ 395, Radeon 8060S, 128 GB, about 90 W, RADV (Mesa 26.3.2).

**0.2.2 to 0.2.5 are not measured.** All values below are of 0.2.0 and 0.1.2.

### 0.2.0: old and new defaults

One program with the defaults of 0.1.2 and with those of 0.2.0, on December 23, 2026, one user, one start after the
other in the order old, new, new, old. The two values of a cell are the two starts.

| One user, tokens per second | Old defaults | New defaults | Change |
|---|---:|---:|---:|
| Writing prose (2 tasks) | 79.2 and 79.3 | 84.7 and 85.6 | +7 to 8 % |
| Changing given text (8 tasks) | 113.7 and 113.6 | 130.3 and 124.6 | +10 to 14 % |
| Reading prompts of 8k and 18k tokens (4 prompts) | 1,390 and 1,474 | 1,683 and 1,671 | +13 to 21 % |

All 24 answers of every start had the same tokens. English and German tasks, greedy, about 90 W.
These are texts of their own, so the values cannot be set against the comparison above.

- **The program attached to 0.2.0 has not run on the device yet.** The measured one is the build before the last
  changes; the [changelog](CHANGELOG.md) lists them. We have no machine for tests at the moment.
- **The new defaults are not measured with several users.**

Every task of 0.1.2 with its spread, for one to eight users: [measurements of 0.1.2](docs/measurements-0.1.2.md).

### Accuracy

`--accuracy fast` and `close` and `--prompt-weights original`, new in 0.2.2 and off by default, come closer to the original
weights. That is [computed on the processor](docs/accuracy.md#computed-fast-and-close), not confirmed on a device. The values
here are those of the default.

Deviation of the fast mode from our own exact mode, mean `KL(exact ‖ fast)` in nats with 95 % intervals, all from our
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
  deviation of the fast mode from the exact mode belongs next to every speed figure. What is measured so far, and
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
