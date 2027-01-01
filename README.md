<p align="center">
  <a href="https://kr3ew.github.io/master-of-engines/">
    <picture>
      <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/banner-dark-narrow.svg">
      <source media="(max-width: 600px)" srcset="docs/images/banner-light-narrow.svg">
      <source media="(prefers-color-scheme: dark)" srcset="docs/images/banner-dark.svg">
      <img src="docs/images/banner-light.svg" alt="MoE - Master of Engines. Large Mixture-of-Experts models on your own machine." width="100%">
    </picture>
  </a>
</p>

<p align="center">
  <a href="https://github.com/KR3EW/master-of-engines/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/KR3EW/master-of-engines?label=release&color=c4560c&labelColor=26303c"></a>
  <a href="https://github.com/KR3EW/master-of-engines/actions/workflows/ci.yml"><img alt="Tests" src="https://img.shields.io/github/actions/workflow/status/KR3EW/master-of-engines/ci.yml?branch=main&label=tests&labelColor=26303c"></a>
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-55616f?labelColor=26303c"></a>
  <img alt="Written in Rust and Vulkan" src="https://img.shields.io/badge/Rust-Vulkan-55616f?labelColor=26303c">
</p>

<p align="center">
  <a href="#quick-start"><b>Quick start</b></a> &nbsp;·&nbsp;
  <a href="docs/user-guide.md">User guide</a> &nbsp;·&nbsp;
  <a href="#how-fast-is-it">Speed</a> &nbsp;·&nbsp;
  <a href="#checked-for-032-without-a-gpu">Checks</a> &nbsp;·&nbsp;
  <a href="#how-close-to-the-original">Accuracy</a> &nbsp;·&nbsp;
  <a href="https://kr3ew.github.io/master-of-engines/#race"><b>Watch the race</b></a> &nbsp;·&nbsp;
  <a href="https://github.com/KR3EW/master-of-engines/discussions">Discussions</a>
</p>

# A 95-billion-parameter model on your mini PC

MoE - Master of Engines runs large Mixture-of-Experts language models at home, for you or for up to eight people. It loads
the files the model vendor published, packs them on your machine and serves them through an OpenAI-compatible interface.
One program, written from scratch in Rust and Vulkan.

> [!IMPORTANT]
> **Status: 0.3.2, early and not measured.** One model (Mistral 5 Nano) on one kind of machine (AMD Strix Halo with Radeon 8060S,
> 128 GB). **Nothing new in 0.2.2 or later has ever run on a real device**: our only test machine is broken. The last version with
> measured speed is [0.2.0](https://github.com/KR3EW/master-of-engines/releases/tag/v0.2.0). For 0.3.2 we show an
> [expected speed](#expected-speed-of-032-calculated-not-measured), kept apart from the measured values, and
> [what we checked without a GPU](#checked-for-032-without-a-gpu).
> [**You can help us measure.**](docs/help-us-test.md)

## Quick start

The installer and container in the `v0.3.2` source archive still load 0.3.1, because they need the checksums of the finished release. For 0.3.2, use the
[release files](https://github.com/KR3EW/master-of-engines/releases) or the installer on `main` once `scripts/install.sh --dry-run` names 0.3.2.

You need Linux on x86-64, **Mesa 26.3.2** (exactly this version) and 63 GB of disk space for the model.
[All requirements](#requirements)

```sh
git clone https://github.com/KR3EW/master-of-engines && cd master-of-engines

scripts/install.sh --dry-run                       # looks at your system, changes nothing
scripts/install.sh                                 # loads 0.3.1 and checks it in this source archive
scripts/get-model.sh ~/models/mistral5-nano        # 63 GB; asks first
scripts/serve.sh --prepare ~/models/mistral5-nano  # once, before the first start
scripts/serve.sh ~/models/mistral5-nano            # loading takes minutes
```

Then ask something:

```sh
curl -sN http://127.0.0.1:8080/v1/chat/completions \
  -d '{"messages":[{"role":"user","content":"Hello"}],"stream":true}'
```

> [!NOTE]
> `serve.sh` turns on **nearly all switches for speed**. They have never run on a real GPU, and some change single words of
> an answer. If the server does not start, is slow or writes nonsense: `scripts/serve.sh --switches-off ~/models/mistral5-nano`.
> What is new in 0.3.2 stays off.

`--prepare` packs closer weights on your machine, in ten minutes to an hour (estimated). By hand, in a container, or if something goes wrong: [installation](docs/install.md). Everything after that:
[user guide](docs/user-guide.md).

## What it can do

| | |
|---|---|
| **Chat, tools, reasoning** | through the OpenAI interface, with streaming. Most programs that accept a custom address should work |
| **Up to eight people at once** | each conversation has its own context; with `--copy-blocks`, changes in load can change individual words |
| **Follow-up questions** | read only what is new. Finished conversations stay in memory until their place is needed |
| **Very long conversations** | up to a million tokens, moved to disk when memory runs short. New and off by default |
| **No converted download** | the published files are packed on your machine |
| **Drafts that cannot do harm** | MoE guesses ahead to be faster, and the model checks every token before you see it |
| **Named approximations** | what is rounded, and [how far that is from the original](docs/accuracy.md), is published. No expert the model selects is skipped |
| **Careful with the machine** | memory is checked before the weights are uploaded, and work on the GPU that takes longer than 0.3 seconds stops the engine |

If you need many models, other graphics cards or Windows today, another engine will serve you better.

## How fast is it?

**Calculated, not measured:** this is where the newest version of every engine should stand today. Against the MoE we
measured on December 23, 0.3.2 should write about 8 % faster, edit files 16 to 51 %, and serve eight people 38 to 46 %
faster. Earlier calculations of ours were often too friendly: the device gave 77 % of the calculated gain (median of 54), so
rather expect less. MoE is still not the fastest engine: the others gained too, and with one user
most of them write faster.
[Watch the engines race in real time](https://kr3ew.github.io/master-of-engines/#race) on the project page.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/newer-dark-narrow.svg">
  <source media="(max-width: 600px)" srcset="docs/images/newer-light-narrow.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/newer-dark.svg">
  <img src="docs/images/newer-light.svg" alt="Six charts of where the newest version of each engine should stand, calculated. The same numbers are in the table below." width="100%">
</picture>

<details>
<summary><b>The same numbers as a table</b></summary>

| | MoE 0.3.2 | Crucible 0.63.0 | faf 3.0.0 | Loom 0.3.0 | Gufo 0.46.0 | libosmos 0.40.0 |
|---|---:|---:|---:|---:|---:|---:|
| Reasoning before prose, after 18k tokens | 73 | 81 to 84 | 80 to 83 | 67.1 | 84 | 63 |
| Reasoning before code, after 18k tokens | 79 | 90 to 94 | 86 to 90 | 77.4 | 95 | 67 |
| Editing a file | 147 to 191 | 107.0 § | 128.7 § | 159.8 | 141.9 § | 76.5 § |
| Reading 8k tokens | 1,710 to 1,860 | 2,260 to 2,290 | 1,630 § | 2,388 | 2,140 | 1,763 § |
| Reading 18k tokens | 1,660 | 2,450 to 2,490 | 2,230 | 2,396 | 2,120 to 2,180 | 1,780 § |
| 4 users, together | 143 to 146 | 187 to 188 | 180 | 163.6 | 108.4 § | 112 to 128 |
| 8 users, together | 169 to 178 | 225 to 226 | 195 | – | 135.6 § | 125 to 144 |

Tokens per second, higher is better. With a range for MoE, the upper value needs switches that can change single tokens. § An older version, as
measured on December 23: nobody reported a gain we can use for this task, so the newest one is probably faster. “–” means never measured.

</details>

[Where every number comes from](docs/comparison.md#newer-versions-calculated-not-measured)

<details>
<summary><b>What we measured on December 23, with MoE 0.1.2</b></summary>

MoE 0.1.2 kept up when one person wrote, and was clearly behind at reading prompts and with four or more users.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/speed-dark-narrow.svg">
  <source media="(max-width: 600px)" srcset="docs/images/speed-light-narrow.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-dark.svg">
  <img src="docs/images/speed-light.svg" alt="Eight bar charts of the speed of MoE beside Crucible, faf, Loom, Gufo and libosmos. The same numbers are in the table below." width="100%">
</picture>

<sub>**Bold** is the best ranked value. ‡ Shown, but not ranked: a side effect of our test. MoE 0.2.0 did not run in this
comparison; its values are those of 0.1.2 times the gain we [measured on other texts](docs/measurements-0.2.0.md).</sub>

| | MoE 0.2.0 † | MoE 0.1.2 | Crucible | faf | Loom | Gufo | libosmos |
|---|---:|---:|---:|---:|---:|---:|---:|
| Writing, one user (mean of five tasks) | – | 77.6 | **79.7** | 76.9 ‡ | 76.3 | 68.6 | 53.8 |
| Reasoning before prose, after 18k tokens | – | 67.8 | **71.4** | 63.5 ‡ | 67.1 | 61.4 | 48.0 |
| Reasoning before code, after 18k tokens | – | 73.0 | **79.7** | 68.9 ‡ | 77.4 | 69.6 | 50.9 |
| Editing a file | ≈ 140 (+10 %) | 126.7 | 107.0 | 128.7 | **159.8** | 141.9 | 76.5 |
| Reading 8k tokens | ≈ 1,710 (+17 %) | 1,454 | 1,871 | 1,630 | **2,388** | 1,733 | 1,763 |
| 4 users, together | – | 119.0 | 152.8 | 128.9 ‡ | **163.6** | 108.4 | 105.9 |
| 8 users, together | – | 122.1 | **178.2** | 147.2 ‡ | – | 135.6 | 125.3 |
| First word of a chat, ms (lower is better) | – | 991 | 903 | 1,000 ‡ | **568** | 729 | 908 |

Tokens per second unless marked **ms**. † Calculated, not measured here. “–” means no result.
“First word” refers to the first piece of reasoning text. In this chat test faf returned no text, so its
1,000 ms ‡ measures the time until the request ended.

All rows, settings and how to repeat it: [the full comparison](docs/comparison.md).

</details>

### Expected speed of 0.3.2: calculated, not measured

These estimates use older measurements and counts of the work the switches could save. **They are the values of 0.3.1:
we claim no speedup for 0.3.2,** and nothing new in it is counted. The figures are for a Radeon 8060S with 128 GB, about 90 W and
`--accuracy fast`.

**Writing.** Rates exclude the first prompt. For several users we count all their tokens from the first to the last across users.
Parentheses show estimated ranges. “Out of the box” means `moe serve` with the device profile alone, not `scripts/serve.sh`.

| Tokens per second | Out of the box | Best switches, same tokens | Plus switches that can change single tokens |
|---|---:|---:|---:|
| Writing a long answer, one user (mostly reasoning) | 81 | 81 to 82 | no value |
| Writing free English prose, one user | 65 to 68 | 65 to 69 | no value |
| Writing free German prose, one user | 59 to 64 | 59 to 65 | no value |
| Writing code, one user | 75 to 76 | 76 to 78 | no value |
| Editing a file, one user | 140 | 147 (142 to 150) | 191 (186 to 196) |
| 2 users, together | no value | 113 (106 to 115) | no value |
| 4 users, together | 120 | 143 (134 to 144) | 146 (142 to 154) |
| 8 users, together | 126 | 169 (149 to 175) | 178 (163 to 190) |
| Writing in a conversation of 250,000 tokens | 58 | 63 | not calculated |
| Writing in a conversation of 533,000 tokens | 47 | 50 to 54 | not calculated |

The script and container enable most switches, including ones that can change the answer. The estimate of 191 for file edits
requires `--copy-blocks`, which cannot be used with `--copy-numbered`. Do not add gains across switches.

**Reading 8k tokens, one user, tokens per second.** These are three scenarios. Reading can also get slower. The last row assumes
independent savings at their upper estimates. None of our three checks against older runs fully confirmed this method.

| Assumption | Same tokens | Plus switches that round differently |
|---|---:|---:|
| No switch helps | 1,710 | 1,710 |
| Revised middle estimates | 1,790 | 1,860 |
| Every switch reaches its upper estimate | 1,990 | 2,120 |

[Assumptions, switches and the earlier measurements](docs/expected-speed.md)

## Checked for 0.3.2, without a GPU

> **Nothing in this section ran on a GPU.** It shows a memory plan and simulations on a processor, no speed.

Most of 0.3.2 is repairs: for conversations on disk, for several users, for memory that grows and for `moe tune`. Some of these faults could
end the server or, with files of the model exchanged under the same names, give wrong answers. New and off by default: answers
in JSON, the Messages API, and switches for [the device profile](https://github.com/KR3EW/master-of-engines/blob/main/docs/device-profile.md).
[Everything that changed](https://github.com/KR3EW/master-of-engines/blob/main/CHANGELOG.md).

### Planned memory

| GPU memory, GB | In the plan | Asked for at most | Left over |
|---|---:|---:|---:|
| Built-in profile, normal start | 83.94 | 83.74 | 0.20 |
| Built-in profile, 8 users with 65,536 tokens each | 84.66 | 84.48 | 0.18 |
| A conversation of up to 1,048,576 tokens, growing, in FP8 | 74.57 | 74.14 | 0.43 |
| The same with 8 users | 75.64 | 75.21 | 0.43 |

A driver that computes nothing counted what a start asks for. In 0.3.1 the plan for memory that grows was 1.3 to about 10 GB too small, and
such a start could end after minutes of loading. What the real driver takes for itself is not in it.

### Simulations

| On a processor | How many | Result |
|---|---:|---:|
| Random server runs: users come, leave, wait and run out of memory | 40,000 runs, 665,179 requests | no wrong answer |
| Starts with pairs of switches, for 1, 2, 4 and 8 users | 6,472 | no failure |
| GPU programs searched for conflicting memory accesses | 1,784, including 114 new | none found with modeled inputs |
| Vulkan tests on a software driver | 652 | passed |

The server runs use a toy model. One of them showed a wrong count of reused tokens
([known problem](https://github.com/KR3EW/master-of-engines/blob/main/CHANGELOG.md#known-problems)). The startup driver records work but does not compute answers. The software driver has no matrix
instructions, so most programs that read prompts on the Radeon never run there. 84 of the new programs differ from a searched one
only by a hint for the cache and were compared with it instead.

The search did not reach every listed access. Separately, 147 programs violate Vulkan alignment rule VUID 08986, and the built-in profile
reads prompts with 30 of them. With `even_rows`, which `scripts/serve.sh` turns on, none does. CPU checks cannot predict driver
behavior or speed.

[What was checked, how, and what is still open](https://github.com/KR3EW/master-of-engines/blob/main/docs/verification-0.3.2.md)

## How close to the original?

The fast mode stores most matrices in 4 to 8 bits. **Most other engines are closer to the original than MoE.** Since 0.2.6 the
default is `fast`, which is closer than the `plain` of before; `near` and `close` are closer still and slower.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/accuracy-dark-narrow.svg">
  <source media="(max-width: 600px)" srcset="docs/images/accuracy-light-narrow.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/accuracy-dark.svg">
  <img src="docs/images/accuracy-light.svg" alt="Distance from the original model for four settings of MoE and seven results of other engines. The numbers are in docs/accuracy.md." width="100%">
</picture>

<sub>Our values are computed on a processor, the others were measured on a device by [strix.jreb.nl](https://strix.jreb.nl/): not
the same kind of number. [Table, ranges and what is not covered](docs/accuracy.md#computed-the-texts-and-the-reference-of-strixjrebnl) ·
[measure it yourself](docs/measure-accuracy.md)</sub>

## Requirements

| | |
|---|---|
| Machine | AMD Ryzen AI Max+ with Radeon 8060S, 128 GB |
| System | Linux x86-64, glibc 2.34 or newer. Avoid Linux 7.3 to 7.3.10 and the candidates of 7.4: they [can hang this GPU](https://github.com/ROCm/amdgpu/issues/251) |
| Driver | RADV of Mesa 26.3.2; every other version is refused |
| Memory | at least 75.5 GB the GPU may use. Many systems allow only half of the memory: [how to change that](docs/install.md#the-gpu-may-use-too-little-memory) |
| Model | [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), 63 GB |

## More models

We plan to support further Mixture-of-Experts models in the near future. That is a plan without a date and no promise.
The first candidate is the Qwen4 family. What comes first and why: [roadmap](ROADMAP.md). Tell us
[which model you want](https://github.com/KR3EW/master-of-engines/issues/new?template=idea.yml).

## Learn more

[All documents](docs/README.md) · [What is tested and how](docs/project.md) · [Changelog](CHANGELOG.md) ·
[Leaderboard rules](leaderboard/README.md) · [Contributing](CONTRIBUTING.md) ·
[Discussions](https://github.com/KR3EW/master-of-engines/discussions) · [Security](SECURITY.md)

Apache-2.0, see [LICENSE](LICENSE). No code is taken from other engines. The model has a license of its own.
