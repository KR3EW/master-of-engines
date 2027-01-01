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
  <a href="https://kr3ew.github.io/master-of-engines/#race"><b>Turn the dial, watch the race</b></a> &nbsp;·&nbsp;
  <a href="#how-fast-is-it">Speed</a> &nbsp;·&nbsp;
  <a href="#checked-for-033-without-a-gpu">Checks</a> &nbsp;·&nbsp;
  <a href="#what-033-repairs">Repairs</a> &nbsp;·&nbsp;
  <a href="docs/user-guide.md">User guide</a> &nbsp;·&nbsp;
  <a href="https://github.com/KR3EW/master-of-engines/discussions">Discussions</a>
</p>

# A 95-billion-parameter model on your mini PC

MoE - Master of Engines runs large Mixture-of-Experts language models at home, for you or for up to eight people. It loads
the files the model vendor published, packs them on your machine and serves them through an OpenAI-compatible interface.
One program, written from scratch in Rust and Vulkan.

> [!IMPORTANT]
> **Status: 0.3.3, early and not measured.** One model (Mistral 5 Nano) on one kind of machine (AMD Strix Halo with Radeon 8060S,
> 128 GB). **Nothing new in 0.2.2 or later has ever run on a real device**: our only test machine is broken. The last version with
> measured speed is [0.2.0](https://github.com/KR3EW/master-of-engines/releases/tag/v0.2.0). Every speed of 0.3.3 on this page is
> calculated, and the same as for 0.3.2. [**You can help us measure.**](docs/help-us-test.md)

## How fast is it?

**Calculated, not measured:** this is where the newest version of every engine should stand today. The full orange dot is MoE 0.1.2 as
we measured it on December 23. The ring is 0.3.3 with `scripts/serve.sh` if all of the calculated gain arrives, the pale band goes down to
the program out of the box, and the small line marks 77 % of the gain.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/newer-dark-narrow.svg">
  <source media="(max-width: 600px)" srcset="docs/images/newer-light-narrow.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/newer-dark.svg">
  <img src="docs/images/newer-light.svg" alt="Six charts of where the newest version of each engine should stand, calculated. The numbers are in docs/comparison.md." width="100%">
</picture>

**Why a line at 77 %?** We compared 54 older calculations of ours with what the device showed later, and that was the median. New kernels brought
only about a quarter. So rather expect less than the ring: 74 and not 76 tokens per second before prose, 154 and not 178 for eight people.
On the project page you can [turn the dial yourself and let the engines race](https://kr3ew.github.io/master-of-engines/#race).

[Every number and its source](docs/comparison.md#newer-versions-calculated-not-measured) ·
[all expected speeds of 0.3.3](docs/expected-speed.md)

### When several people write

Counted from sending the requests to the last word of the last person, as measured on December 23:

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/round-dark-narrow.svg">
  <source media="(max-width: 600px)" srcset="docs/images/round-light-narrow.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/round-dark.svg">
  <img src="docs/images/round-light.svg" alt="Whole rounds with two, four and eight people, measured with the versions of December 23. The numbers are in docs/comparison.md." width="100%">
</picture>

For 0.3.3 we calculate 112 to 127 tokens per second with four people and 120 to 154 with eight. The others have become faster since as well.

**With `serve.sh` the first person waits longer,** because all prompts are read together: by our calculation 1,100 instead of 890 ms for the first word
with four people, 1,810 instead of 900 with eight. The last one waits much less.

<details>
<summary><b>What we measured on December 23, with MoE 0.1.2</b></summary>

MoE 0.1.2 kept up when one person wrote, and was clearly behind at reading prompts and with four or more users.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/speed-dark-narrow.svg">
  <source media="(max-width: 600px)" srcset="docs/images/speed-light-narrow.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-dark.svg">
  <img src="docs/images/speed-light.svg" alt="Eight bar charts of the speed of MoE beside Crucible, faf, Loom, Gufo and libosmos. The numbers are in docs/comparison.md." width="100%">
</picture>

<sub>**Bold** is the best ranked value. ‡ Shown, but not ranked: a side effect of our test. MoE 0.2.0 did not run in this
comparison; its values are those of 0.1.2 times the gain we [measured on other texts](docs/measurements-0.2.0.md).</sub>

[All rows, settings and how to repeat it](docs/comparison.md#speed)

</details>

### Why others are faster, and what we do about it

MoE is not the fastest engine. With several users most of the gap has one cause: a pass that computes eight rows at once takes us too long.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/pass-dark-narrow.svg">
  <source media="(max-width: 600px)" srcset="docs/images/pass-light-narrow.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/pass-dark.svg">
  <img src="docs/images/pass-light.svg" alt="How long one pass with eight users takes, MoE 0.1.2 as 100. Crucible 0.52.0 measured 85, MoE 0.3.3 calculated 88 and 84." width="100%">
</picture>

The switches that shorten it are built. Whether they do is the first thing we will measure on the next device. For long prompts we know of no proven
way to Loom's speed yet. [Where MoE loses time](docs/comparison.md#where-moe-loses-time)

## Checked for 0.3.3, without a GPU

> **Nothing in this section ran on a GPU.** It shows a memory plan and simulations on a processor, no speed.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/checks-dark-narrow.svg">
  <source media="(max-width: 600px)" srcset="docs/images/checks-light-narrow.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/checks-dark.svg">
  <img src="docs/images/checks-light.svg" alt="Three fields of squares: 1,789 GPU programs searched, 731,354 requests in random server runs, 6,704 starts." width="100%">
</picture>

The server runs use a toy model. CPU checks cannot predict driver behavior or speed.

<details>
<summary><b>The numbers, and what they do not show</b></summary>

### Simulations

| On a processor | How many | Result |
|---|---:|---:|
| Random server runs: users come, leave, wait and run out of memory | 40,000 runs, 731,354 requests | no wrong answer |
| Starts with pairs of switches, for 1, 2, 4 and 8 users | 6,704 | no failure |
| GPU programs searched for conflicting memory accesses | 1,789, including 5 new | none found with modeled inputs |
| Vulkan tests on a software driver | 659 | passed |

The startup driver records work but does not compute answers. The software driver has no matrix
instructions, so most programs that read prompts on the Radeon never run there. 84 programs differ from a searched one
only by a hint for the cache and were compared with it instead.

The search did not reach every listed access. Separately, 147 programs violate Vulkan alignment rule VUID 08986, and the built-in profile
reads prompts with 30 of them. With `even_rows`, which `scripts/serve.sh` turns on, none does.

### Planned memory

| GPU memory, GB | In the plan | Asked for at most | Left over |
|---|---:|---:|---:|
| Built-in profile, normal start | 83.94 | 83.74 | 0.20 |
| Built-in profile, 8 users with 65,536 tokens each | 84.66 | 84.48 | 0.18 |
| A conversation of up to 1,048,576 tokens, growing, in FP8 | 74.57 | 74.14 | 0.43 |
| The same with 8 users | 75.64 | 75.21 | 0.43 |

A driver that computes nothing counted what a start asks for. In 0.3.1 the plan for memory that grows was 1.3 to about 10 GB too small, and
such a start could end after minutes of loading. What the real driver takes for itself is not in it.

</details>

[What was checked, how, and what is still open](https://github.com/KR3EW/master-of-engines/blob/main/docs/verification-0.3.3.md)

## What 0.3.3 repairs

Six faults stand out. Only the second could lead to wrong answers, on a machine where the kernels of `--accuracy close` compute wrongly; we know of
none. Whoever comes from 0.3.1 or older also gets the
[repairs of 0.3.2](https://github.com/KR3EW/master-of-engines/blob/main/CHANGELOG.md#032), and those matter more.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/repairs-dark-narrow.svg">
  <source media="(max-width: 600px)" srcset="docs/images/repairs-light-narrow.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/repairs-dark.svg">
  <img src="docs/images/repairs-light.svg" alt="Six faults as lines over the releases, each from the version it came with to 0.3.3. The table below names them." width="100%">
</picture>

<details>
<summary><b>The six faults, and who they concerned</b></summary>

| Fault | Who it concerned | Since |
|---|---|---|
| A read error while the server started removed saved conversations, and they had to be read again | `--disk-keep restarts` | 0.2.1-rc.1 |
| The lock of `--accuracy close` was gone after an update of MoE, although its kernels had given wrong numbers on this machine | whoever ran `moe tune` and uses `--accuracy close` | 0.2.1-rc.1 |
| `cached_tokens` was too high after a background request had been interrupted | `--background auto` | 0.3.2 |
| A safety stop could crash or hang in the graphics driver instead of ending with exit code 3 | everybody | the first version |
| Excerpts with indented lines were hardly copied, so writing them again was slower | `--copy-numbered` | 0.3.0 |
| Some JPEG files were refused | `--vision` | 0.2.1-rc.1 |

"Since" is read from the code of each version, not tried with it. Nobody has seen the crash or hang of the fourth on a device.

</details>

New: [one command that measures your machine](docs/help-us-test.md#what-measuresh-does), and tasks in `moe-bench` for the visible answer. New and off by
default: `--ready-switches`, `--probe-drafts`, a switch for the device profile, and `--copy-numbered` together with `--copy-blocks`.
[Everything that changed](https://github.com/KR3EW/master-of-engines/blob/main/CHANGELOG.md)

## Quick start

The installer and container in the `v0.3.3` source archive still load 0.3.2, because they need the checksums of the finished release. For 0.3.3, use the
[release files](https://github.com/KR3EW/master-of-engines/releases) or the installer on `main` once `scripts/install.sh --dry-run` names 0.3.3.

You need Linux on x86-64, **Mesa 26.3.2** (exactly this version) and 63 GB of disk space for the model.
[All requirements](#requirements)

```sh
git clone https://github.com/KR3EW/master-of-engines && cd master-of-engines

scripts/install.sh --dry-run                       # looks at your system, changes nothing
scripts/install.sh                                 # loads 0.3.2 and checks it in this source archive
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
> What is new in 0.3.3 stays off.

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
