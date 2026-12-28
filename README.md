<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/banner-dark.svg">
    <img src="docs/images/banner-light.svg" alt="MoE - Master of Engines" width="860">
  </picture>
</p>

# MoE - Master of Engines

MoE runs large Mixture-of-Experts language models on your own machine, straight from the files the model vendor
published. It is a single program with an OpenAI-compatible server, written from scratch in Rust and Vulkan.

> **Status: 0.2.6, early.** One model (Mistral 5 Nano) on one kind of machine (AMD Strix Halo with Radeon 8060S, 128 GB).
> **Nothing new in 0.2.2 or later has ever run on a real device**: our only test machine is broken. The last version with
> measured speed is [0.2.0](https://github.com/KR3EW/master-of-engines/releases/tag/v0.2.0).
> [You can help](docs/help-us-test.md).

## Who it is for

You have a Strix Halo mini PC or laptop with 128 GB and want a 95-billion-parameter model on it, for yourself or for up
to eight people. You like to know what an engine rounds, and how much. If you need many models, other graphics cards or
Windows today, another engine will serve you better.

## Quick start

You need Linux on x86-64, **Mesa 26.3.2** (exactly this version) and 63 GB of disk space for the model.

```sh
git clone https://github.com/KR3EW/master-of-engines && cd master-of-engines
scripts/install.sh --dry-run                     # looks at your system, changes nothing
scripts/install.sh                               # loads 0.2.6 and checks it; no root needed
scripts/get-model.sh ~/models/mistral5-nano      # 63 GB; asks first
scripts/serve.sh --prepare ~/models/mistral5-nano  # once: closer weights, ten minutes to an hour (estimated)
scripts/serve.sh ~/models/mistral5-nano          # loading takes minutes
```

`serve.sh` turns on **nearly all switches for speed**. They have never run on a real GPU, and some change single words of an answer.
If the server does not start, is slow or writes nonsense: `scripts/serve.sh --switches-off ~/models/mistral5-nano`.

Then ask something:

```sh
curl -sN http://127.0.0.1:8080/v1/chat/completions \
  -d '{"messages":[{"role":"user","content":"Hello"}],"stream":true}'
```

By hand, in a container, or if something goes wrong: [installation](docs/install.md). Everything after that:
[user guide](docs/user-guide.md).

## How fast is it?

Measured by us on December 23, 2026, on one machine with the same prompts. Tokens per second, higher is better, unless
the row says otherwise. **Bold** is the best ranked value.

| | MoE 0.1.2 | Crucible | faf | Loom | Gufo | libosmos |
|---|---:|---:|---:|---:|---:|---:|
| Writing, one user | 77.6 | **79.7** | 76.9 ‡ | 76.3 | 68.6 | 53.8 |
| Editing a file | 126.7 | 107.0 | 128.7 | **159.8** | 141.9 | 76.5 |
| Reading 8k tokens | 1,454 | 1,871 | 1,630 | **2,388** | 1,733 | 1,763 |
| 4 users, together | 119.0 | 152.8 | 128.9 ‡ | **163.6** | 108.4 | 105.9 |
| 8 users, together | 122.1 | **178.2** | 147.2 ‡ | – | 135.6 | 125.3 |
| First word of a chat, ms (lower is better) | 991 | 903 | 1,000 | **568** | 729 | 908 |
| Deviation from the original, KL (lower is better) | 0.0156 | **0.0138** | 0.0183 | – | – | – |

**MoE is not the fastest engine.** It keeps up when one person writes, and is clearly behind at reading prompts and with
four or more users. ‡ is not ranked, "–" is not measured.

MoE 0.2.0 did not run in that comparison. Against the settings of 0.1.2, on other texts, [we measured](docs/measurements-0.2.0.md)
7 to 8 % more when writing prose, 10 to 14 % when editing and 13 to 21 % when reading. The other engines have new versions
too, which we have not measured. All rows, settings and how to repeat it:
[the full comparison](docs/comparison.md). For the newest version there is only a forecast,
[calculated and not measured](docs/expected-speed.md).

## What it can do

- **Chat, tools and reasoning** through the OpenAI interface, with streaming. Most programs that accept a custom address
  should work.
- **Up to eight people at once.** Who else is being served does not change your answer.
- **Follow-up questions read only what is new.** Finished conversations stay in memory until their place is needed.
- **Very long conversations**, up to a million tokens, that move to disk when memory runs short. New and off by default.
- **No converted download.** The published files are packed on your machine while they load.
- **Named approximations.** The fast mode stores most matrices in 4 to 8 bits; [how far that is from the
  original](docs/accuracy.md) is published, the worse values too, and where other engines are closer. No expert the model
  selects is skipped.
- **Drafts that cannot do harm.** MoE guesses ahead to be faster, and the model checks every token before you see it.
- **Careful with the machine.** Memory is checked before the weights are uploaded, and work on the GPU that takes
  longer than 0.3 seconds stops the engine.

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
