# What we checked in MoE 0.3.3

**No Radeon measurement for this version.** Nothing on this page ran on the GPU MoE is made for, and nothing here says how fast it is.
The tests used a small random model, a software driver, a driver that computes nothing, or a processor.

[Data and checks](verification/0.3.3/) · [Changes](../CHANGELOG.md) · [Speed estimates](expected-speed.md)
· [Earlier device measurements](measurements-0.2.0.md) · [The report for 0.3.2](verification-0.3.2.md)

## What ran in GitHub Actions

**The runs that count are those of the release commit.** The check mark beside it on the [page of the tag](https://github.com/KR3EW/master-of-engines/commits/v0.3.3)
leads to them. They started after this report was written, so they are not in the numbers below. The table
and the numbers are of a state shortly before, **[5a8e4ec](https://github.com/KR3EW/master-of-engines/commit/5a8e4ece59bf6972e3940359a171c0fc01086b54): everything passed,** ci at the second attempt, because no machine was
free for one macOS job at the first. After it came:

- the words of the message about the lock of `--accuracy close`,
- one more ending of `scripts/measure.sh`, when its terminal is closed,
- texts, the page and the version number.

The page was not built in that round, because none of its files had changed. Its last run was on [29b5e70](https://github.com/KR3EW/master-of-engines/commit/29b5e70635e749638bde42e27be32f46b8ddcdd6), before the texts of this version.

| Workflow | Jobs passed | What it does |
|---|---:|---|
| [ci](https://github.com/KR3EW/master-of-engines/actions/runs/53183884215) | 38 of 38 | builds, unit tests on Linux and macOS, software Vulkan, kernel list, starts |
| [validation](https://github.com/KR3EW/master-of-engines/actions/runs/53183884597) | 13 of 13 | the Vulkan tests again under the Khronos validation layer |
| [install](https://github.com/KR3EW/master-of-engines/actions/runs/53183884236) | 7 of 7 | installs 0.3.2 on three distributions and in a container with these scripts, `scripts/measure.sh` with a stand-in for the server |
| [secrets](https://github.com/KR3EW/master-of-engines/actions/runs/53183884178), [workflows-lint](https://github.com/KR3EW/master-of-engines/actions/runs/53183884226) | all | no keys in the repository, sound workflows |
| [leaderboard-check](https://github.com/KR3EW/master-of-engines/actions/runs/53159775351), on 29b5e70 | 1 of 1 | the page builds |

- **Unit tests:** Cargo reported 2,131 passes and 24 ignored, the same on Linux and on macOS. The log has 319 lines that start with a skip marker. A test
  can return early and still count as a pass, so these are not 2,131 computations.
- **Software Vulkan (Mesa lavapipe), not a Radeon:** ten parts, 659 passes. It has subgroups of 8 lanes and no matrix instructions. **The
  kernels that read prompts with matrix instructions never run there,** nor do kernels that need 32 lanes.
- **The new kernels ran there:** `write.fast.index_select` = `one` [chose the same positions as the separate kernels](https://github.com/KR3EW/master-of-engines/actions/runs/53183884215/job/164718535492) in 48 selections, 40 of them with
  equal scores at the threshold. They also ran [under the validation layer](https://github.com/KR3EW/master-of-engines/actions/runs/53183884597/job/164694098761). That shows the positions, not the speed.
- **Ran there and gave the same bits or tokens:** [drafts without the nucleus filter](https://github.com/KR3EW/master-of-engines/actions/runs/53183884215/job/164718471563) (`draft_filter`), a joined pass
  against two submissions (`join`), a conversation that comes back from disk, and growing memory.
  [Direct KV packing](https://github.com/KR3EW/master-of-engines/actions/runs/53183884215/job/164718535492): zero words differ with four and eight dispatches.
  [Token selection](https://github.com/KR3EW/master-of-engines/actions/runs/53183884215/job/164718514397): all ten steps in each of four cases match the full-logit path and the reference.
- **The validation layer** looked for missing barriers in all ten parts. Accesses behind the end of a buffer were looked for in a small part only: **not in attention,
  the mixer, the experts, the output head and the prompt path,** because the test programs crash there when kernels are instrumented.
  The cause is open. Two mistakes built in on purpose are found before every run.
- **Kernel list:** 1,085 settings ask for 1,789 modules, and all are in the list, on Linux and on macOS.

The installer at the release commit still loads 0.3.2. No run here covers the download of 0.3.3.

## The sources of the release, on a Mac

With everything in place, the version number too, formatting, Clippy and the translation for Linux passed, and so did all test files of all 16
packages but one: the starts, which are below. 1,785 tests ran and 297 skipped themselves or are marked as ignored. A Mac without Vulkan skips
the tests that need it, so these are checks of the engine, the server, the formats and the tools, not of the kernels. `scripts/serve.sh`, the
page and `scripts/measure.sh` have tests of their own, which passed too.

## Starts and switches

A driver that records work and computes nothing went through starts in the shape of the real model, alone and with every pair of switches.

| Users | Start cases | Switching cases |
|---:|---:|---:|
| 1 | 1,676 | 70 |
| 2 | 1,676 | 18 |
| 4 | 1,676 | 18 |
| 8 | 1,676 | 18 |
| Total | 6,704 | 124 |

Each case ran in exactly one of three parts, which [a script](../.github/scripts/join-start-parts.sh) checks. A case can require a refusal.
These are not 6,704 loads of a large model. They show that the kernels are there and that a start gets to its first request, not that
the numbers are right.

**The memory plan against what a start asks for.** In 12 starts the plan was 185 to 457 MB above the highest amount asked for.

| Users, context, settings | Plan, bytes | Asked for at most, bytes |
|---|---:|---:|
| 1, 24,576, device profile | 83,938,532,400 | 83,740,627,088 |
| 8, 65,536, device profile | 84,661,742,640 | 84,476,744,080 |
| 1, 1,048,576, `--grow-context`, FP8 | 74,569,196,084 | 74,135,446,016 |
| 8, 1,048,576, `--grow-context`, FP8 | 75,639,726,644 | 75,206,113,184 |

[All 12](verification/0.3.3/starts.json). What the driver itself takes is not in it.

## Concurrent requests

The [interplay test](../crates/moe-engine/tests/interplay/main.rs) lets random users come, leave, wait, run out of memory and lose their disk, and compares
every answer and every count of reused tokens with an independent calculation for a toy model. New in 0.3.3 is a wider set of scenes: answers that
keep to a form, copied text and blocks, conversations parked in memory, `--disk-keep-free`, all rules for passes, `--probe-drafts` and `--probe-widths`.

| Test | User counts sampled | Runs | Requests | Test failures |
|---|---|---:|---:|---:|
| The scenes from before, with 39 single cases beside them | 1, 2, 3, 4, 8 | 20,000, from seed 0 | 304,605 | 0 |
| The wider scenes, with the same single cases | the same | 20,000, from seed 0 | 426,749 | 0 |

Both ran on a Mac from the sources of this version, with its version number. [All event counters](verification/0.3.3/interplay.json): an event that
was mixed in often is not a proof for every order of events, and two are rare: 66 passes tried a wider pass, 1,993 tried drafts. A request that ends for want of memory is not a failure. The
toy model has no Vulkan, so nothing here tests the kernels.

**The case that failed in 0.3.2,** a wrong count of `cached_tokens`, has a test of its own now. So have the repairs of saved conversations, of the lock of
`--accuracy close`, of the safety stop and of `--copy-numbered`. The JPEG files were compared outside this repository.

## Memory conflicts inside a kernel

The device profile lists 1,789 modules: 1,784 unchanged since 0.3.2, 5 new, and none is gone. 1,705 of them, 1,293 different binaries, were replayed on a CPU: a tool translates each SPIR-V
module, runs its lanes and records which bytes each lane touches. It looks for two accesses to the same byte, at least
one of them an ordinary write, that the Vulkan memory model does not order. No GPU and no Vulkan driver was involved.

**Only the 5 new ones were replayed for 0.3.3.** The results of the others are those of 0.3.2: the binaries have not changed. 84 modules were not replayed in
either version. They belong to the switch `weight_loads`, carry a hint for the cache at some loads of weights, and are without it byte for byte one
of the replayed binaries.

| Check | Counted over | Sites reached / listed | Conflicts with modeled inputs |
|---|---|---:|---:|
| Workgroup memory, lanes of one workgroup | 1,705 entries | 25,165 / 26,112 | 0 |
| Barriers in these kernels | 1,705 entries | 5,702 / 6,074 | |
| Buffers, lanes of one workgroup | 1,705 entries | 26,930 / 28,077 | 0 |
| Buffers, different workgroups of one dispatch | 1,293 binaries | 21,273 / 21,571 | 0 |

Of the 5 new modules 246 of 255 sites in workgroup memory, all 100 barriers and 150 of 160 buffer sites were reached. Their inputs are recorded dispatches and
hand-written ones with equal scores at the threshold. Four of the five were also run as a processor program against an independent selection: 938 selections, no wrong
position. Mesa 26.3.2 translates all five without spilling registers.

[How the replay works, and what it does not show](verification-0.3.2.md#memory-conflicts-inside-a-kernel) is as in 0.3.2: it is not exhaustive, tests no driver, and
says nothing about whether the computed values are right. 179 entries have a conflict that only random addresses show.
[Counts per module](verification/0.3.3/kernels.json).

## A rule of Vulkan that older kernels break

147 of the 1,789 modules load or store matrices with rows that are not a multiple of 16 bytes apart (VUID 08986), the same as in 0.3.2. The
new ones use no matrices. The built-in profile reads prompts with 30 of them. `prefill.even_rows` uses others that keep the rule. It is on in
`scripts/serve.sh`, off in `moe serve`, and its speed is not measured.

## What was not checked

- **No device.** No Radeon, no real driver on one, no temperature, no power, no speed.
- **No real model with these kernels.** Whether the answers of Mistral 5 Nano are right on the GPU was last checked with 0.2.0.
- **`scripts/measure.sh` and the new tasks of `moe-bench`** ran with stand-ins for the server only.
- **A real read error of a disk.** The tests take away rights or put something else in the place of a file.
- **The crash of the driver at a safety stop** was not reproduced. The test shows that nothing of the libraries runs at the end any more.
- **The installer, the container and the update from 0.3.2** with the released files: see the checks of the commit that follows the release.

## Repeat the checks

```sh
python3 docs/verification/0.3.3/check.py
python3 docs/verification/0.3.3/check.py --cache /path/to/moe-kernel-cache-radeon-8060s/kernel-cache
python3 docs/verification/0.3.3/check.py --assets /path/to/downloads
```

This compares the published counts with one another and with the kernel list, the second call also every module of the cache, the third the seven
[release files](verification/0.3.3/assets.json) before you unpack them. Use the checkout of `main`, not that of the tag. It is not
evidence that a test ran. For the tests themselves, with the small random checkpoint:

```sh
export MOE_TINY_MODEL_DIR="$PWD/target/test-model"
bash .github/scripts/fetch-tiny-model.sh "$MOE_TINY_MODEL_DIR"
MOE_INTERPLAY_FROM=0 MOE_INTERPLAY_RUNS=20000 cargo test --locked -p moe-engine --test interplay -- --nocapture
MOE_INTERPLAY_WIDER=1 MOE_INTERPLAY_FROM=0 MOE_INTERPLAY_RUNS=20000 cargo test --locked -p moe-engine --test interplay -- --nocapture
MOE_REHEARSE_PAIRS=1 cargo test --locked -p moe-cli --test rehearse -- --nocapture
```

On a Radeon: [help us test](help-us-test.md). Save your work first. Our own test machine stopped under load, and we do not know why.
