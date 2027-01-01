# What we checked in MoE 0.3.2

**No Radeon measurement for this version.** Nothing on this page ran on the GPU MoE is made for, and nothing here says how fast it is.
The tests used a small random model, a software driver, a driver that computes nothing, or a processor.

[Data and checks](verification/0.3.2/) · [Changes](../CHANGELOG.md) · [Speed estimates](expected-speed.md)
· [Earlier device measurements](measurements-0.2.0.md) · [The report for 0.3.1](verification-0.3.1.md)

## What ran in GitHub Actions

**The runs that count are those of the release commit.** The check mark beside it on the [page of the tag](https://github.com/KR3EW/master-of-engines/commits/v0.3.2)
leads to them. They started after this report was written, so they are not in the numbers below. Before that, two states ran:

- **[188c235](https://github.com/KR3EW/master-of-engines/commit/188c23586ad9d1b5218dc628edf08d861ac0e244): everything passed.** The table and the numbers below are of this one. After it came
  texts, `scripts/serve.sh` with its test, the file with `even_rows` for `--accuracy close`, `container/disk.yaml`, three more tests, a repair of one
  test and the version number. The program itself is the same, apart from that number.
- **[ba7e127](https://github.com/KR3EW/master-of-engines/commit/ba7e1270735a8cce6259c33c8092333e48a26fe2): one test failed on Linux.** [validation](https://github.com/KR3EW/master-of-engines/actions/runs/53087093282) passed 13 of 13 jobs and
  [install](https://github.com/KR3EW/master-of-engines/actions/runs/53087093293) 6 of 6, [ci](https://github.com/KR3EW/master-of-engines/actions/runs/53087093330) 36 of 38: the unit tests on Linux, and the job that sums all up. The test
  `without_a_record_only_a_younger_cache_is_used` expected packed weights to be younger than the model, but the file system had given both files
  the same time. The program then refuses the packed weights, as it should. The test now waits until time has passed.

| Workflow | Jobs passed | What it does |
|---|---:|---|
| [ci](https://github.com/KR3EW/master-of-engines/actions/runs/53062254991) | 38 of 38 | builds, unit tests on Linux and macOS, software Vulkan, kernel list, starts |
| [validation](https://github.com/KR3EW/master-of-engines/actions/runs/53062254992) | 13 of 13 | the Vulkan tests again under the Khronos validation layer |
| [secrets](https://github.com/KR3EW/master-of-engines/actions/runs/53062254948), [workflows-lint](https://github.com/KR3EW/master-of-engines/actions/runs/53062254940), [leaderboard-check](https://github.com/KR3EW/master-of-engines/actions/runs/53062254929) | all | no keys in the repository, sound workflows, the page builds |

- **Unit tests:** Cargo reported 2,055 passes and 24 ignored, the same on Linux and on macOS. The log has 315 lines that start with a skip marker. A test
  can return early and still count as a pass, so these are not 2,055 computations.
- **Software Vulkan (Mesa lavapipe), not a Radeon:** ten parts, 652 passes. It has subgroups of 8 lanes and no matrix instructions. **The
  kernels that read prompts with matrix instructions never run there,** nor do kernels that need 32 lanes.
- **Ran there and gave the same bits or tokens:** [drafts without the nucleus filter](https://github.com/KR3EW/master-of-engines/actions/runs/53062254991/job/164309827716) (`draft_filter`), a joined pass
  against two submissions (`join`), a conversation that comes back from disk, and growing memory.
  [Direct KV packing](https://github.com/KR3EW/master-of-engines/actions/runs/53062254991/job/164309827522): zero words differ with four and eight dispatches.
  [Token selection](https://github.com/KR3EW/master-of-engines/actions/runs/53062254991/job/164309827607): all ten steps in each of four cases match the full-logit path and the reference.
- **The validation layer** looked for missing barriers in all ten parts. Accesses behind the end of a buffer were looked for in a small part only: **not in attention,
  the mixer, the experts, the output head and the prompt path,** because the test programs crash there when kernels are instrumented.
  The cause is open. 51 known messages are listed with a reason. Two mistakes built in on purpose are found before every run.
- **Kernel list:** 1,076 settings ask for 1,784 modules, and all are in the list, on Linux and on macOS.

The installer at the release commit still loads 0.3.1. No run here covers the download of 0.3.2.

## The sources of the release, on a Mac

With everything but the version number and some texts in place, formatting, Clippy, the tests of the page and of `scripts/serve.sh` passed, and Cargo
reported 1,941 passes, 24 ignored and no failure. The pairs of switches ran apart from that, see below.

## Starts and switches

A driver that records work and computes nothing went through starts in the shape of the real model, alone and with every pair of switches.

| Users | Start cases | Switching cases |
|---:|---:|---:|
| 1 | 1,618 | 70 |
| 2 | 1,618 | 18 |
| 4 | 1,618 | 18 |
| 8 | 1,618 | 18 |
| Total | 6,472 | 124 |

Each case ran in exactly one of three parts, which [a script](../.github/scripts/join-start-parts.sh) checks. A case can require a refusal.
These are not 6,472 loads of a large model. They show that the kernels are there and that a start gets to its first request, not that
the numbers are right.

**The memory plan against what a start asks for.** New in 0.3.2. In 12 starts the plan was 185 to 457 MB above the highest amount asked for.
In 0.3.1 it was 1.3 to about 10 GB too small with `--grow-context`.

| Users, context, settings | Plan, bytes | Asked for at most, bytes |
|---|---:|---:|
| 1, 24,576, device profile | 83,938,532,400 | 83,740,627,088 |
| 8, 65,536, device profile | 84,661,742,640 | 84,476,744,080 |
| 1, 1,048,576, `--grow-context`, FP8 | 74,569,196,084 | 74,135,446,016 |
| 8, 1,048,576, `--grow-context`, FP8 | 75,639,726,644 | 75,206,113,184 |

[All 12](verification/0.3.2/starts.json). What the driver itself takes is not in it.

## Concurrent requests

The [interplay test](../crates/moe-engine/tests/interplay/main.rs) lets random users come, leave, wait, run out of memory and lose their disk, and compares
every answer with an independent calculation for a toy model. In 0.3.2 it also mixes `--fetch-ahead`, `--open-at` and `--separate-keys`,
missing memory for states and buffers, and the later proof of long conversations.

| Test | User counts sampled | Runs | Requests | Test failures |
|---|---|---:|---:|---:|
| Standard suite, with 36 single cases beside it | 1, 2, 3, 4, 8 | 20,000, from seed 0 | 304,605 | 0 |
| Extended, with what the standard suite does not have | the same | 20,000, from seed 600,000 | 360,574 | **1** |

**The one failure is a wrong count, not a wrong answer.** With `--background auto` a request that was interrupted and went on reported 640
`cached_tokens` instead of 300, after another one had left the queue. All 640 were tokens it had read itself. It is not repaired in 0.3.2 and is listed under
[known problems](../CHANGELOG.md#known-problems). The extension adds token masks, copied blocks, conversations parked in memory, `--disk-keep-free` and all three
rules for passes. It is not in the repository.

Both ran on a Mac from the sources of this version, before the version number was set. [All event counters](verification/0.3.2/interplay.json): an event that
was mixed in often is not a proof for every order of events. A request that ends for want of memory is not a failure. The toy model has no Vulkan, so
nothing here tests the kernels.

## Memory conflicts inside a kernel

The device profile lists 1,784 modules: 1,670 unchanged since 0.3.1, 114 new, and one of 0.3.1 is gone. 1,700 of them, 1,288 different binaries, were replayed on a CPU: a tool translates each SPIR-V
module, runs its lanes and records which bytes each lane touches. It looks for two accesses to the same byte, at least
one of them an ordinary write, that the Vulkan memory model does not order. No GPU and no Vulkan driver was involved.

The other 84 modules belong to the switch `weight_loads` and were not replayed. They carry a hint for the cache at some loads
of weights. We removed that hint and compared: each is then byte for byte one of the replayed binaries, so it touches the same
memory. The hint changes no address and no value.

| Check | Counted over | Sites reached / listed | Conflicts with modeled inputs |
|---|---|---:|---:|
| Workgroup memory, lanes of one workgroup | 1,700 entries | 24,919 / 25,857 | 0 |
| Barriers in these kernels | 1,700 entries | 5,602 / 5,974 | |
| Buffers, lanes of one workgroup | 1,700 entries | 26,780 / 27,917 | 0 |
| Buffers, different workgroups of one dispatch (new) | 1,288 binaries | 21,123 / 21,411 | 0 |

The last check is new in 0.3.2. Vulkan does not order the workgroups of one dispatch. A byte that one workgroup writes
with an ordinary write and another one touches is a conflict, even if both write the same value.

**Inputs.** The first two checks combine recorded, hand-written and random inputs. A conflict that only random inputs
show is listed but does not fail the check; 179 entries have one. The check between workgroups uses no random
addresses. It replays dispatches the engine recorded while going through its settings on a driver that computes nothing:
push constants, workgroup counts, buffer bindings and what the host wrote. Values a GPU would have computed are missing
in such a recording and were filled in. Where addresses depend on them, they were made consistent, for example counters
that match the scores they count. Hand-written inputs cover branches the recordings miss.

Results for binaries that did not change since 0.3.1 were reused for the first two checks.

As a control, we removed the buffer barriers from 22 kernels and moved a region onto another one in three. The tool
reported all 25, and nothing for the three unchanged ones.

### The three numbers in the 0.3.1 report

The [report for 0.3.1](verification-0.3.1.md) listed three groups of older entries without an explanation. They overlap
and are 242 entries together. We replayed them with recorded dispatches, and two that no recording contained with
hand-written ones. We found no conflict that the engine's dispatches can cause.

- **5 entries with an aborted workgroup case and 106 with an aborted buffer case.** Random inputs contained row counts
  or list lengths far beyond anything the engine writes, and loops ran into the time limit of ten seconds. All 54
  different binaries hit that limit again when we repeated the cases; none crashed or got stuck at a barrier. Random
  lengths are now bounded, and the bounded cases finish.
- **174 entries with a conflict only at artificial addresses.** Random addresses placed regions on top of each other
  that the engine keeps apart. In the replay of the 242 entries, 6,085 of 6,113 buffer sites were reached. The other 28
  were read in the source: 19 are reads that end before the only region the kernel writes, and nine belong to a copy
  that is switched off in every recorded dispatch of these kernels.

### What this does not show

- **It is not exhaustive.** Only some recorded dispatches are replayed, mostly ten or fewer per binary, and large ones are sampled. For each
  binary at least one dispatch ran with all of its workgroups, usually a small one. Some sites were never reached.
- **30 binaries were in no recording.** They were checked with the dispatches of a closely related kernel, adapted
  where the layout differs. A few others rest on hand-written inputs alone.
- **It does not test a driver or a GPU.** Cooperative matrix instructions are simulated.
- **It relies on the kernels that run before.** If one of them wrote wrong counters or lists, a later kernel could
  address the wrong place, and this replay would not notice.
- **It does not cover the order of different dispatches.** A separate check compares the barriers in the recorded
  command lists with what each module reads and writes.
- **No conflict found does not prove that none exists.** It also says nothing about whether the computed values are right.

[Counts per module](verification/0.3.2/kernels.json).

## A rule of Vulkan that older kernels break

147 of the 1,784 modules load or store matrices with rows that are not a multiple of 16 bytes apart (VUID 08986). All are from 0.3.1 or
older; there it was 148. The built-in profile reads prompts with 30 of them. `prefill.even_rows` uses others that keep the rule, and since
0.3.2 they exist for every setting the profile accepts. It is on in `scripts/serve.sh`, off in `moe serve`, and its speed is not measured.

## What was not checked

- **No device.** No Radeon, no real driver on one, no temperature, no power, no speed.
- **No real model with these kernels.** Whether the answers of Mistral 5 Nano are right on the GPU was last checked with 0.2.0.
- **`weight_loads`:** the kernels translate, and the hint reaches the machine code of Mesa 26.3.2. They were not run with the model.
- **The installer, the container and the update from 0.3.1** with the released files: see the checks of the commit that follows the release.

## Repeat the checks

```sh
python3 docs/verification/0.3.2/check.py
python3 docs/verification/0.3.2/check.py --cache /path/to/moe-kernel-cache-radeon-8060s/kernel-cache
python3 docs/verification/0.3.2/check.py --assets /path/to/downloads
```

This compares the published counts with one another and with the kernel list, the second call also every module of the cache, the third the seven
[release files](verification/0.3.2/assets.json) before you unpack them. Use the checkout of `e3eb605`, the last
commit on `main` with this list of kernels, not that of the tag. It is not
evidence that a test ran. For the tests themselves, with the small random checkpoint:

```sh
export MOE_TINY_MODEL_DIR="$PWD/target/test-model"
bash .github/scripts/fetch-tiny-model.sh "$MOE_TINY_MODEL_DIR"
MOE_INTERPLAY_FROM=0 MOE_INTERPLAY_RUNS=20000 cargo test --locked -p moe-engine --test interplay -- --nocapture
MOE_REHEARSE_PAIRS=1 cargo test --locked -p moe-cli --test rehearse -- --nocapture
```

On a Radeon: [help us test](help-us-test.md). Save your work first. Our own test machine stopped under load, and we do not know why.
