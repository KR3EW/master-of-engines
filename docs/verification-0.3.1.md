# What we checked in MoE 0.3.1

**No Radeon measurement for this version.** The server simulation exercised 354,198 requests. It used a test model,
not Mistral 5 Nano. The largest change in the memory planner below is 1,048,576,000 bytes. It is not a measurement
of memory in use. Neither result predicts tokens per second.

[Data and checks](verification/0.3.1/) · [Changes and rollback](../CHANGELOG.md) · [Speed estimates](expected-speed.md)
· [Earlier device measurements](measurements-0.2.0.md) · [How to submit a real result](../leaderboard/README.md)

## What ran in GitHub Actions

All five [workflows](verification/0.3.1/ci.json) passed on [the release commit](https://github.com/KR3EW/master-of-engines/commit/970861122b2c1bcd2869d4aee7ba3c64bc3fedc7).
The first attempt had a cancelled macOS kernel job. The [completed run](https://github.com/KR3EW/master-of-engines/actions/runs/52736407598)
includes the retry. The leaderboard submission job only runs on pull requests. The installer at this commit still
used 0.3.0 downloads. These results do not cover the later installer update.

Two checks exercised **software Vulkan (Mesa lavapipe)**, not a Radeon:

- [Direct KV packing](https://github.com/KR3EW/master-of-engines/actions/runs/52736407598/job/163245579898):
  the two scheduling budgets produced four and eight dispatches. Both matched the expected buffer with zero words different.
- [Token selection](https://github.com/KR3EW/master-of-engines/actions/runs/52736407598/job/163245578817):
  all ten steps in each of four cases matched both the full-logit path and the reference. This does not establish
  that every prompt or setting produces identical tokens.

## Repeat the checks

Use the [tagged source](https://github.com/KR3EW/master-of-engines/tree/v0.3.1) for the engine tests. The tag and the
checkout that adds the installer have the same engine sources. The latter also includes the repeat counts and
[SHA-256 hashes and sizes](verification/0.3.1/assets.json) of the seven [release files](https://github.com/KR3EW/master-of-engines/releases/tag/v0.3.1).

From the repository root, Python 3.9 or newer can check the totals, paired plans and module hashes against the
versioned kernel list. The second command reads every expected SPIR-V file from the extracted cache. The third
command needs the updated checker from the installer checkout and the original downloads, before extraction.
None of the commands runs a shader, executes the downloads or contacts the network.

```sh
python3 docs/verification/0.3.1/check.py
python3 docs/verification/0.3.1/check.py --cache /path/to/moe-kernel-cache-radeon-8060s/kernel-cache
python3 docs/verification/0.3.1/check.py --assets /path/to/downloads
```

This is a consistency check, not independent evidence that a test ran. The commands below run the tests themselves.
The [CI workflow](../.github/workflows/ci.yml) lists dependencies. For the tests that require the small random
checkpoint, fetch it once and set `MOE_TINY_MODEL_DIR` in the same shell:

```sh
export MOE_TINY_MODEL_DIR="$PWD/target/test-model"
bash .github/scripts/fetch-tiny-model.sh "$MOE_TINY_MODEL_DIR"
cargo test --locked -p moe-draft --test probe
cargo test --locked -p moe-engine --test probe_widths
cargo test --locked -p moe-vk --test compact_experts -- --nocapture
MOE_REHEARSE_PAIRS=1 cargo test --locked -p moe-cli --test rehearse -- --nocapture
```

## Concurrent requests

The [interplay test](../crates/moe-engine/tests/interplay/main.rs) varies available memory, disk delays and failures,
priority, cancelled requests, background work, draft tokens and restarts. It checks answers against an independent
calculation for the test model, checks when the worker is allowed to refuse or cut off a request, and watches for
stalls. An intentional interruption or a request ending for lack of memory is not a failed assertion.

| Test | User counts sampled | Runs from seed 0 | Requests | Test failures |
|---|---|---:|---:|---:|
| Standard suite | 1, 2, 3, 4, 8 | 20,000 | 258,732 | 0 |
| `cost` with width probes | 5, 6, 8 | 5,000 | 95,466 | 0 |

[All event counters](verification/0.3.1/interplay.json) include 235 five-row and 23 six-row probes. The 263 valid
measurements count **all** probed widths, not just those two. The two suites use different loads and overlapping
seeds; they are not a speed comparison. The wide run supplies a table of simulated costs. A probe takes one row per
writer, up to eight, with no draft or copy rows. A previous full-width winner can be tried again even if a slowdown
hit during the first eight samples. The cap is 16 attempts per width until restart, including retries. See the
[scheduling rules](several-users.md) and [tests with injected timings](../crates/moe-draft/tests/probe.rs).

```sh
MOE_INTERPLAY_FROM=0 MOE_INTERPLAY_RUNS=20000 cargo test --locked -p moe-engine --test interplay -- --nocapture
```

For the second run, use this [test-only patch](verification/0.3.1/wide.diff) in a separate clean checkout. It changes
only the user selection, the cost settings and the counters printed by the test. The last line reverses it.

```sh
git apply --check docs/verification/0.3.1/wide.diff
git apply docs/verification/0.3.1/wide.diff
MOE_INTERPLAY_FROM=0 MOE_INTERPLAY_RUNS=5000 cargo test --locked -p moe-engine --test interplay \
  everything_at_once_keeps_every_answer -- --nocapture
git apply -R docs/verification/0.3.1/wide.diff
```

Repeating the wide run with the patch gave the same request and probe counts and passed again. Three event counts
changed by one: disk writes 35,917 to 35,918, disk reads 7,497 to 7,498 and continuations 41,439 to 41,440.
We also repeated the standard run from the release commit in a fresh build directory. All 20 tests passed, with
258,732 requests again. Disk writes changed from 99,298 to 99,297 and abandoned disk operations from 13,122 to
13,123. All other event counts matched. [Repeat counters](verification/0.3.1/repeats.json) are separate from the
totals above. Use a different `CARGO_TARGET_DIR` for each checkout to avoid reusing a patched test binary.

### Additional randomized checks

A separate test harness exercised the same engine code with a substitute model. These are [recorded results](verification/0.3.1/supplement.json),
not additional runs of the commands above. The harness is not bundled. We keep its counts out of the 354,198 requests.

| Clock and workload | First seed | Runs | Requests | Findings |
|---|---:|---:|---:|---:|
| Real threads and disk | 5,000 | 120 | 2,503 | 0 |
| Simulated clock, including slow passes and changes of policy | 1,000,300 | 6,000 | 96,802 | 0 |

A 300-run pilot missed the eight-writer probe and failed its coverage check. The longer run recorded 3,777 probes:
1,285 at width three, 142 at four, 1,727 at five, 492 at six, 93 at seven and 38 at eight. All produced measurements
on the simulated clock. In 103 engine instances a width was tried more than eight times. The per-engine event counts
overlap: a probe and a copy in the same engine need not occur in the same pass.

For a negative control we ran 1,500 scenarios per case on separate copies. The unchanged copy passed. The harness caught
all five injected faults: a late stop, a stalled resume, probing with a prompt waiting, unlimited probing and mixing
probe rows with drafts or copies. This does not test the Vulkan head or reproduce rounding differences on a GPU.

## Local checks and simulated starts

[Local summary](verification/0.3.1/checks.json), before GitHub Actions: formatting and Clippy passed. Linux x86-64
cross-compilation succeeded; it was not a Linux execution test. Cargo reported 1,714 passes and 19 ignored in the
workspace, and 71 passes in the separate reference run. Do **not** add these up as distinct computations. A test can
return early and still count as a pass. The local log had 304 lines starting with a skip marker, not necessarily
304 distinct tests. The Vulkan test for direct KV packing was one such skip. Panic messages from injected interruptions
in the read-ahead and reference tests were caught as intended.

| Users | Start cases | Switching cases |
|---:|---:|---:|
| 1 | 1,453 | 62 |
| 2 | 1,453 | 17 |
| 4 | 1,453 | 17 |
| 8 | 1,453 | 17 |
| Total | 5,812 | 113 |

Each group ran in three parts. The [join check](../.github/scripts/join-start-parts.sh) found each case in exactly
one part. The [driver](../crates/moe-cli/tests/rehearse.rs) records startup and switching without doing GPU math.
A case can require a refusal. These are not 5,812 successful loads of a large checkpoint.

The [tuning rehearsal](verification/0.3.1/tuning.json) completed all 82 scheduled items: 31 with one user and
17 each with two, four and eight. The data lists the steps covered and the kernel counts for each set of switches.
It checks transitions, not which setting is faster. To repeat it, run `moe rehearse --tune --users 1 --tekken
"$MOE_TINY_MODEL_DIR/tekken.json"` and repeat for 2, 4 and 8.

## What the smaller buffer buys

The compact layout removes unused space between expert products. Packing directly from KV pages can avoid a copy
but still needs the old buffer for new rows and fallback. Both options are off by default. Values below are bytes
from `moe serve --plan-only` for the Nano tensor shapes, not peak resident memory. The planner used checkpoint
metadata without running the model. Compare `device_bytes_needed`, not `heap_room_required` (which includes reserve).

| Profile and context | Control | Direct KV only | Compact experts only | Both |
|---|---:|---:|---:|---:|
| Script profile, 24,576 | 81,849,273,664 | 81,849,273,664 | 81,051,045,184 | 81,051,045,184 |
| Script profile, 65,536 | 84,745,985,344 | 84,745,985,344 | 83,947,756,864 | 83,947,756,864 |
| Plain, 24,576 | 83,822,096,544 | not tested | not tested | 82,941,292,704 |
| Plain, 65,536, chunk 12,288 | 85,611,282,592 | not tested | not tested | 84,562,706,592 |

- [32 plans](verification/0.3.1/plans.json): the first two rows use the [0.3.0 script profile](../scripts/radeon-8060s-all-0.3.0.json)
  with `expert_space`, `--pass-rule cost --join-prompts 8 --copy-blocks`, and 1, 2, 4 or 8 users. Each baseline is
  from 0.3.0 and matches 0.3.1 with the options omitted or both false. For each comparison we fixed `--hold` to the
  baseline's `held_conversations`. This keeps the planner from spending savings on extra slots. The totals were the
  same across user counts. All 40 compatibility comparisons matched and 20 invalid profile cases were rejected as
  expected. In particular 0.3.0 rejects either new key even when set to `false`.
- [Four fixed-weight plans](verification/0.3.1/plain.json): the other two rows use the built-in profile plus
  `prefill.even_rows`, without `expert_space`. The control and trial differ only in the two new prefill keys.
  The larger case crosses the 85,000,000,000-byte planning limit. That is not a guarantee of a successful start.
  With automatic weight selection the extra room **can change the weights and answers**. Use `--accuracy plain` on
  both sides and check `weight_bytes`. Do not compare the two profile families as if only the switches differed.

With the original checkpoint at `$MODEL` and `moe` on the path, repeat the fixed-weight comparison with the
[control](verification/0.3.1/control-profile.json) and [trial](verification/0.3.1/trial-profile.json):

```sh
for profile in control trial; do
  file="docs/verification/0.3.1/$profile-profile.json"
  moe serve --model "$MODEL" --device-profile "$file" --accuracy plain --plan-only
  moe serve --model "$MODEL" --device-profile "$file" --accuracy plain --plan-only \
    --users 8 --max-context 65536 --hold 1 --prefill-chunk 12288 --pass-rule cost --probe-widths
done
```

## Kernel inventory and coverage

The generator visited 1,014 settings. All 1,671 modules translated again to identical bytes. The 1,662 older entries
are unchanged; eight new entries implement the compact layout with `expert_space`, one packs KV runs. The new list
requires a matching cache even with the options off. [Module list](../crates/moe-cli/src/radeon-8060s.keys) ·
[Sources and compiler revisions](../crates/moe-cli/src/radeon-8060s.origin.json) · [How to rebuild](../crates/moe-cli/scripts/kernel_cache.py)

| CPU race checks, sites reached / listed | New entries | Full inventory |
|---|---:|---:|
| Workgroup memory | 280 / 280 | 24,086 / 25,038 |
| Barriers | 40 / 40 | 5,451 / 5,823 |
| Buffer accesses | 112 / 112 | 26,144 / 27,317 |

[Per-module records](verification/0.3.1/kernels.json) give `[reached, listed]` in each column. They count named
entries, not unique binaries: 1,271 distinct SHA-256 values. The checks reuse the latest result for identical bytes.
No race was found with the modeled inputs. Five older entries had at least one aborted workgroup case, 106 had an
aborted buffer case, and 174 showed a conflict only with artificially supplied addresses. No new entry had any of
these flags. **The checks are not exhaustive.** They do not model every driver, interleaving or legal input.

### Two independent layout checks on the CPU

- [Expert products](verification/0.3.1/layout.json): 16 comparisons of the first expert product with 24 modules,
  including the unsigned offset wrap when `expert_space` is off. We compared 128 rows at the beginning and five at
  the end of a 640-pair buffer. All 4,358,144 packed words matched. A one-word displacement was detected. Inputs and
  matrix operations were simulated. An earlier build exposed overlapping writes in an audit-only branch. The compact
  kernel no longer emits that copy and still rejects audit mode. Ordinary audit remains available.
- [KV packing](verification/0.3.1/direct-kv.json): CPU replay of the compiled modules with six prefix lengths from
  1 to 5,077, split into up to four runs. `cut` limits groups of 16 rows per piece. All 3,901,952 half-words matched
  in both dispatch orders; the guard after the output was unchanged. Each case detected a displaced source, omitted
  new rows and a removed run bound. The three `*_diff` control counts include changes to the guard if present.

**Alignment is a separate issue.** Four of the eight new expert variants, like their predecessors, have a 72-byte
stride without `even_rows`. That violates Vulkan VUID 08986. The four with `even_rows` use 80 bytes. Both fixed-weight
profiles above enable it. A match in a CPU replay does not settle driver behavior. See [device profile](device-profile.md).

## What still needs hardware

On a Vulkan implementation with a compiler or filled cache, `cargo test --locked -p moe-vk --test direct_kv -- --nocapture`
should print `0 words differ` for each case. A skip is not a result. Even a software Vulkan pass would not test the
cooperative matrix instructions on the target GPU. The detailed CPU replay and race records are evidence from the
release checks, not a bundled emulator.

On a Radeon, compare identical inputs, weights and options, changing one setting at a time. Check actual allocations,
output bits, fallback and time separately. For `direct_kv`, the first chunk has no old rows; look for `page_rows > 0`,
`kv_bytes_copied = 0` and no fallback in a later chunk of `--prefill-trace`. For `--probe-widths`, compare six writers
on a fresh start and after eight writers, and report `width_probes`. With `--copy-blocks`, scheduling and rounding
can change individual tokens. Keep private prompts and raw traces out of public reports.

Our test machine stopped under load. The cause is unknown. Do not put a machine you depend on under full load for
this test. See [testing precautions](help-us-test.md) and the [benchmark rules](methodology.md).
