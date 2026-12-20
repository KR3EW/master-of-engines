# Benchmark methodology

How speed and accuracy are measured for the leaderboard, and what makes a run valid.

> **Status: first draft, suite version 0.1.** A first implementation of the benchmark tool exists as the crate
> `moe-bench` (binary `moe-bench`). It covers the speed scenarios through the HTTP interface and writes result files;
> where it differs from this specification, the section [The tool: moe-bench](#the-tool-moe-bench) says so. No
> real engine has been measured with it yet. Every count, tolerance and threshold here is a starting value that has
> not been calibrated with real runs. The section [What will change](#what-will-change) lists what is still open.

Related documents: the submission and review rules in [leaderboard/README.md](../leaderboard/README.md), the privacy
rules of the tool in [bench-privacy.md](bench-privacy.md), the file format in
[leaderboard/schema/result-0.1.schema.json](../leaderboard/schema/result-0.1.schema.json).

## Principles

1. **Speed and accuracy belong together.** An engine can always get faster by computing something else: fewer
   experts, coarser numbers, an early exit, a cached answer. A speed number is only accepted together with the measured
   deviation from the reference.
2. **Median of all runs, not the best run.** Every counted run of a session is in the file.
3. **Measure the path people use.** Latency and concurrency are measured through the server interface, not through a
   separate benchmark code path.
4. **Same rules for every engine.** MoE gets no special treatment, and other engines are welcome.
5. **No total score.** A single number hides trade-offs. Every table shows every column and can be sorted by any of
   them.
6. **Nothing here proves a run took place.** The rules make cheating harder and easier to notice. What makes a number
   trustworthy is that other people reproduce it.

## Precision tiers

| Tier | Meaning |
|---|---|
| `exact` | The engine computes with the weights exactly as the model vendor published them. Nothing is re-quantized, pruned or approximated. Differences to the reference come only from floating-point arithmetic. This tier is the yardstick for all deviations. |
| `fast` | Anything else: weights converted to a smaller or faster representation, approximations, shortcuts. In MoE this is the default tier. Its deviation from `exact` is measured and published with every result. |

The tier is declared in `settings.tier`. The declaration is not taken on trust: the accuracy numbers in the same file
show what the engine actually did. Rankings never mix tiers.

For engines other than MoE the same definition applies: a run counts as `exact` only if the engine evaluates the
published weights without conversion.

## What is measured

All scenarios use fixed prompts from a published text corpus. Token counts refer to the model's own tokenizer.

| Scenario | Unit | Definition | Mandatory |
|---|---|---|---|
| `decode-short` | tok/s | 512 prompt tokens, 128 generated tokens. Rate of the generated tokens without the first one. | yes |
| `decode-long` | tok/s | 512 prompt tokens, 2048 generated tokens. | yes |
| `decode-long-tail` | tok/s | Rate of the last 256 tokens of `decode-long` (shows the decline as the context grows). | no |
| `prefill-512` | tok/s | Processing 512 prompt tokens from an empty state, no cache. | yes |
| `prefill-8k` | tok/s | Processing 8192 prompt tokens from an empty state, no cache. | yes |
| `ttft-chat` | ms | 1024-token chat prompt through the server interface, empty state: time from sending the request to the first generated token. | planned |
| `parallel-4-total`, `parallel-16-total` | tok/s | 4 or 16 simultaneous conversations, each 256 prompt tokens and 256 generated tokens: total rate. | no |
| `parallel-4-stream`, `parallel-16-stream` | tok/s | The same runs: median rate per conversation. | no |
| `parallel-4-ttft-p95`, `parallel-16-ttft-p95` | ms | The same runs: 95th percentile of the time to the first token. | no |
| `memory-peak-rss`, `memory-peak-gpu` | MiB | Peak process memory and peak graphics memory during `decode-long` and `prefill-8k`. | no |
| `start-warm` | ms | Process start until the first answered one-token request, model files in the page cache. | no |
| `start-cold` | ms | The same with an emptied page cache. Needs administrator rights; left out otherwise. | no |
| accuracy | KL divergence, % | Deviation from the reference of tier `exact`, see below. | yes |
| deterministic run | hash | Greedy generation with a challenge, see below. | yes |

"Planned" means: the scenario becomes mandatory as soon as the server exists. Until then a file without it is valid.

Time to first token and the rate of the remaining tokens are reported separately on purpose. Mixing them hides either
a slow start or a slow stream.

Not measured in suite 0.1: energy per token. The counters need administrator rights on most systems.

### Statistics

For every scenario the file contains

- `runs`: every counted run, in order, at least five;
- `median`, `min`, `max` of those runs;
- `cv_pct`: the coefficient of variation in percent, that is the sample standard deviation (n − 1) divided by the
  mean, times 100.

A scenario with a coefficient of variation above 5 % is **noisy**. A noisy mandatory scenario keeps a result from
being confirmed.

## Accuracy

Accuracy is mandatory for every result, including results of tier `exact`.

1. For every supported model the project publishes a **reference**: the output distributions of the reference
   implementation, computed with the published weights in tier `exact`, on a fixed text corpus. The reference and the
   corpus are identified by SHA-256.
2. The benchmark tool computes the same positions with the engine, tier and model files under test and compares.
3. The file reports
   - `kld_mean`: mean Kullback-Leibler divergence from the reference distribution,
   - `kld_p99`: its 99th percentile (optional),
   - `top1_agreement_pct`: how often the most likely token is the same,
   - `ppl_ratio`: perplexity of the engine divided by perplexity of the reference (optional),
   - `positions`: how many token positions were compared.

Planned size of the reference: 64 passages of 512 tokens, 32,768 positions. To keep the reference file small, it
stores the 64 most likely tokens per position and the remaining probability mass. The KL divergence computed from that
is an approximation, and it is the same approximation for every engine.

Results are compared only within the same model files (identical SHA-256). Different quantizations of a model are
different models as far as the leaderboard is concerned.

Starting thresholds:

| Case | Condition | Consequence |
|---|---|---|
| Every submission | accuracy present; reference and corpus hashes are the published ones | otherwise invalid |
| Reproduction | mean KL divergence within 0.0005 absolute, top-1 agreement within 0.2 percentage points | otherwise it does not count as a confirmation |
| Loss of quality | to be defined once reference values exist | results beyond the limit are listed in a separate table, not in the main ranking |

## Deterministic run and challenge

Purpose: show that the output is current and was really produced by the named engine and model files.

- A fixed prompt from the corpus plus a **challenge**, fixed seed, greedy sampling (temperature 0), 256 generated
  tokens.
- The file contains the 256 token ids and their SHA-256.
- The challenge is the current commit hash of the `main` branch of this repository. You fetch it yourself, for example
  with `git ls-remote`, and pass it to the tool. The tool opens no network connection for it.
- A submission is accepted if the challenge is a commit of `main` and not older than 14 days.

What this achieves: old output cannot be reused, and anyone with the same binary, model files and backend can
recompute the token sequence.

What it does not achieve: it proves nothing about the timings. Someone who really runs the engine can still invent the
speed. Only reproduction by others helps against that.

Limit: floating-point results can differ in the last digits between driver versions and backends, and a greedy
sequence can then diverge after some tokens. Rule: identical binary, model files, backend and driver major version
must give the identical hash. If only the driver differs, the page shows the length of the common prefix and marks the
result as "output differs"; it is not rejected.

## Rules for a valid run

1. **Quiet system.** Before starting, the tool measures the base load for 10 seconds. Above 5 % CPU load, or with
   other load on the GPU, it stops. It can be forced to continue and then records `conditions.quiet = false`; such a
   file is never confirmed.
2. **Power.** Battery operation is detected and recorded, as are the power profile and the CPU governor.
3. **Warm-up.** One warm-up run per scenario, which does not count.
4. **Repetitions.** Five counted runs per scenario.
5. **Median.** The reported value is the median of the counted runs, next to minimum, maximum and all raw values.
6. **Spread.** A coefficient of variation above 5 % marks the scenario as noisy.
7. **Temperature.** Temperature before and after and detected throttling are recorded. Between scenarios the tool
   waits until the start temperature is reached again, at most 120 seconds.
8. **No caches across runs.** The prompt cache is off, and every prefill run starts from an empty state.
9. **No special treatment of the benchmark.** An engine must not recognise benchmark input and handle it differently.
   The changing challenge makes recognition harder.
10. **Complete session.** The tool counts aborted and repeated attempts of a session (`session.attempt_index`,
    `session.aborted_runs`).
11. **Disclose the switches.** All engine switches are in the file in normalised form. Any deviation from the engine's
    defaults sets `settings.tuned = true`.
12. **Comparison run.** The first submission of an account for a hardware class includes a run of a comparison engine
    on the same device, as a file of its own. The ratio of the two is more stable across devices than the absolute
    value.

## Classes

Results are ranked only within the same combination of the following classes.

### Hardware class

`hardware.class_id` names the processor or system-on-chip family, the memory size and nothing more, in the form
`<vendor>-<chip>-<memory>g`, for example `amd-strix-halo-128g`. The first classes will be the AMD Strix Point, Strix
Halo and Gorgon variants by memory size. New classes are proposed in Discussions.

On machines with integrated graphics the speed depends strongly on memory type, speed and channel count, and drivers,
operating system and board change the values too. These are recorded and shown. If results within a class fall apart
along such a property, the class is split.

The hardware section describes a class of machines, never one machine: no serial numbers, no host name, no unique
identifiers. See [bench-privacy.md](bench-privacy.md).

### Model class

Model name, format, and bindingly the SHA-256 values of the files. Only checkpoints that are publicly available count;
the file names the public repository and revision. The first model is Mistral 5 Nano.

### Engine class

| Class | Meaning |
|---|---|
| MoE, official build | The binary hash belongs to a release of this project. |
| MoE, own build | Built from a named commit; the hash is not known to the project. Allowed, and marked. |
| Other engine | Measured through an adapter of the benchmark tool. |

### Configuration class

Default settings of the engine, or tuned (`settings.tuned = true`). The two are listed separately.

## Versions

- `schema_version` is the version of the file format.
- `tool.suite_version` is the version of scenarios, corpus and rules. Results are comparable only within the same
  suite version. A new suite version does not make old results invalid, but outdated. It will change rarely and be
  announced in Discussions first.

## The tool: moe-bench

`moe-bench` measures any OpenAI-compatible address: MoE itself and other engines, with the same tasks and the same
code. It talks to `/v1/chat/completions` with a stream and, if offered, to `/health`. `moe-bench --help` describes the
commands. This section states how the first implementation reads the rules above, and where it falls short of them.

### How the numbers are taken

- **Clock.** Every stream chunk gets a time stamp from the monotonic clock, relative to the moment the request is
  handed to the HTTP client. Each request carries its own `X-Client-Request-Id`.
- **Token counts come from the endpoint** (`usage` in the stream). The tool has no tokenizer and never estimates. A
  response without `usage` yields times but no rates, and the run is flagged `no-usage`.
- **Generation rate** (`decode-*`): generated tokens minus one, divided by the time from the first to the last token.
  Reasoning tokens count as generated tokens.
- **Reading rate** (`prefill-*`): prompt tokens divided by the time from sending the request to the first token. This
  includes the network and the first generated token. All `decode-*` and `prefill-*` scenarios go through the server
  interface too, not only `ttft-chat` and `parallel-*`.
- **Time to first token**: to the first token of any kind. The detail report also has the first reasoning token and
  the first content token separately.
- **Parallel conversations**: total rate is all generated tokens divided by the time from the first request sent to
  the last token received; rate per conversation is the median of the single rates; the 95th percentile uses the
  nearest-rank method.
- **Prompt size is nominal.** Prompts are cut from a handbook text by characters. With `--calibrate` the tool first
  measures characters per token with two one-token requests; single prompts still differ by a few percent, because
  text density varies. The real count of every run is in the detail report, and a run more than 10 % off its nominal
  size is flagged `prompt-size-off`.
- **Cold reading.** Every prompt of a cold scenario begins with a nonce, and the handbook passage rotates from run to
  run. An engine cannot be told through this interface to switch its prompt cache off; the nonce makes a prefix cache
  miss instead.
- **Foreign load.** Before every run the tool asks `/health`; if it reports active or queued requests, the tool waits
  and, if the endpoint stays busy, flags the run. Without such a route, foreign load shows only as spread: a metric
  with a coefficient of variation above 5 % is `noisy`, single runs more than 15 % from the median are marked.
- **Failed runs** (error status, time limit, broken stream, missing token counts) are repeated once and counted in
  `session.aborted_runs`.
- **Sampling.** `greedy` is temperature 0. The vendor preset is temperature 1.0 with top-p 0.95. The seed is fixed.
  Engine-specific request fields (for example reasoning switches) are passed with `--extra-body`; the detail report
  lists their names.

### Scenarios beyond the result format

Defined as data in `bench/suite.json`, with texts in `bench/` in English and German. These appear in the detail
report (`moe-bench-report-<label>.json`) only, because format 0.1 has no place for them:

| Scenario | What it shows |
|---|---|
| `agent-prose`, `agent-code`, `agent-extract` | Tasks behind a system text of about 18,000 tokens, as an agent sends them all day. The warm-up reads the text cold (reported as `cold_read`); the counted runs find it cached and measure the generation rate in a long context. |
| `agent-copy` | Reproducing a section of the system text word for word. |
| `prefill-2k`, `prefill-18k` | Cold reading in further sizes. |
| `followup` | Several turns of one conversation: time to first token and reading rate from the second turn on, and the share of cached prompt tokens if the endpoint reports it. |
| `abort-recovery` | Closing the connection in the middle of a long answer, then the time to first token of the next request. |

`moe-bench compare` runs two endpoints in alternation, run by run (A B A B), and prints medians, ranges and the ratio.

### Not implemented yet

- `decode-long-tail`, `memory-peak-*`, `start-warm`, `start-cold`. The command `moe-bench ready` measures one start
  until the first one-token answer, but not as a scenario with repetitions.
- **Accuracy.** The tool does not measure it; it has no access to output distributions through this interface. The
  numbers come from the engine's own tooling through a manifest. Without them no result file is written: the format
  cannot say "not measured".
- **Deterministic run.** The 256 token ids are taken from the stream if the endpoint sends them (a `token_ids` array
  in the chunk, the choice or the delta). Otherwise only a hash of the text goes into the detail report and no result
  file is written. The request is sent twice to see whether the endpoint repeats itself.
- **Engine, model and settings** cannot be seen through an HTTP address. They are stated in the manifest
  (`moe-bench manifest-template`, `moe-bench hash`).
- **Temperature and throttling** are not read; `conditions.throttled` is always written as `false`, which is a claim
  the tool cannot back yet. No waiting for the start temperature between scenarios.
- **Base load** is the load of the machine the tool runs on: two samples of `/proc/stat` on Linux, the one-minute
  load average on macOS. If the engine runs on another machine, describe that machine there with `moe-bench machine`
  and pass the file.
- **Self-check.** Before anything is written, every string is compared with the patterns of the validator and with
  the host name and user name of the machine. The tool reads those two names for this comparison only and never
  stores or prints them.

## What this method cannot do

| Attack | Countermeasure | What remains |
|---|---|---|
| Invent numbers | reproduction by other accounts, challenge, comparison run | single devices stay unconfirmed |
| Pick the best run | raw runs, median, session counters | several sessions, only the best submitted: noticed only on reproduction |
| Recognise the benchmark | forbidden, changing challenge, measurement through the real server interface | recognition by the shape of the requests |
| Trade quality for speed | accuracy is mandatory | losses below the threshold |
| Caches | prompt cache off, empty state per run | none known |
| A different binary than stated | binary hash, comparison with release hashes | own builds are verifiable only by reproduction |
| Misstate the hardware | recorded memory properties, tuned class | self-declared stays self-declared |
| Several accounts of one person | minimum account age, review, disputes | patient attackers |
| A malicious file | strict schema, size limit, files are never executed | none known |
| The project favours its own engine | same rules, public validator, open data, disputes | trust takes time |

## What will change

This list is the honest state of the draft.

- **`moe-bench` is a first implementation.** Command names, switches and the exact prompts can still change, and the
  gaps listed under [Not implemented yet](#not-implemented-yet) are open. Expect a new suite version when they close.
- **The corpus and the references do not exist yet.** Their size (64 passages of 512 tokens, 64 tokens per position)
  is a plan.
- **Thresholds are uncalibrated:** the 5 % limits for base load and spread, the tolerances, the 14-day window, the
  number of runs.
- **The threshold for "loss of quality"** between tiers and between engines is not defined yet.
- **The comparison engine** per model is not decided.
- **`ttft-chat` and the `parallel-*` scenarios** depend on the server, which comes with 0.1.0.
- **Hardware classes** will be defined with the first submissions.
- **Energy per token** may be added later.
