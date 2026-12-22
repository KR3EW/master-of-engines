# Benchmark methodology

How speed and accuracy are measured for the leaderboard, and what makes a run valid.

> **Status: first draft, suite version 0.1, result format 0.3.** A first implementation of the benchmark tool exists
> as the crate `moe-bench` (binary `moe-bench`). It covers the speed scenarios through the HTTP interface and writes
> result files; where it differs from this specification, the section [The tool: moe-bench](#the-tool-moe-bench)
> says so. It has been run against an engine, but no result has been published yet. Every count, tolerance and
> threshold here is a starting value that has not been calibrated with real runs. The section
> [What will change](#what-will-change) lists what is still open.

Related documents: the submission and review rules in [leaderboard/README.md](../leaderboard/README.md), the privacy
rules of the tool in [bench-privacy.md](bench-privacy.md), the file format in
[leaderboard/schema/result-0.3.schema.json](../leaderboard/schema/result-0.3.schema.json), the model card and the
device profile in [formats/model-card.md](formats/model-card.md) and [formats/device-profile.md](formats/device-profile.md).
Files of format 0.2 stay readable and are shown unranked; format 0.1 is retired: its schema file stays in the
repository, files in it are no longer accepted.

## Principles

1. **Speed and accuracy belong together.** An engine can always get faster by computing something else: fewer
   experts, coarser numbers, an early exit, a cached answer. A speed number counts for the ranking only together with
   the measured deviation from the reference, measured **on the path the speed was measured on**, and with **every
   approximation switch named**. A result without measured accuracy is listed separately and is never confirmed.
2. **Median of all runs, not the best run.** Every counted run of a session is in the file.
3. **Measure the path people use.** Latency and concurrency are measured through the server interface, not through a
   separate benchmark code path.
4. **Same rules for every engine.** MoE gets no special treatment, and other engines are welcome.
5. **No total score.** A single number hides trade-offs. Every table shows every column and can be sorted by any of
   them.
6. **Nothing here proves a run took place.** The rules make cheating harder and easier to notice. What makes a number
   trustworthy is that other people reproduce it.

## Languages: compared in English

Every scenario is measured with English task texts, and **only the English series is ranked or compared with other
engines**. Other engines measure and publish their speed with English prompts. The speed of an engine that drafts
tokens depends on the text it writes, so only the same English texts make numbers comparable across engines.

The same tasks also exist in German, written for this suite (`bench/tasks.json`, `bench/system/`). A session can run
both (`moe-bench run --languages en,de`): all scenarios in English first, then all in German. The German results are
an additional, named series (`german-additional` in `bench/suite.json`). They are in the result file next to the
English ones, each scenario marked with its language, and the leaderboard page shows them per row, collapsed, with
the difference to English. They never change the order and never replace a missing English series: the validator
refuses a file without the English series of every mandatory scenario.

### Speed depends on the text

Engines that draft several tokens and verify them in one forward pass (multi-token prediction, lookup in the
prompt) commit more tokens per pass on text that is easy to predict. Copying a passage, code and English prose
usually give more tokens per pass than free prose in another language. The same engine on the same machine can
therefore show quite different rates for different tasks, and a rate is comparable only with a rate for **the same
texts**. That is why the suite fixes the texts for every engine, and why `moe-bench compare` runs two engines on the
same tasks in alternation.

A result can carry what explains such a rate, if the engine reports it: per scenario, `draft.tokens_per_pass`
(tokens committed per forward pass, 1 without drafting), `draft.acceptance_pct` (accepted divided by proposed draft
tokens) and `draft.pass_ms` (time per pass). These numbers are shown, not ranked.

## Precision tiers

| Tier | Meaning |
|---|---|
| `exact` | The engine computes what the reference implementation of the model vendor computes with the published weights. Nothing is pruned, shortened or approximated beyond that, and no approximation switch is set. Differences to the reference come only from floating-point arithmetic. This tier is the yardstick for all deviations. |
| `fast` | Anything else: weights converted to a smaller or faster representation, approximations, shortcuts. In MoE this is the default tier. Its deviation from `exact` is measured and published with every result. |

The tier is declared in `settings.tier`. The declaration is not taken on trust: the accuracy numbers in the same file
show what the engine actually did. Rankings never mix tiers.

For engines other than MoE the same definition applies: a run counts as `exact` only if the engine computes what the
vendor's reference computes and no approximation switch is set.

### Approximation switches

Several engines buy speed with approximations that their headline numbers do not mention: drafts are verified with 6
instead of 10 experts, the prompt is read with 8-bit weights and the answer is written with 4-bit weights, the output
head looks at a short list of candidates only. "Tier `fast`" alone does not say which of these were on.

Every result therefore lists, in `settings.approximations`, **every switch that was set in the session and can change
the output compared with tier `exact`**, each as a name and a value. Examples:

| Name | Example value | What it means |
|---|---|---|
| `trunk-precision-recipe` | name of the recipe | Which number format each tensor of the trunk uses |
| `draft-experts` | `6 of 10` | Drafted tokens are verified with fewer experts than the model has |
| `prefill-precision`, `decode-precision` | `8 bit`, `4 bit` | Reading the prompt computes with other weights than generating |
| `head-approximation` | `two-stage, 512 candidates` | The output head does not evaluate the whole vocabulary |

Rules:

- The list is mandatory. It is empty **if and only if** the tier is `exact`; the validator rejects a `fast` result
  with an empty list and an `exact` result with entries.
- Names are lower-case identifiers chosen by the engine; values are short plain text. The names of MoE's own switches
  are the ones its documentation uses. For another engine the submitter lists what the engine's settings and
  documentation say; if that cannot be found out, the entry `undeclared` with the value `unknown` says so openly.
- Two results belong to the same result group only if their lists are equal.
- The list is shown in every row of the leaderboard.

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
| accuracy | KL divergence, % | Deviation from the reference of tier `exact`, on the reading path and on the generating path, see below. | for the main ranking and for `confirmed`; a file may say `not-measured` |
| deterministic run | hash | Greedy generation with a challenge, see below. | yes |

"Planned" means: the scenario becomes mandatory as soon as the server exists. Until then a file without it is valid.

Time to first token and the rate of the remaining tokens are reported separately on purpose. Mixing them hides either
a slow start or a slow stream.

Not measured in suite 0.1: energy per token. The counters need administrator rights on most systems.

### The three numbers next to the long generation rate

The leaderboard page shows, for `decode-long`:

| Number | Meaning |
|---|---|
| Device bound | `bound [tok/s] = read bandwidth [10^9 bytes/s] × 10^9 / bytes per token`. The read bandwidth is the one measured on the machine (`device_profile.memory_read_gb_s` in the result file). The bytes per token are the bytes of weights the model reads to generate one token in one conversation without drafting, from the model card: for the precision recipe named in `trunk-precision-recipe` if the card states it, otherwise for the files as published. |
| Best known | The highest English median of the same model files, hardware class and tier among the results that count for a ranking. |
| This row | The value of the file, with its tier and the accuracy of the generating path in the same cell. |

The bound is the rate if reading the weights were the only cost. It is not a hard limit: an engine that stores
weights more compactly than the basis of the bound, or that commits several tokens per pass, can exceed it, which is
why the page names the basis. The bound is shown only when the model card lists exactly the model files of the
result (same SHA-256 values) and the result carries a measured read bandwidth.

### Statistics

For every scenario the file contains

- `runs`: every counted run, in order, at least five;
- `median`, `min`, `max` of those runs;
- `cv_pct`: the coefficient of variation in percent, that is the sample standard deviation (n − 1) divided by the
  mean, times 100.

A scenario with a coefficient of variation above 5 % is **noisy**. A noisy mandatory scenario keeps a result from
being confirmed.

## Accuracy

Accuracy is part of every result, including results of tier `exact`. The field `accuracy.status` says whether it was
measured:

| `accuracy.status` | Meaning | Where the result appears |
|---|---|---|
| `measured` | Reference, corpus and both paths below are in the file. | Normal tables; can become `confirmed`. |
| `not-measured` | The file carries no accuracy value at all. | A separate table, "accuracy not measured". It can be reproduced (`reproduced-1`) but **never reaches `confirmed`**, and it is never ranked against measured results. |

`not-measured` exists so that an engine can be measured through its HTTP interface at all, where output distributions
are not available. It is a statement about the file, not about the engine: the speed in such a file may have been
bought with anything.

### Two paths

Some engines compute differently when they read a prompt than when they generate: other weight precision, drafts
verified with fewer experts, an approximate output head that is only used while generating. Accuracy measured on the
reading path alone would miss exactly the approximations that make generation fast. A measured result therefore
reports both:

| Field | Path | How |
|---|---|---|
| `accuracy.prefill` | Reading | The engine reads each passage of the corpus in one piece, as it reads a prompt. The distributions of all positions are compared with the reference. |
| `accuracy.decode` | Generating | The engine produces the distributions token by token on its generating path, **configured exactly as in the speed scenarios**: with drafting on if it was on, with every approximation switch of the session. The tokens are forced to the corpus text, so the positions are the same as in the reference; what is compared is the distribution the engine would have sampled from at each step. |

1. For every supported model the project publishes a **reference**: the output distributions of the reference
   implementation, computed with the published weights in tier `exact`, on a fixed text corpus. The reference and the
   corpus are identified by SHA-256 (`reference_id`, `reference_sha256`, `corpus_sha256`).
2. The engine's own tooling computes the same positions on each path and compares. `moe-bench` does not do this
   itself: it has no access to output distributions through the HTTP interface (see below).
3. Per path the file reports
   - `kld_mean`: mean Kullback-Leibler divergence from the reference distribution,
   - `kld_p99`: its 99th percentile (optional),
   - `top1_agreement_pct`: how often the most likely token is the same,
   - `ppl_ratio`: perplexity of the engine divided by perplexity of the reference (optional),
   - `positions`: how many token positions were compared (at least 1024).

Planned size of the reference: 64 passages of 512 tokens, 32,768 positions. To keep the reference file small, it
stores the 64 most likely tokens per position and the remaining probability mass. The KL divergence computed from that
is an approximation, and it is the same approximation for every engine. The generating path is slower to measure; it
may use a published subset of the passages.

Results are compared only within the same model files (identical SHA-256). Different quantizations of a model are
different models as far as the leaderboard is concerned.

Starting thresholds:

| Case | Condition | Consequence |
|---|---|---|
| Every submission | `accuracy.status` present; if `measured`: both paths, and reference and corpus hashes are the published ones | otherwise invalid |
| Confirmation | `accuracy.status` is `measured` | a `not-measured` result is never confirmed |
| Reproduction | on each path: mean KL divergence within 0.0005 absolute, top-1 agreement within 0.2 percentage points | otherwise it does not count as a confirmation |
| Loss of quality | to be defined once reference values exist | results beyond the limit are listed in a separate table, not in the main ranking |

## Deterministic run and challenge

Purpose: show that the output is current and was really produced by the named engine and model files.

- A fixed prompt from the corpus plus a **challenge**, fixed seed, greedy sampling (temperature 0), 256 generated
  tokens.
- The file contains a SHA-256 of the output and says what was hashed (`determinism.kind`):
  - `token-ids`: the 256 token ids, which are then in the file too. This is the strong form: a difference shows at
    the exact token. `moe-server` sends the ids when a request asks with `return_token_ids: true`.
  - `text`: the generated text (the UTF-8 bytes of the reasoning text, one line feed, the answer text), for engines
    whose interface gives no token ids. The text itself is not in the file; the hash can be checked only by running
    the same engine again.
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
   waits until the start temperature is reached again, at most 120 seconds. `conditions.throttled` has three values:
   `true`, `false`, and `"unknown"` if the tool could not measure it. `unknown` is not a claim that nothing
   throttled; the page shows it. A result with `throttled: true` is never reproduced or confirmed.
8. **No caches across runs.** The prompt cache is off, and every prefill run starts from an empty state.
   **Clean window.** No request other than the benchmark's own may reach the engine while a series runs. A series
   during which a foreign request arrived is discarded and measured again. `moe-bench` checks `/health` before every
   run; where the engine keeps a request log, check it for requests without the tool's `X-Client-Request-Id`
   (`moe-bench-...`) in the time window of the series.
9. **No special treatment of the benchmark.** An engine must not recognise benchmark input and handle it differently.
   The changing challenge makes recognition harder.
10. **Complete session.** The tool counts aborted and repeated attempts of a session (`session.attempt_index`,
    `session.aborted_runs`).
11. **Disclose the switches.** All engine switches are in the file in normalised form. Any deviation from the engine's
    defaults sets `settings.tuned = true`. Every switch that can change the output is also in
    `settings.approximations` (see [Approximation switches](#approximation-switches)), whether it is a default or not.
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
- **Prompt size and how prompts are cut.** Prompts are cut from a handbook text by characters. With `--calibrate`
  the tool first measures characters per token with two one-token requests of different size that start at the
  same place of the handbook, counting the characters of every text of the request; what the endpoint adds around
  the texts (the chat template) is the only remaining overhead. Each prompt is then cut so that template, system
  text, nonce, task and handbook part together come to the nominal size: the other texts of that very request are
  subtracted before the handbook part is cut. Every language is calibrated on its own texts, because characters per
  token differ between languages. Single prompts still differ by a few percent, because text density varies. The
  real count of every run is in the detail report, and a run more than 10 % off its nominal size is flagged
  `prompt-size-off`.
- **A token that never appears as text.** Some engines open every answer with a marker (for example the start of
  the reasoning part) that is generated but never streamed as text. With one token allowed, as in the reading
  scenarios, the answer then has no visible token at all. If `usage` reports exactly one generated token and no text
  arrived, the arrival of the finish reason counts as the time of that token, and the run is marked
  `token-not-visible` (in the result file: `marks` of the scenario).
- **Cold reading.** Every prompt of a cold scenario begins with a nonce, and the handbook passage rotates from run to
  run. An engine cannot be told through this interface to switch its prompt cache off; the nonce makes a prefix cache
  miss instead.
- **Foreign load.** Before every run the tool asks `/health`; if it reports active or queued requests, the tool waits
  and, if the endpoint stays busy, flags the run. Without such a route, foreign load shows only as spread: a metric
  with a coefficient of variation above 5 % is `noisy`, single runs more than 15 % from the median are marked.
- **Failed runs** (error status, time limit, broken stream or missing required metrics) stop the session.
  A warm-up or counted run is never retried automatically.
- **Sampling.** Every scenario names its sampling preset in `bench/suite.json`, and the result file records it per
  scenario (`sampling_preset`). `greedy` is temperature 0. The vendor preset is the recommendation of the model
  vendor; for Mistral 5 Nano that is temperature 1.0, top-p 1.0, min-p 0.005 (`--vendor-sampling` replaces it). The
  seed is fixed. `--sampling-preset <name>` runs every scenario with one preset instead, for example generation with
  sampling; that measures something other than the suite, so such a session gets no leaderboard file. Engine-specific
  request fields (for example reasoning switches) are passed with `--extra-body`; the detail report lists their
  names.
- **Drafting counters.** If the final `usage` object of a response carries an object `draft` with the counters
  `passes`, `proposed_tokens` and `accepted_tokens`, the tool computes tokens per pass, the accepted share and the
  time per pass (the generating window divided by the passes after the first) and writes their medians as `draft`
  of the generating scenarios. This is not part of the OpenAI interface; an endpoint without it gets no draft
  statistics, and nothing is estimated.
- **Engine, device.** The manifest can name the kernel generation or compute path the engine reports
  (`engine.compute_path`, free text) and a measured device profile (`device_profile`: read bandwidth, power limit,
  driver). Both are optional; the device profile gives the page its bandwidth bound.

### Scenarios beyond the result format

Defined as data in `bench/suite.json`, with texts in `bench/` in English and German. These appear in the detail
report (`moe-bench-report-<label>.json`) only, because the result format has no place for them:

| Scenario | What it shows |
|---|---|
| `agent-prose`, `agent-code`, `agent-extract` | Tasks behind a system text of about 18,000 tokens, as an agent sends them all day. The warm-up reads the text cold (reported as `cold_read`); the counted runs find it cached and measure the generation rate in a long context. |
| `agent-copy` | Reproducing a section of the system text word for word. |
| `prefill-2k`, `prefill-18k` | Cold reading in further sizes. |
| `followup` | Several turns of one conversation: time to first token and reading rate from the second turn on, and the share of cached prompt tokens if the endpoint reports it. |
| `abort-recovery` | Closing the connection in the middle of a long answer, then the time to first token of the next request. |

`moe-bench compare` runs two endpoints in alternation, run by run (A B A B), and prints medians, ranges and the
ratio for every series; its verdict counts the English series only.

### Measuring an engine you use every day

A benchmark session sends hundreds of requests with prompts that no cache knows. An engine that keeps
conversations in memory (a prefix cache or a pool of held conversations) fills it with them and may push out the
conversations of its real users, who then wait for their prompts to be read again. If you measure the engine you
rely on, measure when nobody needs it, consider fewer runs of the large reading scenarios, and restart it or empty
its cache afterwards if it offers that.

### Not implemented yet

- `decode-long-tail`, `memory-peak-*`, `start-warm`, `start-cold`. The command `moe-bench ready` measures one start
  until the first one-token answer, but not as a scenario with repetitions.
- **Accuracy.** The tool does not measure it; it has no access to output distributions through this interface. The
  numbers for both paths come from the engine's own tooling through a manifest. Without them the result file says
  `accuracy.status: not-measured`.
- **Deterministic run.** It always uses the English prompt, also in a session that runs other languages, so that
  hashes of different sessions compare. The request asks for token ids (`return_token_ids: true`). If the endpoint sends 256 of them
  (a `token_ids` array in the chunk, the choice or the delta), the file has the kind `token-ids`. If the endpoint
  ignores the field, or refuses it (the request is then repeated without it), the file has the kind `text`. The
  request is sent twice to see whether the endpoint repeats itself; the answer to that is in the detail report.
- **Engine, model, settings and approximation switches** cannot be seen through an HTTP address. They are stated in
  the manifest (`moe-bench manifest-template`, `moe-bench hash`). A manifest without `settings.approximations` gets
  no result file: not declared is not the same as none.
- **Temperature and throttling** are not read; `conditions.throttled` is written as `"unknown"`. No waiting for the
  start temperature between scenarios.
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
| Trade quality for speed | accuracy on the reading and the generating path, every approximation switch named, no confirmation without measured accuracy | losses below the threshold; a switch that is not declared shows only as a deviation |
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
