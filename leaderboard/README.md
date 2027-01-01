# Leaderboard

Benchmark results for MoE and for other engines, as plain JSON files in this repository, checked by the community.

> **Status: no results yet.** The file format, the validator and the rules are published first so that they can be
> reviewed before any number appears. Result files are written by the benchmark tool `moe-bench` (crate
> `crates/moe-bench`), which exists in a first implementation; no result has been submitted yet. All tolerances
> and thresholds below are starting values and have not been calibrated with real runs.
>
> **Format 0.4 is the current format.** Files of the formats 0.3 and 0.2 stay valid and are shown, unranked: 0.3 does
> not state where the tokens came from and under which conditions the session ran, 0.2 does not record the language of
> the tasks. New submissions must use 0.4. Files of format 0.1 are no longer accepted. What changed is listed under
> [Format 0.4](#format-04), [Format 0.3](#format-03) and [Format 0.2](#format-02).

How the numbers are measured is described in [docs/methodology.md](../docs/methodology.md). What the benchmark tool
records about a machine, and what it never records, is in [docs/bench-privacy.md](../docs/bench-privacy.md).

## Why it works this way

No public leaderboard can prove that a benchmark run really took place. A file with invented numbers looks exactly like
an honest one. The only protection that holds is independent repetition. Therefore:

- A valid file is merely **submitted**. It counts as **confirmed** only after two other GitHub accounts have measured
  the same thing on the same hardware class and landed within the tolerance.
- **Speed without accuracy does not count.** A file states how far the output deviates from the reference of the tier
  `exact`, separately for reading a prompt and for generating, or it says openly that accuracy was not measured. A
  file without measured accuracy is listed in a table of its own and can never be confirmed.
- **Every approximation is named.** Each file lists every switch that can change the output compared with the tier
  `exact`, and each row of the leaderboard shows that list.
- Every file contains **all raw runs** of the session. The leaderboard shows the median, never the best run.
- **Ranked in English.** Every scenario names the language of its task texts. Only the English series is ranked and
  compared with other engines; series in other languages, such as German, are shown as additional information.
- MoE and other engines are measured **under the same rules**. If you think an engine is shown unfairly, open a
  dispute or send a corrected result.

## What is in this directory

| Path | Content |
|---|---|
| `schema/result-0.4.schema.json` | The file format (JSON Schema 2020-12). Unknown fields are rejected. |
| `schema/result-0.3.schema.json`, `schema/result-0.2.schema.json` | The previous formats. Files in them stay valid and are shown unranked; new submissions use 0.4. |
| `schema/result-0.1.schema.json` | The retired first format, kept for reference. Files in it are refused. |
| `schema/model-card-0.1.schema.json`, `schema/device-profile-0.1.schema.json` | Model card and device profile, see [docs/formats/](../docs/formats/). |
| `models/` | Model cards, one per model: `models/<model>.json`. The page takes the bytes per token for the bandwidth bound from here. |
| `tools/validate.py` | The validator for result files. Python standard library only. |
| `tools/validate_formats.py` | The validator for model cards and device profiles. Python standard library only. |
| `tools/build_site.py` | Builds the page from `results/`, `models/`, three files under `docs/` (comparison, accuracy, expected speed) and the section on checks in the README. Python standard library only. |
| `tools/front.py`, `tools/site.css` | The upper part of the page with the charts, and the style of all of it. |
| `tools/tests/` | Tests and synthetic example files, valid and invalid. The examples are not measurements. |
| `results/` | The result files: `results/<class_id>/<model>/<engine>/<YYYYMMDD>-<result_id>.json` |
| `LICENSE` | CC0 1.0 for the result files. |

## Submitting a result

1. **Measure.** Run the benchmark tool as described in the methodology. It writes one JSON file and uploads nothing.
2. **Look at the file.** It is short enough to read. It must not contain anything you do not want to publish. The only
   personal identifier is your GitHub account name, which you pass to the tool yourself.
3. **Check it locally** (optional, needs Python 3.9 or newer and nothing else):

   ```sh
   python3 leaderboard/tools/validate.py --submission --expect-submitter <your-account> <file>
   ```

4. **Submit**, in one of two ways:
   - **Pull request (preferred).** Put the file at
     `leaderboard/results/<class_id>/<model>/<engine>/<YYYYMMDD>-<result_id>.json`. The four parts of the path must
     match `hardware.class_id`, `model.name`, `engine.name` and the date and `result_id` in the file. The pull request
     must contain this one kind of change only: new files under `leaderboard/results/`.
   - **Issue form "Benchmark submission".** Paste the file. A maintainer validates it and commits it with your account
     named as the submitter.
5. **Automatic check.** A workflow validates the new files and reports the result on the pull request.
6. **Merge.** A maintainer checks again, independently of the workflow, and merges.

### What the check looks at

- The file is strict JSON, UTF-8, at most 256 KiB, a regular file with the right name in the right directory.
- It matches the schema. No unknown fields, anywhere.
- Statistics match the raw runs; hashes match what they are computed from; the identifier matches the content.
- Values are plausible (units, mandatory scenarios with an English series, thread counts, memory, dates, draft
  statistics only on scenarios that generate).
- The parts of the format fit together: measured accuracy has its reference and both paths, accuracy that is not
  measured carries no values; the list of approximation switches is empty exactly for the tier `exact`; a
  determinism hash over token ids comes with the ids, one over text without them.
- What stands next to a speed adds up: the origins of the tokens to the generated tokens, reasoning and answer to the
  same number, read and reused prompt tokens to the prompt. A cold reading scenario reused at most 5 % of its prompt,
  no token came from lookup if lookup is stated as off, users that hardly wrote at the same time are marked, and
  `settings.computes_full_model` agrees with the kinds of the approximation switches.
- No string looks like private data: private network addresses, home-directory or system paths, local host names, MAC
  addresses, mail addresses, URLs, invisible characters.
- For a new submission: the format is the current one, the state is `submitted`, `submission.github` is the account
  that opened the pull request, the
  session is not older than 30 days, and the challenge is a commit of `main` that is not older than 14 days.

The validator never executes anything from a result file, and its messages never repeat a value from the file. They
name the position and the rule.

The workflow is feedback for honest submitters, not a security boundary: a pull request could change the workflow
itself. The boundary is the maintainer's check before merging, with the validator from `main`, and the fact that every
file on `main` is validated again on every change.

### Derived fields

So that every implementation computes the same values, the derived fields are defined over text only:

- `determinism.sequence_sha256` with `determinism.kind` = `token-ids`: SHA-256 of the token ids written as decimal
  numbers joined by commas, without spaces (`"17,4021,9"`). The validator recomputes it from `token_ids`.
- `determinism.sequence_sha256` with `determinism.kind` = `text`: SHA-256 of the UTF-8 bytes of the reasoning text,
  one line feed, and the answer text (the line feed is there even without reasoning). The text is not in the file, so
  the validator cannot recompute this hash; a reproduction can.
- `result_id`: the first 12 hexadecimal digits of the SHA-256 of these values joined by line feeds: the literal
  `moe-result`, `schema_version`, `created_utc`, `submission.github` in lower case, `challenge.value`, `engine.name`,
  `engine.version`, `engine.binary_sha256`, the `sha256` of every model file in the listed order,
  `hardware.class_id`, `settings.tier`, one value `name=value` for every entry of `settings.approximations` in the
  listed order, `determinism.kind`, `determinism.sequence_sha256`. From format 0.4 also `settings.rounding_class`,
  `settings.context_lookup` and `conditions.power_limit_w` (a decimal number, or `unknown`), because sessions that
  differ only in these can produce the same output.

  The identifier names the file and detects duplicates. It is not a signature and does not protect the measurements.
- `median`, `min`, `max`: of the raw `runs`. `cv_pct`: sample standard deviation (n − 1) divided by the mean, times 100.
  Reported values may be rounded; the validator accepts a deviation of 0.1 % or 0.001, whichever is larger.

## Format 0.4

Format 0.4 replaces 0.3 for new submissions. It states next to every speed what the speed is made of. What an endpoint
does not report is written as `not-reported`, never as zero. Definitions are in
[docs/methodology.md](../docs/methodology.md); the changes:

| Field | Mandatory | Content |
|---|---|---|
| `scenarios[].origin` | on `decode-*` and `parallel-*-total` | generated tokens, and of those `mtp` (draft head), `lookup` (copied from the context) and `normal`, summed over the counted runs; or `not-reported` |
| `scenarios[].writing` | on `decode-*` | tokens and rate of `reasoning` and of `answer`; or `not-reported` |
| `scenarios[].reading` | on `prefill-*` | `prompt`, `cold` and `reused` tokens and `effective_tok_s`; or `not-reported`. The value of the scenario counts cold tokens only. |
| `scenarios[].users` | on `parallel-*-total` | number of users, and per run the seconds in which all of them wrote |
| `scenarios[].id` | | new: `parallel-2-*` and `parallel-8-*`; `parallel-*-writing` (sum while anybody wrote) and `parallel-*-slowest` |
| `scenarios[].marks` | | new: `short-window`, `not-simultaneous` |
| `conditions.power_limit_w` | yes | whole watts, or `unknown` (then never `confirmed`) |
| `settings.rounding_class` | yes | the name the engine gives to its arithmetic, or `unknown` |
| `settings.context_lookup` | yes | `on`, `off` or `not-reported` |
| `settings.computes_full_model` | yes | `false` if experts or layers are left out anywhere, `true` if not, or `unknown` |
| `settings.approximations[].kind` | yes | `number-format`, `skipped-experts`, `skipped-layers`, `output-head`, `other` or `unknown` |
| `scenarios` | | at most 128 |

```json
{"id": "decode-long", "language": "en", "unit": "tok/s", "sampling_preset": "greedy", "warmup_runs": 1,
 "runs": [9.8, 9.9, 9.7, 9.9, 9.8], "median": 9.8, "min": 9.7, "max": 9.9, "cv_pct": 0.852,
 "origin": {"generated": 10240, "mtp": 4000, "lookup": 600, "normal": 5640},
 "writing": {"reasoning": {"tokens": 3000, "tok_s": 9.2}, "answer": {"tokens": 7240, "tok_s": 10.1}}}
```

The numbers above are synthetic, like every example file.

## Format 0.3

Format 0.3 replaced 0.2. Files of format 0.2 stay valid, are shown in a table of their own and are
not ranked, because they do not say in which language their tasks were written. The changes:

| Field | 0.2 | 0.3 |
|---|---|---|
| `scenarios[].language` | – | **mandatory**, two-letter code. A scenario may appear once per language. The English series (`en`) of every mandatory scenario must be present; it is the only one that is ranked. |
| `scenarios[].sampling_preset` | – | optional: the preset of the suite the scenario used (`greedy`, `vendor`) |
| `scenarios[].marks` | – | optional: `token-not-visible` if a single generated token never appeared as text and was timed at the finish reason |
| `scenarios[].draft` | – | optional, for engines that draft tokens, if the engine reports it: `tokens_per_pass`, `acceptance_pct`, `pass_ms`; only on scenarios that generate |
| `engine.compute_path` | – | optional, free: the kernel generation or compute path the engine reports. Does not enter `result_id` or the result group. |
| `device_profile` | – | optional: `memory_read_gb_s` (measured, mandatory in the block), `memory_read_method`, `power_limit_w`, `driver`. No serial numbers, host names or user names. |
| `scenarios` | at most 32 | at most 96 (one entry per scenario and language) |
| Submission | 0.2 accepted | only 0.3 accepted as new; 0.2 files on `main` stay valid |

```json
"scenarios": [
  {"id": "decode-long", "language": "en", "unit": "tok/s", "sampling_preset": "greedy", "warmup_runs": 1,
   "runs": [9.8, 9.9, 9.7, 9.9, 9.8], "median": 9.8, "min": 9.7, "max": 9.9, "cv_pct": 0.852,
   "draft": {"tokens_per_pass": 1.9, "acceptance_pct": 76.0, "pass_ms": 193.9}},
  {"id": "decode-long", "language": "de", "unit": "tok/s", "sampling_preset": "greedy", "warmup_runs": 1,
   "runs": [9.4, 9.5, 9.3, 9.5, 9.4], "median": 9.4, "min": 9.3, "max": 9.5, "cv_pct": 0.888,
   "draft": {"tokens_per_pass": 1.8}}
],
"device_profile": {"memory_read_gb_s": 200.0, "power_limit_w": 120}
```

The numbers above are synthetic, like every example file.

## Format 0.2

Format 0.2 replaced 0.1. The reasons are in [docs/methodology.md](../docs/methodology.md); the changes are:

1. **Accuracy may be `not-measured`.** `accuracy.status` is `measured` or `not-measured`. A file with
   `not-measured` is valid, appears in a separate table and can never reach the state `confirmed`.
2. **The determinism hash says what it covers.** `determinism.kind` is `token-ids` (the 256 ids are in the file) or
   `text` (for engines whose interface gives no token ids).
3. **Approximation switches are mandatory.** `settings.approximations` lists every switch that can change the output
   compared with the tier `exact`, each with `name` and `value`. The list is empty if and only if the tier is `exact`.
4. **Accuracy on two paths.** With `measured`, `accuracy.prefill` (reading a prompt) and `accuracy.decode`
   (generating, with drafting and every switch as in the speed scenarios) are both mandatory, because some engines
   compute differently when they generate than when they read.
5. **`conditions.throttled` has three values:** `true`, `false` or `"unknown"`.

```json
"settings": {
  "tier": "fast",
  "approximations": [
    {"name": "trunk-precision-recipe", "value": "example-w8"},
    {"name": "draft-experts", "value": "6 of 10"}
  ],
  ...
},
"accuracy": {
  "status": "measured",
  "reference_tier": "exact", "reference_id": "...", "reference_sha256": "...", "corpus_sha256": "...",
  "prefill": {"positions": 32768, "kld_mean": 0.0123, "top1_agreement_pct": 97.5},
  "decode":  {"positions": 8192,  "kld_mean": 0.0456, "top1_agreement_pct": 94.25}
},
"determinism": {"prompt_id": "...", "seed": 20261220, "sampler": "greedy", "n_tokens": 256,
                "kind": "token-ids", "sequence_sha256": "...", "token_ids": [ ... ]}
```

Complete examples, valid and invalid, are in `tools/tests/examples/`. They are synthetic, not measurements.

## States

Every file carries its state in `submission.state`. A new file is always `submitted`. Only maintainers change the
state, and it is the only field that ever changes after a file has been merged. A correction is a new file.

| State | Meaning | Shown |
|---|---|---|
| `submitted` | A valid file on `main`. Nobody else has reproduced it. | grey, "not independently confirmed" |
| `reproduced-1` | One other account is within the tolerance. | grey, "1 of 2" |
| `confirmed` | Two other accounts are within the tolerance: three independent accounts in total. Only possible with measured accuracy. | main ranking |
| `disputed` | An open dispute refers to this file. | marked, stays visible |
| `withdrawn` | A dispute succeeded, or the submitter withdrew the result. | archive only; the file stays |

Three categories are computed when the page is built and are not stored in the files: **single device** (see below),
**accuracy not measured** (`accuracy.status` is `not-measured`; a table of its own) and **outdated** (the file belongs
to an older suite version).

Why two further accounts and not one: two people can agree on a number too easily. Why not more: the hardware is rare
and the community is young.

### What counts as a reproduction

A reproduction is an ordinary submission. It counts for an earlier result if both belong to the same **result group**
(compared on the English series):

- the same hardware class,
- the same model files (identical SHA-256 values),
- the same engine and exact engine version,
- the same backend and the same tier (`exact` or `fast`),
- the same list of approximation switches (`settings.approximations`),
- the same rounding class, the same setting of the context lookup and the same power limit,
- the same configuration class (default settings or tuned),
- the same suite version.

A confirming account

- is not the submitter's account,
- was at least 90 days old when it submitted,
- counts once per result group,
- has not been excluded after proven deception.

A file can only reach `reproduced-1` or `confirmed` if the session ran on a quiet system, `conditions.throttled` is
not `true`, and none of the mandatory scenarios was noisy (coefficient of variation above 5 %). `throttled:
"unknown"` does not block a state; the page shows it in the row. A file with `accuracy.status: not-measured` can
reach `reproduced-1` (its speed was reproduced) and never `confirmed`.

For the first place of a ranking, at least one confirmation must carry a challenge that is newer than the original
submission.

## Tolerances

The median of each scenario is compared with the median of the medians of the group.

| Quantity | Tolerance |
|---|---|
| `decode-*`, `prefill-*`, `parallel-*-total`, `parallel-*-writing`, `parallel-*-stream`, `parallel-*-slowest` | ± 5 % |
| `ttft-chat`, `parallel-*-ttft-p95`, `start-*` | ± 10 % |
| `memory-peak-*` | ± 5 % |
| accuracy, on each of the two paths | mean KL divergence ± 0.0005 absolute, top-1 agreement ± 0.2 percentage points |
| deterministic run | identical hash of the same kind for identical binary, model files, backend and driver major version |

A reproduction counts if every mandatory scenario, the accuracy and the deterministic run are within the tolerance.
For a confirmed group the page shows the median of the medians and the range.

If a group splits into two camps of at least two accounts each, it is marked `disputed` and an issue is opened. The
usual cause is a difference the hardware class does not capture yet, such as memory speed or firmware; the answer is
then a finer class, not a verdict.

These values are wider than what controlled benchmark labs use, because community machines differ in drivers,
operating systems, boards and memory. They will be adjusted once real data exists, and every change will be announced
in Discussions first.

## Single devices

Rare hardware cannot be confirmed, because nobody else owns it. At the start this includes the machine MoE is
developed on.

- A hardware class with only one submitting account is shown in a separate table, never in the main ranking, and its
  results never become `confirmed`.
- **Self-repeated:** three sessions on at least two different days, each with a fresh challenge, all within the
  tolerance.
- **Witnessed:** another account names a fresh challenge in an issue, and the owner delivers a run with it within 48
  hours. This shows that the output is current and real. It does not prove the timings.
- The page shows the ratio to a comparison engine on the same device next to the ratio from confirmed classes, so that
  an outlier stands out.
- As soon as a second account submits for the class, the normal rules apply.

## Disputes

Anyone can dispute any result, including results of MoE itself, with the issue form "Benchmark dispute".

1. The dispute names the `result_id` and a reason. The strongest argument is your own result file.
2. The result is marked `disputed` and stays visible, with a link to the issue.
3. The submitter has 14 days to answer with a new run that uses a fresh challenge.
4. If the value is not confirmed, or there is no answer, the result becomes `withdrawn`. The file stays in the
   repository so that the history remains traceable.
5. Excluding an account after proven deception is decided by the maintainer in person, never automatically.

Questions about the method itself (scenarios, tolerances, new hardware classes) belong in Discussions.

## The page

`tools/build_site.py` turns the files under `results/` into one static page: HTML and CSS, complete without JavaScript (one small script of its own makes it move), light
and dark. It validates every result file with `validate.py` and every model card with `validate_formats.py` first and
writes nothing if one is invalid. Per model and hardware class it lists the result files by state (`confirmed`,
`reproduced-1`, `submitted`), with separate tables for single devices, for results without measured accuracy, for
files of the formats 0.3 and 0.2 and for disputed results. Withdrawn results are counted, not shown.

Above the leaderboard the page says what MoE is, how to start it, and shows charts of our own measurement. Their values
are read from [docs/comparison.md](../docs/comparison.md) and [docs/accuracy.md](../docs/accuracy.md) while the page is
built. **If one of these tables gets another row name, column or mark, the build stops and says where;** then
`tools/front.py` has to be changed with it. The same holds for the few sentences the page relies on (`FACTS`).

What is calculated for the current version is never drawn as if it were measured. The page opens with a dial: value = measurement + share × (calculated −
measurement), for MoE only. The tables it reads are compared with [docs/speed-0.3.3.json](../docs/speed-0.3.3.json) first (`tools/figures.py`), the numbers of the
checks with [the verification report](../docs/verification-0.3.3.md). **A number that differs stops the build.** `tools/story.py` draws the reasons, the checks and
the repairs.

Two sections stand apart from the charts: the forecast, [docs/expected-speed.md](../docs/expected-speed.md) as it is, and what was
checked without a GPU, a section of the [README](../README.md). Each has to begin with its warning and to name the current version,
or the page is not built.

Every row is one result file. The order and every speed column come from the English series. Next to the long
generation rate stand three numbers: the bandwidth bound of the device (measured read bandwidth divided by the bytes
of weights read per token, from the file's device profile and the model card; the formula is in
[docs/methodology.md](../docs/methodology.md)), the best known value of the same model, hardware class and tier, and
the value of the row, with its tier and the accuracy of the generating path in the same cell. Each row also shows
the approximation switches, the accuracy on both paths, the origin of the tokens, the rates while reasoning and while
answering, the share of reused prompt tokens, several users, the power limit, the drafting statistics if reported, and
the series in other languages in a collapsed section with their difference to English. A rate that was mostly copied
from the context is marked, comes last and never counts as the best known value. A `ttft-chat` series with the mark
`token-not-visible` (at least one run had no text) keeps its value but is shown as "end of answer, no text": it never
counts as the best known first token, and no difference between languages is computed with it. For format 0.2, which
has no marks, the page says that this was not recorded.

Not built yet: one line per result group with the median of the medians and the range, the "outdated" category
(files of suite 0.1 are in formats that are not ranked anyway), and the ratio to a comparison engine for single devices. The state shown
is the one stored in the file; the page does not recompute it.

```sh
python3 leaderboard/tools/build_site.py --out /path/to/output-directory
```

The workflow `.github/workflows/pages.yml` builds and publishes the page when something under `leaderboard/` or
one of the documents it is made from changes on `main`.

## Running the validator and its tests

```sh
python3 leaderboard/tools/validate.py --all                 # every file under leaderboard/results/
python3 leaderboard/tools/validate.py <file> [<file> ...]   # single files
python3 leaderboard/tools/validate_formats.py --all         # model cards and device profile examples
python3 -m unittest discover -s leaderboard/tools/tests -t leaderboard/tools
```

Exit status 0 means valid, 1 means at least one finding, 2 means the validator was called wrongly.

## License

Result files under `results/` are dedicated to the public domain under [CC0 1.0](LICENSE), so that anyone can reuse the
data without asking. Each file says so itself in `submission.license`. The schema, the tools and this documentation are
Apache-2.0 like the rest of the repository.
