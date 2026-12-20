# Leaderboard

Benchmark results for MoE and for other engines, as plain JSON files in this repository, checked by the community.

> **Status: no results yet.** The file format, the validator and the rules are published first so that they can be
> reviewed before any number appears. Result files are written by the benchmark tool `moe bench`, which is planned for
> version 0.1.0. Until it exists, nothing can be submitted. All tolerances and thresholds below are starting values and
> have not been calibrated with real runs.

How the numbers are measured is described in [docs/methodology.md](../docs/methodology.md). What the benchmark tool
records about a machine, and what it never records, is in [docs/bench-privacy.md](../docs/bench-privacy.md).

## Why it works this way

No public leaderboard can prove that a benchmark run really took place. A file with invented numbers looks exactly like
an honest one. The only protection that holds is independent repetition. Therefore:

- A valid file is merely **submitted**. It counts as **confirmed** only after two other GitHub accounts have measured
  the same thing on the same hardware class and landed within the tolerance.
- **Speed without accuracy does not count.** Every file states how far the output deviates from the reference of the
  tier `exact`.
- Every file contains **all raw runs** of the session. The leaderboard shows the median, never the best run.
- MoE and other engines are measured **under the same rules**. If you think an engine is shown unfairly, open a
  dispute or send a corrected result.

## What is in this directory

| Path | Content |
|---|---|
| `schema/result-0.1.schema.json` | The file format (JSON Schema 2020-12). Unknown fields are rejected. |
| `tools/validate.py` | The validator. Python standard library only. |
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
- Values are plausible (units, mandatory scenarios, thread counts, memory, dates).
- No string looks like private data: private network addresses, home-directory or system paths, local host names, MAC
  addresses, mail addresses, URLs, invisible characters.
- For a new submission: the state is `submitted`, `submission.github` is the account that opened the pull request, the
  session is not older than 30 days, and the challenge is a commit of `main` that is not older than 14 days.

The validator never executes anything from a result file, and its messages never repeat a value from the file. They
name the position and the rule.

The workflow is feedback for honest submitters, not a security boundary: a pull request could change the workflow
itself. The boundary is the maintainer's check before merging, with the validator from `main`, and the fact that every
file on `main` is validated again on every change.

### Derived fields

So that every implementation computes the same values, the derived fields are defined over text only:

- `determinism.sequence_sha256`: SHA-256 of the token ids written as decimal numbers joined by commas, without
  spaces (`"17,4021,9"`).
- `result_id`: the first 12 hexadecimal digits of the SHA-256 of these values joined by line feeds: the literal
  `moe-result`, `schema_version`, `created_utc`, `submission.github` in lower case, `challenge.value`, `engine.name`,
  `engine.version`, `engine.binary_sha256`, the `sha256` of every model file in the listed order,
  `hardware.class_id`, `settings.tier`, `determinism.sequence_sha256`.

  The identifier names the file and detects duplicates. It is not a signature and does not protect the measurements.
- `median`, `min`, `max`: of the raw `runs`. `cv_pct`: sample standard deviation (n − 1) divided by the mean, times 100.
  Reported values may be rounded; the validator accepts a deviation of 0.1 % or 0.001, whichever is larger.

## States

Every file carries its state in `submission.state`. A new file is always `submitted`. Only maintainers change the
state, and it is the only field that ever changes after a file has been merged. A correction is a new file.

| State | Meaning | Shown |
|---|---|---|
| `submitted` | A valid file on `main`. Nobody else has reproduced it. | grey, "not independently confirmed" |
| `reproduced-1` | One other account is within the tolerance. | grey, "1 of 2" |
| `confirmed` | Two other accounts are within the tolerance: three independent accounts in total. | main ranking |
| `disputed` | An open dispute refers to this file. | marked, stays visible |
| `withdrawn` | A dispute succeeded, or the submitter withdrew the result. | archive only; the file stays |

Two categories are computed when the page is built and are not stored in the files: **single device** (see below) and
**outdated** (the file belongs to an older suite version).

Why two further accounts and not one: two people can agree on a number too easily. Why not more: the hardware is rare
and the community is young.

### What counts as a reproduction

A reproduction is an ordinary submission. It counts for an earlier result if both belong to the same **result group**:

- the same hardware class,
- the same model files (identical SHA-256 values),
- the same engine and exact engine version,
- the same backend and the same tier (`exact` or `fast`),
- the same configuration class (default settings or tuned),
- the same suite version.

A confirming account

- is not the submitter's account,
- was at least 90 days old when it submitted,
- counts once per result group,
- has not been excluded after proven deception.

A file can only reach `reproduced-1` or `confirmed` if the session ran on a quiet, unthrottled system and none of the
mandatory scenarios was noisy (coefficient of variation above 5 %).

For the first place of a ranking, at least one confirmation must carry a challenge that is newer than the original
submission.

## Tolerances

The median of each scenario is compared with the median of the medians of the group.

| Quantity | Tolerance |
|---|---|
| `decode-*`, `prefill-*`, `parallel-*-total`, `parallel-*-stream` | ± 5 % |
| `ttft-chat`, `parallel-*-ttft-p95`, `start-*` | ± 10 % |
| `memory-peak-*` | ± 5 % |
| accuracy | mean KL divergence ± 0.0005 absolute, top-1 agreement ± 0.2 percentage points |
| deterministic run | identical hash for identical binary, model files, backend and driver major version |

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

## Running the validator and its tests

```sh
python3 leaderboard/tools/validate.py --all                 # every file under leaderboard/results/
python3 leaderboard/tools/validate.py <file> [<file> ...]   # single files
python3 -m unittest discover -s leaderboard/tools/tests -t leaderboard/tools
```

Exit status 0 means valid, 1 means at least one finding, 2 means the validator was called wrongly.

## License

Result files under `results/` are dedicated to the public domain under [CC0 1.0](LICENSE), so that anyone can reuse the
data without asking. Each file says so itself in `submission.license`. The schema, the tools and this documentation are
Apache-2.0 like the rest of the repository.
