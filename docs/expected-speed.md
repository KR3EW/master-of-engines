# Expected speed of 0.3.3

> **Calculated, not measured.** Nothing new in 0.2.2 or later has run on a device, 0.3.3 included.
> Measured values exist only for older versions. They are listed separately below the projections.

**We do not claim that 0.3.3 is faster than 0.3.2.** Nothing new in 0.3.3 is counted here, and every value is the same as for 0.3.2. What is new can be
faster in one special case, a [whole numbered file](#--copy-numbered) that is written again. Where a value differs from the page of 0.3.1, we
calculate better, and [a table below](#what-changed-against-the-page-of-031) says how.

**Rather expect less.** We compared 54 older calculations of ours with what the device showed later: the median gain was 77 % of the
calculated one. 25 of the 54 gave between two thirds and one and a half times of it, 7 gave more, 11 only a part, and 11 nothing or a loss.
New kernels that were only calculated, without a test of the kernel on the device, gave about a quarter. Most switches in the tables are of
that kind. The columns "Expected" take both into account, the others do not.

## Speed (calculated, not measured)

Tokens per second. One Radeon 8060S with 128 GB, about 90 W, `--accuracy fast`, English unless a row says otherwise.

| One user | Last measurement | Out of the box | `serve.sh`, same tokens only | `serve.sh` as it is | Expected with `serve.sh` |
|---|---:|---:|---:|---:|---:|
| Writing a long answer (mostly reasoning) | 75.9 → 82 † | 81 | 83 (81 to 83) | 85 (81 to 85) | **82** |
| Writing free English prose | never measured | 67 (65 to 68) | 69 (65 to 71) | 70 (65 to 72) | no value |
| Writing free German prose | never measured | 62 (59 to 64) | 64 (59 to 67) | 65 (59 to 68) | no value |
| Writing code | never measured | 76 (75 to 76) | 78 (75 to 78) | 79 (75 to 80) | no value |
| Editing a file | 126.7 → 140 † | 140 | 147 (140 to 150) | 191 (140 to 196) | **177** |
| Reading 8k tokens | 1,454 → 1,710 † | 1,710 (1,650 to 1,760) | 1,730 (1,620 to 1,990) | 1,800 (1,620 to 2,120) | **1,700** |
| Reading 18k tokens | 1,424 → 1,660 † | 1,660 | no value | no value | no value |

| Several users | Last measurement | Out of the box | `serve.sh`, same tokens only | `serve.sh` as it is | Expected with `serve.sh` |
|---|---:|---:|---:|---:|---:|
| 2 users, together, from the first word | 106.7 | 110 (110 to 111) | 119 (110 to 120) | 121 (110 to 128) | **114** |
| 4 users, together, from the first word | 119.0 | 124 (123 to 124) | 143 (123 to 145) | 146 (123 to 154) | **138** |
| 8 users, together, from the first word | 122.1 | 126 | 169 (126 to 175) | 178 (126 to 190) | **154** |
| 2 users, whole round, from sending | 90.0 | 92 (92 to 93) | 102 (92 to 103) | 104 (92 to 109) | **98** |
| 4 users, whole round, from sending | 107.9 | 112 | 125 (112 to 126) | 127 (112 to 133) | **121** |
| 8 users, whole round, from sending | 116.0 | 120 | 147 (120 to 152) | 154 (120 to 163) | **137** |

| Long conversations, one user | Out of the box | `serve.sh`, same tokens only |
|---|---:|---:|
| Writing in a conversation of 250,000 tokens | 58 | 63 (58 to 63) |
| Writing in a conversation of 533,000 tokens | 47 | 52 (50 to 54) |

† Measured with 0.1.2 on December 23, 2026, then multiplied by the gain of 0.2.0, which we measured in pairs on other texts.
Values without an arrow are measurements of 0.1.2. 0.2.0 was never measured with several users.

- **In brackets:** from "no switch helps" to "every switch reaches its upper estimate". It is a range of assumptions, not of measurements.
- **Out of the box** is `moe serve` with the device profile and, for several users, `--users`. **`serve.sh` as it is** includes switches that round
  differently and can change single tokens. What is new in 0.3.3 is off in both. [`moe tune`](tuning.md) measures the switches on your machine.
- **Use `scripts/serve.sh` from `main`.** The one in the source archive of the tag `v0.3.3` does not know this version yet and starts it without the
  switches, so its speed is that of "Out of the box".
- **Whole round** counts from sending the requests to the last word of the last user. It includes the waiting that the other rows leave out, so
  it is the fairer number. All users start at the same moment. If requests come one after the other, reading prompts together gains nothing.
- **Reasoning and free prose are separate rows.** A long answer is mostly reasoning, and that is easier to draft than prose.
- **Writing code** is code the model was given, replayed on a processor. Code it writes by itself has never been measured.
- **191 for editing a file needs `--copy-blocks`.** For a file shown with line numbers it needs `--copy-numbered` too; up to 0.3.2
  the two do not go together.
- **Other accuracy modes, also calculated:** `plain`, which a server uses until the weights are packed, writes about 1 % faster. `near` is
  5 to 6 % slower than `plain` for one user and 3 to 4 % for eight.
- **Do not add gains up.** Every cell is a calculation of its own.

### The first word

| Milliseconds, lower is better | Last measurement | Out of the box | `serve.sh` | Expected with `serve.sh` |
|---|---:|---:|---:|---:|
| One user, prompt of about 530 tokens | 664 → 600 † | 600 | 560 (540 to 600) | 590 |
| One user, prompt of about 1,050 tokens | 990 → 920 † | 920 | 880 (830 to 920) | 910 |
| 4 users, the first user | 890 | 890 | 1,100 (890 to 1,360) | 1,100 |
| 4 users, 95th percentile | 2,092 | 2,080 | 1,100 (1,100 to 2,080) | 1,330 |
| 8 users, the first user | 900 | 900 | 1,810 (900 to 2,240) | 1,810 |
| 8 users, 95th percentile | 4,450 | 4,410 | 1,810 (1,810 to 4,410) | 2,420 |

- **With `serve.sh` the first of several users waits longer,** because all prompts are read together: 1,100 instead of 890 ms with four users, 1,810 instead of
  900 with eight. The last one waits much less.
- The first word is the first visible piece of text, usually reasoning. What `prefill.even_rows` costs with short prompts is not calculated.

### Reading 8k tokens: three uncertain scenarios

One user with `scripts/serve.sh`, tokens per second:

| Assumption | Same tokens | Plus switches that round differently |
|---|---:|---:|
| No switch helps, and `even_rows` costs the most | 1,620 | 1,620 |
| Middle estimates | 1,730 | 1,800 |
| Every switch reaches its upper estimate, and `even_rows` costs nothing | 1,990 | 2,120 |

- **None of the three is a promise, and we do not know which is closest.** These switches have never run with the model on a device, and reading can
  also get slower than the first row: a kernel related to one of them did on the device.
- **The middle row** assumes 57 % of the estimated savings for two kernels and zero for two others. The rest use middle estimates.
- **The scenarios assume independent savings.** From 584 microseconds per token we subtract 24 or 81.6 with the same tokens and 45 or 112.6 with
  rounding. `even_rows`, which `serve.sh` turns on to keep a rule of Vulkan, adds 0 to 34, in the middle 17.
- **The starting point is calculated too:** 1,454 measured with 0.1.2, times the gain of 0.2.0 on other texts. The spread of that gain
  alone allows 1,650 to 1,760 and moves every row with it.
- **The transfer is not proven.** We checked our way of calculating against older device runs, in three ways. None of the three
  checks passed completely.

## If only part of the gain arrives

Value = measurement + share × (calculated with `serve.sh` − measurement). The measurement is MoE 0.1.2 on December 23, 2026. Tokens per second, rounded:

| | Measured, 0.1.2 | 77 % arrives | All of it arrives | Expected with `serve.sh` |
|---|---:|---:|---:|---:|
| Writing a long answer (mostly reasoning) | 75.9 | 83 | 85 | 82 |
| Reasoning before prose, after 18k tokens | 67.8 | 74 | 76 | 74 |
| Reasoning before code, after 18k tokens | 73.0 | 79 | 81 | 79 |
| Editing a file | 126.7 | 176 | 191 | 177 |
| Reading 8k tokens | 1,454 | 1,720 | 1,800 | 1,700 |
| Reading 18k tokens | 1,424 | 1,610 | 1,660 | 1,660 |
| 2 users, together | 106.7 | 118 | 121 | 114 |
| 4 users, together | 119.0 | 140 | 146 | 138 |
| 8 users, together | 122.1 | 165 | 178 | 154 |
| 2 users, whole round | 90.0 | 101 | 104 | 98 |
| 4 users, whole round | 107.9 | 123 | 127 | 121 |
| 8 users, whole round | 116.0 | 145 | 154 | 137 |
| Writing free English prose | never measured | 65 to 72 | 65 to 72 | no value |
| Writing free German prose | never measured | 59 to 68 | 59 to 68 | no value |
| Writing code | never measured | 75 to 80 | 75 to 80 | no value |

- **77 % is the median of all our older calculations,** the same share for every row. It is no forecast for a single one.
- **"Expected" differs from row to row,** because new kernels brought only about a quarter of what we had calculated: 77 % for the part of a gain that needs
  no new kernels, 25 % for the part that does. Costs count in full. With one user it begins at the gain of 0.2.0, which we measured on other
  texts, and can therefore be a little above the column with 77 %.
- **Reading 18k tokens** is the program out of the box. The switches are not calculated for that length.
- **Rows that were never measured have no starting point.** They show the range we calculate with `serve.sh`, whatever the share.
- The [project page](https://kr3ew.github.io/master-of-engines/#race) has a dial for every share from 0 to 100 %. All numbers as a file: [speed-0.3.3.json](speed-0.3.3.json).

## The same calculation, tested on 0.2.0

| Tokens per second | 0.1.2, measured | 0.2.0, calculated | with 77 % of the gain | 0.2.0, from the measured gain |
|---|---:|---:|---:|---:|
| Long answer | 75.9 | 81 (+7.0 %) | 80 | 82 (+7.6 %) |
| Editing | 126.7 | 138 (+9.2 %) | 136 | 140 (+10.3 %) |
| Reading 8k | 1,454 | 1,640 (+12.5 %) | 1,590 | 1,710 (+17.3 %) |
| Reading 18k | 1,424 | 1,600 (+12.5 %) | 1,560 | 1,660 (+16.9 %) |

The calculation uses only what we knew before that measurement. It came out 0.5 to 4 % too low, and the 77 % would have made it worse: the main parts of
0.2.0 had been tested on the device one by one before. Most switches of `serve.sh` have not. Our tools for replaying are newer than that
measurement, so this checks the method and is not a blind forecast.

## What changed against the page of 0.3.1

| Tokens per second | Before | Now | Why |
|---|---:|---:|---|
| Long answer, `serve.sh`, same tokens | 81 to 82 | 83 | before, one switch was counted; now all that act with one user, in one replay |
| Code, `serve.sh`, same tokens | 76 to 78 | 78 (75 to 78) | the same |
| Free prose, `serve.sh`, same tokens, English / German | 65 to 69 / 59 to 65 | 65 to 71 / 59 to 67 | the same |
| 2 users, out of the box | no value | 110 | the newer replay fits the measured rounds |
| 2 users, `serve.sh`, same tokens | 113 | 119 | both begin together, so no loss at the start is subtracted any more |
| 4 users, out of the box | 120 | 124 | the old replay was 3 % below the measurement of 0.1.2 and was not corrected for it |
| Reading 8k, `serve.sh`, same tokens / all | 1,790 / 1,860 | 1,730 / 1,800 | `prefill.even_rows` is on there and its cost was not counted |

Unchanged: editing a file, 4 and 8 users with `serve.sh`, 8 users out of the box, reading out of the box, long conversations.

## What is new in 0.3.3: no value for its speed

All new switches are off by default, also in `scripts/serve.sh`. None has run on a device. Calculated or replayed, each alone; **do not add
them to the tables:**

| | What it is about | Calculated |
|---|---|---|
| `--copy-numbered` together with `--copy-blocks` | writing a whole file again that was shown with line numbers | 42 % less modelled time than `--copy-numbered` alone; nearly nothing in recorded work of coding agents |
| `write.fast.index_select` = `one` | writing in conversations of more than 2,048 tokens | no value; it can be slower |
| `--probe-drafts` | two to four people writing | no value; one whose drafts are seldom right can write slower |
| `--ready-switches on` | `moe serve` without `scripts/serve.sh`, which has both of its switches on anyway | nothing beyond the columns with `serve.sh` |

The first row is [replayed below](#--copy-numbered), with everything it assumes.

What we could check without a GPU is on [a page of its own](verification-0.3.3.md).

## What came with 0.3.2: no value for its speed

Its switches are off by default, also in `scripts/serve.sh`, except for one with `--accuracy close`. None has run on a
device. Calculated or replayed, each alone; **do not add them to the tables:**

| | What it is about | Calculated |
|---|---|---|
| `write.fast.draft_filter` = `free` | writing with `top_p` below 1 | 2.2 to 2.4 ms less per round of drafts |
| `prefill.small_experts_rows` | waiting for the first token of a short prompt | 0.1 s less at 540 tokens |
| `--fetch-ahead on` | waiting for a long conversation on disk | 12 to 14 % less with a hard disk, 7 % with an SSD, replayed with recorded requests |
| `write.fast.weight_loads` = `stream` | writing | no value; with eight rows it may be slower |
| `prefill.even_rows` with `--accuracy close` | keeps to a rule of Vulkan; on in `scripts/serve.sh` | reading takes up to about 12 % longer |

- **The repairs of `join` and of conversations on disk are about answers and crashes, not about speed.**
- `moe tune --repeat` and `--mixed` change how switches are measured, not how fast they are.

What we could check without a GPU then: [verification of 0.3.2](verification-0.3.2.md).

## What came with 0.3.1: no value for its speed

The three switches are off by default, also in `scripts/serve.sh`. Nine GPU programs came with them and run only with the first two.

- **`prefill.compact_experts`** makes a buffer smaller. That frees memory. The chunks stay as large as before, so we expect no speedup from
  the switch alone.
- **`prefill.direct_kv`** can skip a copy when a conversation goes on. How long that copy takes on the device is not measured.
- **`--probe-widths`** tries wider passes when several people write. Whether they are faster on the device is the open question, and
  every try costs time.
- **One change works by itself:** at temperature zero and without logit bias, a valid `top_p` below 1 no longer forces a
  transfer of all target logits to the CPU. We have not measured the time saved.

What we could check without a GPU then: [verification of 0.3.1](verification-0.3.1.md).

## What came with 0.3.0, replayed on a processor

Both options are off by default, also in `scripts/serve.sh`. The replays below are those of 0.3.0, not repeated since. They ran without
the model and without a GPU. **They give no tokens per second, and none can be derived from them.**

### `--copy-numbered`

Compared: the same request **with and without `--copy-numbered`, both without `--copy-blocks`.** The file came as numbered lines in the
JSON of a tool result, and the answer was given beforehand. "Cost" is the sum over all passes, each at the price our planner sets for its
number of rows. It is not a time.

| The answer gives back | Cases | Passes, without → with | Modelled cost | Cases that got more expensive |
|---|---:|---:|---:|---:|
| the whole file as JSON | 84 | 56,409 → 39,851 | −14.8 % | 10 |
| of these, only source code | 24 | 18,357 → 9,253 | −24.5 % | 0 |
| only a patch | 36 | 13,640 → 12,610 | −4.2 % | 8 |
| something else, unrelated to the file | 84 | 29,588 → 29,588 | 0.0 % | 0 |

- **It is not a comparison with the usual start.** `scripts/serve.sh` turns `--copy-blocks` on. Up to 0.3.2 it leaves it out when you ask
  for `--copy-numbered`; from 0.3.3 on it takes both, see below.
- **How well the draft head of the model guesses is assumed.** With two other assumptions the whole files
  cost 14.1 and 19.6 % less instead of 14.8.
- **It can cost more:** up to 5.8 % for a whole file and 4.3 % for a patch under the main assumption.
  With another assumption the largest increase for a whole file was 6.4 %.
- The edits follow fixed rules and are not answers of the model. Passes are the sum of two random seeds.
- JSON in the middle of other text is not recognized, and then nothing is gained. We do not expect a gain in everyday use, where few
  answers give back a whole numbered file.

**Together with `--copy-blocks`** (new in 0.3.3), replayed on January 1, 2027, without the model and without a GPU. 145 edits, 61 of
them real changes from the history of this repository and 84 made by rule, each shown as two forms of a listing. The price of a block
has never been measured on a device, so these are modelled times, not tokens per second:

| The answer gives back | Cases | Modelled time with both, against `--copy-numbered` alone | against `--copy-blocks` alone |
|---|---:|---:|---:|
| the whole file as JSON | 290 | −42 % | −59 % |
| the changed passages, old and new | 290 | −5 % | −16 % |
| prose that quotes the file | 290 | −6 % | −17 % |
| a unified diff | 290 | 0 % | −3 % |
| prose that has nothing of the file | 290 | 0 % | 0 % |
| a file that came without numbers | 145 | −43 % | 0 % |

- **Most of it comes from files with few changes.** Of the 290 whole files 165 gain 8 % or more against the better of the two, and 37
  take over 1 % longer. Where every few words change, blocks bring nothing.
- **In recorded work of coding agents it hardly shows:** 0.4 % for 400 calls that write a file, 1 % for 400 patches, nothing for 300 other
  calls. Other models wrote them, and they seldom give back a whole file they have read.
- With a block priced a fifth higher, both together still take 37 % less time for whole files than `--copy-numbered` alone.
- Blocks round differently, so this belongs to the column of switches that can change single tokens.

### `--first-token-first on`

This is about waiting, not about tokens per second. Several users send short prompts at the same moment, with reasoning on:

| First visible text of the first user | Measured, 0.1.2 | Calculated with the option |
|---|---:|---:|
| 2 users | 0.90 s | 0.72 s (0.71 to 0.73) |
| 4 users | 0.89 s | 0.72 s (0.71 to 0.73) |

- **It is the first piece of reasoning, not the answer.** The very first token is a marker that is never shown, so its earlier time is
  not a time to first text.
- **This holds for `--join-prompts 1`.** With `--join-prompts 8`, which `scripts/serve.sh` sets, the option changes nothing for short
  prompts that arrive together.
- The other users get their first text 21 to 35 ms later, and the whole round takes about as long as before (−0.2 to +0.1 %), also
  calculated. For eight users the replay is too far off for the later ones, so we give no row.
- The measured times are medians of 12 rounds each on December 23, 2026, from sending the request to the first text at the client.

### `--expect-reasoning on`

Also about waiting. The same rounds of version 0.1.2 as above, and the chat test with one user:

| First visible text of the first user | Measured, 0.1.2 | Calculated with the option |
|---|---:|---:|
| 1 user, about 1,050 tokens | 0.99 s | 0.96 s |
| 2 users | 0.90 s | 0.68 s |
| 4 users | 0.89 s | 0.67 s |

- **How it is calculated:** the measured time between the hidden marker and the first text (27 ms alone, 224 and 222 ms with two and
  four users) goes away, and the first pass gets one more row (2 ms, from the measured times of passes with one and two rows).
- **It assumes that the answer begins with the marker.** It did in all 644 stored answers with token ids.
- **For several users this holds for `--join-prompts 1`.** Prompts that are read together begin together, and then it saves about a pass
  or less.
- Reading the prompt is by far the largest part for one user, and this option does not change it.

### Shortened copy blocks

The corrected accounting of `--copy-blocks` is a fix, not a gain in speed. Replayed against the version before the fix: of 48 interrupted
answers 36 had a lower planned cost and 12 the same. In a wider series of 900 interruptions it was lower in 32, the same in 864 and higher
in 4. Answers without an interruption went through the same passes in all 590 cases.

## Measured on the device: older versions

Radeon 8060S, 128 GB, about 90 W, December 23, 2026. Both builds used what is now called `--accuracy plain`. **The two tables have other texts and other clocks. Do not set them against each
other or against the projections.**

**0.1.2,** release build, commit `ef76140`, over HTTP, English, clock of the client. `moe-bench` measured all rows but the edited file, which
had a script of its own. Median, slowest and fastest run in brackets:

| Benchmark | Tokens per second | What is counted |
|---|---:|---|
| `decode-long`, one user | 75.9 (73.5 to 81.7) | tokens written, first to last |
| Editing a short Python file, one user | 126.7 (122.4 to 127.3) | tokens written, first to last text |
| `prefill-8k`, one user | 1,454 (1,398 to 1,498) | tokens read, from sending the request to the first token |
| 2 users | 106.7 (103.3 to 117.7) | all users, first text of any to last text of any |
| 4 users | 119.0 (118.5 to 120.2) | the same |
| 8 users | 122.1 (120.4 to 123.4) | the same |

With the reading of the prompts included, several users reached 90.0, 107.9 and 116.0. All tasks: [measurements of 0.1.2](measurements-0.1.2.md).
Other engines in the same session: [comparison](comparison.md).

**0.2.0,** the build before its last changes, not the released program. One user, texts of our own in English and German, clock of the
engine. The two values are the means of two starts with the new defaults:

| Task | Tokens per second | What is counted |
|---|---:|---|
| Writing, 2 tasks (59 % reasoning tokens) | 84.7 and 85.6 | tokens written, over the time of writing |
| Changing given text, 8 tasks | 130.3 and 124.6 | the same |
| Reading 8k tokens, 2 prompts of 7,133 and 7,224 | 1,702 and 1,700 | tokens read, over the time of reading only |
| Reading 18k tokens, 2 prompts | 1,663 and 1,643 | the same |

Details and the old defaults of the same session: [measurements of 0.2.0](measurements-0.2.0.md).

## It can turn out lower

Some parts that looked good in a calculation brought nothing on the device before. We will replace the projections with measured values,
whatever they are. If you have such a machine, [you can measure it](help-us-test.md).
