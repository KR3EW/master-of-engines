# Expected speed of 0.3.2

> **Calculated, not measured.** Nothing new in 0.2.2 or later has run on a device, 0.3.2 included.
> Measured values exist only for older versions. They are listed separately below the projections.

**We do not claim that 0.3.2 is faster than 0.3.1.** Both tables are unchanged, and nothing new in 0.3.2 is counted in them. The
section on 0.3.2 below says why. The first table goes back to 0.2.6, except for the row on code, which came with 0.3.1. Reading 8k tokens was
calculated again for 0.3.0.

**Rather expect less.** We compared 54 older calculations of ours with what the device showed later: the median gain was 77 % of the
calculated one, and 25 of the 54 gave between two thirds and one and a half times of it. New kernels that were only calculated, without a
test of the kernel on the device, gave about a quarter. Most switches in the tables are of that kind. The tables are not reduced by this.

## Scenario projections (calculated, not measured)

One AMD Radeon 8060S with 128 GB, about 90 W, the default `--accuracy fast`. In brackets: the range we think possible, not a
range of measurements.

| Tokens per second | Out of the box | Best switches, same tokens | Plus switches that can change single tokens |
|---|---:|---:|---:|
| Writing a long answer, one user (mostly reasoning) | 81 | 81 to 82 | no value |
| Writing free English prose, one user | 65 to 68 | 65 to 69 | no value |
| Writing free German prose, one user | 59 to 64 | 59 to 65 | no value |
| Writing code, one user | 75 to 76 | 76 to 78 | no value |
| Editing a file, one user | 140 | 147 (142 to 150) | 191 (186 to 196) |
| 2 users, together | no value | 113 (106 to 115) | no value |
| 4 users, together | 120 | 143 (134 to 144) | 146 (142 to 154) |
| 8 users, together | 126 | 169 (149 to 175) | 178 (163 to 190) |
| Writing in a conversation of 250,000 tokens | 58 | 63 | not calculated |
| Writing in a conversation of 533,000 tokens | 47 | 50 to 54 | not calculated |

- **What is counted:** with one user, the tokens written from the first to the last. With several users, all their tokens from the first
  token of any user to the last token of any user, so others may still be waiting for theirs. Reading the first prompt is not in it.
  English text unless a row says otherwise.
- **How we got there:** times measured on the device with 0.1.x and 0.2.0, counts of what newer parts save, and minus 0.4 to 1.1 % for
  `--accuracy fast`. Every value is a calculation of its own. **Do not add gains up:** the switches overlap.
- **Reasoning and free prose are separate rows.** A long answer is mostly reasoning, and that is easier to draft than prose. Do not take the
  81 for prose.
- **"Out of the box"** is `moe serve` with the device profile and no other switch.
- **"Best switches"** are off in the program. `scripts/serve.sh` and the container turn nearly all of them on, those of the last column
  too, without having measured anything. [`moe tune`](tuning.md) measures them on your machine and keeps what helps. The last column needs
  `--allow-rounding` there, the last two rows `--long`.
- **Writing code was replayed on December 31, 2026.** The draft rule of 0.3.1 ran on a processor over ten given texts, mostly source
  code, with the times per pass measured on the device with 0.2.0. Lookup and copying were off. It is code the model
  was given, not code it made up, so your own can be slower or faster.
- **Other accuracy modes, also calculated:** `plain`, which a server uses until the weights are packed, writes about 1 % faster. `near` is
  5 to 6 % slower than `plain` for one user and 3 to 4 % for eight.
- **191 for editing a file needs `--copy-blocks`.** For a file shown with line numbers it needs `--copy-numbered` too; up to 0.3.2
  the two do not go together.
- **Four and eight users gain mostly because all of them begin to write sooner,** not because each one writes faster.

### Reading 8k tokens: three uncertain scenarios

One user, tokens per second:

| Assumption | Same tokens | Plus switches that round differently |
|---|---:|---:|
| No switch helps | 1,710 | 1,710 |
| Revised middle estimates | 1,790 | 1,860 |
| Every switch reaches its upper estimate | 1,990 | 2,120 |

- **None of the three is a promise, and we do not know which is closest.** These switches have never run with the model on a device. A
  switch can also make reading slower: a kernel related to one of them did on the device. So the first row is not a floor.
- **The middle row** assumes 57 % of the estimated savings for two kernels and zero for two others. The rest use middle estimates.
  The 57 % comes from a rounded estimate for one earlier kernel; its measured saving was closer to 53 %.
- **The transfer is not proven.** We checked our way of calculating against older device runs, in three ways. None of the three
  checks passed completely.
- **The scenarios assume independent savings.** From 584 microseconds per token we subtract 0, 24 or 81.6 with the same tokens,
  or 0, 45 or 112.6 with rounding. The last row is an optimistic illustration, not a forecast of the combined gain.
- **The starting point is calculated too:** 1,454 measured with 0.1.2, times the gain of 0.2.0 on other texts. The spread of that gain
  alone allows 1,650 to 1,760 and moves every row with it.
- **This replaces the 1,970 on the page of 0.2.6.** It assumed that unconfirmed gains arrive in full.
- We draw no ranking against other engines from these values.

## What is new in 0.3.2: no value for its speed

Most of 0.3.2 is repairs. Its new switches are off by default, also in `scripts/serve.sh`, except for one with `--accuracy close`. None has run on a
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

What we could check without a GPU is on [a page of its own](verification-0.3.2.md).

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
  for `--copy-numbered`; newer versions take both, see below.
- **How well the draft head of the model guesses is assumed.** With two other assumptions the whole files
  cost 14.1 and 19.6 % less instead of 14.8.
- **It can cost more:** up to 5.8 % for a whole file and 4.3 % for a patch under the main assumption.
  With another assumption the largest increase for a whole file was 6.4 %.
- The edits follow fixed rules and are not answers of the model. Passes are the sum of two random seeds.
- JSON in the middle of other text is not recognized, and then nothing is gained. We do not expect a gain in everyday use, where few
  answers give back a whole numbered file.

**Together with `--copy-blocks`** (newer than 0.3.2), replayed on January 1, 2027, without the model and without a GPU. 145 edits, 61 of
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
