# Seven engines on one mini PC: Mistral 5 Nano on Strix Halo

Measured on December 23, 2026, one engine after the other, on the same machine with the same prompts. One of them,
MoE, is ours, so please check us: the steps to repeat this are at the bottom.

**The short version: MoE 0.1.2 is not the fastest engine.** In 21 English tasks it was never alone in front, tied for
the lead or behind nobody in 8, and clearly behind at least one other engine in 13. It holds up when one user writes.
It is clearly behind when reading prompts, with four or more users, and at the first start.

**MoE 0.2.0 is faster than 0.1.2 in every task we measured with one user,** by 8 to 17 % in the rows below. It has its
own column, but it did not run in this comparison: its values (†) are calculated from the gain we measured.
The section on 0.2.0 below shows how.

**MoE 0.2.2 and later are not in this comparison.** Nothing new in them has run on a device, so their
speed is not known. That includes the current version, 0.3.2. All values of MoE here are of 0.1.2 and 0.2.0. What we
expect of MoE 0.3.2 is calculated and has [a page of its own](expected-speed.md).

## Speed

Tokens per second, higher is better, unless the row says otherwise. **Bold** is the best ranked value of a row.
Differences below 3 %, or runs that overlap, are a tie all the same: the bold value is then the highest, not a clear
winner.

| | MoE 0.2.0 † | MoE 0.1.2 | Crucible | faf | Loom | Gufo | libosmos | Super Roc \* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Writing, one user (mean of five tasks) | – | 77.6 | **79.7** | 76.9 ‡ | 76.3 | 68.6 | 53.8 | 78.0 |
| Writing a short answer | – | **91.0** | 83.1 | 108.8 ‡ | 80.7 | 73.4 | 59.5 | 83.8 |
| Writing a long answer | **≈ 82 (+8 %)** | 75.9 | 80.9 | 73.4 ‡ | 74.8 | 68.8 | 56.2 | 78.8 |
| Reasoning before prose, after 18k tokens | – | 67.8 | **71.4** | 63.5 ‡ | 67.1 | 61.4 | 48.0 | 71.3 |
| Reasoning before code, after 18k tokens | – | 73.0 | **79.7** | 68.9 ‡ | 77.4 | 69.6 | 50.9 | 77.3 |
| Copying a text | – | 111.0 | 96.5 | 98.6 | **114.9** | 101.6 | 68.4 | 86.6 |
| Editing a file | ≈ 140 (+10 %) | 126.7 | 107.0 | 128.7 | **159.8** | 141.9 | 76.5 | 95.6 |
| Reading 512 tokens | – | 831 | 816 | 863 | **1,586** | 1,150 | 915 | 1,010 |
| Reading 2k tokens | – | 1,343 | 1,539 | 1,279 | **2,247** | 1,628 | 1,523 | 1,471 |
| Reading 8k tokens | ≈ 1,710 (+17 %) | 1,454 | 1,871 | 1,630 | **2,388** | 1,733 | 1,763 | 1,843 |
| Reading 18k tokens | ≈ 1,660 (+17 %) | 1,424 | 1,958 | 1,645 | **2,396** | 1,776 | 1,780 | 2,130 |
| 2 users, together | – | 106.7 | **119.1** | 109.0 ‡ | 112.7 | 101.3 | 82.0 | 84.6 |
| 4 users, together | – | 119.0 | 152.8 | 128.9 ‡ | **163.6** | 108.4 | 105.9 | 80.2 |
| 8 users, together | – | 122.1 | **178.2** | 147.2 ‡ | – | 135.6 | 125.3 | 78.1 |
| First word of a chat, ms (lower is better) | – | 991 | 903 | 1,000 ‡ | **568** | 729 | 908 | 792 |
| First word, 4 users, ms, 95th percentile (lower is better) | – | 2,092 | 2,065 | 2,158 | **584** | 1,457 | 1,632 | 1,495 |
| First word, 8 users, ms, 95th percentile (lower is better) | – | 4,450 | 4,169 | 4,828 | – | **2,818** | 3,020 | 3,291 |
| Start, s, benchmark runs (lower is better) | – | 187 to 426 | **95 to 107** | 123 to 178 | 126 to 137 | 127 to 140 | 133 to 135 | 90 to 177 |

† Calculated, not measured in this comparison: the value of 0.1.2 in this table times the gain in brackets, which we
measured with both on the same texts. "–" means that no gain was measured.

\* Super Roc skips part of the model's work by default to gain speed, as its own documentation says. We show its
numbers but do not rank them. With eight slots it used up the memory of this machine and we stopped it. Its values for
8 users come from that run, the others from a run with four slots.

‡ Shown, but not ranked. When an answer gets close to its length limit, faf ends the thinking part and inserts a fixed
sentence of 24 tokens. The short `max_tokens` of our requests triggered this, so it is a side effect of our test, not
a trick. Counting only the tokens before that sentence, faf wrote 95.7 / 110.4 / 119.6 tokens per second with 2 / 4 /
8 users; MoE over the same length 106.4 / 113.0 / 111.7. On the short answer faf reached 100.3 and MoE 95.0.

“First word” means the first piece of text the server sent. In these runs it was reasoning, not the answer.
In the single-user chat test, with a limit of 16 tokens, faf returned just one token and no text in any of the
five runs. Its 1,000 ms ‡ is the time to the end of the request, not a time to first text.

Start times include loading the model and waiting for the first text (for faf, the end of the request without
text). The MoE range excludes a separate diagnostic run under CPU load that took 465 seconds.

With several users we count from the first text of the first user. Crucible holds the first texts back until all prompts are read, which helps it in
this row: over the whole round, from sending to the end, it was 8 % ahead of MoE 0.1.2 with four users and 13 % with eight, Loom 39 % with four.

Loom was measured with up to four users.

The two rows "after 18k tokens" ask for prose or for code at the end of a long prompt, and the answers were cut at 600 tokens. **What was
measured there is reasoning, not prose or code:** 599 of the 600 tokens with MoE, Crucible, Gufo and libosmos, and 534 with faf, which ends the
reasoning itself (‡). Loom and Super Roc do not report it. Until January 1, 2027 these rows were called "writing prose" and "writing code". All engines had the same task, so the comparison holds, but it does not say how fast any of
them writes the code itself. The next one will have tasks for that.

## Newer versions: calculated, not measured

**None of this ran on our machine.** The other engines have moved on since December 23, most of them a lot. For a rough idea of
today we multiply our own measurement by the gain that was reported since. State of January 1, 2027, tokens per second:

| | MoE 0.3.2 | Crucible 0.63.0 | faf 3.0.0 | Loom 0.3.0 | Gufo 0.46.0 | libosmos 0.40.0 |
|---|---:|---:|---:|---:|---:|---:|
| Reasoning before prose, after 18k tokens | 73 | 81 to 84 | 80 to 83 | 67.1 | 84 | 63 |
| Reasoning before code, after 18k tokens | 79 | 90 to 94 | 86 to 90 | 77.4 | 95 | 67 |
| Editing a file | 147 to 191 | 107.0 § | 128.7 § | 159.8 | 141.9 § | 76.5 § |
| Reading 8k tokens | 1,710 to 1,860 | 2,260 to 2,290 | 1,630 § | 2,388 | 2,140 | 1,763 § |
| Reading 18k tokens | 1,660 | 2,450 to 2,490 | 2,230 | 2,396 | 2,120 to 2,180 | 1,780 § |
| 4 users, together | 143 to 146 | 187 to 188 | 180 | 163.6 | 108.4 § | 112 to 128 |
| 8 users, together | 169 to 178 | 225 to 226 | 195 | – | 135.6 § | 125 to 144 |

§ An older version, as measured on December 23: nobody reported a gain we can use for this task. The newest one is probably faster.
"–" means never measured.

**Our own values are calculated, and such calculations of ours have often been too friendly.** We compared 54 older ones with what the device
showed later: in 25 the device gave between two thirds and one and a half times the calculated gain, and the median was 77 %. So rather expect
less.

**MoE is still not the fastest engine.** Against the version we measured, 0.3.2 should write about 8 % faster, edit files 16 to 51 %, and
serve four people 20 to 23 % and eight people 38 to 46 % faster. The others gained too, so with one user most of them
write faster.
Closest to the front is editing a file: Loom lies within our range. Loom is the only engine with the same version as then, so its values
are measured.

Where each gain comes from:

- **MoE 0.3.2:** the values of 0.3.1, because nothing new in 0.3.2 is counted. They are the gain of 0.2.0 on a long answer that we measured (7.6 %), used for both rows of reasoning, and the gain of 0.2.0
  for reading 18k tokens. The other rows are the [expected speed](expected-speed.md) with the best switches: the lower value with the same
  tokens, the upper one with switches that can change single tokens. `scripts/serve.sh` turns nearly all of them on. For reading, the lower
  value is the case that no switch helps. Nothing new since 0.2.2 has run on a device.
- **Crucible:** the gain of 0.53.0 in the project's own [paired test](https://github.com/jaedync/crucible-strix-halo/pull/309), same prompts and
  settings before and after: 13 to 14 % for one user, 22 to 23 % for four and 26 to 27 % for eight, applied to our value of 0.52.0. The upper value for
  reasoning adds 3.7 % for another weight package. What later versions gained for writing is not separately measured. Reading: a third
  party, [strix.jreb.nl](https://strix.jreb.nl/), measured 0.51.2 and 0.63.0 on one machine of the same kind, 30 to 35 % faster; we apply that
  to our own value of 0.51.2.
- **faf**, with the package `speedy`: its release notes of [2.2.0](https://github.com/Cheblan/faf/releases/tag/2.2.0),
  [2.3.0](https://github.com/Cheblan/faf/releases/tag/2.3.0) and [3.0.0](https://github.com/Cheblan/faf/releases/tag/3.0.0) and the results
  published with them: one user 31 % faster than 2.1.0, reading 16k tokens 36 % faster than 2.2.0, four users 40 % and eight 33 % faster than
  2.2.0. What 2.2.0 gained for several users is not named. Our own values have the side effect marked ‡ above; the lower values for
  reasoning leave the inserted sentence out.
- **Gufo:** its release notes of [0.45.0](https://github.com/gufo-org/gufo/releases/tag/v0.45.0) and
  [0.46.0](https://github.com/gufo-org/gufo/releases/tag/v0.46.0): writing after 16k tokens 37 % faster together. For reading after 16k
  tokens we take 20 to 23 %, the gain between two runs on the same machine; the notes compare two different ones. For eight users it reports
  90 % more, but all of them send the same prompt, so we do not carry that over.
- **libosmos:** its release notes of [0.37.2](https://github.com/mrsirg97-rgb/libosmos/releases/tag/v0.37.2) (one user 19.5 %, four users
  5.8 %) and [0.38.3](https://github.com/mrsirg97-rgb/libosmos/releases/tag/v0.38.3) (about 10 % for one user; 14 % for four and
  15 % for eight, but with other weights, hence the ranges). No gain for reading is named. 0.39.4 and 0.40.0 name none for this model.
- **Super Roc** is left out: it skips part of the model's work.

**Corrected on January 1, 2027.** This table said 101 to 107 for Crucible and reasoning before code, and up to 199 and 232 for four and eight users. Those
came from two runs in which the versions had not written the same text: the newer one ended its reasoning after 96 of 128 tokens in every
run. The row for prose was 76 to 81. faf with eight users was 182, which left out the gain of 3.0.0, and Gufo 2,200 for reading 18k tokens.

These gains were reported on other texts, often with more power, and with settings we have not checked. A real measurement of all of
them, on one machine, comes as soon as we have one again.

## How close are the answers to the original model?

The engines use different model files, some with fewer bits than others. We compared each with a reference that
computes with the published weights: KL divergence while reading fixed texts (lower is better), and how often the
engine picks the reference's top choice while writing (higher is better).

| Engine | Mean KL, reading | 95 % range | Reference's top choice, writing |
|---|---:|---:|---:|
| Crucible | 0.0138 | 0.0104 to 0.0176 | 94.0 % |
| MoE 0.1.2 | 0.0156 | 0.0125 to 0.0188 | 94.5 % |
| faf | 0.0183 | 0.0142 to 0.0225 | 92.9 % |
| libosmos | not measurable | – | 98.9 % |
| Gufo | not measurable | – | 96.8 % |
| Loom | not measurable | – | 96.7 % |
| Super Roc \* | partial data | – | 85.9 % |

- **MoE is not the most accurate engine here.** Where two ranges overlap, we cannot say which engine is closer.
- "Not measurable" means the server does not report usable probabilities. For faf only the tokens before its inserted
  sentence count.
- **We are player and referee.** The reference is MoE's own exact mode. On the CPU it matches the model code the
  vendor published, computed in FP32: all 40 blocks with the original weights, on three short texts with 128 positions,
  mean KL below 1e-9. In place of the GPU routines of that code we ran equivalents of our own. Texts of more than 48
  tokens and the vendor's own server were not checked that way.
- All KL values are lower bounds. The writing test is small, and every engine is judged on its own text. MoE ran with
  a build that adds one interface for this test; weights and kernels are those of 0.1.2.

## What we know about MoE 0.2.0

We measured the new defaults against the old ones in one session on the same machine, in the order old, new, new, old,
with one user. All 24 answers of each run had the same tokens.

| One user, tokens per second | Old defaults | New defaults | Change |
|---|---:|---:|---:|
| Writing prose | 79.2 and 79.3 | 84.7 and 85.6 | +7 to 8 % |
| Editing files, mean of eight tasks | 113.7 and 113.6 | 130.3 and 124.6 | +10 to 14 % |
| Reading 8k and 18k tokens | 1,390 and 1,474 | 1,683 and 1,671 | +13 to 21 % |

**How the first column of the speed table is calculated:** the value of 0.1.2 there, times this measured gain.

| Tokens per second | Old defaults | New defaults | Gain | 0.1.2 in the comparison | Calculated for 0.2.0 |
|---|---:|---:|---:|---:|---:|
| Writing a long answer | 79.3 | 85.3 | 7.6 % | 75.9 | 82 |
| Editing a file | 107.1 | 118.2 | 10.3 % | 126.7 | 140 |
| Reading 8k tokens | 1,450 | 1,701 | 17.3 % | 1,454 | 1,710 |
| Reading 18k tokens | 1,414 | 1,653 | 16.9 % | 1,424 | 1,660 |

- **Why we do not put the measured values there.** The texts differ. The edited file of this session was a longer one in
  Rust, the one of the comparison a short one in Python that is easier to predict. 118.2 next to 126.7 would look like
  a loss, although 0.2.0 was 10 % faster on the same file.
- **What the calculation assumes:** that the gain is the same on the texts of the comparison. Only a new measurement can
  confirm that.
- **The release build itself has not run on the device yet.** The measured build is the one before the last fixes. No
  machine for tests is available to us at the moment. The [changelog](../CHANGELOG.md) lists what was added since.
- The new defaults were not measured with several users.
- Reading is still well behind Loom: these gains do not close a gap of 39 to 41 %.

## What we tested

- **Machine:** Minisforum N5 MAX, AMD Ryzen AI Max+ 395, 128 GB, about 90 W. Loom's published numbers were measured at
  123 W; most other projects do not state the power. Do not expect published numbers to match ours.
- **Versions:** Crucible 0.52.0, faf 2.1.1, Gufo 0.44.0, libosmos 0.35.4, Loom 0.3.0, MoE 0.1.2 (commit `ef76140`),
  Super Roc 0.26.9. Newer versions of several engines have come out since and are not measured. Crucible reports
  13 to 27 % faster writing since 0.53.0 (its own values, on another machine).
- **Settings:** chosen by us from each project's documentation for this model and machine, with speculative decoding
  on. The authors have not checked them.
- **Method:** one engine at a time, memory cleared and the machine cooled down in between, medians, English prompts,
  the same sampling parameters sent per task. We did not set `top_k` or verify that every server applied the same
  defaults. Each reading prompt is new. The start includes
  loading the model from hard disks. Most of the tokens in the writing rows are reasoning, for every engine: the runs
  stop before most answers begin.

## Repeat it

1. Start one engine with its OpenAI-compatible server and wait until it answers.
2. Run `moe-bench` from this repository against it:

   ```sh
   moe-bench run --url http://127.0.0.1:8080 --model MODEL_NAME \
     --scenarios decode-short,decode-long,agent-prose,agent-code,agent-extract,prefill-8k,prefill-18k \
     --languages en
   ```

3. Stop it, let the machine cool down, start the next one.

Different numbers, or a better setting for one of the engines? Please open an issue.
