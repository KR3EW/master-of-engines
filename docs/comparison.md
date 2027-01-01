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
speed is not known. That includes the current version, 0.3.3. All measured values of MoE here are of 0.1.2 and 0.2.0. What we
expect of 0.3.3 is calculated: beside the newest version of every engine [below](#newer-versions-calculated-not-measured), and in full on
[a page of its own](expected-speed.md).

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

With several users we count from the first text of the first user. The table of whole rounds below counts from sending the requests.

Loom was measured with up to four users.

The two rows "after 18k tokens" ask for prose or for code at the end of a long prompt, and the answers were cut at 600 tokens. **What was
measured there is reasoning, not prose or code:** 599 of the 600 tokens with MoE, Crucible, Gufo and libosmos, and 534 with faf, which ends the
reasoning itself (‡). Loom and Super Roc do not report it. Until January 1, 2027 these rows were called "writing prose" and "writing code". All engines had the same task, so the comparison holds, but it does not say how fast any of
them writes the code itself. The next one will have tasks for that.

## Several users: the whole round

The same rounds of December 23, counted from sending the requests to the last token of the last user. This is the time people wait. Each user sends
about 256 tokens and gets 256. Tokens per second of all users together, medians. **Bold** is the best ranked value:

| | MoE 0.1.2 | Crucible | faf | Loom | Gufo | libosmos | Super Roc \* |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 users, whole round | 90.0 | 96.3 | 96.7 ‡ | **104.3** | 90.3 | 74.3 | 76.3 |
| 4 users, whole round | 107.9 | 116.5 | 116.5 ‡ | **149.8** | 98.9 | 99.5 | 76.2 |
| 8 users, whole round | 116.0 | **131.2** | 133.6 ‡ | – | 127.9 | 120.5 | 76.1 |

Crucible holds the first texts back until nearly all prompts are read. That helps it in the speed table, where the clock starts with the first text:
28 % ahead of MoE with four users and 46 % with eight. Over the whole round it is 8 % and 13 %. Loom's lead is real in both: 39 % over the
whole round with four users. With eight users Crucible and Gufo are less than 3 % apart, a tie. ‡ and \* mean the same as above. Nobody has reported
whole rounds for the newer versions of the other engines. For MoE 0.3.3 we calculate 112 to 127 for four users and 120 to 154 for
eight, from out of the box to `serve.sh`. Do not set that against the measured values of older versions above: the others have become faster too.
[How we calculate it](expected-speed.md#speed-calculated-not-measured).

## Newer versions: calculated, not measured

**None of this ran on our machine.** The other engines have moved on since December 23, most of them a lot. For a rough idea of
today we multiply our own measurement by the gain that was reported since. State of January 1, 2027, tokens per second:

| | MoE 0.3.3 | Crucible 0.63.0 | faf 3.0.0 | Loom 0.3.0 | Gufo 0.46.0 | libosmos 0.40.0 |
|---|---:|---:|---:|---:|---:|---:|
| Reasoning before prose, after 18k tokens | 72 to 76 | 81 to 84 | 72 to 83 | 67.1 | 84 | 64 to 69 |
| Reasoning before code, after 18k tokens | 78 to 81 | 90 to 94 | 82 to 90 | 77.4 | 95 | 68 to 70 |
| Editing a file | 140 to 191 | 107.0 § | 128.7 § | 159.8 | at least 152 | 76.5 § |
| Reading 8k tokens | 1,710 to 1,800 | 2,260 to 2,290 | 2,040 to 2,210 | 2,388 | 2,100 to 2,200 | 1,860 to 1,880 |
| Reading 18k tokens | 1,660 | 2,450 to 2,490 | 2,230 | 2,396 | 2,120 to 2,180 | 1,780 § |
| 4 users, together | 124 to 146 | 187 to 188 | 154 to 180 | 163.6 | 108.4 § | 115 to 136 |
| 8 users, together | 126 to 178 | 218 to 226 | 159 to 195 | – | 135.6 § | 131 to 150 |

§ An older version, as measured on December 23: nobody reported a gain we can use for this task. The newest one is probably faster.
"–" means never measured. **The order is no ranking:** these values are calculated, most ranges are wide, and many overlap.

**Our own values are calculated, and such calculations of ours have often been too friendly.** We compared 54 older ones with what the device
showed later: 25 gave between two thirds and one and a half times the calculated gain, 7 gave more, 11 only a part, and 11 nothing or a loss. The
median was 77 %. So rather expect less: [what MoE reaches if only part of the gain arrives](expected-speed.md#if-only-part-of-the-gain-arrives).

**MoE is still not the fastest engine.** Against the version we measured, 0.3.3 should write 6 to 12 % faster, edit files 10 to 51 %, and
serve four people 4 to 23 % and eight people 3 to 46 % faster. The lower value is the program out of the box, the upper one `scripts/serve.sh`. The
others gained too, so with one user most of them write faster.
Closest to the front is editing a file: Loom lies within our range. Loom is the only engine with the same version as then, so its values
are measured.

Where each gain comes from:

- **MoE 0.3.3:** from the [expected speed](expected-speed.md). The lower value is `moe serve` with the device profile, the upper one is `scripts/serve.sh` with
  nearly all switches, some of which can change single tokens. Nothing new in 0.3.3 is counted, so the values are those of 0.3.2. For reading 18k tokens there is only the value out of
  the box. Nothing new since 0.2.2 has run on a device.
- **Crucible:** the gain of 0.53.0 in the project's own [paired test](https://github.com/jaedync/crucible-strix-halo/pull/309), same prompts and
  settings before and after: 13 to 14 % for one user, 22 to 23 % for four and 27 % for eight, applied to our value of 0.52.0. The lower value for eight
  users is its [older test series](https://github.com/jaedync/crucible-strix-halo/blob/v0.63.0/docs/RESULTS.md), 22 %. The paired test does not say whether the
  users had different prompts. The upper value for reasoning adds 3.7 % for another weight package. Reading: a third party,
  [strix.jreb.nl](https://strix.jreb.nl/), measured 0.51.2 and 0.63.0 on one machine of the same kind, 30 to 35 % faster; we apply that to our own
  value of 0.51.2.
- **faf**, with the package `speedy`: the upper values are its [published averages](https://github.com/Cheblan/faf/blob/3.0.0/docs/BENCHMARKS.md), one user 31 % faster
  than 2.1.0, four users 40 % and eight 33 % faster than 2.2.0. The prompts were the same, the answers were not. The lower values for
  reasoning use only the gain up to 2.3.0 on an [answer that stayed identical](https://github.com/Cheblan/faf/tree/3.0.0/docs/benchmarks), 23 %, and our measurement before the
  inserted sentence (‡ above). The lower values for several users leave that sentence out too. Reading 8k tokens lies between its gains for
  4k (25 %) and 16k (36 %).
- **Gufo:** writing after 16k tokens is 37 to 38 % faster, from comparisons on one machine each: [0.44.0 to 0.45.0](https://github.com/gufo-org/gufo/releases/tag/v0.45.0),
  then [#2652](https://github.com/gufo-org/gufo/pull/2652) and [#2704](https://github.com/gufo-org/gufo/pull/2704). Reading: 21 to 27 % for 8k tokens and 20 to 23 % for 16k, from its
  [tables](https://github.com/gufo-org/gufo/blob/v0.46.0/docs/internal/models/nemochonk-nano/BENCHMARKS.md). Editing a file: 7.5 % from #2652 alone, so a lower limit. For several users it reports much more, but
  with the same prompt for all of them or without saying so. We do not carry that over, and 135.6 for eight users is certainly too low.
- **libosmos:** its release notes of [0.37.1](https://github.com/mrsirg97-rgb/libosmos/releases/tag/v0.37.1) (1 to 9 % for one user, 2 to 4 % for several, 6 to 7 % for reading 4k tokens,
  which we apply to 8k), [0.37.2](https://github.com/mrsirg97-rgb/libosmos/releases/tag/v0.37.2) (one user 19.5 %, four users 5.8 %, eight 3 %) and
  [0.38.3](https://github.com/mrsirg97-rgb/libosmos/releases/tag/v0.38.3) (about 10 % for one user; for four and eight up to 16 and 15 %, for eight with other weights).
- **Super Roc** is left out: it skips part of the model's work.

These gains were reported on other texts, often with more power, and with settings we have not checked. A real measurement of all of
them, on one machine, comes as soon as we have one again.

## Corrected on January 1, 2027

The first table of that day had mistakes of ours. What changed for the other engines, and why:

| | Before | Now | Why |
|---|---:|---:|---|
| faf, reasoning before prose / code | 80 to 83 / 86 to 90 | 72 to 83 / 82 to 90 | the 31 % came from answers that were not the same; 23 % is what the same answer shows |
| faf, 4 / 8 users | 180 / 195 | 154 to 180 / 159 to 195 | the lower value now leaves out the inserted sentence (‡) |
| faf, reading 8k | 1,630 § | 2,040 to 2,210 | its gains for 4k and 16k were there, we had not used them |
| libosmos, reasoning before prose / code | 63 / 67 | 64 to 69 / 68 to 70 | we had missed 0.37.1 |
| libosmos, 4 / 8 users | 112 to 128 / 125 to 144 | 115 to 136 / 131 to 150 | the same, and a part of 0.37.2 |
| libosmos, reading 8k | 1,763 § | 1,860 to 1,880 | 0.37.1 names a gain for reading; we had said there was none |
| Gufo, reading 8k | 2,140 | 2,100 to 2,200 | we had compared two different chips |
| Gufo, editing a file | 141.9 § | at least 152 | a paired test of this very task exists; we had said there was none |
| Crucible, 8 users | 225 to 226 | 218 to 226 | its own older test series shows less than the paired test |

Earlier that day Crucible had been up to 107 before code and up to 199 and 232 for four and eight users. Those came from two runs that had not written the
same text.

**Our own values changed too.** Reading 8k tokens with `scripts/serve.sh` fell from 1,790 to 1,860 to 1,730 to 1,800, because `prefill.even_rows` is on there and we had not
counted what it costs. The lower value of every row is now the program out of the box. Before, it was the best switches.

## Not in the table

Two more engines run this model on this kind of machine. **We have not measured them.** What they say about themselves cannot be set beside our values:
[Strigid 0.8.0](https://github.com/strigid-ai/strigid) names 141.3 tokens per second for code. That is visible code without reasoning, always the
most likely token, after a short prompt; our rows are reasoning with sampling, for which it names 85.3. It has 4-bit weights of its own.
[PwnPeter 1.6.0](https://github.com/PwnPeter/Mistral5-Nano-Strix-Halo-gfx1151) names 71.1 for prose, 82.9 for code with little reasoning and 168 for
four users, with the original weights; prompts, sampling and power are not given. We want to measure both in the next comparison.

## Where MoE loses time

We looked at when the tokens of December 23 arrived. With several users most of the gap has one cause, **the pass with eight rows.** In a pass the
model computes one token for every row, and with eight users each of them has one. Ours takes too long:

| One pass with eight users | Time, MoE 0.1.2 = 100 | |
|---|---:|---|
| MoE 0.1.2 | 100 | measured |
| Crucible 0.52.0 | 85 | measured |
| MoE 0.3.3, best switches, same tokens | 88 | calculated |
| MoE 0.3.3, plus a switch that can change single tokens | 84 | calculated |

Shorter is better. The measured times come from the arrival of the tokens at the client. Crucible has become faster since, so 84 would not catch the
version of today.

- **Eight people:** the shorter pass explains all of Crucible's lead over the whole round. The switches that shorten ours are built and have never
  run on a device.
- **Four people:** Loom and Crucible guess ahead for all four and got about seven tokens out of a pass, MoE four. With a pass as long as ours was,
  guessing would have cost more than it gives. From about 88 on the scale above it begins to pay, calculated.
- **One person:** we found no single fault. Another guessed token in the same pass costs us too much, so we guess less far ahead. Only small steps are
  in sight.
- **Long prompts:** our matrix products for the experts use less of the GPU than Loom's. Switches that are built close a part of the gap. We know of
  no proven way to Loom's speed.

The pass with eight rows is the first thing we will measure on the next device: four users, eight users and editing files all depend on it.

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
