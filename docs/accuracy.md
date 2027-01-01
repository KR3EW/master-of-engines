# Accuracy: what is measured and how to read it

Speed without accuracy is not a result. The device profile uses the tier `fast`, since 0.2.6 with the weights of
[`--accuracy fast`](#computed-fast-near-and-close); its deviation
from the tier `exact` belongs next to the speed. What is measured so far, and what is not, is
listed [below](#measured-the-fast-mode). Without a profile the tier is `exact`.
The crate `moe-eval` produces that number. This page says what it measures, how, and what the
numbers do and do not tell you.

## The two sides

Every measurement compares a **candidate** with a **reference**.

- The reference is the tier `exact`: the model as the vendor describes it, with the published
  weights, computed by the scalar backend of MoE. It was checked against an independent PyTorch
  implementation on two tiny test models, and against the model code the vendor published: all 40
  blocks with the original weights, computed in FP32 on the CPU, on three texts of 40, 40 and 48
  tokens. Over the 128 positions the mean KL was 4e-11 and the most likely token was the same
  everywhere. The GPU routines of that code were replaced by PyTorch equivalents, the loop over
  the experts and the cache of the attention are our own. Not checked: longer texts, above all
  those over 2048 tokens, where the model starts to select positions; the draft head; pictures;
  the vendor's server with its FP8 activations. The tier is slow, so its result can be stored once
  and reused (a *reference pack*, see below).
- The candidate is whatever is being judged: a faster tier, another backend, a build with an
  approximation switched on. Every switch that can change the output is listed by name and value
  in the result (`candidate.approximations`). A result with an unlisted switch is wrong, however
  good its numbers look.

Both sides must have read the same model files and the same tokens. The result therefore
carries the SHA-256 of every model file, the digest of the corpus set and a digest over the
token IDs.

## The two paths

An engine does two different things, and it can be accurate at one and not at the other.

**Read path** (`read` in the result, `prefill` on the leaderboard). Both sides read the same
text token by token (teacher forcing). At every position the two distributions over the next
token are compared. This is the classic measurement and the one most published numbers refer
to.

**Write path** (`write` in the result, `decode` on the leaderboard). The candidate writes text
the way it does in production: with drafts, in bundles, with whatever it does to be fast while
generating. This path exists because some engines verify drafts with fewer experts than they
read with, or write with a coarser copy of the weights. On the read path such an engine looks
better than what it writes.

### How the write path is compared

Two inexact systems that write freely drift apart after the first differing token, and from
there on they are no longer answering the same question. The comparison therefore keeps the
candidate on the reference text:

1. The reference writes `N` tokens after a prompt, one position at a time. Tokens are chosen by
   a *chooser* that is a pure function of the logits and the position: greedy, or sampling as
   a maximum search with noise keyed by seed, position and token. This is the reference text
   `y_1 … y_N`.
2. The candidate gets the same prompt and the same chooser and writes in **rounds**. A round
   delivers one or more tokens (an accepted draft delivers several), and for each token the
   logits it was chosen from.
3. The tokens of a round are checked against the reference text in order. Equal: the position
   counts as a match. The first token that differs counts as a **mismatch**; the rest of that
   round is discarded, because it was written after a prefix the reference never produced; the
   candidate's text is cut back and the reference token `y_t` is put in its place (*forcing*).
   Then the next round starts.

Every position is compared exactly once, always under the reference prefix. At every position
the logits of both sides are compared with the same metrics as on the read path.

With the same seed and position-keyed noise, **a candidate that computes the same logits as the
reference writes the same text**: zero mismatches, zero divergence, in every bundle size and
with any draft source. If an "exact" build does not reproduce the reference text, it is not
exact.

Writing always runs for exactly `N` tokens per prompt; it does not stop at an end-of-sequence
token. The prompts are the first tokens of the corpus texts, so the continuation has a natural
context in every category.

For MoE the candidate writes with the draft driver of the engine (`moe-draft`): proposals from
the context and from the model's multi-token-prediction head, the cost gate, the exact
acceptance rule. Tokens are chosen by the production sampler (`moe-sample`), by default with
the vendor's settings (temperature 1.0, `min_p` 0.005) and a fixed seed. Two details differ
from a live server and change no token: the gate decides from a fixed cost table instead of
measured pass times, so that the result file is reproducible; and after a forced token the
candidate returns to the checkpoint taken at the start of the round and restarts its
conversation, which drops the draft of the model head for that round.

A consequence of forcing: after a mismatch the candidate starts a fresh round. With a high
mismatch rate its drafts are restarted more often than in production. This changes how many
tokens it delivers per round, not whether a position matches.

## The numbers

KL divergences are in **nats**. Agreements and shares are fractions between 0 and 1 in the
result file; the leaderboard prints them as percentages.

| Field | Meaning |
|---|---|
| `kl_mean`, `kl_median`, `kl_p99`, `kl_max` | `KL(reference ‖ candidate)` per position: mean, median, 99th percentile, largest |
| `top1_agreement` | share of positions where both sides have the same most likely token |
| `near_tie_share` | share of positions where the reference's two most likely tokens are within `near_tie_margin` logits of each other (default 0.1) |
| `top1_agreement_decided` | top-1 agreement on the positions that are *not* near-ties |
| `top1_agreement_near_tie` | top-1 agreement on the near-ties only |
| `topk_agreement` | mean share of the reference's top-k tokens found in the candidate's top-k (default k = 10) |
| `logit_err_max`, `logit_err_mean` | largest and mean absolute difference of the raw logits |
| `logit_err_centered_max` | largest logit difference after removing the mean difference of the position |
| `ppl_reference`, `ppl_candidate`, `ppl_ratio`, `nll_delta` | perplexity of both sides on the text, their ratio, and the difference of the mean negative log-likelihoods |
| `ci` | 95 % confidence intervals of the main numbers |

Write path only:

| Field | Meaning |
|---|---|
| `token_mismatch_rate` | share of positions where the candidate, given the reference prefix, wrote another token |
| `kl_at_mismatch_mean`, `kl_at_mismatch_max` | KL divergence at the mismatching positions |
| `kl_at_match_mean` | KL divergence at the matching positions |
| `mismatches_near_tie` | mismatches at positions where the reference itself was a near-tie |
| `identical_texts` | texts reproduced token for token |
| `candidate_rounds`, `candidate_tokens_per_round`, `candidate_tokens_discarded` | how the candidate wrote during the measurement |

### How to read them

- **`kl_mean` is the headline.** It answers "how different are the distributions on average".
  As a feel for the scale: independent noise of standard deviation σ on every logit gives a KL
  divergence of about σ²/2 · (1 − Σ p²). A mean of 0.001 nats corresponds to logit noise of
  roughly 0.05.
- **`kl_p99` and `kl_max` show the bad positions.** A candidate can have a fine mean and still
  be badly wrong at one position in a hundred. For an agent that runs for thousands of tokens,
  the tail matters more than the mean.
- **Do not judge by raw `top1_agreement`.** When the reference's two best tokens are almost
  equally likely, the smallest numerical difference flips the winner, and nothing of value was
  lost. `top1_agreement_decided` leaves those positions out; it is the number that says whether
  the candidate picks the wrong token when there was a right one. `near_tie_share` tells you how
  much of the corpus was set aside.
- **`logit_err_*` is for engine developers.** Logits are only defined up to a constant per
  position; a backend that adds 3.0 to every logit has a `logit_err_max` of 3.0 and exactly the
  same distribution. `logit_err_centered_max` removes that freedom.
- **`ppl_ratio` near 1 is necessary, not sufficient.** Errors of opposite sign cancel in a
  perplexity. Symmetric noise barely moves it while the KL divergence shows it plainly.
- **`token_mismatch_rate` depends on the chooser.** With greedy choice it counts flipped
  top-1 tokens. With sampling and shared noise it is of the order of the total variation
  between the two distributions, which is at most `sqrt(kl / 2)`. Always read it together
  with `chooser`.

### Arithmetic

All per-position arithmetic is done in `f64` on log-probabilities relative to the row maximum.
The KL divergence is evaluated as `Σ [p_i (ln p_i − ln q_i) + q_i − p_i]`; the added terms sum
to zero, every summand is non-negative in exact arithmetic, and identical rows give exactly
`0.0`. Top-k sets break ties by the smaller token ID. Quantiles use the nearest-rank rule, so
they are always observed values. Rows with NaN or infinite logits are an error, not a number.

### Confidence intervals

Positions of one text are not independent, so the uncertainty is estimated by resampling
**texts**: a replicate draws as many texts as the set has, with replacement, pools their
positions and evaluates the statistic; the interval is the central 95 % of 1,000 replicates
(percentile bootstrap). The resampling uses a fixed seed that is written into the result, so
the same measurement always reports the same interval.

The interval says how much the number would move with *other texts of the same kind*. It says
nothing about texts of another kind, and nothing about the run-to-run variation of a backend
that is not deterministic.

## Measured: the fast mode

How far the recipe `fast-v0` is from the tier `exact`: `KL(exact ‖ fast)` in nats. There are two series. They used
different texts, lengths and arithmetic, so they do not replace each other, and neither is *the* value.

| Series | Path | Language | Texts | Positions | `kl_mean` (95 %) | Median | 99th percentile | Largest | Same most likely token |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1, corpus | reading | English | 27 | 2,160 | **0.0195** (0.013 to 0.028) | 0.0085 | 0.141 | 6.36 | 93.2 % |
| 1, corpus | generating | English | 27 | 1,728 | **0.0276** (0.013 to 0.051) | 0.0078 | 0.256 | 10.01 | 93.4 % |
| 2, prompt kernels | reading | German | 10 | 320 | 0.0156 (0.008 to 0.023) | 0.0063 | 0.082 | 1.10 | 94.4 % |
| 2, prompt kernels | reading | English | 10 | 320 | 0.0130 (0.010 to 0.016) | 0.0079 | 0.092 | 0.25 | 92.5 % |

**These are our own measurements and not confirmed results.** No reference is published yet that others could compare
with, and the kernels of the profile that generate were not measured. Result files for the leaderboard therefore keep
`accuracy.status` at `not-measured`.

What to take from it:

- **Typical positions are close, single ones are not.** The median stays below 0.01 everywhere, but the largest value is
  10. The mean depends strongly on whether such a position is in the sample, hence the wide intervals.
- **Answers in the chat format are not measured yet.** Series 1 contains two chats, but only their beginnings: reading
  covered the system text and the start of the user's question, and generating continued the system text after 32
  tokens, which is not how a conversation runs. These two texts have the highest means of the series, 0.07 and 0.11
  when reading and 0.11 and 0.27 when generating, and hold its largest values. They are part of the result, but they
  do not say how far answers in a chat deviate. The chat of series 2 was read as plain text, without control tokens.
- **Generating:** 7.2 % of the sampled tokens differed from those of the reference, given the same text before them.

### Series 1: our corpus, reading and generating

Made with `moe-eval` on the scalar CPU backend, both sides, from the published weights. The 27 English texts of the
corpus below (prose, code, technical text, tables, structured data, numbers, the beginnings of two chats, one long
text). Reading: the first 80 tokens of each text, every position. Generating: 64 tokens after a prompt of 32, sampled with the settings of
the vendor and with drafts, as described above. The intervals are bootstrap intervals over texts. The texts are short,
so the series says nothing about long prompts. The scalar backend computes the recipe exactly; the profile adds the
rounding of its own kernels.

### Series 2: longer prompts with the prompt kernels of the profile

Prompts of 411, 640, 1,024 and 2,048 tokens on the device of the profile.

- **Texts.** Ten pairs of a German and an English text: eight are official versions of the same publications of the
  European Commission from October to December 2026 (questions and answers, a speech, a statement, information pages;
  © European Union, CC BY 4.0), one is prose from our corpus (the same genre, not a translation) and one is a chat
  written in both languages. They are not the corpus described below, and `moe-eval` did not produce these numbers.
- **Positions.** Each text was cut to each of the four lengths and read as one prompt from an empty state. Eight
  positions count per prompt: the last one and seven before it, 48 tokens apart. That makes 10 texts × 4 lengths ×
  8 positions per language.
- **Both sides on the same device**, with the published weights. The reference used the recipe `exact` and exact
  arithmetic, the candidate the recipe `fast-v0` and the prompt kernels of the profile (`pdense_x`, `h128v`). Complete
  rows of logits were compared.
- **Uncertainty.** The intervals are 95 % intervals over the ten texts (Student's t), not over positions, because the
  positions of one text are not independent. It is wide for German: one text has a mean of 0.044, most of it from the
  single position with 1.10. The difference between the languages, 0.003 ± 0.007, is not significant.
- **Where it comes from.** The same recipe with exact arithmetic deviates by 0.0141, so nearly everything is the
  recipe and the prompt kernels add next to nothing.
- **An earlier, smaller run** on the device gave 0.028 for three German prose texts (192 positions) and 0.006 for one
  generated English log (192 positions). So few texts show mostly the choice of texts.

### Both series

**Which versions.** 0.1.0, 0.1.1, 0.1.2 and 0.2.0 use the same recipe. Their prompt kernels are the ones of series 2 or
gave the same bits on the full model in every prompt compared; for the new prompt path of 0.2.0 (`sieve`) the tokens of
all 24 answers were compared, not the logits. 0.2.2 to 0.2.5 use the same recipe by default (`plain`); they
have not run on a device, so nothing was compared there. **Since 0.2.6 the default is `fast`:** both series are about
`--accuracy plain`, and nothing here was measured with the new default. 0.3.0 and 0.3.1 have the recipes of 0.2.6.

**What the profile approximates.** The recipe `fast-v0` stores every weight matrix except the routed experts and the
token embedding in 4 to 8 bits; those two keep the published format. Reading a prompt uses FP16 operands, so its results are not bit-identical to generating the same
tokens; that rounding is part of the numbers of series 2. The experts of the generating kernels add in another fixed order.
Every expert the model selects is computed, in every layer, for prompts, written tokens and drafts alike. The output head
finds the token that all logits would give; since 0.2.0 it leaves out tokens whose upper bound
proves that they cannot win. Shortcuts without a proof exist only in the draft head, whose proposals the model verifies.

**Not covered:** the kernels of the profile that generate. They read the same weights but add in another order than the
kernels measured here. Generating German text was not measured, and prompts beyond 2,048 tokens were only sampled with
two pairs of texts.

## Computed: `fast`, `near` and `close`

***Computed on the CPU with the packed weights, not yet confirmed on the device. `fast` is the default of the device profile since
0.2.6, on the strength of these computed values.** The kernels of the device round differently from this computation, and the speed of `near` and `close` is not measured.*

What [`--accuracy`](device-profile.md#accuracy) gives, against the tier `exact`, in nats. `plain` is the packing of
0.2.0 and of the series above.

| `--accuracy` | `--prompt-weights` | Reading: KL divergence (95 %) | Writing: KL divergence (95 %) | Writing: loss per token | Same best token | Weights read per pass |
|---|---|---:|---:|---:|---:|---:|
| `plain`, default up to 0.2.5 | `packed` | 0.0158 (0.0125 to 0.0191) | 0.0151 (0.0127 to 0.0177) | 0.0130 | 95.9 % | 3.63 GB |
| `plain` | `original` | 0.0008 (0.0007 to 0.0010) | 0.0129 (0.0107 to 0.0152) | 0.0113 | 96.2 % | 3.63 GB |
| **`fast`, default since 0.2.6** | `packed` | 0.0069 (0.0055 to 0.0083) | 0.0067 (0.0057 to 0.0078) | 0.0050 | 97.3 % | 3.68 GB |
| `fast` | `original` | 0.0008 (0.0007 to 0.0010) | 0.0061 (0.0051 to 0.0071) | 0.0042 | 97.6 % | 3.68 GB |
| `near` | `packed` | not computed | 0.0041 (0.0035 to 0.0048) | 0.0033 | 97.7 % | 3.95 GB |
| `close` | `packed` | 0.0024 (0.0018 to 0.0031) | 0.0023 (0.0019 to 0.0028) | 0.0022 | 98.3 % | 4.43 GB |
| `close` | `original` | 0.0008 (0.0007 to 0.0010) | 0.0021 (0.0016 to 0.0025) | 0.0018 | 98.4 % | 4.43 GB |

**How to read it.** Smaller is closer to our tier `exact`, the original weights on the vendor's FP8 grid; 0 is the same. That tier is
itself 0.0035 away from a [reference made from the published BF16 values](#computed-the-texts-and-the-reference-of-strixjrebnl), against which
`fast` has 0.0086 on other texts. The column "Writing" is for text the model
writes itself: there the choice of `--accuracy` matters most, and `--prompt-weights original` adds 10 to 15 %.

**Where the numbers come from.** Everything about closeness is computed on the processor. The bytes are counted from the
sizes of the matrices, for one row without a draft. Nothing in this table is measured on the device, and it says nothing about
speed.

- **`near`** was computed on the texts for writing only, and not with `original`. Paired with `fast` it is closer by 0.0026
  (0.0021 to 0.0031), paired with `close` it is farther by 0.0018 (0.0016 to 0.0021).
- **Reading:** 574 positions in 24 texts, German and English prose, code and chats. The value is a lower bound from the
  20 most likely tokens, computed as for the other engines in the comparison. Over all 7,496 positions of these texts
  and the whole vocabulary it is higher: 0.0161, 0.0075 and 0.0029, and 0.0010 with the original weights.
- **Writing:** 7,680 positions in 60 texts, after prompts of 28 to 62 tokens. The texts stop after 128 tokens, and 58 of them
  are still reasoning there. About 95 % of the tokens are English. Finished answers and German text are not measured. The
  divergence is over the whole vocabulary. The loss is the logit of the best token minus that of the chosen one, both
  by the exact weights. It hangs on few positions where the best token changes, so it scatters more than the divergence.
- **Chats deviate most.** Reading them, `fast` has 0.0098 for chats with a German question and 0.0078 for English ones,
  prose 0.0041 and 0.0048. Two thirds of the text of the German chats is English, because it includes the reasoning of
  the model.
- **None of these texts shaped the weights.** The texts for the rounding are others, in `eval/calibration`.
- **How far the CPU can be trusted here.** `plain` on the CPU gave 0.0158 where version 0.1.2 gave 0.0156 on the device,
  and it chose the token of 0.1.2 at every position of its eight answers. That says nothing yet about the kernels that
  only `close` uses.

**Beside other engines `fast` is not the most accurate when writing.** *The column `fast` is that of 0.2.1-rc.1, with 5 bits
around the experts. The present one is closer, but was not computed on these texts.* Each row is the text one engine wrote for the same
eight questions: the loss of that engine, and ours at the same positions.

| Text by | Its own loss | `plain` | `fast` | `close` |
|---|---:|---:|---:|---:|
| libosmos | 0.0012 | 0.0176 | 0.0085 | 0.0021 |
| Loom | 0.0046 | 0.0207 | 0.0092 | 0.0023 |
| Gufo | 0.0050 | 0.0177 | 0.0108 | 0.0010 |
| Crucible | 0.0209 | 0.0193 | 0.0133 | 0.0033 |

- `fast` is behind libosmos, Loom and Gufo; all three differences are outside the 95 % range. Against Crucible the
  difference is within it.
- `close` is ahead of Loom, Gufo and Crucible, outside the range. Against libosmos the difference is within it: neither
  is shown to be better.
- When reading, `fast` (now 0.0069) is ahead of Crucible (0.0138), outside the range.
- Eight questions are few. The texts of the others were written on the device, our values are computed. `near` was not computed on
  these texts.

## Computed: the texts and the reference of strix.jreb.nl

***The values of MoE are computed on a CPU with the packed weights, those of the other engines were measured on a device. The two are
not the same kind of number: what the kernels of a device round is missing in ours.***

[strix.jreb.nl](https://strix.jreb.nl/) shows how far engines are from a reference on
[20 windows of English WikiText](https://github.com/JohannesBertens/strix-benchmarks/tree/main/scripts/nemochonk/kld), 10,240 positions, and
publishes the 200 most likely tokens of the reference at each. We computed the same number, the KL divergence over these 200 tokens and
one bucket for all others. The values from there were measured on a device, December 21 to 24:

| | KL divergence (95 %) | Same best token | Measured or computed |
|---|---:|---:|---|
| Gufo 0.44.0 | 0.0015 (0.0013 to 0.0016) | 98.1 % | measured on a device |
| Loom 0.3.0, UD-Q4_K_XL and Q8_0 (the same values) | 0.0015 (0.0013 to 0.0017) | 98.0 % | measured on a device |
| Loom 0.3.0, Ciru CROWN | 0.0017 (0.0015 to 0.0019) | 97.8 % | measured on a device |
| faf 2.1.1, near-native | 0.0018 (0.0016 to 0.0021) | 97.9 % | measured on a device |
| libosmos 0.35.5 | 0.0037 (0.0033 to 0.0043) | 96.7 % | measured on a device |
| **MoE, `--accuracy close`** | 0.0049 (0.0042 to 0.0057) | 96.4 % | **computed** on a CPU |
| **MoE, `--accuracy near`** | 0.0063 (0.0059 to 0.0068) | 95.7 % | **computed** on a CPU |
| **MoE, `--accuracy fast`** | 0.0086 (0.0078 to 0.0095) | 95.1 % | **computed** on a CPU |
| Loom 0.3.0, Ciru MASTERCLASS | 0.0097 (0.0089 to 0.0105) | 94.6 % | measured on a device |
| **MoE, `--accuracy plain`** | 0.0144 (0.0130 to 0.0160) | 94.3 % | **computed** on a CPU |
| Crucible 0.51.2 | 0.0146 (0.0132 to 0.0161) | 93.9 % | measured on a device |
| *our tier `exact`: the original on the FP8 grid* | *0.0035 (0.0031 to 0.0040)* | *96.8 %* | *computed on a CPU* |
| *the original in BF16, computed by us* | *0.0012 (0.0010 to 0.0013)* | *98.2 %* | *computed on a CPU* |

- **MoE is less accurate here than Gufo, faf and Loom with three of its four sets of weights,** with every `--accuracy`. libosmos has
  a lower value than all of ours too; only its range and that of `close` just touch.
- **The table has every result for this model published there** as of December 28. They hold for the versions and weights named; the
  engines have newer ones. The 95 % ranges are ours, from the values per window.
- **Two readings of the same files.** The vendor ships most dense matrices in BF16 with scales for FP8. This reference uses the BF16
  values as they are; our tier `exact`, and everything packed from it, first rounds them to the FP8 grid as the vendor's software
  does. That alone is 0.0035 here, so no `--accuracy` of MoE can come below about that.
- **Values below about 0.002 cannot be told apart.** The reference itself, read in pieces of 128 tokens instead of at once, is 0.0015
  away from itself.
- Against our own tier `exact` the same positions give 0.0127 with `plain`, 0.0068 with `fast`, 0.0045 with `near` and 0.0025 with
  `close`, near the table above for other texts.
- Not covered: the rounding of the kernels of the device, chats, other languages.

## Prompts read with the original weights

***Computed on the CPU, not yet confirmed on the device. Off by default (`--prompt-weights original`).***

The prompt path multiplies with FP16 copies of the dense weights. They can be made from the published weights instead of
the packed ones: the same bytes on the device, the same kernels. The numbers are in the [table above](#computed-fast-near-and-close).

- **What the model writes gains less than what it reads.** Without `--copy-blocks` no written token comes straight from the
  prompt path: the last token of a prompt and every written token go through the packed weights. The conversation
  they continue is closer to the original.
- **Paired, the divergence while writing falls** by 0.0022 with `plain` (0.0016 to 0.0029), by 0.0007 with `fast` (0.0004 to
  0.0009) and by 0.0002 with `close` (0.0001 to 0.0003). With `fast` and `close` the loss falls too, but within its 95 % range.
- **Reading is the same with every `--accuracy`,** because the prompt then never meets the packed matrices of the trunk.
- **With `--copy-blocks`** long copied passages of an answer are checked on the prompt path, so with the original weights
  too. When one conversation runs alone with enough memory and no interruptions, the same tokens determine
  the same blocks. Under a different load, block boundaries can move and the answer can change. We have not
  measured `--copy-blocks` together with `--prompt-weights original`.
- **Short prompts gain nothing.** A conversation with fewer than 32 tokens before the last one is read by the write path.
  Every later message of it is read by the prompt path, with all that came before.
- **Not read through the copies:** the routed experts, which are never packed and have their published values on both
  paths; norms, convolutions and the embedding, as published; the output matrix and the draft block, packed.

## Conversations kept in `f16` or `fp8`: computed on a CPU, not confirmed on the device

***Computed with the published weights. Nothing here was measured on a device. The default is `f32`, which rounds nothing.***

What [`--conversation-format`](server.md#long-conversations) costs: the KL divergence from the same computation with `f32`, in
nats. It comes on top of what the weights cost (above).

| Format | Documentation, 39,576 tokens (95 %) | Research notes, 92,167 tokens | Source code, 95,684 tokens | Same best token | Hidden numbers found, in the two long texts |
|---|---:|---:|---:|---:|---:|
| `f32`, computed in other pieces | 0.00014 (0.00012 to 0.00018) | 0.00009 (0.00008 to 0.00011) | 0.00007 (0.00007 to 0.00008) | 99.7 to 99.9 % | 19 of 20, 19 of 20 |
| `f16` | 0.00041 (0.00037 to 0.00046) | 0.00055 (0.00051 to 0.00059) | 0.00020 (0.00018 to 0.00022) | 99.2 to 99.8 % | 19 of 20, 19 of 20 |
| `fp8` | 0.0044 (0.0022 to 0.0084) | 0.0026 (0.0025 to 0.0027) | 0.0029 (0.0013 to 0.0062) | 98.0 to 98.9 % | 19 of 20, 19 of 20 |

**How to read it.** The first row is the noise of the computation itself: the same format, only cut into other pieces. `f16` is three to
six times that, `fp8` 28 to 40 times. In two of the texts about half of the value of `fp8` comes from one single position each; without
it they are at 0.0024 and 0.0013.

- **Limits set before the computation:** for `f16`, an upper end below 0.0001 or a value of at most ten times the noise of the same text;
  for `fp8`, an upper end below 0.002. `f16` is within its limit in all three texts, by the second condition only: the first one lay
  below the noise. `fp8` is above its limit in all three.
- **The hidden numbers:** 20 per long text, 15 of them with names that are easy to confuse. The test counts only if `f32` finds at
  least 18 and a store that was damaged on purpose at most 4. That one found 1 and 4, so in the source code the test only just
  counts. In each text the missing number is the same one for every format. A test with five numbers in the shortest text did not count.
- **Length:** up to 95,684 tokens the divergence of `f16` did not grow. That of `fp8` is higher at the end of the source code, because of
  the single position there. Longer conversations were not computed.
- **`fp8` is the storage format of the vendor's reference,** so `f32` keeps more than the vendor does. Whether that gives better answers is
  not known.

**Single positions where the output becomes almost uniform.** At rare positions nearly all tokens become about equally likely. Among the
27,661 positions counted here that happened twice with `f32` and twice with `fp8`, once at the same position. With `fp8` one position was
lost that was fine with `f32`, and at another it was the other way round: there `fp8` was right, and the divergence counts that as its
error. For `f16` it was looked for in the first two texts only, and not found. These are too few for a rate. Whether the model or our
computation causes it is open.

**What was computed.** Three given texts (English documentation, German research notes, source code), with the begin-of-sequence token,
not answers the model wrote. Every eighth position counts, from 2,048 tokens on. The intervals are bootstrap intervals over blocks of 32
counted positions within one text, so they say nothing about other texts.

## The corpus

`eval/corpus/` holds 48 texts written for this project and dedicated to the public domain
(CC0): German and English prose, technical text, chats with a system message, code in Rust,
Python, C and TypeScript, JSON and tool calls, Markdown tables, arithmetic, mixed-language text,
and three long texts in which later parts depend on facts from thousands of tokens earlier.
`eval/corpus/README.md` describes it.

Two sets:

| Set | Texts | Tokens (Mistral 5 Nano tokenizer, with BOS, chats in prompt format v15) | Use |
|---|---:|---:|---|
| `small` | 12 | 9,368 | continuous integration, slow references |
| `full` | 48 | 54,554 | published numbers |

Every file is listed in `manifest.json` with its SHA-256. A set is identified by its *set
digest* (the SHA-256 over the `<sha256>  <path>` lines of its files); that digest is the
`corpus_sha256` of a result. `moe-eval` refuses to measure on a corpus that differs from its
manifest.

Chats are stored as message lists. With a model's tokenizer file, `moe-eval` encodes them the
way the model sees a conversation: for Mistral 5 Nano the prompt format v15 with its control
tokens (system text, model settings with the default reasoning effort, `[INST]` turns,
assistant turns with tool calls, tool results; a final assistant turn is closed with `</s>`).
The tokenizer identifier then ends in `:chat=v15`. Without a tokenizer that knows the format,
chats are flattened into a neutral transcript (`<role>` lines).

The corpus is small. It is large enough to tell 0.001 from 0.002 nats and to find tail
positions at the 1 % level; it is not a statement about every kind of text. It contains no
image input, no very long documents (the longest text is about 8,000 tokens) and only two
natural languages in depth.

## Memory, and why reference packs hold full rows

A row of logits for Mistral 5 Nano is 262,144 values: 1 MiB as `f32`. The logits of a corpus do
not fit into memory, and nothing in `moe-eval` keeps them:

- **In step** (default for two local backends). Texts are read in chunks of 16 rows; both
  sides compute the chunk, every scored row is reduced to its metrics (88 bytes) and dropped.
  Peak memory is two chunks of logits (32 MiB at the default) plus what the backends need. No
  disk, no approximation.
- **Reference pack.** The reference rows are written to a file once; later comparisons read
  the file instead of running the reference.

A pack stores **complete rows**. The KL divergence needs the reference probability of every
token; a file with the 64 or 200 most likely tokens plus the rest mass can bound the divergence
but cannot compute it. Two encodings:

| Encoding | Bytes per row (Nano) | Exactness |
|---|---:|---|
| `f32-logits` | 1,048,576 | bit-exact: the same numbers as against the live reference |
| `f16-logprobs` | 524,288 | log-probabilities in half precision; moves the reference by 1e-7 to a few 1e-6 nats |

The noise floor of `f16-logprobs` is far below the divergence of any lossy tier (1e-3 and
more), but above the difference between two backends that are meant to be exact; compare those
against `f32-logits` or in step.

Rows are what makes a pack large, so a pack can thin the scored positions (`stride`): every
token is still read, but only every n-th position gets a row.

| Pack for Mistral 5 Nano | Rows | `f32-logits` | `f16-logprobs` |
|---|---:|---:|---:|
| `small`, every position | 9,368 | 9.1 GiB | 4.6 GiB |
| `small`, every 8th position | 1,177 | 1.1 GiB | 0.57 GiB |
| `full`, every position | 54,554 | 53 GiB | 27 GiB |
| `full`, every 8th position | 6,842 | 6.7 GiB | 3.3 GiB |

### Pack file layout (version 1, little-endian)

```text
offset 0   8 bytes   magic "MOEREFPK"
       8   u32       layout version (1)
      12   u32       H = length of the header in bytes
      16   H bytes   header, UTF-8 JSON
           0-7 bytes zero padding to a multiple of 8
           body      for every text of the header, in order:
                       tokens   u32 × tokens
                       rows     (f32 | f16) × vocab × rows, positions ascending
           8 bytes   magic "MOEREFEN"
           32 bytes  SHA-256 over every byte before this field (content hash)
```

The header names: `vocab`, `encoding`, the model with the SHA-256 of each of its files, the
reference side (engine, version, backend, tier, recipe), the corpus set with its digest, the
tokenizer, the selection of positions (`stride`, `offset`), and per text its ID, token count,
row count and a hash of its tokens.

Two hashes identify a pack:

- `key_sha256` (in the header) is a hash over what *determines* the content: model file
  hashes, corpus digest, tokenizer, token hashes, tier, recipe, vocabulary and selection. Packs
  with the same key hold the same reference, whoever computed them and in whichever encoding.
- The **content hash** (the last 32 bytes) identifies the bytes of this file. It is what a
  result quotes as `reference_sha256`.

Reading a pack checks the file size against the header before any row is read, compares the
tokens of every text with the tokens of the candidate (another tokenizer or prompt format is an
error, not a slightly different number), and verifies the content hash at the end.

## The result file

`moe-eval` writes an *accuracy manifest*: one JSON file, schema `moe-accuracy-manifest` version
`0.1`, with

- `model` (ID, files with hashes), `vocab`;
- `reference` and `candidate`: engine, version, backend, tier, recipe, `approximations`
  (name and value of every switch that can change the output);
- `corpus`: name, revision, set, set digest, tokenizer, number of texts and tokens, digest of
  the tokens;
- `reference_pack`: content hash, key and encoding, if a pack was used;
- `read` and `write`: the numbers of each path with confidence intervals and per-text results;
- `http`: the approximate comparison described below, if one was made;
- `notes`.

The file contains no time stamp and no host name; the same measurement gives the same bytes.

The benchmark tool copies the leaderboard's `accuracy` object from it
(`AccuracyManifest::leaderboard_accuracy`):

| Leaderboard field (format 0.4, unchanged since 0.2) | From the manifest |
|---|---|
| `status` | `measured` |
| `reference_tier` | `reference.tier` (must be `exact`) |
| `reference_sha256` | `reference_pack.content_sha256`, or the pack key if both sides ran in step |
| `corpus_sha256` | `corpus.sha256` |
| `prefill.positions`, `.kld_mean`, `.kld_p99` | `read.summary.positions`, `.kl_mean`, `.kl_p99` |
| `prefill.top1_agreement_pct` | `read.summary.top1_agreement × 100` |
| `prefill.ppl_ratio` | `read.summary.ppl_ratio` |
| `decode.*` | the same fields of `write.summary` |
| `settings.approximations` | `candidate.approximations`, plus a `kind` for every switch (see [methodology.md](methodology.md#approximation-switches)) |

The leaderboard takes the plain top-1 agreement. The manifest additionally holds the top-1
agreement without near-ties, the mismatch rate of the write path and all intervals.

## Your own measurement on the device

The program `moe-eval` below computes on the processor only. To compare what the kernels of the device give, `moe logits`
writes full rows of logits at any positions, on the paths a server uses: [measure the accuracy yourself](measure-accuracy.md).

## Other engines over HTTP: an approximation

An OpenAI-compatible endpoint does not hand out logits. The most it reports per position is the
log-probability of its `N` most likely tokens. `moe-eval` can compare that with the full
reference rows (one request per scored position: the prefix as token IDs, one new token,
`logprobs: N`). The result is stored under `http` and carries the sentence "approximation from
reported top-N log-probabilities" in the file itself.

What this measures:

- **Top-1 agreement**, exactly, as far as reported token texts map back to token IDs.
- **Top-k overlap** for `k ≤ N`.
- A **lower bound of the KL divergence** (`kl_lower_bound_*`). With `M` the reported tokens,
  all other tokens merged into one outcome "rest":
  `Σ_{i∈M} p_i ln(p_i/q_i) + p_rest ln(p_rest/q_rest) ≤ KL(p ‖ q)`.
  The true divergence can be larger by any amount if the remote engine reshuffles probability
  inside the tail. `reference_mass_covered_mean` says how much of the reference distribution
  the bound actually looks at.

What it cannot measure:

- the KL divergence itself, its percentiles, any logit error;
- perplexity (the next token of the text is often not among the reported ones);
- **the write path as the engine runs it.** A forced prefix with one new token per request
  never exercises a drafted bundle. An engine that verifies drafts with fewer experts looks
  exact here;
- whether the endpoint reports the distribution it samples from. Some servers report
  log-probabilities after temperature and filters, some round them.

A `kl_lower_bound_mean` must never be put in the same column as a `kl_mean`. For an engine
that should stand next to ours in a table, the full comparison needs its logits: a native
export of full rows in the pack layout above is enough.

## Running it

The program `moe-eval` (crate `moe-eval`, feature `reference`) measures the scalar reference
backend with a precision recipe or a pack cache against tier `exact`:

```sh
cargo build --release -p moe-eval --features reference

# a recipe against exact, both paths, the small set
target/release/moe-eval compare --model /path/to/model --reference exact \
    --candidate fast-v0 --set small --out fast-v0.accuracy.json

# compute the reference once (read pack and write pack), then compare candidates with it
target/release/moe-eval reference-pack --model /path/to/model --reference exact \
    --set small --out-read small.refpack --out-write small.write.refpack
target/release/moe-eval compare --model /path/to/model --candidate dense8-v0 \
    --reference-pack small.refpack --write-pack small.write.refpack --set small \
    --out dense8-v0.accuracy.json

# read a result back, with the leaderboard's accuracy object
target/release/moe-eval check fast-v0.accuracy.json --reference-id mistral5-nano-ref-v1
```

A candidate is a built-in recipe (`exact`, `dense8-v0`, `close-v0`, `fast-v1`, `fast-v0`), a recipe file or a pack
cache file built from the model. Further options (`moe-eval help`): `--path read|write|both`,
`--stride N` (score every N-th position on the read path), `--max-tokens N` (cut every text),
`--prompt-tokens`, `--new-tokens`, `--chooser greedy|sample:SEED`, `--draft gate|off|all|fixed:N`,
`--threads N`.

- **Progress** goes to stderr, one line per text with its time.
- **Interruptions.** The result of every finished text is kept in `<out>.partial/` (a pack in
  `<pack>.parts/`). Started again with the same arguments, a run continues after the last
  finished text and writes the same file as an uninterrupted run. Other arguments with the
  same output are refused.
- **Threads** do not change any number: the reference sums every value in a fixed order, the
  texts are processed in corpus order, and the metrics run on one thread.

A **write pack** holds, per prompt, the text the reference wrote after it and the rows each
written token was chosen from. Its header carries `write` (chooser, prompt and written tokens)
and per text the range of positions that have rows (`rows_from`, `rows_to`); both also enter
`key_sha256`. A comparison refuses a write pack that was written with another chooser or
other lengths. A read pack is version 1 exactly as described above.

The crate also ships small programs for the corpus and the cost of the comparison:

```sh
# verify the corpus against its manifest
cargo run -p moe-eval --example corpus_manifest -- eval/corpus

# count tokens with a model's tokenizer
cargo run --release -p moe-eval --features tekken --example corpus_tokens -- \
    eval/corpus /path/to/model/tekken.json

# two toy backends on the small set: read path, write path, manifest
cargo run --release -p moe-eval --example compare -- eval/corpus \
    --set small --sigma 0.05 --out accuracy.json --pack reference.refpack

# what the comparison itself costs at a vocabulary of 262,144
cargo run --release -p moe-eval --example cost -- 262144
```

The example `compare` runs with the toy backend that ships with the crate: a small
deterministic model and a copy with known noise on its logits. The tests use the same pair to
check that identical backends give exactly zero and that a known disturbance is measured at
the size the theory predicts; with `MOE_TINY_MODEL_DIR` set, the tests of the feature
`reference` run the whole path on the published tiny checkpoint and its rescaled variant.
