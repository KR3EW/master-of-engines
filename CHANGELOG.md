# Changelog

## 0.3.3

**This build has not run on a Radeon,** like everything new since 0.2.2. The [verification report](docs/verification-0.3.3.md) says what was
checked without one and what is open. It is not calculated to be faster than 0.3.2. Every new switch is off by default, in `scripts/serve.sh` too.

### Before you update from 0.3.2

- **Use the kernel cache of this release.** Five kernels are new, and the two caches cannot be exchanged.
- **If you use `--tuned`, run `moe tune` again.** The results of 0.3.2 are not used; the start says so and goes on without them.
- **Conversations on disk are read again once.** The old files stay until their space is needed.
- **Packed weights stay** if they were made after the last change of the model files.

### To go back to 0.3.2

- **Write the service again** with the `serve.sh` of 0.3.2 if you had written it with `--switches-off` or `--copy-numbered`. It names options
  that 0.3.2 refuses, and would not start.
- **Take every other option and profile key that is new here out of your own calls and profiles,** such as `--probe-drafts` and
  `--ready-switches`. 0.3.2 does not start with them, whatever their value.
- Its kernel cache, its results of `moe tune` and its saved conversations count again. Packed weights are used by both.

### New

- `moe-bench` measures how fast the visible answer is written, apart from the reasoning: `write-prose` and `write-code`, and both
  behind a prompt of 18,000 tokens (`--scenarios writing`). The older tasks mostly stop before the answer begins. A run whose
  answer is cut off, too short or cannot be counted does not count and says why. Suite version 0.3; all other tasks are
  unchanged, and so is the result format. It has not run against a real model yet. See [visible answers](docs/methodology.md#visible-answers).
- `scripts/measure.sh` measures a machine with one command: it looks at the system, starts the server without and then with the
  switches of `serve.sh`, runs four short tasks with `moe-bench`, and writes one file without private data. It sends nothing. It stops
  after 45 minutes or when the GPU gets too hot. Tested with a stand-in for the server, not on a device. See
  [Help us test](docs/help-us-test.md#what-measuresh-does).
- `write.fast.index_select` = `one` selects the positions of the attention in one kernel per layer instead of five behind a
  barrier each: 32 steps less per pass in conversations of more than 2,048 tokens. The same bits. For contexts of up to 32,768
  tokens without `--grow-context`; any other start says in the log that it keeps the separate ones. Off by default, not measured on
  a device. It adds five kernels: a build of this needs a kernel cache made for it, that of 0.3.2 does not go with it.
- `moe serve --ready-switches on` gives the built-in profile two switches that no device has measured yet: `--join-prompts 8` and
  `draft_group` = `kept`. They keep every token and use no kernel the profile does not use anyway. With eight short prompts at once
  the first answer begins later and, as calculated, the last one sooner. Off by default, not measured on a device. `--tuned` and
  options you name win. `scripts/serve.sh --switches-off` names them as off.
- `moe serve --pass-rule cost --probe-drafts` finds out while two to four people write whether drafts pay. Until now a starting
  estimate that was too high for eight rows could keep drafts out until the restart. In replays of recorded drafts with assumed times
  it drafts where that is faster for all together and stops where it is not. One user whose drafts are seldom right can still write slower than
  without drafts. Off
  by default, not measured on a device. `/v1/moe/stats` counts the tries under `draft_probes`. See
  [several users](docs/several-users.md#finding-out-whether-drafts-pay).
- `--copy-numbered` and `--copy-blocks` go together: long passages of a file that was shown with line numbers are checked in blocks as
  well. `moe serve` no longer refuses the two, and `scripts/serve.sh --copy-numbered` keeps the `--copy-blocks` it adds where the
  installed version takes both. In replays without the model, answers that wrote a whole numbered file again took 42 % less modelled time
  than with `--copy-numbered` alone; everyday work of agents hardly changed. Single tokens can differ from those with `--copy-blocks`
  alone. `--copy-numbered` stays off by default and is not measured on a device. See
  [expected speed](docs/expected-speed.md#--copy-numbered).
- `--copy-numbered` also finds listings of the forms `12→text` and `12: text`.

### Fixed

- `--copy-numbered` no longer takes a space from every line of an excerpt whose lines are all indented by an even number of spaces. Such an excerpt was hardly
  copied before; the answers were right. Since 0.3.0.

Both known problems of 0.3.2 are repaired:

- **A read error while the server starts no longer removes conversations kept with `--disk-keep restarts`.** They stay, the log says
  how many and why (`conversations_not_read`), and the next start tries again. Until then they are read again from the text your client
  sends. Only what is gone, was damaged or belongs to another key is removed. Their space counts towards `--disk-bytes`, and when it is
  needed they go before those in use. A file that cannot be removed counts as well.
- **With `--background auto`, `cached_tokens` is right again** for a background request that was interrupted, also if another one leaves
  the queue while its conversation is looked for on disk. What it had read is also no longer given up for that reason.

Also:

- **`--accuracy close` stays locked after an update** if `moe tune` found wrong numbers from its kernels, until `moe tune` has checked them
  again with this version, driver and power setting. Since 0.2.1-rc.1 an update of MoE lifted the lock; up to 0.2.2 a new driver did too.
- When a safety check stops the server, the process ends at once after the message. In all versions before, the graphics driver cleaned up first,
  while it could still be translating kernels: that could crash or hang instead of ending with exit code 3. Not seen on a device.
- JPEG files whose Adobe marker names an unknown colour transform (not 0, 1 or 2) are read instead of refused, as libjpeg-turbo does. Since 0.2.1-rc.1, which
  brought `--vision`.

### Tests

- The random scenes of `tests/interplay` have a wider set (`MOE_INTERPLAY_WIDER=1`): answers that keep to a form, copied text,
  conversations in host memory, a disk that has to keep something free. The scenes from before are unchanged.
- `--fetch-ahead` has tests for who keeps a place while the disk works, and for a conversation that had to go before its turn.

## 0.3.2

**This build has not run on a Radeon.** The [verification report](docs/verification-0.3.2.md) says what was checked without one and what
is open. Most of this version is repairs. The new switches are off by default, except `prefill.even_rows` with `--accuracy close` in
`scripts/serve.sh`.

### Before you update from 0.3.1

- **Use the kernel cache of this release.** The list of kernels has changed, and the two caches cannot be exchanged.
- **If you use `--tuned`, run `moe tune` again.** The results of 0.3.1 are not used; the start says so and goes on without them.
- **Conversations on disk are read again once.** With `--disk-keep restarts` the first request in each saved conversation reads it again from
  its text. The old files stay until their space is needed.
- **Packed weights stay** if they were made after the last change of the model files. The first start reads about 7 GB of the model once in
  the background, to note what they were made from. Otherwise they are packed again.
- **One directory, one setting:** a start with `--disk-keep run`, which is the default, removes what `--disk-keep restarts` had kept in the
  same `--disk-dir`, and the other way round.

### To go back to 0.3.1

- **Run `scripts/install.sh --version 0.3.1`, or use its program together with its own kernel cache.** Its results of `moe tune` and its saved
  conversations count again. It cannot use those of 0.3.2. Packed weights are used by both.
- **If `scripts/serve.sh --unit` wrote your service, write it again after that,** with the same call. With `--disk` the service of 0.3.2
  names `--disk-keep-free`, and 0.3.1 ends with exit code 2 at that option. With `--accuracy close` it names a file with `even_rows`, which
  0.3.1 refuses there.
- **Take every other option and profile key that is new here out of your own calls and profiles.** 0.3.1 does not start with them, whatever
  their value.

### Known problems

- **A read error while the server starts can remove conversations kept with `--disk-keep restarts`,** even if it would have passed. They are then
  read again from the text your client sends. The same in 0.3.1.
- **With `--background auto`, `cached_tokens` can be too high** for a background request that was interrupted and then went on, if another one
  left the queue meanwhile. It then counts tokens the request had read itself. No text of others is in it, and the answer is right. New in 0.3.2.

### What changed

- `scripts/serve.sh --disk` keeps long conversations on disk instead of reading them again: up to 262,144 tokens each, at most
  100 GB and at most half of what is free, at most 200 GB written per day. It is off unless you name it, because the text of
  conversations is then written, encrypted. `--clear-disk` removes it all. For the container there is `container/disk.yaml`.
  None of this has run on a device.
- With `--disk` a request waits up to an hour for its turn and not 60 seconds (`MOE_QUEUE_TIMEOUT_S`), because with long conversations
  those before it can take many minutes. A value you have set wins, and `--unit` now writes it into the service. Your client
  [has to wait as long](docs/server.md#limits-and-the-queue). Without `--disk` nothing changes.
- [Computed on a CPU](docs/accuracy.md#conversations-kept-in-f16-or-fp8-computed-on-a-cpu-not-confirmed-on-the-device): what
  `--conversation-format f16` and `fp8` cost in accuracy, in three texts of up to 95,684 tokens. The default stays `f32`.
- `moe serve --disk-keep-free SIZE` leaves so much of the disk free, whoever fills it. Off by default.
- A directory for `--disk-dir` that others can open or that cannot be written to is refused before the model is loaded. Until now
  that was said after minutes of loading.
- `moe serve --expect-reasoning on` checks the hidden marker that opens the reasoning as a draft in the first
  writing pass, so that the first visible text comes a pass sooner. Off by default, not measured on the device.
  `/v1/moe/stats` counts it under `expected_openings`.
- The server can keep answers to a form: JSON by `response_format`, forced tool calls by `tool_choice`, and strict tool
  arguments. Off by default (`MOE_STRUCTURED_OUTPUT=1`); without it such requests are refused as before. Requests that ask
  for no form are computed as before. See [structured output](docs/server.md#structured-output).
- `MOE_MESSAGES_API=1` also serves the Messages API (`/v1/messages`, `/v1/messages/count_tokens`), without stored state. Off by
  default.
- `GET /v1/models/{id}`.
- `moe serve --fetch-ahead on` brings the conversation of the next request back from disk while the answers before it
  are still written, if there is memory for it. Off by default; needs `--disk-dir`. The order of the requests and the
  tokens stay the same. It has only been replayed with a cost model and tested without a device.
- `moe tune --repeat` measures every winner a second time before it counts. In simulations at most 12 % of whole runs
  then had a wrong winner; without it at most 41 %, and 50 % in 0.3.1. One user's writing is now compared at equal rows, so that gains
  are found that were called unclear, and short prompts can make a switch win.
- `moe tune --mixed --users 8` measures eight switches in 24 fixed rows of several at once instead of one after the other, and
  then the winners as one set. In simulations it found about 65 % of what there was to gain, and one switch after the other 36 to 46 %
  in the same time. No device has run it. Off by default.
- `prefill.small_experts_rows` (768 or 3072) reads short chunks with small expert tiles, while longer ones keep `expert_space`.
  Calculated 0.1 s less for a prompt of 540 tokens; not measured. It rounds differently up to the limit. Off by default;
  `moe tune --allow-rounding` tries it.
- `write.fast.draft_filter` = `free` proposes drafts for requests with `top_p` below 1 without that filter, from the
  short list on the GPU. Every token is still verified with the settings of the request. Off by default, not measured
  on a device. `moe tune --sampling` measures it.
- `prefill.even_rows` now also goes with `--accuracy close`, with every pair of expert kernels and with every
  combination of `pdense_wide`, `attn_merged` and `gdp_fold` the profile accepts. Before, `close` refused it and the others had no
  kernels for it in the cache. Without a profile there is `--prefill-even-rows`. Off by default, the same bits, speed not measured.
  `scripts/serve.sh` turns it on with `--accuracy close` too, as it does with the other weights. By a calculation reading prompts takes
  up to about 12 % longer with it; `--switches-off` leaves it out.
- `write.fast.weight_loads` = `stream` marks the loads of the weights of the write path as not needed again soon. Mesa 26.3.2 and
  26.3.3 then keep them from staying in the inner caches of the GPU, but not in its memory-side cache of 32 MB; that takes a later
  Mesa. The same bits. Off by default, speed not measured; with eight rows it may be slower. The kernels
  of `mul_add`, which `scripts/serve.sh` turns on, have no such form yet. `moe tune` measures it.
- `moe serve --separate-keys` reuses what was read before only for requests with the same `prompt_cache_key` (or `user`). Without
  it whoever may use the server can find out by guessing how another conversation begins: `cached_tokens` and the time tell how
  far a guess was right. No text of others is given out either way. Off by default.
- `moe serve --grow-context --open-at 24576` serves conversations up to that length before the longer ones are proven, which took
  about a minute of the start in old measurements. Off by default, not measured in this version.
- `moe rehearse --memory` counts what a start asks the device for and compares it with the memory plan, without a device.

### Fixed

All of it is also in 0.3.1, and since 0.2.1-rc.1 where a line does not name another version. That is read from the code of each
version, not tried with it.

- With `--disk-keep restarts`, conversations saved with other weights went on with the new ones if the files had the same names
  and sizes, and so did those saved with a recipe file that was edited since. The answers could be wrong.
- With `join`, which `scripts/serve.sh` turns on, the server could end with exit code 3: with `--grow-context` when memory went
  back to the machine between a draft and its pass, and possibly where a conversation grew into the next size of buffers. All
  running answers were lost. Programs that use the backend without the strict checks of `moe serve` could get numbers of one
  conversation into the state of another after a pass that failed.
- With `--disk-dir` and `--draft off` or `--draft-sources lookup` the server ended with exit code 3 when it put the first long
  conversation on disk, again after every start.
- With `--disk-dir`: the count of bytes written per day was lost when the disk was full, a conversation too large for the limits
  pushed out all others, a read error that passes deleted good files while the server ran (at the start it still can, see the known
  problems), and what was refused once was never tried again. With
  `--disk-keep restarts` an interrupted start could leave an empty key file, and a power cut pages without their end.
- `moe generate` and programs without a guard took a healthy device for a lost one if several submissions together took longer
  than `--fence-timeout`, and did not notice a single submission above the limit. In all versions before.
- With `--grow-context`, `moe serve` ended with "safety stop" when memory was short for a moment. Now a finished conversation gives
  up its place, or the request waits.
- With `--disk-dir`, a conversation that had to come from disk could wait 20 seconds while the server had idle work to do, and beside
  a long prompt it was not fetched at all (since 0.2.4).
- With `--open-at` and two or more users, a request that overtook others could end the server. Since 0.2.4.
- With several users: whoever leaves the queue no longer blocks those behind, a prompt that waits for the disk no longer holds up the
  answers of others, and a paused background answer no longer takes memory promised to someone else.
- `moe tune` took a damaged file of results for an empty one and lost all measurements, among them which switch had ended the
  program. The file is kept now. A second Ctrl-C, a short call after a long one, and a change of the power settings no longer
  spoil the result either.
- Packed weights did not always notice another model in the same directory, for example one of which only some layers were trained
  further, and old weights then ran together with new ones. A small file beside them now says what they were made from. After a
  copy of the model the first start reads about 7 GB once more to compare, and says so.
- `moe tune` measured with the unpacked weights if packing failed, and `moe logits` went on with another model of the same size
  after an interruption. Both now notice. Since 0.2.6.
- The cache for packed weights was too small for all three accuracies: the third one silently removed the first. It now holds
  11 GB, 12.5 GB with the file for `--head-screen`, and names what it removes. Since 0.2.6, which brought the third.
- `--plan-only` said that `near` and `close` do not fit where the server starts with `fast`. The plan now names the weights.
  Since 0.2.6.
- `moe tune` checks the matrix instruction with rows a multiple of 16 bytes apart. The old check broke the rule of Vulkan
  it relies on (VUID 08986), so a correct driver could have failed it.
- `moe kernels` and the tests refuse a new kernel that breaks this rule and has no twin that keeps it. In 0.3.1, 148 of
  the 1,671 kernels break it; the built-in profile uses 30 of them to read prompts. Generating text uses none. Versions
  up to 0.2.0 have such kernels too.
- The memory plan with `--grow-context` was 1.3 to about 10 GB too small: the start was let in, loaded the model, and could end in
  the warm-up for want of memory. With `--prompt-weights original` a check counted 6.8 GB twice and could refuse a start that
  fits (since 0.2.2). `--keep-free` above 16 GB and `--park-bytes` now count from the beginning.
- With `--grow-context` and little memory, long prompts were let in without room for their buffers. Their answers ended with an
  error. Now they wait, or are refused at once.
- One request with very many small values, tool calls or keys could take gigabytes of memory or hold up all others. In all versions
  before. Now a body may have 262,144 JSON values (400 `too_many_values`), large bodies that arrive together wait for room and get 503
  if there is none in time, and `X-MoE-Adjusted` names at most eight messages that were left out. Files of a model with sizes no model
  has are refused when they are read.
- A tool call with a name no function can have is now text. Before, it came back with the next turn and the conversation was
  refused from then on. In all versions before.
- Messages that client libraries build from a stream are accepted when they come back (`parsed`, `parsed_arguments`, `null`).
  All versions before refused them.
- With `--disk-dir`, a conversation that waited more than 30 seconds for memory is now fetched from disk. Before, the
  server took that wait for a disk that hangs and read the whole conversation again. The answers were right either way. Since 0.2.4.
- With `--copy-blocks`, a copied chain that reaches a picture stays within the usual write width; with `--max-pass-rows` from 8 to
  30 the answer could end with an error there (since 0.3.0 at the latest). Block times no longer affect the price of drafts.
- With `--copy-blocks --grow-context` and little memory, a copied chain could be let in without room for it, or fail when only its
  first rows were right. The answer ended with an error.
- Without `--grow-context`, every draft failed whose steps did not fit into one submission. They now run one by one.
- With `join`, drafts and passes stayed apart until the next start once a draft had reached the length proven so far.
- With `--disk-dir`, a file left by a start that was killed could stop the next one where every start has the same process number, as in
  a container. Parts of a conversation that was gone on with while it was saved were written twice.
- Packing weights in a container could fail on a leftover of an earlier start and remove the file of another one. `moe generate`,
  `moe logits` and `moe tune` packed with too little free memory, which `moe prepare` and the server refuse.
- `moe tune` could take a jump of the clock for a gain, and keep two switches together that were slower than one of them alone.
- When waiting for the device failed for want of memory, the error said that there was no room, although the device was lost.
- With `--background auto`, a request could report the `cached_tokens` of another one that had been interrupted and left.
- Each time the driver refused one of the buffers for conversations above 131,072 tokens, those made before it were lost until the end
  of the program.
- The file of `--head-screen`, 0.5 GB, stayed in the memory of the server after it was on the device. Since 0.2.0.

## 0.3.1

**This build has not run on a Radeon.** The [verification report](docs/verification-0.3.1.md) includes
25,000 simulated runs, per-module coverage, memory plans and instructions for repeating the checks.
These are not speed measurements. The three new switches are off by default.

- At temperature zero, a valid `top_p` below 1 no longer forces the target head to send all logits back
  to the CPU when there is no logit bias. Greedy selection ignores the nucleus filter. Draft selection is unchanged.
  This is automatic. With `--copy-blocks`, these requests can now use the block head too. Its rounding can change
  individual tokens compared with 0.3.0.
- `prefill.compact_experts` reduces the temporary space between the two expert products during prompt reading.
  `prefill.direct_kv` can skip copying the prefix of a conversation before packing it. Both [profile options](docs/device-profile.md)
  are off by default. They do not change the chunk size. The smaller buffer can let the server use closer weights
  instead of falling back to a smaller recipe. That can change answers. For comparisons use `--accuracy plain` on both sides.
- `moe serve --pass-rule cost --probe-widths` occasionally tries a wider pass instead of relying on the initial
  time estimate. Off by default. With `--copy-blocks`, changes in scheduling can change individual tokens.
- Use the kernel cache for this build even if the new switches are off. The list of kernels has changed.
  If you use `--tuned`, run `moe tune` again. Tuning results and saved conversations are version-specific.
- To go back to 0.3.0, use its binaries, kernel cache, profile and state directory. Drop `--probe-widths` and
  remove both new profile keys entirely: 0.3.0 rejects even `false`. Restart with the old options.

## 0.3.0

**This version has not run on a Radeon.** Both new server options are off by default.
The speed estimates in the release notes are calculations, not device measurements.

### Before you update from 0.2.6

- Install the kernel cache supplied with this release. The kernels have not changed.
- If you use `--tuned`, run `moe tune` again. Tuning starts from scratch. Neither choices nor unfinished runs carry over.
- With `--disk-keep restarts`, expect the first request in each saved conversation to read the conversation again.
  If you go back, 0.2.6 cannot reuse conversations or tuning results saved by 0.3.0 either.
- As in 0.2.6, the device profile defaults to `--accuracy fast`. A correction to our earlier advice: with `--copy-blocks`,
  a change in load can move block boundaries and change individual words even with the same seed.

### What changed

- `moe serve --copy-numbered` can propose text from numbered files in user messages and tool results without
  copying the line numbers. It still verifies every token. It needs drafts and does not work with `--copy-blocks`.
  `scripts/serve.sh` leaves out its usual `--copy-blocks` when you ask for `--copy-numbered`.
- With `--first-token-first on`, when no answer is underway, the server can write a first token before reading
  the next waiting prompt. That token can be a control token: the first text may still come later.
- `moe tune` now tests switches for two and four users according to the passes the selected rule can make.
  It reports inconclusive comparisons when the mix of pass sizes changes too much.
- `scripts/serve.sh` still starts for one user unless you specify `--users`. It now points this out at startup.
  With `--accuracy close` it keeps `--pass-rule cost` and `--join-prompts 8` unless overridden. Conflicting
  options such as `--pass-users` with `--pass-rule cost` now exit with status 2 even with `--print` or `--unit`.
- When the engine shortens a planned copy block, it now charges its copy budget only for the rows it checks
  as a block. It no longer counts a short writing pass as a failed block. This affected 0.2.1-rc.1 through 0.2.6.
- `moe-bench compare` and the leaderboard no longer treat the end of an answer without text as a winning
  time to first token. This affected versions since 0.1.0. The measured values remain visible.

## 0.2.6

What is new since 0.2.5. Which versions are released is on the
[page of the releases](https://github.com/KR3EW/master-of-engines/releases).

**Read this before you update from 0.2.5:**

- **Answers change: `--accuracy fast` is now the default of the device profile.** Computed on a processor, the mean KL divergence
  from our own exact mode while writing falls from 0.015 to 0.0067. That mode is itself a little away from the published weights:
  against a reference made from those, on other texts, `fast` has [0.0086 and `plain` 0.0144](docs/accuracy.md#computed-the-texts-and-the-reference-of-strixjrebnl).
  By the bytes alone `fast` is about 1 % slower for one user. None of this is measured on a device. `--accuracy plain` gives the weights of 0.2.0 to 0.2.5.
- **Run `moe prepare --model DIR` once before the first start** (`scripts/serve.sh --prepare`). It packs those weights on your machine,
  2.8 GB in `~/.cache/moe`, and makes the file of `--head-screen` if it is missing. Without it the first start uses `plain`, makes
  both while it is idle, and the next start uses them. If you used `--accuracy fast` before, the file is there already.
- **Conversations saved with `--disk-keep restarts` are read again from their text,** once after the update, and once more if the
  weights are packed only after the first start.
- **Take the kernel cache of this version,** which comes with the release. That of 0.2.5 does not fit, and the device profile
  does not start with it: 102 modules are new, 100 for `--accuracy near` and two for `write.fast.ahead` = `draft`. The other 1,560 are
  those of 0.2.5, byte for byte.

### What changes by itself

- **The kernels for the new weights** are those `--accuracy fast` had in 0.2.5.
- **0.12 GB more memory,** so with some numbers of users and contexts
  [one finished conversation less](docs/several-users.md#context-and-memory) stays in memory. Where that does not fit, the start goes on
  with `plain` and says so, unless `fast` was asked for by name. That is the case for eight users with 65536 tokens each together with
  `--copy-blocks` and `prefill.half_streams`.
- **An idle server makes the small file first,** in about three minutes, and then the weights. In 0.2.5 with `--accuracy fast` both came at
  the end of the long work.
- **The log says how long the packing still takes** (`minutes_left`), and `"state":"ready"` when everything is there.
- **`moe tune` packs the weights first if they are missing,** so that it measures what the server will use.
- **`/v1/moe/stats` says how long the GPU waits for the processor:** `engine.write_times`, and the same for each request in the
  log. Until now this time was hidden in `pass_seconds` and `mtp_seconds`. See [the counters](docs/server.md#engine-counters).
- `moe tune` measures switches that fill the same gap (`gdp_beside`, `experts_beside`, `moe_beside`) one on top of the other, so
  that each is on only if it adds something.

### New

- **`--accuracy near`,** between `fast` and `close`: 5 bits for the inputs of the recurrent layers and 8 bits for their outputs, the
  rest as with `fast`. Computed on a processor over 7,680 written positions, the mean KL divergence from the exact weights is
  0.0041, after 0.0151 with `plain`, 0.0067 with `fast` and 0.0023 with `close`. Calculated, one user writes 5 to 6 % slower than with
  `plain`. **It has not run on a device.** It goes with all switches of the profile, which `close` does not, and needs a file of
  3.1 GB, made like that of `fast`: `moe prepare --accuracy near`.
- `moe prepare`: makes the files a server otherwise makes in idle time. Needs no device, uses all cores, ends with an error if
  something could not be made.
- `moe logits`: writes every logit at chosen positions of given token sequences, on the paths a server uses, so that anybody can
  [measure the accuracy](docs/measure-accuracy.md) of MoE with any weights and switches. It has run on a processor only.
- `MOE_CORS_ORIGINS`: web pages that may ask [from inside a browser](docs/server.md#web-pages-in-a-browser). Off by default, and only for
  origins you name.

### New switches, off until you turn them on

- `write.fast.ahead` = `tables`, for one user: the page tables of the next step are made while the GPU computes this one.
  It changes no bit of an answer. `moe tune` measures it.
- `write.fast.ahead` = `draft`, for one user: that, and the pass takes the draft behind it into its submission, so the GPU waits
  once less for each pass. The tokens of an answer stay the same. `moe tune` measures it.
- Neither value of `write.fast.ahead` has run on a device.
- `write.fast.expert_start` = `all`: as `early`, in passes of two to four rows too, so for one user with drafts and for a few
  users. The bits are the same. It has not run on a device, and it can be slower; `moe tune` measures it.
- `prefill.experts_beside`: the routed experts of a layer start beside the recurrent mixer in front of them when a
  prompt is read. No bit of an answer changes and no kernel is new. It has not run on a device.

## 0.2.5

What is new since 0.2.4. Which versions are released is on the
[page of the releases](https://github.com/KR3EW/master-of-engines/releases).

**Read this before you update from 0.2.4:**

- **Nothing here has run on a device,** as in 0.2.2 to 0.2.4. The speed of this version is not measured. The last version with
  measured speed is 0.2.0.
- **Take the kernel cache of this version,** which comes with the release. That of 0.2.4 does not fit, and the device profile
  does not start with it: 14 modules are new. The other 1,546 are those of 0.2.4, byte for byte.
- **Run `moe tune` again if you use `--tuned`.** Results hold for one version and one list of kernels. Until then the server
  starts without those of 0.2.4 and says so.
- **Conversations that 0.2.4 saved with `--disk-keep restarts` are read again from their text,** once each. If you go back, 0.2.4
  does not use those of 0.2.5 either.
- The files of `--head-screen` and `--accuracy`, those in `--pack-cache` and the checksums of the weights are used as before.
- **If you change nothing, the same kernels run as with 0.2.4.** What does change is in the next list.
- If you come from an earlier version, read the same lists of the versions between below too.

### What changes by itself

- **A client that takes nothing of its answer for two minutes loses its connection.** A line that is slow but steady is not cut
  off; one that takes less than about 3 KB a second can be, because the server sees progress only when a good part of what the
  system holds for the client is gone. That value is calculated from measurements on a Mac; Linux can differ. A computer that
  sleeps for longer than two minutes has to ask again. `MOE_WRITE_TIMEOUT_S` sets the time, `0` switches it off.
- **An answer that is finished no longer keeps its place until its client has read it.** What is not fetched yet waits in memory,
  up to 64 MB for all together.
- **The start log says the memory limit of the container or service** (cgroups, version 1 and 2), what it covers and whether the
  process may need more: event `memory_limit`, before the load and again after it. So a limit that is too small is known before
  Linux ends the server in the middle of the load. `moe doctor` says the limit too. It is only said; nothing is refused.
- **With `--disk-dir`, nothing is fetched from disk any more for a client that has left,** and what was begun stops, unless another
  request waits for the same conversation. `cache.disk_fetch_left` in `/v1/moe/stats` counts them.

### New switches, off until you turn them on

None of them has run on a device, and none changes a bit of an answer. `moe tune` measures them.

- `write.fast.expert_start` = `early`, for five to eight users who write at the same time: the routed experts start beside the
  input projections of the GDP mixer. `moe tune --users 8` measures it.
- `prefill.expert_blocks`, for reading prompts: the activations of the first expert product lie in memory as the matrix
  instructions take them, so a load uses four whole cache lines instead of a quarter of sixteen. That is counted, not timed.
- `write.fast.host_read` = `lean`, which was there before, now covers passes of five to eight rows too.
- `moe tune --users` also measures `final_stretch_us`, and `host_read`, `head_scan` and `moe_up` as one switch
  (`small_ones_users`).

### Fixed

For everybody:

- A client that stopped reading a long streamed answer, for example a laptop that went to sleep, kept its place although the
  answer was finished. With one user all others got 503 until its connection was gone. In all versions before; in 0.1.0 the
  whole engine stood still.
- While such a client was connected, a second Ctrl-C or SIGTERM ended the server only after `MOE_SHUTDOWN_GRACE_S`, not at once.
  In all versions before.
- A tool sent without `parameters`, or with `null`, is described to the model with `{}`, as Mistral's own library does. All
  versions before wrote an empty schema of an object instead.

Only with `write.fast.head_rank` = `free`, which is off by default:

- In a pass of one row with `top_k` or `top_p`, the step that checks the rank of the drawn token could find its count of
  candidates already cleared, because a barrier was missing. Such a token is then usually drawn again from the whole output
  matrix, which only costs time; that a token outside `top_k` or `top_p` gets through cannot be ruled out. In 0.2.2 to 0.2.4. The
  check of the recorded lists now compares the ranges of writes as well and refuses this.

Only with `--grow-context`, `--disk-dir` or `--background`:

- `--grow-context`, or `--background` with `flex` requests: while an answer waits, its client gets a sign of life every ten
  seconds. If it took none of them for many hours, they could fill the room kept for its answer, and then the whole engine stood
  still until that client read again or its connection was gone. Found by reading the code, never seen. In 0.2.4.
- `--disk-dir`: a request that waited was still fetched from disk after its client had left, and idle conversations could go for
  it. The answers were right. In 0.2.1-rc.1 to 0.2.4.
- `--grow-context --disk-dir`: a request whose conversation was on disk could wait until the last answer had been read again. In
  0.2.1-rc.1 to 0.2.4.
- `--grow-context` with several users: an answer that was put back for others and found less memory the second time ended with an
  error that said its tokens were different. They were not; now it ends with `length`. In 0.2.4.

## 0.2.4

What is new since 0.2.3. Which versions are released is on the
[page of the releases](https://github.com/KR3EW/master-of-engines/releases).

**Read this before you update from 0.2.3:**

- **Nothing here has run on a device,** as in 0.2.2 and 0.2.3. All times and amounts below are computed, and the speed of this
  version is not measured. The last version with measured speed is 0.2.0.
- **Take the kernel cache of this version,** which comes with the release. That of 0.2.3 does not fit, and the device profile
  does not start with it.
- **Run `moe tune` again if you use `--tuned`.** Until then the server starts without the results of 0.2.3. With one user it now
  continues an English and a German text to measure prose, as it already did with several users. Until now it asked a question
  in each language, and the model was probably still reasoning, mostly in English, when the measurement ended.
- **Conversations that 0.2.3 saved with `--disk-keep restarts` are read again from their text,** once each. If you go back, 0.2.3
  does not use those of 0.2.4 and removes most of their files.
- The files of `--head-screen` and `--accuracy`, those in `--pack-cache` and the checksums of the weights are used as before.
- **If you stop the server in a container,** give it more than the usual 10 seconds when conversations are very long:
  `docker stop -t 60` and `--save-on-stop 50`. After a crash, or if it is killed before it has written everything, the last turns
  of a conversation have to be read again, and a new one from the start.
- **Without `--users`, `--grow-context` and `--disk-dir` hardly anything changes:** the server only makes itself the first program
  to go if memory runs out, and twenty-two kernels got the order Vulkan asks for.
- If you come from an earlier version, read the same list of 0.2.3 and 0.2.2 below too.

### What changes by itself

- **A long prompt lets short ones pass** (with `--users 2` or more). Until now a request waited until the prompt before it was
  read to its end, up to eight minutes with 500,000 tokens. Now the reading stops at the end of a chunk for a request that is
  read much sooner, and goes on from there. Long prompts end about a fifth later. `--read-in-turns off` brings back the old order.
- **If the memory of the machine runs out, the system ends this server first** and not some other program, because Linux does
  not count GPU memory. The server raises its own `oom_score_adj` at the start and says so in the log, unless you have set a
  score yourself. `--oom-first off` leaves it as it was.
- **With `--grow-context` memory goes back to other programs sooner.** The free memory is looked at four times a second. What
  is on disk already goes first and at once, then idle conversations are written to disk, and answers give way only when a
  quarter of `--keep-free` is left. Memory also goes back while a long prompt is read.
- **With `--disk-dir` a conversation is written after two minutes of rest** and no longer after every turn, which saves many
  states nobody needs. The one that would go next is written at once, also while others are served, so that nobody waits for it.
- **With `--disk-keep restarts` the server writes what is not on disk yet when it is stopped,** for 7 seconds after the signal,
  first what saves most reading. `--save-on-stop SECONDS` sets the time, `0` switches it off. `docker stop` waits for 10 seconds.
- **A directory of `--disk-dir` fills more slowly.** Earlier states of a conversation go when a longer one replaces them; until
  now every turn left about 32 MB. With `--disk-keep restarts` the start reads a small file per conversation instead of its
  whole state. Conversations in `fp8` and `f16` come back with as many bytes on their way as those in `f32`.
- **A disk that is slower than reading the prompt again is not waited for.**
- **The start log says what the limits of `--disk-dir` are enough for,** and what to set if that is tight (event `disk_room`).
  With `--grow-context` and without a disk it warns if few long conversations stay in memory. The defaults stay.
- **`/v1/moe/stats` says whether memory and disk are enough:** `cache.read_again_tokens` counts what was read again because its
  conversation was neither in memory nor on disk. It also counts bytes and waiting times of the disk.
- Streams that wait for memory or for their turn get a comment line every ten seconds.

### New switches, off unless you set them

- **`--grow-context` with `--users 2`, `4` and `8`.** No answer ends because others need the memory: it pauses, or gives its
  memory up and goes on later with the same tokens. The start log says how many long conversations fit.
- **`--priority asked`:** an answer with `service_tier: "priority"` or `"fast"` begins sooner while others write, for the one a
  person waits for beside agents. `--priority auto` does the same for short conversations beside very long ones.
- `write.fast.draft_group` = `together` also with `--grow-context`.
- **`write.fast.index_sieve` = `coarse`: writing in long conversations reads less.** The attention looks for its 2048 best
  positions, and for that every pass reads the index keys of the whole conversation. With the switch it reads a copy in
  8 bits and scores exactly only what can be among the best. The bound holds for every input and is no estimate. Only with
  `--grow-context`, conversations kept in `f32`, and from 65,536 tokens on. It takes 109 MB for each 100,000 tokens. Counted
  on recorded keys: at 500,000 tokens a quarter of the bytes
  ([docs/device-profile.md](docs/device-profile.md#the-index-of-long-conversations)).
- **`moe tune --long`** measures it at 250,000 and 500,000 tokens. Computed, that takes about a quarter of an hour, and the text
  is read once ([docs/tuning.md](docs/tuning.md#very-long-conversations)).
- **`moe-bench` says in which language the engine really wrote,** in the detail report, for reasoning and answer apart
  (`written_language`, format 0.3 of the report). It counts common words of English and German. `--keep-texts` also writes the
  generated texts to a file of its own, for the tasks of the suite only. The format of the leaderboard is unchanged.

The tokens are the same with every switch of the server. `docs/server.md` has an example for agents with long conversations,
and says what to look at in the log and in `/v1/moe/stats`.

### Fixed

- **`--grow-context --disk-dir` could, in very rare cases, lead to a wrong answer.** If a request put another text in the place of
  a conversation that was being written to disk, and both ended at the same length, the file held parts of both under the name of
  the first one. Reproduced on a processor with a test model, for an answer of one step to a prompt read in one step; no prompt
  that we measured on a device was read in fewer than 15. Also in 0.2.1-rc.1, 0.2.2 and 0.2.3. This version does not use the
  files of those.
- `--grow-context --disk-dir`: with little memory, a request that begins like a held conversation could be tried again and again
  without ever starting, and nobody else was answered either. Also in 0.2.1-rc.1, 0.2.2 and 0.2.3.
- `--disk-dir`: if several requests looked for their conversations at the same time, the answer to one could get lost. It waited
  for ever, and so did all that looked on disk after it. Also in 0.2.1-rc.1, 0.2.2 and 0.2.3.
- `--grow-context`: a request was refused with "out of conversation memory" although only a `flex` request that had been
  interrupted held the memory. Also in 0.2.1-rc.1, 0.2.2 and 0.2.3.
- `--disk-dir`: if the disk stopped answering, a request that needed it waited for ever, and so did stopping the server. Now the
  prompt is read again after 30 seconds of silence, and the server ends in time. Also in 0.2.1-rc.1, 0.2.2 and 0.2.3.
- `--grow-context`: a prompt longer than any before could end with "out of conversation memory" although finished
  conversations could have made room. Also in 0.2.2 and 0.2.3, with one user too.
- Without `--grow-context` a very long prompt could take finished conversations their last point to go on from, and their next
  turn was read from the start. Also in 0.2.2 and 0.2.3.
- `--grow-context --disk-dir`: when a conversation came back from disk while the last answer was read again, that answer kept
  its memory until the server stopped. Also in 0.2.2 and 0.2.3, with one user too.
- `--grow-context --disk-dir`: an idle conversation was closed without being written when a prompt under way needed its memory,
  and `--keep-free` was lowered to 8 GB for a while although the disk would have kept the conversation.
- A request in the background that had to make room ended with an error. Now it is computed later.
- `--disk-dir`: a server that started while the one before it was still ending went on without a disk until its next start. Now it
  waits for the directory, two seconds at most.
- Twenty-two kernels relied on an order that Vulkan does not promise: one lane of a workgroup read a place in a buffer
  and another one wrote it, or the other way round, with no barrier in between, with one that orders shared memory only,
  or with one that names buffers on one side only. **We have never seen a wrong result.**
  - The choice of index positions in prompts of more than 131,072 tokens with `--grow-context`. Also in 0.2.1-rc.1, 0.2.2
    and 0.2.3; 0.2.0 has neither the switch nor these kernels in its profile. Here the machine code of Mesa 26.3.2 lacks a
    wait it needs. A lane could read a position before it is written, and the attention could then get other positions.
  - The keys and the state of the GDP mixers in every prompt: from 0.2.0 on. Rounding with `--conversation-format fp8`:
    from 0.2.1-rc.1 on. The check of `top_k` and `top_p` in the screened output matrix: from 0.2.2 on. What these write
    depends on everything that was read before, so we expect no effect on a device.
  - Computed on a processor, old and new kernels give the same bits.

## 0.2.3

What is new since 0.2.2. Which versions are released is on the
[page of the releases](https://github.com/KR3EW/master-of-engines/releases).

**Read this before you update from 0.2.2:**

- **Nothing here has run on a device,** as in 0.2.2. The device profile and its kernels are those of 0.2.2, and every
  switch stays off unless `moe tune` finds a gain and `--tuned` is given.
- **Run `moe tune` again if you use `--tuned`.** Results of 0.2.2 are not used, and until then the server starts without them.
  An unfinished measurement begins anew as well.
- **Conversations of `--disk-dir` with `--disk-keep restarts` are read again from their text,** once each. The old files
  stay until `--disk-bytes` needs their space.
- **Everything else stays as it is.** The kernel cache of 0.2.2 fits, its 1494 modules are the same. The files of
  `--head-screen` and `--accuracy`, those in `--pack-cache` and the checksums of the weights are used as before.
- If you come from an earlier version, read the same list of 0.2.2 below too.

### Added

- `moe doctor` says what is known about the version of Linux: 7.3 to 7.3.10 and the release candidates of 7.4 can hang
  the GPU of the Radeon 8060S ([ROCm/amdgpu#251](https://github.com/ROCm/amdgpu/issues/251)), 7.3.11 and 7.4 repair it. It
  goes by the number alone, and a distribution can have the repair under an older one. It opens no device. `moe serve`
  with the device profile writes the same warning to its log and starts all the same.
- `moe tune --users 2`, `4` and `8` also measure `attn_fetch` and `attn_uniform`. Until now only one user did.
- `moe tune --allow-rounding` also measures `mul_add` and `gdp_waves` at once, for one user and for several, without
  `--quick`. What gains most stays: one of them, or both.
- `moe tune` measures first what promises most for the number of users. It says before loading the model which switches it has
  time for, and at the end which are still open.

### Changed

- Saved conversations and the results of `moe tune` name the driver they were made with: name, version and build. With
  another one they are not used, and files of earlier versions, which do not name the build, count as made with another one.
  `--tuned` then says what has changed and that it has to be measured again.
- Files in `--disk-dir` that another version or driver made stay until `--disk-bytes` needs their space, and then go
  before all that can be used. Until now they counted like the others and could displace newer conversations.
- If `moe tune` found wrong numbers from the kernels of `--accuracy close`, that stays locked after a change of the driver
  until `moe tune` has checked them again.
- The device profile has a list of checked versions of the driver in place of a single one, and an error that names
  them ([docs/device-profile.md](docs/device-profile.md#versions-of-the-driver)). Mesa 26.3.2 is still the only one accepted.
  26.3.3 is prepared: it makes the same machine code of all kernels, but has not run on the device.
- `top_p` sorts the whole ranking where it needs most of the vocabulary, which took a fraction of a second per token. The
  ranking is the same.

## 0.2.2

What is new since 0.2.0. There is no final 0.2.1: everything in the preview 0.2.1-rc.1 is part of this version and listed
here.

**Read this before you update from 0.2.0:**

- **Nothing here has run on the device, so nothing here says how fast it is.** We have no machine for tests at the moment.
  Bits were compared on a software Vulkan driver or by running the kernels on a processor. The new switches are therefore
  off, and the device profile has the settings of 0.2.0. `moe tune` measures on your machine what helps there.
- **On without asking are repairs, a more careful start and better texts for one file,** all under "Without a switch" and
  "Fixed". The tokens of an answer stay those of 0.2.0, except where a repair says otherwise.
- **The kernel cache of 0.2.0 or 0.2.1-rc.1 does not fit.** Download the archive attached to this release together with the
  program. It has 1494 modules.
- **The file of `--head-screen` is made again,** once, while the server is idle. Until then that of 0.2.0 is converted at
  each start, which takes some seconds.
- Conversations that 0.2.1-rc.1 kept with `--disk-dir` are read again from their text.

### Added

Finding out what helps:

- `moe tune` measures on your machine which switches make it faster, and `moe serve --tuned` uses the ones that do
  ([docs/tuning.md](docs/tuning.md)). It loads the model once and changes only kernels in between. A switch wins only with the
  same tokens, at least 1 % and more than the spread of equal measurements. Switches for writing that are too small to win
  alone are measured once more as one. Several users are measured in English and in German, each alone. `--sampling` measures
  writing with `top_p` and `top_k`. `--allow-rounding` also takes switches that round differently, with a rule of its own in
  place of equal tokens. Nothing is sent, and nothing is used unasked. The command itself has only run on a driver that
  computes nothing.

Closer to the original model, computed on the processor and not confirmed on a device ([docs/accuracy.md](docs/accuracy.md)):

- `--accuracy plain|fast|close` with the device profile. `plain`, the default, keeps the answers of 0.2.0. `fast` rounds the
  weights for the inputs they get and packs the two projections around the routed experts in 8 bits instead of 5. It reads
  50 MB more per pass and takes 0.12 GB more memory; the divergence from the exact weights while writing, measured
  on text that is mostly reasoning, fell from 0.0151 to 0.0067. `close` reads 800 MB more per pass and stays closer
  still, at 0.0023; by the bytes alone it is 12 % slower for one user. Both change the answers and need a file that `moe serve` makes itself while it is idle, once, in an estimated
  20 to 40 minutes; the start after that uses it. `fast` had 5 bits there in 0.2.1-rc.1: a file of that version is
  noticed, and a new one is made.
- `--prompt-weights original` reads prompts with the published weights, rounded once to FP16, in place of the packed ones.
  While reading, the divergence from the exact weights fell to 0.0008, from 0.0158 with `plain` and 0.0069 with `fast`;
  while writing after it by 15 % and 10 %. The kernels and the memory are the same, the start reads and converts more. It
  changes the answers. Not together with `--grow-context`.

Longer and more conversations:

- `moe serve --grow-context`, one user at a time: conversations take memory as they get longer, up to a million tokens of
  context, instead of a fixed place each. `--conversation-format f16|fp8` keeps them in a half or about a quarter of the
  memory; both round, so answers can differ. `--draft-window N` shortens what the draft block keeps. `--disk-dir DIR`
  keeps finished conversations on disk, encrypted and readable by their owner only.
- `--join-prompts N` reads short prompts that wait at the same time in one chunk. Same bits on the software driver.
- `--pass-rule cost` shares the rows of a pass by the times measured so far. `--long-answer-after SECONDS` gives the oldest
  long answer a row in every pass.
- `--background auto`: requests with `service_tier: "flex"` give way to all others.
- `--read-first FILE` reads the beginning of chats before the server opens. It helps only where the prompt of the client
  begins with the same words; a date in the system prompt ends the match there.
- `--open-at N` opens the server once conversations of N tokens are proven and proves longer ones later.

Other options:

- `--check-weights` compares the weight files with their checksums while they load; `moe check DIR` does it without a device.
- `--pack-cache` checks, renews and tidies its files.
- `--vision` reads pictures. Its kernels give the values of the reference when they run on a processor; on a Vulkan driver
  the repaired kernels have not run yet, and on the device never. They are not in the kernel cache of the device profile.

Switches in a device profile, all off ([docs/device-profile.md](docs/device-profile.md)). These keep every bit or every token:

- Reading prompts, in `prefill`: `pdense_live`, `moe_beside`, `gdp_beside`, `expert_lean`, `expert_space`, `dense_blocks` and
  `even_rows`. The last one puts the rows of the matrix operands in workgroup memory a multiple of 16 bytes apart, as Vulkan
  asks (VUID-RuntimeSpirv-OpCooperativeMatrixLoadKHR-08986). `expert_lean` needs a driver that keeps subnormal FP16
  numbers and is refused elsewhere.
- Writing, in `write.fast`: `head_scan`, `head_rank`, `attn_uniform`, `attn_fetch`, `eight_rows`, `mtp_context`, `draft_order`,
  `moe_up`, `wave_load`, `gdp_waves` and `draft_group`, and at the top `join` and `final_stretch_us`. `head_rank` draws with
  `top_k` and `top_p` from the screened output matrix, by the same proven bounds. `draft_group` makes the drafts of up to
  four conversations in one step.

These round differently, so single words of an answer can change:

- `--copy-blocks` verifies long copies in blocks on the path that reads prompts.
- `write.fast.mul_add` = `fma` rounds once per weight instead of twice, the same in every form of a kernel.
- `prefill.small_experts` computes expert tiles of at most eight rows without the matrix instructions. Not together with
  `expert_space`.
- `prefill.half_gdp`, `half_streams` and `half_experts` keep what one kernel of the prompt path leaves for the next in FP16
  instead of FP32. On the processor the divergence from the exact weights did not grow.

### Changed

Without a switch:

- The file of the screened output matrix is made while the server is idle, no longer before the first start. The first
  start is not held up; the file counts from the next one on. Its rotation comes from 40 built-in texts instead of 16,
  conversations and tool calls among them. On texts it has not seen, a third fewer tokens are left after the first step;
  the tokens drawn are the same. Counted, not measured.
- The warm-up reads the long prompt as a whole once instead of three times. Every kernel still runs alone twice before it
  is used. The first bundles of prompt work are planned shorter.
- While the weights load, threads have the driver translate the kernels, and the readers of the weight files start before
  the buffers are made. Expert weights are written once instead of three times on their way to the device.
- The draft gate starts from the times of 0.2.0, not from older ones. It corrected them within the first drafts of a
  server, so only those are chosen better.

### Fixed

In 0.2.0 as well:

- A request that offers no tools, or has `tool_choice: "none"`, never gets `tool_calls` any more. If the model writes a
  call all the same, it is text in `content` and `finish_reason` is `stop`. Before, a client could take it for a call to
  one of its tools. A call without arguments has `"{}"` instead of an empty string, which is not JSON. All versions from
  0.1.0 on are affected.
- In kernels that read prompts through the experts, a barrier was missing: the lanes of a subgroup could overwrite weights
  in workgroup memory that others of the same subgroup had not read yet. No wrong result is known; on the processor the
  outputs have the same bits with and without the barrier. Four kernels of 0.2.0 have the fault.
- `prefill.sieve`, on by default with the profile since 0.2.0: Vulkan promises no accuracy for the matrix instruction
  that picks what is scored exactly. The margin of 0.2.0 was enough for the rounding AMD documents for this device and for
  all we measured on it, but not for every rounding Vulkan allows for ordinary sums. Now it is, and it costs two to four
  more exact scores per token and layer. We know of no case in which 0.2.0 chose wrong positions.
- The bounds of the screened output matrix no longer lean on the driver to keep subnormal numbers or to round to the
  nearest. The driver 0.2.0 is made for, RADV of Mesa 26.3.2, does both, so 0.2.0 drew the right tokens with it.
- A file of the screened output matrix that was made for another matrix no longer ends the start.
- `--prefill-rounding device-f16` without a device profile took devices whose subgroups cannot have 32 lanes, and read
  prompts wrong there without a word. They are refused now, before the weights are read. The profile was never affected:
  it checks the device. Nor is the default without a profile, which does not use the matrix instructions.
- The check for missing barriers between kernels did not see loads and stores of the matrix instructions, and in the walk
  over all kernels it saw nothing. It now knows what each listed module reads and writes, and the walk checks every setting
  on any machine, without a GPU. A test also goes through the start of a server for every switch, every pair and the sets
  that are meant to be on together, for 1, 2, 4 and 8 users.
- `docs/server.md` named a route `/metrics` that does not exist. The rates are in `/v1/moe/stats`.

Only in 0.2.1-rc.1:

- `--copy-blocks`: the same request now really gives the same answer. Where a block of a copied passage began could
  depend on how long earlier passes had taken, and blocks round differently from single rows.
- Conversations on disk know whether long copies went through the prompt path, and which switches that round differently
  read their prompts (`small_experts`), and go on only with the same settings.
- Eleven more kernels had the missing barrier described above.

## 0.2.1-rc.1

A preview for people who want to measure, replaced by 0.2.2. What it brought is listed there.

### Known problems

- With `--copy-blocks` the same request can get different answers from one run to the next, because where a block begins
  depends on measured times. Without the switch, the default, this does not happen. Leave it off if answers have to repeat;
  the next version fixes it.

## 0.2.0

**Read this before you update from 0.1.2:**

- **The kernel cache of 0.1.2 does not fit.** Download the archive attached to this release together with the program.
  It has 654 modules; the 567 of 0.1.2 are among them, unchanged.
- **The attached program has not run on the device yet.** The measurement below was made with the build before the
  last changes. We have no machine for tests at the moment. Added since, and not measured on the device: the faster
  packer in a whole start, the count of free memory, going on without the file of the screened output matrix, `moe
  batch` without that file, and the new defaults inside the program (they were given from outside, with the same
  values).
- **The new defaults are not measured with several users.** If something is slower with `--users 2`, `4` or `8`, please
  tell us; each default can be switched off.
- **The very first start takes longer, once.** It makes a file of 0.5 GB in `$XDG_CACHE_HOME/moe` or `~/.cache/moe`,
  with which writing is faster. In the one start we measured that took about four minutes. `--head-screen off` does
  without.
- **The smallest memory plan of the profile grows by 0.9 GB.** Every combination of users and context that fitted
  before still does. At 32768 tokens one finished conversation less is kept.

**Measured** on the full model over HTTP, one user, the same program with the old and the new defaults in the order old,
new, new, old: writing prose 79.2 and 79.3 against 84.7 and 85.6 tokens per second, changing given text 113.7 and 113.6
against 130.3 and 124.6, reading prompts of 8k and 18k tokens 1,390 and 1,474 against 1,683 and 1,671. All 24 answers of
every start had the same tokens. The server was ready after 210 and 198 seconds with the old defaults and after 178 with
the new ones once the file was there; one start says little. A [comparison](docs/comparison.md) with six other engines
shows where 0.1.2 stood: clearly behind at least one of them in 13 of 21 tasks.

### Changed

New defaults of the profile `radeon-8060s`. None of them changes a token. In a copy of the profile each can be
switched off:

- `head_screen`: the output matrix is stored a second time in two and four bits. A proven upper bound rules out the
  tokens that cannot win, the rest is computed as before. Command line: `--head-screen [DIR]`, `--head-screen off`.
- `prefill.sieve`: for long prompts a coarse estimate with a bound leaves out most of the exact scores; the chosen
  lists are the exact ones. A rest of at most 512 rows is read with the chunk before it.
- `copy_rows` 8 instead of 4: one conversation that writes alone copies up to eight rows per pass where that pays.
- `copy_edits`: a change that was made once while copying is proposed again where the source has the same tokens.
- `awake`: one processor core wakes now and then while the GPU computes, which keeps the memory clock up.
- `load_readers` 8: threads read the weight files in the order of their use.

Without a switch:

- Packing the dense weights at the start takes 11 to 12 seconds instead of 46, measured twice on the processor of the
  same machine, with the same bytes. The whole start with it is not measured.
- Recording a chunk of a prompt writes the source of each kernel once instead of once per product and layer.
- A prompt of several chunks that was broken off is read on from its last chunk when it is asked again, not from the
  start. Tested with small models, not measured on the full one.

### Fixed

- A start counts the graphics memory that Linux keeps for the next buffer (`GPUReclaim`). After another program had
  used the GPU, up to 27 GB were missing: the start was refused or kept fewer finished conversations. Not yet
  confirmed on the device.
- With `--users` above 1, without a device profile and without `--hold`: a client that stops an answer and asks again
  at once goes on where it was; its whole prompt was read again.
- `--copy-rows` 5 to 8 with several users no longer puts nine rows into a pass.
- After a wait for the GPU that failed or ran out, nothing the GPU may still use is given back before the process ends.
  `moe serve` and `moe batch` were not affected.
- A conversation that runs out of memory while it grows gives its pages back. Not reachable with the profile, which
  sets all memory aside at the start.

### Known limitations

- Every answer compared on the full model had the same tokens: for reuse in 0.1.2, the profile at 24576 tokens of
  context, greedy, one to eight users; for the new defaults the 24 answers above, one user. Other settings were not
  compared.
- Finished conversations take their memory at the start, and a short one takes as much as a long one.
- Reading long prompts and serving many users are not the strengths of this version. See the comparison.
- Text only: the image part of the model is not used.
- The deviation of the generating kernels from the exact mode is not measured yet.
- 53 of the 654 kernel modules, those that read prompts with matrix instructions, load matrices from shared memory with
  a row distance of 72, 136 or 264 bytes. Vulkan asks for multiples of 16 (VUID 08986). With RADV of Mesa 26.3.2 they
  compute the right values: that driver loads at most 8 bytes at once, and the kernels were compared bit for bit on the
  device. The profile `radeon-8060s` is safe, because it refuses every other driver. **Without the profile, stay with this
  driver:** another one could compute wrong values without an error. Earlier versions are built the same way. A
  corrected form is planned for the next version.

## 0.1.2

**Read this before you update from 0.1.1:**

- **The kernel cache of 0.1.1 does not fit.** Download the archive attached to this release
  together with the program.
- **The profile takes more memory where it is free:** up to 85 GB instead of about 70 GB, to
  keep finished conversations. `--hold 1` keeps it small. A start leaves 16 GB of system
  memory for the rest of the machine, 10 GiB before.
- **Defaults of the profile `radeon-8060s` changed:** one or two draft rows in every pass, and
  copied text in chains of up to four rows.

**Measured** on the full model over HTTP, medians. One user: generating 77.6 tokens per second in
English tasks and 75.3 in German tasks (nearly all of it reasoning, which is probably English in both),
reading English prompts of about 2k, 8k and 18k tokens at 1,343,
1,454 and 1,424. Two, four and eight users in English: 106.7, 119.0 and 122.1 tokens per second
together while all of them write, 90.0, 107.9 and 116.0 over the whole round. How it was measured, and why
the values cannot be set against those of 0.1.1: README.

### Added

- `moe serve --users 2|4|8` writes several conversations at the same time, each with its own
  context of up to `--max-context` tokens; the default stays one. Every write pass holds rows
  of several users, with kernels for passes of up to eight rows. How they share it follows
  their number, or `--pass-users` and `--draft-users`. `--read-pause-ms` says how long they
  wait while a prompt is read. Requests can choose with `draft` and `pass_rule`. The tokens
  of an answer do not depend on who else is served.
- With a device profile finished conversations stay in memory until their place is needed: as
  many as fit next to the users, 19 with one user and 12 with eight at 24576 tokens. Reused are
  the next turn of a chat and common beginnings of different chats, also of users who are being
  served. `--hold N` holds at most N, `--park-bytes` keeps more of them in host memory.
- The profile chooses between one and two draft rows (`1-2`) and writes copied text in chains
  of up to four rows (`copy_rows`), with new kernels for two to eight rows. `--copy-rows 0`
  switches the chains off. The tokens stay the same.
- The words the draft head can propose were counted again, with German and English chats and EU
  documents next to source code. In twelve German answers it had no word for 2.9 % of the tokens
  instead of 8.8 %. Sources and licences: `NOTICE`.
- After a slow rehearsal a folded write plan needs two clean series in a row and gets up to
  five, and one more round at the end of the warm-up (`patient_rehearsal` in the profile).
- Two users who copy get the copied token as their draft row; with three users the row that is
  left goes to one who copies.
- The memory limit of the profile follows the free memory of the machine: 16 GB stay free for
  the rest of the system. That allows 65536 tokens per user for up to four users and 49152 for
  eight.

### Fixed

- A prompt that shares its beginning with a held conversation reads only pages of its own. Before,
  the held one could be closed while the prompt was read, a third conversation could write into
  its last page, and the prompt went on with those rows: a wrong answer, without an error. It took
  several requests at the same time. 0.1.0 and 0.1.1 contain it too; with their device profile
  they serve one request at a time, without a profile up to four.
- A chat goes on from the end of its last prompt also after the client stopped
  the answer and sends it back empty, for several users at the same time. The chats that ended
  last stay, however short they are.
- A finished answer is read again only after 300 ms without a request
  (`--reread-after-ms`). A turn that follows at once reads the answer and what is new together.
- The log of a request named rates below zero, and the time per pass of another number of rows.
- The documents said "straight from the original checkpoint" and "part of the weights in 4 to 8
  bits". They now say which weights the profile converts while it loads: every matrix except the
  routed experts and the token embedding. They also say what the exact mode was checked against.
  The program did not change in this.

### Known limitations

- Every answer compared after reuse on the full model had the tokens of a cold read: the profile
  at 24576 tokens of context, greedy, one to eight users. Other settings were not compared.
- With `--users` above 1, without a device profile and without `--hold`: a client that stops an
  answer and asks again at once has its whole prompt read again. The profile is not affected.
- `--copy-rows` 5 to 8 with several users can put nine rows into a pass instead of eight. Equal
  bits are not promised then. The default of 4 is not affected.
- Finished conversations take their memory at the start, and a short one takes as much as a long
  one.
- Reading long prompts and serving many users are not the strengths of this version: eight users
  together get hardly more tokens per second than four.
- The first start takes several minutes when the model files are not in memory.
- Text only: the image part of the model is not used.
- The deviation of the generating kernels from the exact mode is not measured yet.

## 0.1.1

**Read this before you update from 0.1.0:**

- **The kernel cache of 0.1.0 does not fit.** `moe` 0.1.1 refuses it before it opens the GPU.
  Download the archive attached to this release together with the program.
- **New result files use format 0.4.** `moe-bench` asks for the power limit and the rounding
  class in the manifest. Files of the formats 0.2 and 0.3 stay valid and are shown unranked.
- **Defaults of the profile `radeon-8060s` changed:** prompts are read in chunks of up to 10240
  tokens instead of 8192, which takes about 1 GB more memory at the default context, and on
  an integrated GPU buffers come from system memory instead of the small fixed part.

**Measured** on the full model over HTTP, medians, one user (0.1.0 in brackets): generating
68.6 tokens per second in English tasks (65.9) and 68.4 in German tasks (64.4), mostly reasoning, reading prompts of about
2k, 8k and 18k tokens at 1,347 (1,347), 1,418 (1,426) and 1,403 (1,331). All values: README.

### Changed

- Generation with the profile `radeon-8060s`: the mixer and the routed experts of a block
  run side by side (`decode_order`), with new kernels for passes of three rows and faster
  dense products. The output bits stay the same.
- Prompts with the profile: chunks of up to 10240 tokens instead of 8192, taller tiles for
  the dense products (`pdense_wide`), an attention that joins its weight sums with its
  products (`attn_merged`) and a preparation of the recurrent state in one pass
  (`gdp_fold`). Each is a switch of the profile and keeps every output bit.
- A folded write pass is rehearsed warm before it is judged, and one slow repeat alone asks
  for a complete new series instead of refusing the plan. The counted repeats keep their
  limit; the two warm passes before them have the limit of a plan in use (twice the time
  below 99 ms instead of three times).
- The module list of the profile names the 509 modules the profile can ask for, instead of
  1955 of which most had no recorded source.

### Added

- Every kernel source comes from the generator in this repository: `moe kernels` writes them
  all, and a table names source, generator keys and compiler of each module. CI checks the
  sources, not yet the translated bytes. `kernel_cache.py verify` builds the modules from
  source code and compares every byte with the list
  ([how](docs/device-profile.md#building-the-modules-yourself)).
- `--draft 1-2`: one draft row, or two in the passes where the second is worth its time.
- `moe serve --draft-sources all|mtp|lookup` limits where proposed tokens come from.
- `moe-bench` states for every task where the tokens came from (draft head, lookup, plain
  passes), separates reasoning from the answer and read from reused prompt tokens, measures
  2, 4, 8 and 16 users, and can run without lookup (`--without-lookup`).
- The deviation of the fast mode from the reference model, from all our measurements so far, for
  reading (English and German) and generating (English), with their limits; answers in the
  chat format are not measured yet:
  [accuracy](docs/accuracy.md#measured-the-fast-mode).
- Result format 0.4 with the power limit, the rounding class and the kind of every
  approximation. Files of the formats 0.2 and 0.3 stay valid and are shown unranked.

### Fixed

- Prompts of several chunks lost the checkpoints of all chunks but the last, so a second
  conversation with the same long beginning read it again.
- One late fence after a tiny submission could make the prompt planner cut every later
  chunk into its smallest pieces.
- A start could fail on integrated GPUs with a small fixed part of memory (VRAM). The buffers
  filled it almost completely, although the driver needs it for page tables; this is the
  likely cause, not a proven one. Buffers now come from system memory there. The start checks
  the room first and, if it is too small, ends with a message that says what is missing.
- `moe-bench` could name an older commit as its own after a new commit on the same branch.
- An answer ended by a stop string or by its client lost the whole conversation, and the
  next turn read it again from the start (`moe serve`, also in 0.1.0).
- With the profile `radeon-8060s`, a chat that followed a much longer conversation lost its state
  after each answer, and its next turns were read from the start, whether or not the client
  returned the reasoning (also in 0.1.0). `moe serve` now holds two finished conversations with
  the profile, in the memory it already planned for: the one that ended last, and the most
  valuable of those before it. If the next turn continues the chat that ended last with its
  earlier messages unchanged, at most the last answer and the new message are read.
- A client that no longer read its stream held up the answers of all others.
- A taken port, or an address outside loopback without a key, was reported only after the
  model had been loaded.
- `moe-bench` did not notice requests of others on a `moe` server while it measured.

### Known limitations

- With the profile, an answer that continues a held conversation can differ from the answer
  to the same prompt read from the start. The rest of the prompt and the tokens the model wrote
  itself were rounded in other groups of rows. Equal tokens are not promised.
- The deviation of the generating kernels from the reference model is not measured yet.

## 0.1.0

The first release: Mistral 5 Nano on one class of machine, from the published checkpoint.

### What it does

- `moe serve`: an HTTP server with OpenAI-compatible chat completions, streaming, reasoning
  effort and tool calls. `moe batch` runs a list of prompts, `moe generate` a single one,
  `moe inspect` shows a checkpoint.
- Reads the safetensors files of the published checkpoint as they are. No repacked download.
- The device profile `radeon-8060s` runs prompt and generation on the GPU with the weight
  tier `fast-v0`. Drafting with the prediction head of the model: every proposed token is
  verified by the model before it is given out.
- A context of up to 65536 tokens; 24576 by default. Held conversations keep their state.
- Safety on a shared GPU: no submission may run longer than 0.3 seconds, every kernel is
  checked by SHA-256 before the device is opened, and the memory plan is checked before
  weights are uploaded.
- `moe-bench` measures a server and writes result files for the leaderboard. `moe-eval`
  measures the deviation from a scalar reference.

### What it does not do

- One user at a time: the profile runs one request, others wait in a queue.
- One model: Mistral 5 Nano. Text only, no images.
- One class of GPU: AMD Radeon 8060S (Strix Halo) with the Vulkan driver RADV of Mesa
  26.3.2. The profile refuses other devices and other driver versions.
- No GGUF, no container image, no binaries for Windows or macOS.
- No output that is forced into a JSON schema.

### Known limitations

- The profile needs the kernel cache attached to this release. Most of its modules have not
  been translated again from recorded sources; `BUILD-INFO.json` in the archive counts them.
- `fast-v0` and the `device-f16` arithmetic of the prompt path deviate from the reference.
- After a held prefix whose length is not a multiple of four, reading the rest of a prompt
  can round differently from reading the whole prompt again.
- Prompt chunks of 10240 and 12288 rows have not been compared with 8192 on the full model.
- Loading takes minutes: weights are uploaded and every kernel is rehearsed before the
  server listens.
