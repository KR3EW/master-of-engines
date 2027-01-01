# Finding the switches that help on your machine

`moe` has switches for the Radeon 8060S that should make it faster and are off in the program. `scripts/serve.sh` and the
container turn nearly all of them on that go together, without having measured anything (with `--switches-off` or `--tuned`
none, with `--accuracy close` only `--pass-rule cost`, `--join-prompts` and, from 0.3.2 on, `prefill.even_rows`). Of those that are new in 0.2.6
`write.fast.ahead` = `tables` is on there. Its value `draft`, `prefill.experts_beside` and the value `all` of `write.fast.expert_start` are off even there: calculated, they bring little
or nothing. **None of the switches
has ever run on a device.** Their results were compared bit by bit on a software driver or on a processor, their gains are
only counted or computed. Whether they help, nobody knows. `moe tune` finds out on your machine and writes down the ones that do.

`moe tune` also measures, since 0.3.2, `write.fast.weight_loads`, with `--sampling` `write.fast.draft_filter`, and with `--allow-rounding`
`prefill.small_experts_rows`. **It does not measure these, and they are off unless you ask for them:** `--copy-numbered`,
`--first-token-first`, `--expect-reasoning`, `--fetch-ahead`, and what came with 0.3.1: `--probe-widths`, `prefill.compact_experts` and `prefill.direct_kv`
([how to try the last two](device-profile.md#trying-compact_experts-and-direct_kv)). New in 0.3.3 and not measured either:
`--probe-drafts`, `--ready-switches` and `write.fast.index_select`. What an older version measured does not count
for 0.3.3: run `moe tune` again after the update.

```sh
moe tune  --model "$MODEL" --kernel-cache "$CACHE"           # up to 45 minutes
moe serve --model "$MODEL" --kernel-cache "$CACHE" --device-profile radeon-8060s --tuned
```

Stop other `moe` processes first: the model fits into the memory once. Leave the machine alone meanwhile, because
everything else that runs makes the measurement less certain.

| Option | |
|---|---|
| `--quick` | the three most promising switches for prompts and the three for writing, up to 15 minutes; with `--users` those that matter most there |
| `--users 2`, `4`, `8` | what matters with several users at the same time; run it without the option first |
| `--sampling` | only what helps requests with `top_p` or `top_k` at a temperature above 0 (`head_rank`, `draft_filter`), measured by writing with `top_p` 0.95 and with `top_k` 20; for one user, after a run without it |
| `--long` | only what helps very long conversations (`index_sieve`), at 250,000 and 500,000 tokens; [see below](#very-long-conversations) |
| `--long-text FILE` | a text of yours for `--long` instead of those of this program |
| `--minutes N` | another time limit |
| `--allow-rounding` | also measure and switch on what [rounds differently](#switches-that-round-differently): answers may have other words |
| `--prompt-weights original` | measure with the published weights for prompts, as `moe serve` with this option. All switches can be measured; for `dense_blocks` some copies are written again from the model files, a few seconds each time |
| `--repeat` | measure every winner a second time before it counts; [see below](#one-of-twenty) |
| `--mixed` | with `--users 8`: several switches at once in fixed rows, which finds smaller gains; [see below](#several-switches-at-once) |
| `--fresh` | forget what earlier calls measured for this number of users |

The times are computed from the speed of 0.2.0, not measured. Near the limit nothing new begins, and the next call goes on
with what is left. The switch that promises most is measured first. Before the model is loaded, `moe tune` says how many
switches it has time for and which have to wait, and at the end which are still open.

- Without `--allow-rounding` one call should do for everything, with two exceptions. With eight users five switches may
  have to wait: `final_stretch_users`, `small_ones_users`, `eight_rows_quad4`, `gdp_waves_users` and `mtp_context`. With four users more switches
  follow if `--pass-rule cost` wins, and some of them can wait too.
- With `--allow-rounding` one or four users may need a second call, and eight users may need three calls.
- `--quick` with eight users has time for one switch only, `join_prompts`. It promises most there, by far. For everything
  else start without `--quick`.

If the weights of the default `--accuracy fast` are missing, `moe tune` packs them first, so that it measures what the server will use;
`moe prepare` does that beforehand. If the file of `--head-screen` is missing, `moe tune` makes it first, once, and loads the model again; that takes some
minutes and is not part of the limit.

## Very long conversations

`moe tune --long` measures `write.fast.index_sieve`, which matters only to `moe serve --grow-context
--conversation-format f32` and from 65,536 tokens on. It reads one text up to 250,000 tokens, writes answers there without,
with, with and without the switch, reads on to 500,000 and does the same. The text is read once.

- **About a quarter of an hour, computed,** up to eight minutes of it reading. The command says how long before it loads the
  model.
- **Ctrl-C stops at any time.** A length that is not done as a whole counts for nothing, one that is done stays, and the next
  call goes on.
- **If the free memory is not enough** for 500,000 tokens, it measures 250,000 only. If not for that either, it says how many
  fit and measures nothing.
- It does not go with `--prompt-weights original`, as `--grow-context` does not, and says so before it loads anything.
- Switches that earlier calls found for one user are on in all four measurements, except those that round differently.
  `moe serve --tuned` then uses all of them.
- The texts of this program repeat after a while. The switch helps less with such a text than with one that does not:
  `--long-text` takes a file of yours, at best 2 MB. Nothing of it is written down or sent.

The switch wins by the same rules as all others.

## What it does

1. **Checks.** Two kinds of kernels that no Vulkan driver of our CI can run get known numbers. If the matrix
   instruction is wrong, `moe tune` ends, because the device profile needs it. If the FP8 products by whole waves are wrong,
   `moe serve --accuracy close` is refused on this machine from then on. The kernels for pictures are not checked:
   `--vision` does not go with the device profile yet.
2. **Each switch**: without, with, with, without. The model is loaded once; only kernels and options change. New
   kernels are proven as at every start of the server, alone twice and then bundled, with the same limit of 0.3 seconds for a
   submission.
3. **The small ones as one**, with one user and without `--quick`: all switches for writing that did not win alone, against
   none of them. Several gains of half a percent each are too small to be seen, their sum is not. A switch that was worse
   in both of its measurements stays out. The set wins or loses as a whole, by the rules below, and it gets one
   measurement of its own, not one per combination.
4. **All winners together** against none of them. If they are not good together, or clearly gain less than one of them does
   alone, the weakest is left out and the rest is measured again. The small ones count as one. Is there no time left for
   that, the set that an earlier call measured stays on; without one, only the best switch is on.

A switch is only on if all of this holds:

- Every answer has the same tokens as without it.
- The gain reaches the threshold of the switch, and at least 1 %.
- Both measurements with it are better than both without.
- The gain is larger than the spread between equal measurements of the same run explains, and larger than the two
  measurements without it, or the two with it, lie apart. A clock that jumps once in between is no gain.
- `dense_blocks`, `experts_beside` and `moe_beside` win with short, middle or long prompts, by 2 % with the first two. For
  three chances the spread counts for more than for one.
- Nothing else that was measured beside it got slower.

With `--users`, everybody writes English first and then everybody German, and both are measured and shown apart, because
drafts are accepted at other rates. A switch such as `--pass-rule cost` wins if one language reaches the threshold and the
other does not get clearly slower. `attn_fetch` and `attn_uniform` are measured again with several users
(`attn_fetch_users`, `attn_uniform_users`), because passes of four and eight rows spend more time in the attention. They
need 1 % in one of the two languages, as do three more: `weight_loads_users` is `weight_loads` = `stream`,
`final_stretch_users` is `final_stretch_us` = 300, and
`small_ones_users` is `host_read` = `lean`, `head_scan` = `copy` and `moe_up` = `first` at once, because each alone is too
small to be seen. `expert_start` is measured with eight users, and with four as described below, and has to make a pass 1 ms shorter.
Its other value, `all`, is measured with one user (`expert_start_all`) and with two or four (`expert_start_all_users`), and
needs 1 %.

**What depends on `--pass-rule cost`** (two and four users). Only this rule lets four users draft while all of them write,
and only then has a pass more than four rows. So with four users `eight_rows`, `expert_start` = `early`, `draft_group` and
`draft_order_users` (`draft_order`) are measured only if the rule has won, and only if such passes were seen in both
measurements with it. The rule is then on in all four measurements of these switches, and also in those of
`expert_start_all_users` and `gdp_waves_users`, because they shorten the same work; `gdp_waves_users` is measured with the
better value of `eight_rows` on as well, if one has won. If the rule leaves the set of winners, those that need it go too.
Two users never have more than four rows in a pass, so `eight_rows` and `early` are not measured there. The rule itself is
measured on top of `draft_group` = `together` there, if that has won, and `draft_order_users` on top of both. Before each
measurement with the rule everybody writes 64 tokens that are not counted: the rule decides by the times of the passes and
has to learn them first.

If the rule does not win alone, a switch that would only make it worth it is not found.

**Passes with other rows.** The same answer can go through passes of other sizes from one run to the next, and that alone
changed the speed of one user by up to 4.4 %. `moe tune` writes down how many passes had how many rows. If more than a tenth of them
differ between two measurements, tokens per second say little. **With one user the time of a pass is compared instead**
(`pass_at_equal_rows_ms`): the passes of all four measurements are put together, and each is charged for that same mixture
with its own times, its drafts and what lies between two passes included. Between two runs of the same answer this differed
half as much as the tokens per second, so it decides for every switch for writing, not only where the rows differ. The gain in
tokens per second stands beside it. With several users more tokens per second are no gain then: the verdict is
`unclear: the passes had other rows`, with the shares of all four. `--pass-rule cost` is there to change them and is judged as before, as is what rounds
differently. `draft_group` may change them, but then alike in both measurements. The time of a pass is always compared at
equal rows; for five to eight rows with four users it is `pass_5_to_8_rows_ms`, with the same threshold of 1 ms.
Fewer tokens per second in such passes are no loss either: with several users, if something else gained, the verdict is the same `unclear`
instead of `faster, but ... got worse`.

**Unclear because of other rows is neither a win nor a loss.** The switch stays off, because nothing shows that it helps, and
nothing shows that it does not. The next call does not measure it again, unless other switches have won beneath it by then:
whoever repeats until it wins finds chance. A set of winners that was unclear together is not tried again either, and goes on
without its weakest. To ask again, use `--fresh`. It forgets everything that was measured for this number of users, also what
was left out after a crash, and starts over; the file for `--tuned` stays until the new call writes it.

A state on disk from before the rows were counted cannot say whether passes were wide enough. `moe tune` says so and measures
those switches again, without `--fresh`.

`ahead_tables` and `ahead_draft`, two values of one switch, are measured with one user only, because they do nothing with
several.

A small real gain can fail this. That is intended: without the fourth rule, a switch without any effect would win in
about one of six cases. With it, simulated switches without effect won in at most one of twenty. The same holds for the
small ones as one, which `--repeat` does not measure again. If they win, each of them is on, also one that does nothing by itself: which of them it was, the
measurement does not say.

### One of twenty

One of twenty for each switch means that about every second call over all of them has a winner that does nothing. It costs
no speed, but it is no finding either. **With `--repeat` every winner is measured a second time.** It stays one only if the
second gain alone reaches half of what chance explains and both on average reach the threshold. Each takes about two minutes; what there is no time for follows in the next call with `--repeat`, and until
then a winner that was measured once is on. Use it before you tell others that a switch helps.

## Several switches at once

With eight users the gains of single switches are small and one measurement takes more than a minute. `moe tune --mixed` goes
through 24 fixed rows with two to six of eight switches on in each. Every switch is on in twelve rows and off in twelve, and
every two of them are on together in six, so each measurement counts for every switch.

```sh
moe tune --mixed --users 8 --model "$MODEL" --kernel-cache "$CACHE"      # 40 to 55 minutes, computed
```

- **It finds more in the same time, so far only in simulations:** about 65 % of what there was to gain. One switch after the
  other with `--repeat` found 36 to 46 %, depending on how long new kernels take. The gains were made up. No device has run it.
- **What counts as a gain.** The tokens per second of both languages, on average. A slow drift of the machine and passes with
  other rows are estimated from the 24 rows and taken out. A gain has to be 2.8 times as large as its error, more with few
  rows. In simulations at most one of 200 switches without effect got there. There is no least gain.
- **Then all winners as one set against nothing:** without, with, with, without. They are on only if that is faster, with the
  same tokens and nothing clearly slower. That is why there is no `--repeat` here. The set does not find out a switch
  without effect among real winners: it costs nothing and brings nothing.
- **Every row has to give the tokens of a measurement without any switch.** One that does not is named and does not count. If
  one switch explains three such rows, it is locked, and the other rows go on without it.
- **If the program ends in a row,** the next call leaves out that row and every switch of it that was in no good row before.
  Nobody knows which of them it was; a call without `--mixed` measures each by itself. What such a call has locked is in no
  row.
- **Every row is written down.** A stop costs one row at most, and the same command goes on.
- **Not in the rows:** `join_prompts` and `pass_rule`, which have measures of their own, `eight_rows_quad4`, the second value of
  `eight_rows`, and all that rounds differently. `moe tune --quick --users 8` measures `join_prompts`, which promises most; run
  that first. Winners that no row has stay on, and the set is measured on top of them. The last call decides what is in the file.

One user has no such rows. In simulations they found hardly more there than one switch after the other, and less where the
machine drifts.

## Switches that round differently

These switches can change words of an answer, so they stay off without `--allow-rounding`, and all but `small_experts` are
not even measured. They compute the same sums with another rounding:

| Switch | What it changes | Threshold |
|---|---|---|
| `copy_blocks` | long passages an answer copies are checked on the path that reads prompts; one user who writes alone | files 10 % faster on average |
| `mul_add` | the products of the write path round once per weight instead of twice, in every answer | 0.4 ms per pass of two rows, 0.6 of four or 3 of eight |
| `mul_add_waves` | `mul_add` and `gdp_waves` at once; the waves themselves change no bit | that of `mul_add` |
| `small_experts` | short groups of rows of a prompt go through other expert kernels; not together with `expert_space` | 25 ms per prompt of 500 tokens |
| `small_experts_768` | the same only in chunks of at most 768 rows; goes together with `expert_space` | 25 ms per prompt of 500 tokens |
| `small_experts_3072` | the same up to 3072 rows | 25 ms per prompt of 1,000 tokens |
| `half_gdp`, `half_streams`, `half_experts` | what one kernel that reads prompts leaves for the next is rounded to 16 bits | long prompts 1 % faster |

The two limits of `small_experts` find out up to which length it pays: the prompt of 500 tokens lies below the first, the
one of 1,000 between the two and the one of 8,000 above both. One of the three stays on. If the first limit wins and the
second does not, small tiles end there. If `small_experts` and the second limit win, the limit stays when `expert_space` has
won as well, because long prompts can keep that then, and otherwise `small_experts`.

`mul_add` and `gdp_waves` shorten the same kernel, so their gains do not add up. Each is measured alone and both at once
(`mul_add_waves`, not with `--quick`), and what gained most stays. If both at once are not the best, only the better one of
the two is on.

**What can change:** where two words are nearly equally likely, the other one can be chosen, and from there on it is
another answer. With `copy_blocks`, sharing the server or running short of memory can move block boundaries
and change the answer under a different load.

The rule of equal tokens cannot hold here. In its place, with answers written without chance:

- Two runs with the switch give the same tokens, as do two without. For `copy_blocks`, run this check with one
  conversation, enough memory and no interruptions.
- Where an answer parts from the one without the switch, the model is asked again without the switch, with the text up to
  there. Both words have to be within 0.5 in log probability of the best one. Between two ways to round, no
  difference in 15,236 places of real text was larger than 0.4.
- Where there are three such places or more, they are at most three in a hundred words compared. Other rounding alone gave
  0.4 to 0.8.
- No task loses more than 4 %. Beside a code file and a German text that are given back with a small change, a text
  in English and one in German are continued, where nothing is copied. They are not questions: the model would first reason
  about those, mostly in English.

This finds kernels that compute wrongly. It does **not** say how close the answers are to the original model: that takes
a comparison with the exact weights, and small losses would pass here.

## The file

The result is `tuned-<key>.json` in `$XDG_CACHE_HOME/moe` or `~/.cache/moe`: the switches, where each is set, and
everything that was measured. It holds for one device, build of the driver, version of `moe` and power setting (the
platform profile and the power limit of the GPU). `moe serve` uses it only with `--tuned`, and only for a number of users that was
measured. If something does not fit, the server starts without it, and the log says why:

```json
{"event":"tuned","used":false,"reason":"another power setting: `performance, limit 120 W` then, `balanced, limit 90 W` now; measure again with `moe tune`"}
```

What you name on the command line wins over the file. Delete the file whenever you like. One exception: if `moe tune` found
wrong numbers from the kernels of `--accuracy close`, that stays locked after a change of the driver or of MoE until `moe tune` has
checked them again. What it finds then holds for that version, driver and power setting; with another one the old result locks it again.

## Stopping

Ctrl-C ends it after the work on the device; a second one ends it at once. What was measured stays, and the same command goes
on from there. If the device fails or a submission takes too long, `moe tune` ends, and the switch that was being
measured is not tried again (`--fresh` does). If the program was asked to stop and was then ended before it could, that
switch is tried once more. If the power setting changes meanwhile, `moe tune` ends as well: the results hold for one setting.
A file with measurements that cannot be read is kept with the ending `.damaged`, and everything is measured again. Temperature is not looked at: that is the job of the firmware. Power
and clock are only written down.

## Sharing

At the end it prints a text with the device, the driver, the version, power, clock and the gains. It has no names, no paths and no
addresses. **Nothing is sent.** If you want to help others, post it as a
[test report](https://github.com/KR3EW/master-of-engines/issues/new?template=test-report.yml): so far there is not one measurement
of these switches. What else helps, and the risks: [help us test](help-us-test.md).
