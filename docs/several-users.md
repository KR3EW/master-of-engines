# Serving several users

With the [Radeon 8060S profile](device-profile.md) `moe serve` can write up to eight
conversations at the same time. This page says how to start it, what it costs in memory and
what is reused between requests. The rules by which users share a pass are in
[Several users](device-profile.md#several-users) of the profile.

## Start lines

`MODEL` is the directory of the model, `CACHE` the kernel cache of exactly this version.

```sh
# One user: the shortest gaps between tokens, long context.
moe serve --model "$MODEL" --device-profile radeon-8060s --kernel-cache "$CACHE" --max-context 65536

# Two users
moe serve --model "$MODEL" --device-profile radeon-8060s --kernel-cache "$CACHE" --users 2 --max-context 65536

# Four users
moe serve --model "$MODEL" --device-profile radeon-8060s --kernel-cache "$CACHE" --users 4 --max-context 49152

# Eight users
moe serve --model "$MODEL" --device-profile radeon-8060s --kernel-cache "$CACHE" --users 8 --max-context 24576
```

`scripts/serve.sh "$MODEL" --users 4` fills in profile and cache and adds `--pass-rule cost` and `--join-prompts 8`. **Without
`--users` it is a server for one user too,** and says so when it starts. For the container see
[its options](../container/README.md#other-options).

`--users` takes 1, 2, 4 or 8 and is the largest number, not a fixed one: a server started for
eight serves a single user with drafts as a server for one does. More requests than that wait in a
queue (`MOE_MAX_QUEUE`, `MOE_QUEUE_TIMEOUT_S`). With `--copy-blocks`, starting another request
can shorten a block. This can change rounding and individual words, even with the same seed.

## Context and memory

`--max-context` is the length of **each** conversation, prompt and answer together; users do
not share it. The memory is taken at startup, so nothing runs out later. The profile takes at
most 85 GB (10^9 bytes, weights included) on a machine with 128 GB, and what the users do not
need goes to finished conversations. The first table says how many of full length fit on an
empty machine, the second how much memory the plan has with `--hold 1`, the smallest choice.

| Users | 16384 | 24576 | 32768 | 49152 | 65536 |
|---:|---:|---:|---:|---:|---:|
| 1 | 24 | 19 | 15 | 10 | 8 |
| 2 | 23 | 18 | 14 | 9 | 7 |
| 4 | 21 | 16 | 12 | 7 | 5 |
| 8 | 17 | 12 | 8 | 3 | 1 |

| GB with `--hold 1`, users | 16384 | 24576 | 32768 | 49152 | 65536 |
|---:|---:|---:|---:|---:|---:|
| 1 | 70.9 | 71.5 | 72.1 | 73.3 | 74.5 |
| 2 | 70.9 | 71.6 | 72.2 | 73.4 | 74.7 |
| 4 | 71.9 | 73.1 | 74.1 | 76.0 | 78.0 |
| 8 | 73.9 | 76.0 | 77.7 | 81.2 | 84.7 |

Both come from the plan, not from runs with every combination, and hold for the default `--accuracy fast`.
`--accuracy plain`, which is also what a start has before the weights of `fast` are packed, takes 0.12 GB
less and holds one finished conversation more in seven of the twenty cases. With `--accuracy near` it takes 0.27 GB more than
with `fast` and holds as many conversations in all twenty cases. With `--accuracy close` the plan takes
0.9 GB more: up to one finished conversation less, and no room for eight users with 65536 tokens
each, where the start goes on with `--accuracy fast`.

The following limits assume `prefill.compact_experts` is **off**. With `--copy-blocks` there is no room for
eight users with 65536 tokens each either; that start is refused unless `--head-screen off`,
`prefill.half_gdp` or `prefill.half_streams` frees the memory. `prefill.half_streams` alone does
not free enough for that start with `fast`, so it goes on with `plain`, and is refused if `--accuracy fast` is
asked for by name. It is refused as well with `write.fast.draft_group` = `together`, which takes 0.08 GB; `prefill.half_gdp` or `--head-screen off`
does. Every other pair of switches fits with `fast` wherever it fits with `plain`.
Eight users with 65536 tokens each and `--copy-blocks` fit with `near` in two cases: with `--head-screen off`, or with
`prefill.half_gdp` and `prefill.half_streams` together and without `draft_group` = `together`. With `--head-screen off`
and `draft_group` = `together` one of the two `prefill` switches is needed. Else the start goes on with `fast` where that fits. Without `--hold` the plan takes
81 to 85 GB. 0.6 GB of it are for the [screen of the output matrix](device-profile.md#screening-the-output-matrix);
`--head-screen off` frees them.

Alternatively, `prefill.compact_experts` can make room for eight users at 65536 with `--copy-blocks`.
Check `--plan-only` with the actual profile. The smaller buffer can also change which weights fit;
see [the device profile](device-profile.md).

Next to the plan the GPU needs 4 GB of room and the machine 16 GB of available memory. A start
that does not find them ends with `not started:` and the reason, before the weights are
loaded. `--plan-only` prints the plan for any combination without opening the GPU:

```sh
moe serve --model "$MODEL" --device-profile radeon-8060s --users 4 --max-context 32768 --plan-only
```

## Finished conversations

Finished and stopped conversations stay until their place is needed. The one used longest ago
goes first, and no time ends one. A short conversation takes a whole place, and the number counts
the conversations of all users together. One without a place is read again at its next turn.

A start also looks at the memory that is free at that moment, so it can hold fewer than the table
says. `--hold N` (1 to 64) holds at most N and leaves more memory to the rest of the machine; it
never raises the number above what fits. If N do not fit, `moe` starts with fewer. The log of the
start names the number that counts (`"event":"held_conversations"`, `most`).

Checked on the full model: profile `radeon-8060s`, 24576 tokens of context, greedy sampling, one
to eight users, prompts of up to about 18,000 tokens. Every answer we compared after reuse had
the tokens of a cold read. Other settings are built the same way but were not compared.

### Follow-up questions

A next turn reads only what is new. It works without any setting in the client:

- **The client does not send the reasoning back.** Most do not. The conversation then goes on
  from the end of the last prompt; the earlier answer, as it was sent, and the new message are
  read.
- **The client stopped the answer,** in the reasoning or in the visible text. The conversation
  stays held like a finished one.
- **Others asked in between.** The conversation stays as long as fewer others than there are places
  came after it.

After 300 ms without a request (`--reread-after-ms`) a finished answer is read as a prompt, so
that the next turn finds it done.

The earlier messages, the tools and the reasoning effort must stay the same; a client that puts
the time of day into its system text starts from there every time.
`usage.prompt_tokens_details.cached_tokens` says how much was reused.

### A common system text

Chats that begin with the same text share it: the first one reads it, the others copy its
state, also while the first is still being written. A cache key is not needed. Put what is common
first and what differs, such as the name of the user, at the end. Reuse begins
at a whole group of rows, so a few tokens before the difference are read again.

This also means that a user can find out whether somebody else has sent a certain beginning. If your users must
not, see [who can learn what from reuse](server.md#who-can-learn-what-from-reuse) and `--separate-keys`.

## Who waits for whom

Prompts are read one after the other. While others write, reading stops at least every 200 ms
for one token of each (`--read-pause-ms`; half of that for prompts above 2048 tokens). A longer
pause shortens the wait for a first token and makes the gaps of the others longer. With
`--join-prompts 8` short prompts that wait at the same time are read together: the first one
or two of them then wait longer for their first token, those behind them less, see
[Several users](device-profile.md#several-users).

When nobody writes yet, the first answer also waits up to that pause: its prompt is read, and the server goes on with
the next one. `--first-token-first on` (default `off`) lets the server run a first writing pass
before continuing with the next prompt. Once an answer is underway, the usual scheduling rules apply. This has not
been measured on the device yet. We expect a whole round to take about as long as before, or a little longer.
A rate measured from the first token can look lower just because that token comes sooner.

What to expect of it:

- **It is one pass, not the first word you see.** With reasoning on, the first token is the marker that opens the reasoning
  (`[THINK]`), and it is not shown. The first visible text comes a pass later, after up to one more `--read-pause-ms` of
  reading. One of the two pauses is gone, the other one stays.
- **With `--join-prompts 8`, which `scripts/serve.sh` adds, it often changes nothing.** Short prompts that wait at the
  same moment are read together, and their answers begin together. It counts only if other prompts are still unread then.
- **Many requests for a single token get slower.** Writing begins anew with each of them, so each has a pass of its own
  instead of one for several, and the last ones wait longer. Leave it off for those.
- **[`--priority`](server.md#answers-somebody-waits-for):** with `asked` and `auto`, a waiting request marked with
  `priority` prevents an unmarked answer from getting this extra preference. A short chat that `auto` prefers only
  for its length does not. The time limit on reading still applies.
- **`--background auto`:** if the request in the background is due for its pass at that moment, it has it right after the
  first token, and the next prompt waits for both. That pass takes no long block of `--copy-blocks`. The order is the same
  if reading the first prompt took longer than `--read-pause-ms`, or with `--read-pause-ms 0`.
- **A group may need several passes.** If the answers do not all fit in one pass, the server normally schedules
  more passes before it reads again. A background request that becomes due can take one of those later passes.
  With `--read-pause-ms 0` the server reserves no extra passes for the rest of the group.

### The first visible text

With reasoning on, an answer begins with the marker `[THINK]`, which is never shown. The text behind it needs a second
writing pass, and when other prompts wait the server reads up to `--read-pause-ms` of them between the two.

`--expect-reasoning on` (default `off`) expects the marker and checks it as a draft in the first pass. If the model
does begin with it, the first visible text comes out of the same pass. Not measured on the device yet; what we calculated
is on [Expected speed](expected-speed.md#--expect-reasoning-on).

- **The answers are the same.** The model still decides the first token. If it begins otherwise, the guess cost one row.
  With `--copy-blocks`, changes in scheduling can change individual tokens, and this is one.
- **It works for one user as well,** where it saves a single pass.
- **Nobody is expected to begin with reasoning** where the client has already begun the answer (`prefix`).
- **It needs drafts:** the start is refused with `--draft off`, and a request with `"draft": false` goes without.
- **A pass has eight rows at most.** If eight answers begin in one pass, nothing is gained and nothing lost.
- **It goes with `--first-token-first on`.** That option removes the pause before the first token, this one the pause
  behind it.

### Trying wider passes

With `--users 8 --pass-rule cost`, six people may be writing while the server takes only four
at a time. If it never tries six rows, its estimate for six may stay too high. `--probe-widths`
lets it try one row per writer, without extra rows for drafts or copies. It is off by default.

```sh
scripts/serve.sh "$MODEL" --users 8 --probe-widths      # the script adds --pass-rule cost
```

The server tries at most once in 16 eligible passes, never while a prompt waits or is being read.
After eight valid measurements the median of the last eight replaces the initial estimate.
Once the full width has won a regular decision, even on the initial estimate, the server can
retry it after a slowdown. With eight measurements already available, a retry requires 64 eligible
opportunities at that width without a fresh measurement of it. Regular passes count by their total
rows, including drafts and copies. Probes only try the full width, never a subset: with six writers
and room for all six, the server will not probe four. A bad estimate for four can persist until
four-row passes run again.
After 16 total attempts at a width, probes for it stop until restart.
Regular passes still update the times. Without a cost profile the server does not probe.
Specify `--pass-rule cost` explicitly even with `--tuned`: if the tuning file is ignored and the
rule falls back to `count`, the server rejects the option. With `--copy-blocks`, a different schedule
can change individual tokens. A probe costs time. The net effect on a device is not yet known.

With the option on, `/v1/moe/stats` reports `width_probes` by actual row count (`rows`, `passes`,
`measured`). To return to the usual scheduling, restart without `--probe-widths`.

### Finding out whether drafts pay

With four people writing, a draft for each means a pass of eight rows instead of four. Whether that is faster depends on how long
eight rows take on your machine and on how often the drafts are right. `--pass-rule cost` starts from an estimate, and if that is
too high, it never computes such a pass and never learns better. `--probe-drafts` lets it find out. It is off by default.

```sh
scripts/serve.sh "$MODEL" --users 4 --probe-drafts      # the script adds --pass-rule cost
```

- **It tries.** The first time after four passes, then at most once in 16, a pass computes the drafts at hand only to learn what so many
  rows take. It does not while a prompt of one of the `--users` waits or is read. Two measured times of a row count are enough. It does not try what could not pay even with cheap rows.
- **It decides for all together.** The last 32 drafts of everybody are played against the measured times. A plan in which one user
  falls behind so that the others gain has to bring clearly more.
- **It goes back.** Where drafts do not pay, it writes without them, and looks again now and then: after 256 passes at first, later
  less often. So a slow spell of the machine does not keep the drafts out for good.

It works with two to four people writing at the same time; with more, each draft is
decided by itself as with `--pass-rule cost` alone, and only the measured times replace the estimate. Most of the gain
needs drafts that are computed in one step for everybody (`write.fast.draft_group` = `together` in the
[device profile](device-profile.md)). With two people, the sum while both write can be a little lower than with `--pass-rule cost`
alone, because it weighs the slower one more. **One whose drafts are seldom right can still write slower than without drafts:** in replays
with assumed times down to 0.84 of that speed with two people and 0.75 with four. Without a cost profile nothing is tried. With `--copy-blocks`, a different schedule can change
individual tokens. None of this has been measured on a device.

`/v1/moe/stats` reports the tries as `draft_probes`.

## Measured with 0.1.2

The defaults that are new in 0.2.0 are not measured with several users. The tables show 0.1.2.

`moe-bench` over HTTP on December 23, 2026, with the `moe` and the kernel cache attached to release 0.1.2, on a Ryzen
AI Max+ 395 with Radeon 8060S and 128 GB, started with `--users 8 --max-context 24576`:

| Users at once, English | All together, from the first word of anybody to the last | All together over the whole round | Slowest user while writing | First token, 95th percentile |
|---:|---:|---:|---:|---:|
| 2 | **106.7** (103.3 to 117.7) | 90.0 (88.2 to 98.0) | 54.5 | 1.0 s |
| 4 | **119.0** (118.5 to 120.2) | 107.9 (107.5 to 108.8) | 30.5 | 2.1 s |
| 8 | **122.1** (120.4 to 123.4) | 116.0 (114.4 to 117.3) | 16.0 | 4.5 s |

Medians of 10 runs, the slowest and the fastest in brackets. Each user sends a prompt of about 256 tokens at the
same moment and gets 256 tokens. The first column counts from the first token of any user to the last token of any user, so also the time in
which some still wait for their first token. The second begins with the first request and includes reading the prompts. One user on the same server:
[measurements of 0.1.2](measurements-0.1.2.md).
