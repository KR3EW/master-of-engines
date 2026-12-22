# Serving several users

With the [Radeon 8060S profile](device-profile.md) `moe serve` can write up to eight
conversations at the same time. This page says how to start it, what it costs in memory and
what is reused between requests. The rules by which users share a pass are in
[Several users](device-profile.md#several-users) of the profile.

## Start lines

`MODEL` is the directory of the model, `CACHE` the kernel cache of exactly this version.

```sh
# One user: the shortest gaps between tokens, long context.
moe serve --model "$MODEL" --device-profile radeon-8060s --kernel-cache "$CACHE" --hold 4 --max-context 65536

# Two users
moe serve --model "$MODEL" --device-profile radeon-8060s --kernel-cache "$CACHE" --users 2 --hold 4 --max-context 65536

# Four users
moe serve --model "$MODEL" --device-profile radeon-8060s --kernel-cache "$CACHE" --users 4 --hold 4 --max-context 49152

# Eight users
moe serve --model "$MODEL" --device-profile radeon-8060s --kernel-cache "$CACHE" --users 8 --hold 4 --max-context 24576
```

`--users` takes 1, 2, 4 or 8 and is the largest number, not a fixed one: a server started for
eight serves a single user with drafts as a server for one does. More requests than that wait in a
queue (`MOE_MAX_QUEUE`, `MOE_QUEUE_TIMEOUT_S`). The answer to a request does not depend on who
else is served.

## Context and memory

`--max-context` is the length of **each** conversation, prompt and answer together; users do
not share it. All of it is set aside at startup, so nothing runs out later. The table is the
memory plan in GB (10^9 bytes), weights included. The profile takes at most 85 GB on a machine
with 128 GB.

| Users | `--hold` | 16384 | 24576 | 32768 | 49152 | 65536 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | off | 69.8 | 70.4 | 71.1 | 72.3 | 73.5 |
| 1 | 4 | 71.5 | 72.5 | 73.5 | 75.4 | 77.4 |
| 2 | 4 | 71.6 | 72.8 | 74.0 | 76.3 | 78.7 |
| 4 | 4 | 72.7 | 74.3 | 75.8 | 78.9 | 82.0 |
| 8 | 1 | 73.3 | 75.0 | 76.7 | 80.2 | 83.7 (planned, never run) |
| 8 | 4 | 74.9 | 77.2 | 79.5 | 84.1 | refused |

Next to the plan the GPU needs 4 GB of room and the machine 16 GB of available memory. A start
that does not find them ends with `not started:` and the reason, before the weights are
loaded. `--plan-only` prints the plan for any combination without opening the GPU:

```sh
moe serve --model "$MODEL" --device-profile radeon-8060s --users 4 --hold 4 --max-context 32768 --plan-only
```

## What `--hold` keeps

`--hold N` (1 to 4) keeps the last N finished or stopped conversations. Without the option the
profile keeps two and may round reused text in another way than a cold read. With it, every answer has
exactly the tokens it would have after reading the whole prompt again. The number counts
finished conversations of all users together, so with more chats than `--users` plus `N` the
least valuable one is read again at its next turn.

### Follow-up questions

A next turn reads only what is new. It works without any setting in the client:

- **The client does not send the reasoning back.** Most do not. The conversation then goes on
  from the end of the last prompt; the earlier answer, as it was sent, and the new message are
  read.
- **The client stopped the answer,** in the reasoning or in the visible text. The conversation
  stays held like a finished one.
- **Another user asked in between.** The conversation that ended last is not dropped while
  another can go.

After 300 ms without a request (`--reread-after-ms`) a finished answer is read as a prompt, so
that the next turn finds it done.

The earlier messages, the tools and the reasoning effort must stay the same; a client that puts
the time of day into its system text starts from there every time.
`usage.prompt_tokens_details.cached_tokens` says how much was reused.

### A common system text

Chats that begin with the same text share it: the first one reads it, the others copy its
state, also while the first is still being written. This needs `--hold`; a cache key is not
needed. Put
what is common first and what differs, such as the name of the user, at the end. Reuse begins
at a whole group of rows, so a few tokens before the difference are read again.

## Who waits for whom

Prompts are read one after the other. While others write, reading stops at least every 200 ms
for one token of each (`--read-pause-ms`; half of that for prompts above 2048 tokens). A longer
pause shortens the wait for a first token and makes the gaps of the others longer.

## Preliminary numbers

> **Preliminary.** One run of a build before the release, over HTTP on a Ryzen AI Max+ 395 with
> Radeon 8060S and 128 GB, started once with `--users 8 --hold 4 --max-context 24576` for all
> rows below. These values are replaced by those of the released files.

| Users | Tokens per second of all together while everybody writes, two rounds |
|---:|---:|
| 2 | 90.1 and 111.0 |
| 4 | 131.7 and 131.6 |
| 8 | 142.7 and 142.8 |

The table counts only the time in which all of them write. Reading the prompts and the end of a
round, when some have finished, are not in it, so a whole round is slower.

A single user got between 72 and 128 tokens per second in eight mixed tasks, one run each; the high
values come from answers that repeat parts of the prompt.
