# Server reference

Every field, option, counter and variable. If you are new here, begin with the [user guide](user-guide.md). The kernels and
settings for the Radeon 8060S are in the [device profile](device-profile.md).

`moe-server` is the HTTP interface of MoE: an OpenAI-compatible chat completions server in front of
an inference engine. The crate contains no model code. It talks to an engine through the `Engine`
trait and to the tokenizer through the `ChatCodec` trait, and ships a toy engine for tests.

Design rules:

- **Nothing is dropped silently.** Every request field is used, rejected by name (HTTP 400), or, if
  it is harmless, accepted and named in the `X-MoE-Ignored` response header and in the log.
- **Reject rather than answer wrongly.** If the engine cannot guarantee something (for example
  JSON that follows a schema), the request is refused with a reason.
- **Configuration through `MOE_*` environment variables**, read once at start. `moe serve` has options of its own for
  the engine (`moe serve --help`); `--port` wins over `MOE_PORT`, `--draft` over `MOE_DRAFT`.
- **Loopback by default.** The server binds to `127.0.0.1` unless told otherwise.
- **No prompt or answer text in the log.**

## Trying it

```sh
cargo run -p moe-server --example toy_server
curl -s http://127.0.0.1:8080/health
curl -sN http://127.0.0.1:8080/v1/chat/completions \
  -d '{"messages":[{"role":"user","content":"Hi"}],"stream":true,"stream_options":{"include_usage":true}}'
```

The example answers every request with the same text. `MOE_TOY_TEKKEN=/path/to/model/tekken.json`
makes it use the real tokenizer and prompt format, `MOE_TOY_DELAY_MS` sets the pause between tokens.

## Routes

| Route | Purpose |
|---|---|
| `POST /v1/chat/completions` | Chat completion, with or without `stream` |
| `POST /v1/messages`, `POST /v1/messages/count_tokens` | The Messages API, only with `MOE_MESSAGES_API=1`. See "The Messages API" |
| `GET /v1/models` | The models of the engine with context length and capabilities |
| `GET /v1/models/{id}` | One of them, or 404 `model_not_found` |
| `GET /health` | Self-description: status, version, model, active and waiting requests, default sampling and where it comes from, limits, how many tokens a conversation may have without waiting for the warm-up (`ready_up_to_tokens`, see `--open-at`), the parameter lists below, and the engine's description of itself (`engine`). Always open, also when a key is set. HTTP 503 with `"status": "no_model"` if the engine serves no model |
| `GET /v1/moe/stats` | Counters as JSON: requests, completed, cancelled, rejected, busy, errors, token totals, active, queued; and under `engine` the counters the engine reports (see "Engine counters") |

Any other path answers 404 (`unknown_route`), a wrong method 405 (`method_not_allowed`), both in
the error format below.

## Request fields of `POST /v1/chat/completions`

A field with the value `null` counts as absent.

### Used

| Field | Notes |
|---|---|
| `model` | Must be an id from `/v1/models`, else 404 `model_not_found`. Absent: the first model |
| `messages` | See "Messages" |
| `stream` | `true` answers with server-sent events |
| `stream_options.include_usage` | Adds the usage chunk; only allowed with `stream: true` |
| `max_tokens`, `max_completion_tokens` | The same thing; if both are sent they must be equal. A value above the room left in the context is lowered and reported in `X-MoE-Adjusted` |
| `stop` | A string or up to 16 strings. Applied by the server to the answer text (not to reasoning or tool arguments); the stop string is not part of the answer; the generation is cancelled |
| `seed` | Integer |
| `temperature` | 0 to 100; 0 is greedy. Absent: see "Sampling defaults" |
| `top_p` | Above 0, at most 1. Without effect at `temperature` 0 |
| `top_k` | Integer, 0 = off |
| `min_p` | 0 to 1, 0 = off |
| `reasoning_effort` | A string. The efforts a model has are listed by its tokenizer file (`low`, `high`, `max` for Mistral 5 Nano; default `high`) and shown in `/health`. A name the model does not have is mapped, not refused: see "Reasoning effort" |
| `reasoning` | Nested form of the same: `{"effort": "high", "enabled": true}`. `enabled: false` asks for no reasoning |
| `logprobs`, `top_logprobs` | Only if the engine reports the capability; `top_logprobs` up to the engine's limit (at most 20) |
| `tools` | Functions (`type: "function"`). The JSON text of `parameters` goes into the prompt with the key order of the request |
| `tool_choice` | `"auto"` (default) or `"none"` (the tool list is left out of the prompt). With structured output also `"required"` (at least one call and no other answer) and `{"type": "function", "function": {"name": …}}` (one call of this function). Without a tool list the answer never has `tool_calls`: a call the model writes all the same is part of `content`, name and arguments in a row |
| `response_format` | `{"type": "text"}` always. `json_object` and `json_schema` only with structured output, else 400 `unsupported_response_format` |
| `prompt_cache_key` | Names the conversation for the cache: hashed (FNV-1a, 64 bit) into the key the engine uses to find the state it holds for this conversation (see "Held conversations") |
| `user` | Used as the cache key when there is no `prompt_cache_key` (hashed in its own name space, so it never equals a `prompt_cache_key`). The request header `X-Client-Request-Id` is not used for this: clients send a new one with every request |
| `prediction` | `{"type": "content", "content": …}` with a string or a list of `{"type": "text", "text": …}` parts: the answer the client expects (for example a file it is about to have edited). The engine uses it as a draft source: tokens of the prediction are checked in the same pass as the answer, so a good prediction makes the answer faster and a wrong one changes nothing. The answer is always the one the request would get without it |
| `return_progress` | With `stream: true`: prompt reading progress as SSE comment lines (`: prompt_progress processed=… total=… cached=…`) |
| `draft` | `true` or `false`: compute draft rows for this request or not. `true` also drafts while more users write than the server is set to draft for, as far as the rows of a pass allow. Absent: the engine decides. The answer is the same either way; with `--copy-blocks` single tokens can differ |
| `pass_rule` | `limits`, `count` or `cost`: how the writing requests share the rows of a pass (see the device profile). It replaces the setting of the server only while every writing request asks for the same. The answer is the same either way; with `--copy-blocks` single tokens can differ |
| `service_tier` | With `moe serve --background auto` the value `"flex"`: nobody waits for this answer. See "Requests in the background". With `--priority asked` or `auto` also `"priority"` and `"fast"`: somebody waits for it. See "Answers somebody waits for". Everything else: accepted and ignored |
| `return_token_ids` | `true` adds the ids of the generated tokens: `choices[0].token_ids` in every stream chunk (the tokens since the previous chunk; a chunk can carry none or several) and in the answer without a stream. Absent or `false`: no such field |
| `continue_final_message` | The last message, an assistant message, is the start of the answer (same as `prefix: true` on that message) |

### Accepted and ignored (named in `X-MoE-Ignored` and in the log)

`metadata`, `store`, `service_tier`, `safety_identifier`, `stream_options.include_obfuscation`,
and in messages `name`, `refusal`, `annotations`, `audio`, `reasoning_details`, `parsed`, and `parsed_arguments` in the
functions of their tool calls. `prediction` is listed
here too if the engine's tokenizer cannot encode plain text.

### Accepted only with the value that changes nothing

`n: 1`, `frequency_penalty: 0`, `presence_penalty: 0`, `repetition_penalty: 1`, `repeat_penalty: 1`,
`parallel_tool_calls: true`, `logit_bias: {}`, `modalities: ["text"]`. Any other value is a 400 that
names the field.

### Rejected (HTTP 400, `unsupported_parameter`, with the name in `error.param`)

Every other field, known or not. Among them: `functions`, `function_call` (use `tools`),
without structured output `tool_choice: "required"` or a forced function and
`tools[].function.strict: true`, `enable_thinking`, `thinking`, `max_thinking_tokens` (use
`reasoning_effort`), `audio`, `web_search_options`, non-neutral penalties and
`logit_bias`, `n` above 1, unknown fields inside `stream_options`, `reasoning`, messages, tool calls
and tools.

### Reasoning effort

Clients send effort names a model may not have (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`,
`max`). Such a request is served, never refused and never changed silently:

- A name the model has is used as it is.
- A name between two efforts of the model becomes the next stronger one; a name above the strongest
  becomes the strongest. For Mistral 5 Nano (`low`, `high`, `max`): `minimal` → `low`, `medium` →
  `high`, `xhigh` → `max`.
- `none` and `reasoning.enabled: false` switch reasoning off if the prompt format of the model can
  express that (it lists `none`); otherwise they become the weakest effort (`low` for Mistral 5
  Nano, which cannot answer without reasoning). `enabled: false` wins over an effort sent with it.
- A name outside that list becomes the default effort of the model.
- If the model takes no reasoning effort at all, the field is dropped.

Every change is named with the old and the new value in the response header `X-MoE-Adjusted` and in
the `adjusted` field of the log line, for example
`reasoning_effort 'medium' changed to reasoning_effort 'high' (supported: low/high/max)`. The log
field `reasoning_effort` holds the effort that was used. A wrong type (a number, a list) and two
different names in `reasoning_effort` and `reasoning.effort` are still a 400.

### Sampling defaults

For `temperature`, `top_p`, `top_k` and `min_p` the first of these that exists is used:

1. the value in the request;
2. the server default the operator set (`MOE_DEFAULT_TEMPERATURE` and so on);
3. the recommendation of the model vendor from the model description of the engine (for Mistral 5
   Nano: `temperature` 1.0, `top_p` 1.0, `min_p` 0.005);
4. the neutral value (`temperature` 1.0, `top_p` 1.0, `top_k` off, `min_p` off).

`/health` shows the values a request without sampling fields gets (`defaults`), where each one
comes from (`defaults.sampling_source`: `config`, `model` or `neutral`) and, if one comes from the
model, what the engine says about the recommendation (`defaults.sampling_origin`, for example
`vendor recommendation for the mistral5-nano family`). Values are shown as the decimals they were
written as (`0.005`, not the nearest double of a 32-bit float).

### Held conversations

An engine may keep the state of finished conversations to reuse it when the next request starts
with the same tokens (`usage.prompt_tokens_details.cached_tokens` says how many prompt tokens were
not read again). The engine of `moe serve` places a request like this:

1. The source is the held conversation with the longest common prefix among those last used under
   the same cache key (`prompt_cache_key`, else `user`), or, if there is none, among all.
2. If the whole source is a prefix of the new prompt and it belongs to no other key, it is
   continued: this is its next turn.
3. Otherwise the common part of the source is copied into a new conversation and the source keeps
   its state. Two chats that share only a system prompt, or several chats under one `user`, never
   take each other's state away; an edited turn leaves the old version held until it is dropped.
4. Without a source the prompt is read from the start.

Without a device profile at most four finished conversations are held, and they hold at most a number of bytes
(`moe serve --max-held-bytes`, default half of the free memory where the backend keeps them: device
memory after loading on the Vulkan backend, available host memory on the reference; the start log
names the limit and where it comes from). Storage that a copied conversation shares with its
source counts once. When one more finishes and a limit is exceeded, the least valuable is dropped:
the number of tokens it holds divided by how many requests ago it was last used. Where more than one
is held, the conversation that ended last is not chosen while another can go. Nothing is dropped
for being idle, and a conversation that is being read or written is never dropped.

With a device profile finished and stopped conversations stay until their place is needed. At
the start `moe` counts how many of full length fit next to the users, into the memory limit of
the profile and into the free memory of the machine less 16 GB; `moe serve --plan-only` prints
the number for an empty machine (`held_conversations`), the start log the one that counts. With
24576 tokens each that is 19 next to one user and 12 next to eight. The one used longest ago
goes first, only when a new conversation needs a place, and no time ends one. Their memory is
taken at the start, and a short conversation takes a whole place. `--hold N` holds at most N; if
they do not fit, fewer are held and the start log says how many. Without a profile the option turns
all of this on.

It also changes what is reused. A backend may round the rows of a prompt in groups and written
tokens in another way than read ones, so a prompt continues only from checkpoints at whole groups
inside what was read as a prompt: every 4096 tokens or more, after the first and the last message
start, where two prompts parted, and at the end. The answer is read again
as a prompt after it is out, while no request waits, so the next turn reads only what is new; a
request that arrives meanwhile and does not continue it stops that. It begins
after 300 ms without a request (`--reread-after-ms`), so that a turn that follows at once reads
the answer and what is new in one piece. The next turn of a chat goes
on in place. With `--users` prompts are read one after the other, and a prompt may continue
from what the chat of another user has read, also while that one is written.

With `--park-bytes SIZE` conversations without a place move to host memory instead of being dropped,
and a later prompt takes them back without reading. Common beginnings are kept once. The copies
run after the answer is out, in submissions of at most 32 MiB. Where the GPU shares the memory of the
machine, SIZE is taken off what the places on the device may use. Host memory holds what users
wrote; it is never logged, it is gone when the server stops, and it is written to disk only if
you name a directory for that (`--disk-dir`, below).

### Who can learn what from reuse

Conversations share the memory of a common beginning, and whoever asks sees it: `cached_tokens` and
`prompt_progress` say how many tokens were not read again, and the first word comes sooner. Someone who
may use the server can therefore send a guess of how a conversation of somebody else begins and learn
whether, and up to about which token, it is right. No text is handed out, and an answer never depends on
it. This is how the server works by default, with or without different cache keys: a key decides which
conversation is taken first, not who may share. For one person or people who trust each other that is
fine.

`moe serve --separate-keys` ends it. It has not run on a Radeon yet.

- A request goes on only from what was read under the same `prompt_cache_key` (or, without one, the same
  `user`), on the device, in host memory (`--park-bytes`) and on disk (`--disk-dir`).
- **A request without a key reuses nothing and leaves nothing behind.** Every turn of such a chat is read
  from the start, which takes minutes for a long one. Check that your client sends a key.
- What `--read-first` reads is shared by all keys. Put nothing there that not everybody may know.
- **The key is the only thing that separates.** The server does not check who sends it, so it must be hard to
  guess: a long random text for each user, not a name. If the people themselves are not to be trusted
  with that, let a proxy set it.
- The same beginning is read, kept and written to disk once for each key. That costs time and memory.
- It does not go with `--vision`.

What it does not hide, and neither does the default: all share one machine, so the time an answer takes, how
long a conversation stays, and messages about missing memory show how much others ask. `/v1/moe/stats`
has the sums over all users, among them the number and the tokens of the held conversations; with a single
one that is its length. Do not let people reach that address who must not know it. On disk, sizes and times
of files can be seen by whoever can read the directory.

### Beginnings that are read first

Every chat of a client starts with the same system prompt and the same tools. After a start of the
server the first chat waits until they are read. `moe serve --read-first FILE` reads them before the
server opens:

- A text file is a system prompt. A `.json` file is the body of a chat request; `messages`, `tools`
  and `reasoning_effort` count, everything else in it is ignored.
- **It only helps where the file and the prompt of the client begin with the same words, to the
  letter.** The tokens are compared from the start, and the first difference ends the match: a date
  or a time in the system prompt makes everything after it be read again, for every chat. Clients
  often put one there. The log of the first request says how many tokens were reused
  (`cached_tokens`); if it is a small number, look for what changes near the top.
- The option can be given up to eight times. The start takes as long as reading the files, and each one
  takes the place of a finished conversation until that place is needed.
- The answers are the same as without it. A file that cannot be read as a prompt is named in the
  log, and the server starts without it. The log never has the text.

### Long conversations

With `--grow-context` a conversation takes memory as it grows, up to `--max-context` tokens, and
idle conversations stay until their memory is needed. All of them together may take what the
machine has free after the start, less what `--keep-free` leaves to everything else (default 16
GB). There is no fixed number: memory the graphics driver keeps for later counts as free, and
`--total-context` sets a limit only if you want one.

The start log says in one sentence what fits (event `conversation_room`), and if it is less than
`--users` conversations of full length, how long they can be instead:

    The free memory is not enough for 8 conversations of 524288 tokens at the same time (fp8):
    2 of them fit, or 8 fit with up to 131000 tokens each.

About so many conversations stay in memory on a machine with 128 GB, computed with 16 GB for everything else:

| Tokens of each | `f32` | `f16` | `fp8` |
|---:|---:|---:|---:|
| 100,000 | 12 | 22 | 39 |
| 250,000 | 4 | 9 | 17 |
| 500,000 | 2 | 4 | 9 |
| 1,000,000 | 1 | 2 | 4 |

If you go back and forth between more of them than that, use `--disk-dir` (below). Without it the ones that do
not fit are read again from their text, which takes minutes for a long one.

`--users` may be more than one. When the memory is not enough for all answers being written, idle conversations
go first, then the answer that began last pauses until another one has ended. If all of them wait, the one that
began last gives its memory up and is computed once more: the client gets a pause, then the rest of the same
answer. The oldest answer never gives way. Only an answer that is alone and has all the memory ends early, with
`length`. Streams get a comment line every ten seconds while they wait. `cache.room_pauses`, `room_restarts` and
`room_stops` in `/v1/moe/stats` count this. `--copy-blocks` does not go with it for more than one user.

`--conversation-format` chooses how the keys and values of conversations are kept:

| Format | Memory per 500,000 tokens | |
|---|---:|---|
| `f32` | 11.5 GB | What was computed, unrounded. |
| `f16` | 5.8 GB | Rounded to half precision. |
| `fp8` | 3.0 GB | The storage format of the vendor's reference: 8-bit numbers with a power of two per 128 values. The queries of the indexer are rounded in the same way, as there. |

`f16` and `fp8` round what later tokens read, so answers can differ from `f32`. By how much, computed on a CPU and not confirmed
on the device: [accuracy](accuracy.md#conversations-kept-in-f16-or-fp8-computed-on-a-cpu-not-confirmed-on-the-device). Without the
option the device profile decides; it has `f32`.

#### Memory for everything else on the machine

The server looks at the free memory four times a second, not only at the start. When other programs need more and less than
`--keep-free` (default 16 GB) is left, idle conversations go one after the other, to disk with `--disk-dir`, and their
memory goes back to the system. Those that are on disk already go first, because their memory is there at once. If a long
prompt is being read at that moment, the reading stops, the memory goes back and the reading goes on from the last chunk.
Below a quarter of `--keep-free` nobody waits for the disk any more, and answers give way too, all but the oldest: they go
on later with the same tokens. Without `--disk-dir` a long conversation that was
just used may take the free memory down to 8 GB for a while, because reading it again takes minutes.

- **After 45 seconds without a request the buffers for reading prompts go back,** about 12 GB, and the next prompt builds them
  again. The one time we measured it, with an early version, that prompt waited about half a second longer for its first token.
  `--idle-release SECONDS` sets the time, `0` keeps the buffers. When the machine runs short of memory they go back all the same.
- **Do not set `--keep-free` too low.** A program that takes several GB a second is faster than a hard disk.
- **If the memory runs out all the same,** Linux ends the program that seems to hold the most, and it does not count the memory
  of the GPU. It would end something else, so the server raises its own `oom_score_adj` to 1000 and goes first (event
  `oom_score` in the start log). A score you have set yourself stays. `--oom-first off` switches this off.
- **In a container** the same holds, no additional rights are needed. The container comes back by itself only with a restart
  policy (`--restart unless-stopped`; the default is `no`), and the conversations only with `--disk-keep restarts` and
  `--disk-dir` on a volume.
- **A memory limit of the container (`--memory`) does not limit what the GPU takes,** because Linux up to 7.4 does not count
  that there ([ROCm/TheRock#9233](https://github.com/ROCm/TheRock/issues/9233)). Only what the process itself holds counts,
  `--park-bytes` for example. If that goes over the limit, the system ends the server, also in the middle of an answer. The
  start log says before the load what the limit is and what the process needs for it, and again with exact numbers when the
  model is there (event `memory_limit`). It is a warning if the limit may be too small, and says `too small` if the load
  cannot fit. By estimate the load of this model takes 0.6 to 1.6 GB in the process. The weight files are not in that: they
  go through the file cache, which counts too but gives way. `moe doctor` says the limit as well. `moe` only reports it and
  refuses and changes nothing because of it. So set no limit, or a generous one, and leave memory to others with `--keep-free` and
  `--total-context`. In containers that show their own numbers in `/proc/meminfo` (LXC with lxcfs) the server can take more
  memory for free than the machine has; do not rely on `--keep-free` there.
- **ZFS:** its cache (ARC) is not part of what Linux calls available
  ([openzfs#10255](https://github.com/openzfs/zfs/issues/10255)), so the server takes it for used. That is the safe side,
  but without a limit the cache may grow over nearly all the memory, and conversations go to make room for it. Set
  `zfs_arc_max`, for example to 8 GB.

#### Example: agents with long conversations

A machine with 128 GB that also does other things, two agents at a time, several more conversations of up to 500,000 tokens
that are gone on with now and then, and a hard disk for those that do not fit. **All numbers here are computed; nothing of
this has been measured on a device.**

```sh
moe serve --model "$MODEL" --device-profile radeon-8060s \
  --users 2 --max-context 524288 --grow-context --keep-free 16G --pass-rule cost \
  --disk-dir /mnt/disk/moe --disk-keep restarts --disk-bytes 300G --disk-bytes-per-day 1T
```

- **What to expect:** two conversations of 500,000 tokens stay in memory with `f32`, the others are on disk. Changing to one
  of them takes about 40 seconds from a disk with 0.3 GB/s, reading it again would take about eight minutes.
- **`--disk-keep restarts`** is for agents: after a restart or a crash every conversation goes on from the last state that was
  written. When the server is stopped it writes what is missing (`--save-on-stop`, see "When the server stops").
  After a crash the last turns may be missing, or a new conversation as a whole: they are written after two minutes of rest
  while the server has nothing else to do, or when they have to go. With `run`, the default, all of them are read again
  from their text. The price is that the key lies beside the files, readable by you only, so keep the directory out of
  backups that others can read. After an update of the server or the graphics driver they are read again in either case.
- **`--users` is how many write at the same time,** not how many conversations there are. Everybody who writes gets the same
  speed: a short conversation beside one of 500,000 tokens writes at about half of what it does alone.

What to look at:

| Where | What | Good |
|---|---|---|
| log, `conversation_room` | how many conversations of full length fit into memory | what you expect |
| log, `conversation_memory` | what conversations hold, and `host_available`, at every change | above `host_reserve` |
| log, `"what":"reserve opened"` | part of `--keep-free` is in use for a while | seldom, never with `--disk-dir` |
| stats, `held_conversations`, `cache.room_evictions` | conversations in memory, and how many had to go | |
| stats, `cache.disk_saved`, `cache.disk_fetched` | written to disk, and back from there | both grow |
| stats, `cache.read_again_tokens` | read again because neither memory nor disk had the conversation | near 0 |
| stats, `cache.disk_errors` | the disk or one of its limits refused | 0 |
| stats, `cache.room_pauses`, `cache.room_restarts` | answers that waited for memory or were computed once more | small; else fewer `--users` |
| stats, `cache.room_stops` | answers that ended early because even alone they had no room | 0 |

### Conversations on disk

A conversation of 500,000 tokens takes about 11.5 GB of memory with Mistral 5 Nano and many
minutes to read again. With `--grow-context --disk-dir DIR` finished conversations are written
to `DIR` when nobody has gone on with them for two minutes and the server has nothing else to do, or at
once if memory is about to run short, also while others are served. When their memory is needed they go,
and the next request that continues one gets it back from disk, with the same bits. Only that request
waits; the others go on. Whatever goes wrong with the disk costs reading the prompt again, never
a wrong token.

**Off by default: without `--disk-dir` no text and no state of a conversation is written.** `scripts/serve.sh --disk` turns it
on with limits that fit the disk ([user guide](user-guide.md#long-conversations)).

| Option | Default | |
|---|---|---|
| `--disk-dir DIR` | none | A directory of its own, for one server at a time. It is created with access for you only; one that others can read is refused. |
| `--disk-keep run` | yes | The files are of use until the server stops. The key is only in memory; what is left over cannot be read, and the next start removes it. |
| `--disk-keep restarts` | | Conversations outlive a restart. The key is in `DIR/shelf.key`, readable by you only: whoever can read your files, or a backup of them, can read the conversations. |
| `--disk-bytes SIZE` | `100G` | Most space used. Files that can no longer be used go first, then what was used longest ago. |
| `--disk-bytes-per-day SIZE` | `200G` | Most bytes written per day (UTC), to spare an SSD. Above it nothing is written until the next day. |
| `--disk-keep-free SIZE` | `0` | So much of the disk stays free, whoever fills it. If less would be left nothing more is written until there is room again; what is there stays. `0`: not looked at. Not in 0.3.1 and older. |
| `--disk-min-tokens N` | `8192` | Shorter conversations are read again instead. |
| `--save-on-stop SECONDS` | `7` | With `--disk-keep restarts`: so long after the signal to stop conversations are still written. `0`: none. |
| `--fetch-ahead on` | `off` | The conversation of the next request comes back while the others are still computed, see below. |

- **One directory, now `run` and now `restarts`:** a start with the other setting removes the conversations that are there, in both
  directions, and going back does not bring them back. `run` is the default, so a single start without `--disk-keep restarts` deletes
  what was kept, with its key. The conversations are then read again from their text. For a trial take another `--disk-dir`.
- **What is written:** the keys, values and recurrent states of the conversation, encrypted with
  AES-256-GCM. File names show nothing of the content; sizes and times can be seen. A file that
  was changed or damaged is noticed and not used.
- **How much:** about 23 KB per token once, and about 32 MB per finished turn. Pages that are
  there already are not written again, and conversations with a common beginning share them.
  Several agents with long conversations need more than the defaults: when a limit is reached, what
  no longer fits into memory is read again. Look at `disk_errors` in `/v1/moe/stats`.
- **After an update** of the server, the graphics driver, its settings or the weights the old files are not
  used, and the conversations are read again from their text. That holds for another package of the same
  driver version too. **The first start after the weights of `--accuracy` were packed counts as well,** because the start
  before it had others: `moe prepare` before the first start avoids that. Weight files that were copied, moved or replaced
  count as others too, also with the same names and sizes. With `--disk-keep restarts` such files stay, encrypted, with the key beside them, until
  `--disk-bytes` needs their space: whoever goes back to the earlier version can use them again.
- **What a longer state of the same conversation replaces goes** at once. The one before it stays, and further ones each
  about half as long as the next. A client that goes back between two of them has more read again, with the same answer.
- **A disk that hangs or is slower than reading the prompt again** is not waited for. The prompt is read, and the log
  says so (`conversation_not_fetched`). With `f32` that begins somewhere below 40 MB per second (computed): USB sticks, SD
  cards and slow network drives are no use.
- **Files that cannot be read when the server starts** (too many open files, say, or a disk that drops out) stay, and the next
  start tries again. Until then these conversations are read again from their text, and the log says how many and why
  (`conversations_not_read`). Their space counts towards `--disk-bytes`; when it is needed they go before those in use. Only
  what is gone or was damaged is removed. Versions up to 0.3.2 removed them.
- **A full disk** costs reading again, no answer. What could not be written is given up and counted in `disk_errors`, and the
  log says why (`conversation_not_saved`). But `--disk-bytes` knows only the server's own files: if less than that is free, the
  server can fill the disk for everybody else. `--disk-keep-free` prevents that. `scripts/serve.sh --disk` also takes no more
  than half of what is free when it is called; a service keeps the number it was written with.
- **A directory that cannot be used,** because others can open it or you cannot write there, ends the start with a reason. If
  another server uses it, this one goes on without a disk and says `conversations stay in memory only`.
- **If the disk is not mounted,** `moe serve` makes the directory in its place and fills the disk below. A service of `scripts/serve.sh --disk
  --unit` does not start then, and neither does the container.
- **To get rid of all files,** stop the server and call `scripts/serve.sh --clear-disk DIR`, or empty the directory yourself,
  `shelf.key` included. The next start makes a new key. The files are deleted, not overwritten: with `--disk-keep restarts`
  the old key may still be found on the medium by somebody who has the disk.

#### Fetching for the next request

By default a request gets its conversation from disk when it is its turn. Nothing else runs in that place meanwhile: with
one user and several agents that is up to 40 s for 500,000 tokens in `f32` from hard disks. With `--fetch-ahead on` the
server looks at the request that is next while the others are still computed, and fetches its conversation then.

- **The order stays, and so do the tokens.** Nobody goes before the one whose conversation is on its way.
- **Only with room.** Nothing is fetched ahead unless it fits beside the running answers and 16,384 more tokens for each of
  them. In `f32` that means two conversations of up to about 500,000 tokens; where both do not fit, it is as without.
- **What to expect,** replayed with a cost model from the times and token counts of agents, not measured on a device: requests waited 11 to 34 %
  less on average with hard disks (0.3 to 0.65 GB/s) and 5 to 17 % less with an SSD (1.7 GB/s). The gain is smallest where
  conversations are so long that two rarely fit. With one agent at a time there is none.
- **It hands one more request to the engine.** That one does not count as waiting for `MOE_QUEUE_TIMEOUT_S` any more. If you
  set `MOE_MAX_CONCURRENT` yourself, make it one more than `--users`.
- `disk_fetched_ahead` in `/v1/moe/stats` counts the conversations that were here before their turn.

#### When the server stops

With `--disk-keep restarts` conversations that are not on disk yet are written after SIGTERM or SIGINT, for `--save-on-stop`
seconds, also while the last answers are still written. First comes what saves most reading for its bytes and will be
whole in time, usually the last turns of long conversations that are there already. When all is written the server ends at once.
The log says what was left (`saved_before_stop`).

**`docker stop` kills a container after 10 seconds.** The default of 7 fits into that. What it is enough for, computed and not
measured, with a fifth of the time kept in reserve:

| | Single hard disk (0.2 GB/s) | Several (0.65 GB/s) | SSD (one core encrypts, about 1 GB/s) |
|---|---:|---:|---:|
| New tokens in 7 s, `f32` | 47,000 | 150,000 | 240,000 |
| New tokens in 7 s, `fp8` | 180,000 | 600,000 | 900,000 |
| Time for a new conversation of 500,000 tokens, `f32` | 72 s | 22 s | 15 s |

For more give both more time: `docker stop -t 60` (`stop_grace_period: 60s` in a compose file) and `--save-on-stop 50`.

- **Whatever ends it, the state before stays valid.** If the time is over, the process is killed or the disk hangs, a
  conversation goes on from its last whole state. What was handed to the disk when the time ended may still be
  finished, for less than two seconds; a disk that does not answer delays the end by no more than that.
- **`--disk-bytes` and `--disk-bytes-per-day` hold here too.** Above them nothing is written.
- **Running answers may finish as before,** for `MOE_SHUTDOWN_GRACE_S` (30 s), and new connections are refused from the signal
  on. An answer that ends within `--save-on-stop` is saved with its conversation, a later one is not. If the container is killed
  after 10 seconds, answers that still run are cut off then.
- A second signal ends answers and writing at once.

#### When it pays, what it writes, and which disk

All numbers here are computed for Mistral 5 Nano, from the number formats and from the token counts of one person's agents
over three and a half busy days. Nothing of it has been measured on a device.

- **It pays as soon as you go back and forth between more long conversations than fit into memory.** The start log says
  how many fit (`conversation_room`), and warns if they are fewer than ten and `--disk-dir` is not given. Without a disk every change to one that does not fit reads it again from its text.
  With one conversation at a time, or with short ones, you do not need it.
- **What is written is only what is new:** every page once, and a state of about 32 MB whenever a conversation has rested
  for two minutes or has to go.

| Format | One conversation of 500,000 tokens | Written on such a busy day | Back from several hard disks (0.65 GB/s) | From an SSD (1.7 GB/s) |
|---|---:|---:|---:|---:|
| `f32` | 11.5 GB | 860 GB | 18 s | 7 s |
| `f16` | 5.8 GB | 370 GB | 9 s | 3 s |
| `fp8` | 3.0 GB | 150 GB | 5 s | 2 s |

- **A hard disk is enough.** A single one gives about 0.2 GB/s and takes three times as long as the table says, still
  far less than reading again. While one conversation comes back others are computed, so with several of them the faster
  disk makes hardly a difference. If only one request runs at a time and it is the one that waits, an SSD saves the
  seconds between the last two columns.
- **An SSD wears out by writing.** Common ones are guaranteed for 600 TB per TB of size. With 900 GB a day that is less
  than two years for 1 TB; with the default limit of 200 GB a day it is about eight.
- **The defaults (`100G`, and `200G` a day) are careful, not generous.** They are not enough for several agents with
  long conversations: above the daily limit nothing more is written, and what does not fit into memory is read again.
  The start log compares the limits with `--max-context` and `--users` and names values that would do (event
  `disk_room`). On a hard disk you can use them without a second thought.

To see whether it works, look at `cache` in `/v1/moe/stats`:

| Counter | |
|---|---|
| `disk_fetched`, `disk_fetched_tokens`, `disk_bytes_read` | Conversations that came back, their tokens, the bytes read for them. |
| `disk_fetch_seconds`, `disk_fetch_longest_s` | How long requests waited for that once it was their turn, all together and the longest. With `--fetch-ahead on` also the time before their turn. |
| `disk_read_seconds`, `disk_open_seconds` | Of it, reading the files, and checking and decrypting them. |
| `read_again`, `read_again_tokens` | Prompts that continued a conversation whose memory had been given away and that did not come from disk, and the tokens read once more. **With a disk that keeps up this stays near 0.** It is counted without `--disk-dir` too. |
| `disk_fetched_ahead` | Of `disk_fetched`, those that were here before their request had a place (`--fetch-ahead on`). |
| `disk_saved`, `disk_pages_written`, `disk_bytes_written` | Conversations, new pages and bytes written since the start. |
| `disk_errors`, `disk_fetch_slow` | Writes and reads that failed or were refused by a limit, and waits that were given up. |
| `disk_fetch_left` | Conversations found on disk that were not fetched, or not to the end, because the client had left. |

The log has a line for every conversation that is written, comes back or is read again (`conversation_saved`,
`conversation_fetched`, `conversation_read_again`), with tokens, bytes and seconds and nothing of the text.

**Set the server up in your client as an OpenAI-compatible endpoint of its own,** not as a service of the model's
vendor. Some clients leave the reasoning out of earlier answers for services that do not take it. Then what the client
sends back is not what was written, and every answer is read again from its beginning.

`timings` and `/v1/moe/stats` never mix the two rates: `prompt_per_second` counts computed tokens
only, `cache_n` the reused ones, `prompt_effective_per_second` both. The engine's `prompt_rates`
has the same three as sums, and apart from them what was read between requests.

Prompts are read in steps: in chunks of the size the backend prefers (`moe serve --prefill-chunk`
sets it; 2048 by default on Vulkan, 4096 or 10240 with the Radeon profile, 64 on the reference), each chunk in short steps (one device
submission each on the Vulkan backend). Between two steps the engine runs a writing pass of the
other conversations, so a long prompt does not stop their tokens, and of several prompts the one
with the fewest tokens left is read first. A request cancelled while its prompt is read keeps
what the conversation held before it; the reference backend also keeps the part read up to the last
chunk boundary, the Vulkan backend of `moe serve` does not. One cancelled while it
is answered, by its client or by a stop string, stays held like a finished one.

The end of every prompt is a point the engine can return to. A client that does not send the
reasoning of an answer back, as most do, changes the conversation from the first token of that answer
on; its next turn then reads the earlier answer, as it was sent, and the new message, but not what
came before. This holds while the conversation is held and the earlier messages, the tools and the
reasoning effort stay the same.

Checked on the full model: profile `radeon-8060s`, 24576 tokens of context, greedy sampling, one
to eight users, prompts of up to about 18,000 tokens. Every answer we compared after reuse had
the tokens of a cold read. Other settings are built the same way but were not compared.

Without a device profile and without `--hold` reuse does not promise the tokens of a cold read.

`max_tokens` above the room left in the context is lowered and reported, not refused.

Log probabilities (`logprobs`) describe the distribution of the model: the softmax of its logits at
that position, before temperature, `top_p`, `top_k` and `min_p` are applied. They do not change
with the sampling settings of the request.

### Structured output

Off by default. With `MOE_STRUCTURED_OUTPUT=1` the server keeps an answer to a form if the request asks for one:

- `response_format` with `json_object` or `json_schema`: the answer is JSON, or JSON that follows the schema.
- `tool_choice: "required"` or a function: the answer is a call of an offered tool, or exactly one call of that function.
  All tools stay in the prompt. Arguments follow `parameters` if the tool is `strict`; otherwise they are any object.
- `tools[].function.strict: true` with `tool_choice: "auto"`: the model writes as it likes, and the arguments of that tool
  follow `parameters`.

Before each token the engine works out which tokens may come next. Only these can be drawn, and the end of the answer is one
of them only where the form is complete. Forbidden tokens drop out before the temperature and before `top_k`, `top_p` and
`min_p`. Reasoning before the answer is not held to the form. Two things can still cut an answer off in the middle:
`max_tokens` (`finish_reason` is `length`) and `stop`.

Schemas may use `type`, `properties`, `required`, `additionalProperties`, `items`, `minItems`, `maxItems`, `minLength`, `maxLength`,
`minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `enum`, `const`, `anyOf` and `$ref` inside the schema, also recursive.
Others, among them `oneOf`, `allOf`, `pattern` and `format`, cannot be kept. Declared fields come in the order of the schema.

A schema that cannot be kept is refused with 400 and the name of the field, never followed in part. An answer the client began
itself (`continue_final_message`, `prefix`) cannot be held to a form either, unless it ends inside the reasoning.

Drafts work as ever and change nothing. While a form restricts the next token, the logits of the rows go to the host, which is
slower than drawing on the device, and there are no copied blocks. In reasoning and free text everything stays on the device.
Requests that ask for no form are computed exactly as without the switch, also in the same pass.

### Requests in the background

A client may prepare something nobody waits for yet, for example the summary of a long chat, written
ahead of time while its user goes on. With one user that request would hold the only
place: the next question waits for its end, and after `MOE_QUEUE_TIMEOUT_S` (60 s) it is answered
with 503.

`moe serve --background auto` heeds `service_tier: "flex"`. Such a request takes no place of the
others. While another request is there it stops: a writing one after the current pass, with its
state kept; one whose prompt is read after the current submission, and it goes on from the last
chunk. Then it runs on at full speed. Its tokens and those of the others are the same as without a
pause, unless `--copy-blocks` is on: then a pause can move a block and change single tokens. One
request at a time runs in the background, the next one waits. While it is open
one finished conversation less is held, so at least two are needed (`--hold 2`), and if memory runs
short it is the first to end, with an error. While others take longer than ten seconds, it gets a
pass of its own now and then, so that its client sees that it goes on. The default is `off`: the
field is ignored.

A client marks such a request itself, with one more field in the body:

```json
{ "service_tier": "flex" }
```

### Long prompts beside others

Reading 500,000 tokens takes about eight minutes. With `--users 2` or more nobody waits that long for somebody else: at the
end of a chunk (10,240 tokens, 6 to 12 seconds) the reading stops for a request that has at most a quarter of its tokens left
to read, or that asks for `priority`, and then goes on from there. The tokens are the same for everybody, and hardly
anything is read twice. Of two long prompts the one with much less left goes first.

- **Price:** a long prompt ends about a fifth later (computed), mostly because the others write meanwhile. It lets others
  pass for at most half as long as it was read itself, and ten seconds; `priority` is not limited, but at least one chunk is
  read between two stops.
- **Memory:** what was read stays in memory like any finished conversation. If memory runs short it goes to disk with
  `--disk-dir` and comes back; without it, it is read again. If there is no room for both, the reading does not stop.
- **Writing goes on while a prompt is read:** by default about 0.1 s of reading, then a token or two for everybody.
  `--read-pause-ms` sets how long: with 400 a long prompt beside three long conversations takes about 40 % less time, and
  they write at a third of the speed (computed).
- `--read-in-turns off` reads one prompt after the other, to the end. `prefill.read_pauses` in `/v1/moe/stats` counts the
  stops.

### Answers somebody waits for

When you write while agents work, everybody gets the same speed, and one agent with a very long conversation slows all
of them down. `moe serve --priority asked` heeds `service_tier: "priority"` (or `"fast"`, which means the same):

```json
{ "service_tier": "priority" }
```

For its first 1,000 tokens, thinking included, such an answer gets two passes for itself for each one it shares with the
others, and its prompt is read before those of others that wait. After that all write at the same pace again.
`--priority auto` does the same for conversations of at most a quarter of the longest one beside them, if that one has
100,000 tokens or more. The default is `off`. The tokens are the same in every case, except that
with `--copy-blocks` another order of passes can change single ones.

Computed, not measured, 480 tokens beside agents with 500,000 tokens each:

| | First visible word | Answer complete | Agents take |
|---|---:|---:|---:|
| short chat, one agent | 2.4 → 1.5 s | 14.6 → 9.8 s | 9 % longer |
| short chat, three agents | 5.6 → 2.4 s | 32.3 → 14.7 s | 5 % longer |
| 500,000 tokens as well, three agents | 6.3 → 3.2 s | 37.3 → 18.7 s | 2 % longer |

- **Nobody is left out for long:** after two such passes, or a quarter of a second, there is one for all. A request that
  has waited ten seconds is not passed any more.
- **Mark only what a person waits for.** If every request asks for it, all are equal again. The server does not guess from
  the messages: agents send most of theirs as `user` too.
- **There must be a free place.** Priority does not end another answer. With `--users 2` and two agents a third request waits
  until one of them is done, so give it one more user than you have agents. A long prompt being read stops for it, see
  "Long prompts beside others".
- **With the other settings:** `flex` gives way to everybody. An answer past `--long-answer-after` keeps its row in every pass.
  All others follow the rule above. `prefill.priority_passes` in `/v1/moe/stats` counts the passes.
- **With `--first-token-first on`** a waiting marked request prevents an unmarked answer from
  getting the extra first pass, even with `auto`. The time limit on reading still applies. A short chat that `auto`
  prefers only for its length can wait for that pass, or for several passes if a group starts writing together.

## Messages

- Roles: `system`, `developer` (treated as `system`), `user`, `assistant`, `tool`.
- `content`: a string, `null`, or a list of `{"type": "text", "text": …}` parts, with `--vision`
  also pictures ([Pictures](#pictures)). Other part types are rejected (400 `unsupported_content`,
  `error.param` names the part, for example `messages[3].content[1]`).
- Assistant messages may carry `tool_calls` (OpenAI shape; `arguments` is JSON text),
  `reasoning_content` or `reasoning` (earlier reasoning; it is written back into the prompt as a
  closed reasoning block, so the prompt matches what the model generated and the cache can be
  reused), and `prefix: true` on the last message.
- Tool messages need `tool_call_id`; results are matched to calls by id.
- **An assistant message with no content, no reasoning and no tool calls is accepted.** This is what
  a client holds after an answer was cut off inside its reasoning. The prompt format has no empty
  assistant turn, so the message is left out of the prompt and this is reported in
  `X-MoE-Adjusted` (for example `messages[2] left out (assistant message without content or tool
  calls)`; after eight of them only the number of the others). The neighbouring user messages are then merged by the
  prompt format.
- What the prompt format itself refuses (a tool result without a call, an assistant message at the
  end without `prefix`, …) comes back as 400 `invalid_conversation` with the reason.
- A prompt that fills the whole context is refused with 400 `context_length_exceeded`.

## Pictures

Off by default: without `--vision` a request with a picture gets 400 `unsupported_content` with a
message that names the option, and the image encoder takes no memory. With it, `moe serve` loads
the encoder from the checkpoint of the model, which takes about 4 GB more.

```json
{"role": "user", "content": [
  {"type": "text", "text": "What does this receipt add up to?"},
  {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,…"}}
]}
```

- **As a data URL only.** The server never fetches an address from a request: it could be made to
  reach into the network it stands in.
- PNG, JPEG and WebP without animation, up to 40 MiB and 50 million pixels per file. The first
  bytes decide what a file is, not the type in the URL. All pictures of a request together may take
  512 MiB after scaling, about 50 of 1024 x 768. With `--vision` the limit of the request body is
  128 MiB unless `MOE_MAX_BODY_BYTES` is set.
- In `user` and `tool` messages. `detail` is accepted and ignored: a picture is always read in full,
  scaled down only if a side is longer than 1540 pixels. `--vision-side 1024` lowers that limit for
  all pictures: less time and fewer tokens, at the price of small print.
- A picture takes one token per 28 x 28 pixels, one more per row: 1064 tokens for 1024 x 768.
- **Photos are turned upright** by the orientation mark phones write (Exif). The vendor's
  preprocessing ignores that mark and shows the model such a photo lying on its side. Files without
  the mark, or marked upright, give the same pixels as there. Nothing else is read from the
  metadata, and nothing of it is logged. In a PNG the mark counts if it stands before the pixels.
- **A picture is computed once.** The next turn finds it in the held conversation. If the place
  before it has changed, for example after a client shortened the chat, the text is read again but
  the picture is not computed again while its result is kept (512 MiB for all). `/v1/moe/stats`
  counts under `engine.pictures`.
- Pictures are compared by the SHA-256 of their pixels and size. Two users whose prompts differ
  only in the picture never share anything from the picture on.
- A conversation with a picture is never written to disk (`--disk-dir`).
- `--vision exact` keeps the result of the encoder within about 0.03 % of 32-bit arithmetic,
  `--vision fast` within about 0.3 % in less than two thirds of the time. `--vision` alone means
  `exact`.

## Answers

Without `stream`:

```json
{
  "id": "chatcmpl-…", "object": "chat.completion", "created": 1797774158, "model": "…",
  "choices": [{
    "index": 0,
    "message": {"role": "assistant", "content": "…", "reasoning_content": "…", "tool_calls": [ … ]},
    "logprobs": null,
    "finish_reason": "stop"
  }],
  "usage": {
    "prompt_tokens": 22, "completion_tokens": 12, "total_tokens": 34,
    "prompt_tokens_details": {"cached_tokens": 0},
    "completion_tokens_details": {"reasoning_tokens": 6}
  },
  "timings": {"prompt_n": 22, "cache_n": 0, "predicted_n": 12, "prompt_ms": …, "predicted_ms": …,
              "prompt_per_second": …, "predicted_per_second": …, "queue_ms": …, "ttft_ms": …}
}
```

- `reasoning_content` and `tool_calls` are only present if there is something in them. With tool
  calls and no text, `content` is `null`.
- `finish_reason`: `stop` (the model ended its turn, or a stop string matched), `length`
  (`max_tokens` or the context was reached), `tool_calls` (the model ended its turn and called at
  least one tool).
- Tool call ids are nine letters and digits. A call without arguments has `"{}"`, so that `arguments` is JSON;
  only where the answer was cut off (`length`) it can be empty or incomplete. What the model writes as arguments is passed on
  as it is, also if it is not valid JSON: check it before you run anything.
- **A call whose name no function can have** (empty, with spaces or other characters than letters, digits, `_` and `-`, or
  longer than 64) is part of `content`, name and arguments in a row, as without a tool list. As a call it would come back
  with the next turn, and the prompt format would refuse the conversation from then on. White space around a good name
  is taken off. The log names such calls under `adjusted`.
- `logprobs.content` lists every generated text token (reasoning included, control tokens not) with
  `token`, `logprob`, `bytes` and `top_logprobs`. A token that is part of a character shows as
  U+FFFD in `token`; `bytes` is exact.
- `timings` is an extension. Times measured by the engine are `null` if the server ended the
  generation itself (stop string).

With `stream: true` the answer is `text/event-stream`, each event a `data:` line with a
`chat.completion.chunk`:

1. a chunk with `delta: {"role": "assistant", "content": ""}`;
2. chunks with `delta.reasoning_content`, `delta.content` or `delta.tool_calls` (first the call with
   `index`, `id`, `type`, `function.name` and empty `arguments`, then pieces of
   `function.arguments`); text is only sent in whole characters;
3. one chunk with an empty `delta` and the `finish_reason`;
4. with `stream_options.include_usage`: one chunk with `choices: []`, `usage` and `timings` (all
   earlier chunks then carry `"usage": null`);
5. `data: [DONE]`.

If the engine fails after the stream began, an event `data: {"error": {…}}` is sent, followed by
`data: [DONE]`.

With `return_token_ids: true` every chunk of kind 1 to 3 has `choices[0].token_ids`, the ids of the
tokens generated since the previous chunk. A token that yields no text of its own (part of a
character, a control token) travels with the next chunk; the chunk with the `finish_reason` carries
what is left. All lists in order are exactly the tokens the server took from the engine, including
the token that completed a stop string. Whether the end-of-sequence token is among them depends on
the engine.

Response headers: `X-Request-Id` (the value of the request header `X-Client-Request-Id` if it is 1
to 128 characters of letters, digits and `-_.:`, else a generated id), `X-MoE-Ignored`,
`X-MoE-Adjusted`.

## The Messages API

Off by default. With `MOE_MESSAGES_API=1` the server also takes requests in the form of the Messages API, for clients
that speak nothing else. Give such a client the address of the server without `/v1`.

It is another form of the same thing: the prompt, the engine and the limits are those of the chat route, and **nothing is
stored between requests**. Everything the chat route refuses is refused here too, by name.

```sh
MOE_MESSAGES_API=1 moe serve ...
curl -s http://127.0.0.1:8080/v1/messages \
  -d '{"max_tokens":1000,"messages":[{"role":"user","content":"Hi"}]}'
```

**Requests**

| Field | |
|---|---|
| `model`, `max_tokens`, `stream`, `temperature`, `top_p`, `top_k`, `service_tier` | As on the chat route; `max_tokens` may be absent |
| `system` | Text or text blocks, with a blank line between them. A first block of one line in the form of a header (`x-name: value`) is left out: some clients name themselves there, differently in every conversation, and no two of them could share what was read of the system prompt |
| `messages` | Blocks `text`, `image` (`base64`; needs `--vision`), `tool_use`, `tool_result`, `thinking`. Tool results are put in front of the other blocks of their message. An assistant message at the end is the start of the answer. A `system` message after the first turn becomes a user message, because the prompt format has no place for it |
| `stop_sequences` | `stop` |
| `tools` | Tools the client runs itself. `strict: true` needs [structured output](#structured-output). Tools a service would run (web search and the like) are refused |
| `tool_choice` | `auto` and `none`; `any` and `tool` need [structured output](#structured-output). With `disable_parallel_tool_use` the answer ends after its first call |
| `output_config` | `effort` is `reasoning_effort`, `format` is `response_format` |
| `thinking` | `disabled` asks for as little as the model can. The amount follows `output_config.effort`; `budget_tokens` has no effect. `display: "omitted"` hides the text |
| `metadata.user_id` | `user`, a key for the cache |

Accepted without effect and named in `X-MoE-Ignored`: `cache_control` everywhere (every prompt is cached as far as it can be),
`context_management`, `speed`, `thinking.budget_tokens`, `output_config.task_budget`, other `metadata`, and `is_error` of a
tool result with content: the prompt format has no mark for it, so the text has to say what went wrong. Every other field is
refused. `thread` is refused with the code `thread_unsupported_request`; client libraries then send the whole conversation
themselves, as they have to here.

**Answers**

- Blocks `thinking`, `text` and `tool_use`. `stop_reason` is `end_turn`, `max_tokens`, `stop_sequence`, `tool_use` or
  `model_context_window_exceeded`.
- **Send reasoning blocks back as they came,** and the next prompt begins with exactly what the model wrote and is not read
  again. Their `signature` proves nothing. With `display: "omitted"` it holds the reasoning in base64, readable by
  anyone who has the answer. Reasoning of other models is left out and named in `X-MoE-Adjusted`.
- **A tool call is sent when it is whole, in one piece,** because clients give up on an answer at the first wrong character in
  its input. While a long one is written the stream has a `ping` after every five seconds of silence. If the
  input is not a JSON object the client gets `{"INVALID_JSON": "<what the model wrote>"}`; the check of the tool should
  refuse that, and the model can try again. A call the limit cut off is left out and named in the log.
- `usage.input_tokens` counts only what was read anew, `cache_read_input_tokens` the rest. In a stream the first event does
  not know the cache yet; the last one, `message_delta`, has the right numbers.
- Errors have the form `{"type": "error", "error": {"type": …, "message": …}, "request_id": …}`, in a stream as an
  `error` event. `request-id` is the same as `X-Request-Id`.
- `count_tokens` takes the same body and answers `{"input_tokens": n}` with the exact number. It needs no free slot.

With `MOE_API_KEY` the key may also come as `x-api-key`. Log lines of these requests have `"api": "messages"`.

Tool names may have up to 64 characters, not 128 as there. Not offered: documents, citations, files, batches, containers.

## Errors

```json
{"error": {"message": "…", "type": "invalid_request_error", "param": "top_p", "code": "invalid_value"}}
```

| Status | `code` | When |
|---|---|---|
| 400 | `invalid_json`, `invalid_value`, `unsupported_parameter`, `unsupported_response_format`, `unsupported_content`, `invalid_conversation`, `context_length_exceeded` | The request cannot be served as sent |
| 401 | `invalid_api_key` | A key is configured and the request has none or a wrong one |
| 404 | `model_not_found`, `unknown_route` | |
| 405 | `method_not_allowed` | |
| 408 | `request_timeout` | The body did not arrive within `MOE_READ_TIMEOUT_S` |
| 400 | `too_many_values` | More than 262,144 JSON values in the body (what stands in strings does not count): they would take far more memory than the body |
| 413 | `request_too_large` | Body above `MOE_MAX_BODY_BYTES` |
| 429 | `queue_full` | All slots busy and the queue is full; `Retry-After` is set |
| 503 | `engine_busy`, `no_model` | No slot became free within `MOE_QUEUE_TIMEOUT_S`, or too many bodies above 64 KiB arrive at once (together they may be 16 times `MOE_MAX_BODY_BYTES`; small ones never wait for that); `Retry-After` is set |
| 500 | `engine_error`, `tokenizer_error` | The engine failed |
| 504 | `engine_timeout` | The engine was silent for longer than `MOE_IDLE_TIMEOUT_S` |

## Cancelling

Closing the connection cancels the generation at once, during prompt reading as well as during
generation, with and without `stream`. The server drops the engine's event stream; the engine must
stop when that happens. The request is logged with `"end": "cancelled"`.

## Limits and the queue

At most `MOE_MAX_CONCURRENT` generations run at the same time. Further requests wait, at most
`MOE_MAX_QUEUE` of them, each for at most `MOE_QUEUE_TIMEOUT_S`. A request is parsed and checked
before it waits, so a bad request is refused immediately. `/health` shows `requests.active` and
`requests.queued`.

**With long conversations 60 seconds are too short.** One user, about ten agents at a time and a hard disk with 0.3 GB/s, replayed
with a cost model and not measured: a request waited 20 minutes for its turn on average and 95 of 100 at most 34 minutes, with
0.2 GB/s 43. `scripts/serve.sh --disk` and `container/disk.yaml` therefore set `MOE_QUEUE_TIMEOUT_S` to 3600, unless you have set it.
What that means:

- **Your client has to wait as long.** Until its turn a request gets nothing, no header and no sign of life, also with `stream`. Clients
  and proxies often have a limit of their own, of minutes: raise it too. Who hangs up leaves the queue at once, but a client
  that then asks again starts at its end.
- **`MOE_MAX_QUEUE` stays at 16.** With more agents than that and `--users` together, raise it, or the others get 429 at once.
- **Each waiting request keeps its connection open and its text in memory.**
- **An overloaded server says so later.** Whoever prefers a quick 503 sets a smaller value; it wins.

A client has `MOE_READ_TIMEOUT_S` to send the head of a request (the connection is closed
otherwise, also an idle kept-alive connection) and again as long to send the body (408
`request_timeout` otherwise).

**A client that does not read its answer** takes no slot once the engine is done with it: the rest
waits in memory, 64 MB for all such answers together, and others get their turn. Beyond that an
answer keeps its slot until it is fetched. If a client takes nothing at all for
`MOE_WRITE_TIMEOUT_S`, its connection is closed, the engine stops writing for it if it still does,
and the log has `write_timeout`. A line that is slow but steady is not cut off; one that takes less
than about 3 KB a second can be. The server sees progress only when the system has room again for
more of the answer, and that is when a good part of the up to 128 KB it holds is gone. The value is
calculated for the default of 120 s from measurements on a Mac; Linux can differ, and a longer time
lowers it. A computer that goes to sleep in the middle of an answer and wakes up within that time gets all
of it. Later it finds the connection closed and no `[DONE]`: ask again; what was read before is
reused as after any other stop.

## Stopping

`Server::serve` stops when its shutdown future completes; `moe serve` completes it on SIGINT or
SIGTERM. Then no new connections are accepted and idle ones are closed, and running answers may
finish for `MOE_SHUTDOWN_GRACE_S`. Answers still running after that are cut off (their connections
are closed, which cancels their generations). A second SIGINT or SIGTERM to `moe serve` ends running
answers at once. The log has `stopping` (with the number of open connections), `shutdown_timeout`
if answers were cut off, and `stop`.

## Configuration

All settings are environment variables with the prefix `MOE_`, read once at start. A value that
cannot be used stops the start with a message that names the variable (and never shows the value).
`MOE_*` variables the program does not know are reported by name in the start-up log
(`"event": "unknown_env"`); they do not stop the start.

"Changes output" says whether the variable can change the text a model generates for the same
request. Values in a request always win over defaults.

| Variable | Default | Changes output | Meaning |
|---|---|---|---|
| `MOE_HOST` | `127.0.0.1` | no | Address to bind to. An address outside loopback needs `MOE_API_KEY` (see "Binding outside loopback") and is reported at start (`non_loopback_bind`) |
| `MOE_PORT` | `8080` | no | Port; `0` picks a free one |
| `MOE_API_KEY` | unset | no | If set, every route except `/health` needs `Authorization: Bearer <key>`. Compared in constant time, never logged |
| `MOE_ALLOW_UNAUTHENTICATED` | `0` | no | `1` allows a bind outside loopback without `MOE_API_KEY`. Reported at start (`unauthenticated_bind`) |
| `MOE_CORS_ORIGINS` | unset | no | Web pages whose scripts may use the server from inside a browser, separated by commas (see "Web pages in a browser"). Unset: none |
| `MOE_MESSAGES_API` | `0` | no | `1` serves the Messages API too, see "The Messages API". Without it the route does not exist |
| `MOE_MAX_BODY_BYTES` | `16777216` | no | Largest request body |
| `MOE_MAX_CONCURRENT` | `1` | no | Generations running at the same time (1 to 1024). `moe serve` takes the number the engine shares its passes between if this is unset: 4, or `--users` (default 1) with a device profile. Leave it unset there: the memory is planned for `--users` |
| `MOE_MAX_QUEUE` | `16` | no | Requests that may wait for a slot |
| `MOE_QUEUE_TIMEOUT_S` | `60` | no | Longest wait for a slot, in seconds (0 to 86400). `scripts/serve.sh --disk` sets 3600 if it is unset, see "Limits and the queue" |
| `MOE_IDLE_TIMEOUT_S` | `0` | no | Longest silence of the engine between two events; `0` = no limit |
| `MOE_READ_TIMEOUT_S` | `30` | no | Longest time a client may take to send the head of a request, and again its body; `0` = no limit |
| `MOE_WRITE_TIMEOUT_S` | `120` | no | Longest time a client may take nothing of what is to be sent to it, then its connection is closed; `0` = no limit |
| `MOE_SHUTDOWN_GRACE_S` | `30` | no | After the shutdown signal, running answers may finish for this long |
| `MOE_STRUCTURED_OUTPUT` | `0` | no | `1`: see "Structured output". `0`: requests that need it are refused |
| `MOE_LOG` | `on` | no | `on` or `off`: JSON log lines on stderr |
| `MOE_DEFAULT_TEMPERATURE` | model vendor, else `1.0` | **yes** | `temperature` for requests without one |
| `MOE_DEFAULT_TOP_P` | model vendor, else `1.0` | **yes** | `top_p` for requests without one |
| `MOE_DEFAULT_TOP_K` | model vendor, else `0` | **yes** | `top_k` for requests without one |
| `MOE_DEFAULT_MIN_P` | model vendor, else `0.0` | **yes** | `min_p` for requests without one |
| `MOE_DEFAULT_MAX_TOKENS` | unset | **yes** | `max_tokens` for requests without one; unset = until the context is full |
| `MOE_DEFAULT_REASONING_EFFORT` | unset | **yes** | `reasoning_effort` for requests without one; unset = the default of the tokenizer file. A name the model does not have is mapped and reported like one in a request |

The table is also in the code (`moe_server::config::VARIABLES`); a test checks that every variable
listed there is parsed.

### Binding outside loopback

Without a key every machine that can reach the address can use the model. The server therefore
refuses to start on an address outside loopback (`MOE_HOST` other than `127.0.0.1` or `::1`,
including `0.0.0.0`) unless one of these is true:

- `MOE_API_KEY` is set, or
- `MOE_ALLOW_UNAUTHENTICATED=1` is set. The log then has a warning line
  `"event": "unauthenticated_bind"` that says so in words. It is written once, when the address is
  bound (`Server::bind`) or, for a listener bound elsewhere, when serving starts (`Server::serve`).

The refusal is an error at start (`refusing to serve on <address> without a key: …`) from both
`Server::bind` and `Server::serve`, not a silent fallback to loopback. `/health` stays open with a key as well; it shows the model, limits and
defaults, never content.

### Web pages in a browser

A browser lets the script of a page read answers of another server only if that server names the page (CORS). MoE names
none unless `MOE_CORS_ORIGINS` lists it:

```sh
MOE_CORS_ORIGINS=http://localhost:3000,https://chat.example moe serve ...
```

- An entry is an origin as browsers send it: scheme, host, and the port if it is not the usual one. No path, no `/` at the end.
  It has to match exactly. `*` and `null` are refused at the start: with them any page you open could use the model.
- **Whoever can put scripts on a listed page can use the server** from the browsers of its visitors, as far as those reach it. With
  `MOE_API_KEY` the page needs the key too; only the question a browser asks beforehand (`OPTIONS`) is answered without it.
- It is about browsers only and no protection against other programs, which need no permission of this kind.

## Log

One JSON object per line on stderr.

At start: `unknown_env` (one per unknown variable), `non_loopback_bind` and `unauthenticated_bind`
if they apply, then `start`
with version, bind address, model, context length, limits, whether a key is set, the sampling
defaults and the engine's description of itself (`engine`). At the end: `stopping`, possibly
`shutdown_timeout`, and `stop`.

Per chat request exactly one line, also when it is rejected or cancelled:

```json
{"event":"chat","id":"smoke-1","status":200,"stream":true,"model":"…","end":"length","code":null,
 "param":null,"prompt_tokens":22,"cached_tokens":0,"completion_tokens":12,"reasoning_tokens":6,
 "reasoning_effort":"high","queue_ms":0.001,"prompt_ms":0.002,"ttft_ms":6.907,"gen_ms":89.734,
 "total_ms":90.051,"tok_s":133.73,"ignored":["metadata"],"adjusted":[],"ts":1797774158.12}
```

`end` is `stop`, `length`, `tool_calls`, `cancelled`, `rejected` (4xx), `busy` (429, 503) or
`error`. `id` is the request id (see `X-Request-Id`). Other routes get a short line with method,
path, status and time (`"event": "request"`).

The log never contains message text, tool definitions, tool arguments, answers, stop strings, the
cache key or the API key. From the request it only holds the request id, the model id, and names of
request fields (`param`, `ignored`), cut to 80 characters.

## For engine authors

```rust
pub trait Engine: Send + Sync + 'static {
    /// The models this engine serves; the first one is the default.
    fn models(&self) -> Vec<ModelInfo>;            // id, context_length, capabilities
    /// Starts a generation; must return quickly. Dropping the stream cancels it.
    fn generate(&self, request: GenerateRequest) -> Result<EventStream, EngineError>;
    /// Sampling values the model vendor recommends; the default is "none".
    fn recommended_sampling(&self, model: &str) -> Option<RecommendedSampling> { None }
    /// Where that recommendation comes from, in words; shown in `/health`.
    fn recommended_sampling_origin(&self, model: &str) -> Option<String> { None }
    /// The engine's counters as a JSON object; shown under `engine` in `/v1/moe/stats`.
    fn stats(&self) -> Option<serde_json::Value> { None }
    /// A short description of the engine as a JSON object; shown under `engine` in the start-up
    /// log line and in `/health`.
    fn describe(&self) -> Option<serde_json::Value> { None }
}
```

All methods after `generate` have default implementations, so an engine that only implements
`models` and `generate` keeps working.

- `RecommendedSampling`: `temperature`, `top_p`, `top_k`, `min_p`, each optional. It comes from the
  model description of the engine and becomes the default for requests that leave the field out
  (see "Sampling defaults"). Values outside the valid range are not used.
- `TokenLogprob` holds log probabilities of the model distribution (softmax of the logits, before
  temperature and filters).

- `GenerateRequest`: `model`, `prompt: Vec<u32>`, `sampling: SamplingParams` (`temperature`,
  `top_p`, `top_k`, `min_p`, `seed: Option<u64>`, `max_tokens`, `stop`), `conversation: Option<u64>`
  (the cache key from `prompt_cache_key` or `user`), `logprobs: Option<u32>`,
  `grammar: Option<Grammar>` (what `response_format` asks for), `mask: Option<OutputMask>` (the
  tokens the output may consist of; an engine that cannot keep to it refuses the request),
  `prediction: Vec<u32>` (the tokens of `prediction`, empty without
  one; an engine may use them as drafts and must not let them change the answer).
- `ChatCodec::encode_text` encodes the plain text of `prediction`; its default answers "cannot",
  and the field is then reported as ignored.
- `ChatCodec::masks`, `output_tokens` and `token_id` make the masks; without them structured output
  is refused.
- `Capabilities`: `grammar` (the engine can draw under a mask), `logprobs`, `max_top_logprobs`.
- `EventStream::channel(capacity)` gives the engine an `EventSender` (`send`, `blocking_send`,
  `is_cancelled`, `cancelled`) and the server the stream.
- Events: `PromptProgress { processed, total, cached }` (at least once before the first token),
  `Token { id, logprob }`, and last `End(Finish)` with the reason (`Stop`, `Length`,
  `Error(text)`), `prompt_tokens`, `cached_tokens`, `completion_tokens`, `prompt_time`,
  `generation_time`.
- The engine enforces `max_tokens` and the end-of-sequence token. Stop strings are enforced by the
  server; an engine may ignore `sampling.stop`.
- `ToyEngine` plays a scripted token sequence with a delay; `ToyCodec` is a tokenizer that needs no
  file. Both are for tests.

## Engine counters

The engine of `moe serve` reports under `engine` in `/v1/moe/stats`, among others:

- `requests`, `completed`, `cancelled`, `failed`, `active`, `queued`;
- `passes`, `rows`, `mandatory_rows`, `draft_rows`, `accepted_draft_rows`, `discarded_rows`, and the
  same for reading prompts (`prefill_passes`, `prefill_rows`);
- `draft_sources`: per source (`model` is the model's own draft head, then `lookup` and
  `prediction`) the proposals, the rows computed, the accepted tokens, the acceptance, and rows and
  accepted tokens by draft depth (`rows_by_depth`, `accepted_by_depth`, index 0 is the first token
  after the mandatory row). `moe serve --draft-sources mtp` leaves out the lookup, `--draft-sources
  lookup` the draft head; a `prediction` is used with both, and the answers stay the same;
- `mtp_calls`, `mtp_steps`, `mtp_coupled` (draft tokens of the draft head are drawn with the same
  sampler and noise as the answer), `mtp_mean_confidence`;
- `held_conversations`, `held_tokens`, `held_bytes`, `max_held_bytes`, `cached_tokens`, and
  `cache`: `hits`, `keyed_hits`, `forks` (a shared prefix was copied), `rollbacks`, `evictions`,
  `byte_evictions` (dropped to stay within `max_held_bytes`);
- `prefill`: `chunk` (rows per chunk), `steps`, `submissions`, `longest_step_s`, `tokens_per_s`
  (prompt tokens per second of reading), `interleaved_write_passes` (writing passes that ran while
  a prompt was read), `aborted`, `running`, `read_together` (prompts that shared a chunk with
  others, `--join-prompts`) and `times_together`, `first_token_passes` (passes with a first token that came
  before a prompt that waited, `--first-token-first`; one that begins several answers counts once);
- `expected_openings`, with [`--expect-reasoning on`](several-users.md#the-first-visible-text): answers whose marker was
  expected (`rows`) and those that did begin with it (`accepted_rows`);
- `first_token`: time from a request's arrival to its first token (`requests`, `mean_s`, `max_s`,
  `last_s`);
- `width_probes`, only with [`--probe-widths`](several-users.md#trying-wider-passes): for each number of rows (`rows`) the
  passes that tried it (`passes`) and those of them whose time counted (`measured`);
- `draft_probes`, only with [`--probe-drafts`](several-users.md#finding-out-whether-drafts-pay): passes that computed drafts to
  learn what so many rows take;
- times (`prefill_seconds`, `pass_seconds`, `mtp_seconds`) and seeds (`seeds_chosen`, `last_seed`).
  `pass_seconds` and `mtp_seconds` are the time of the calls, with what the processor prepares and
  reads for them. **The time in which the GPU has nothing to do is in them,** so what is left between
  them is not that time;
- `write_times`: where the time of writing went, by one clock that runs from mark to mark, so nothing
  is missing or counted twice. `device_seconds`: from handing work over until the processor knows it is
  done. The other four are the time in which the GPU waits: `read_seconds` (reading the results),
  `engine_seconds` (accepting tokens, handing them out, choosing the next rows), `tables_seconds`
  (writing what the next step reads) and `submit_seconds` (handing it over). `waiting_ms_per_pass` is
  their sum for one pass with its draft, `device_ms_per_pass` the rest of it. `passes`, `drafts` and
  `submissions` count the steps; `pauses` are longer times without a call (over 50 ms), which are
  waiting for requests and in none of the sums. Prompts and the warm-up are not in here either.
  `tables_ahead` and `tables_late` count page tables with
  [`write.fast.ahead`](device-profile.md): made while the GPU computed, or in front of the step.
  `drafts_ready` and `drafts_unused` count the drafts computed behind a pass.

## Tests

```sh
cargo test -p moe-server                                   # toy tokenizer only
MOE_TINY_MODEL_DIR=/path/to/tiny-model cargo test -p moe-server   # also with the real tekken.json
```

The tests start the real HTTP server inside the test process with the toy engine and talk to it
over TCP.
