# User guide

How to work with MoE once it is [installed](install.md). Every option and field in detail is in the
[server reference](server.md).

This guide is for MoE 0.3.2. **That version has not run on a real device,** so nothing here about its speed is measured:
[what we expect](expected-speed.md), [what we measured with older versions](comparison.md),
[what was checked without a device](verification-0.3.2.md).

The examples call `moe` directly. `MODEL` is the directory of the model, `CACHE` the kernel cache, here as `scripts/install.sh`
puts it:

```sh
MODEL=~/models/mistral5-nano
CACHE=~/.local/share/moe/current/moe-kernel-cache-radeon-8060s/kernel-cache
```

**Shorter:** `scripts/serve.sh "$MODEL"` fills in profile and cache and turns on nearly all
[switches for speed](tuning.md). Every option below can be put behind it, for example `scripts/serve.sh "$MODEL" --users 4`. Without
`--users` one answer is written at a time and further requests wait. **The switches have never run on a device,** and some of them
round differently, so single words of an answer can change. `scripts/serve.sh --switches-off "$MODEL"` starts the server of the
examples here. [What each switch does](device-profile.md), [how to find those that help you](tuning.md).

## Start

```sh
moe serve --model "$MODEL" --device-profile radeon-8060s --kernel-cache "$CACHE"
```

This is a server for one person, with conversations of up to 24,576 tokens, on `http://127.0.0.1:8080`. It is ready when the log
has `"event":"start"`. Options you may want from the beginning:

| Option | What it does |
|---|---|
| `--max-context 65536` | longer conversations: 8192, 16384, 20480, 24576, 32768, 49152 or 65536. For more see [long conversations](#long-conversations) |
| `--users 4` | up to 2, 4 or 8 people [at the same time](#several-users) |
| `--hold 1` | keeps only one finished conversation and takes 71 instead of up to 85 GB |
| `--port 9000` | another port |
| `--plan-only` | prints how much memory a start with these options takes, and ends |

## Your first question

```sh
curl -sN http://127.0.0.1:8080/v1/chat/completions \
  -d '{"messages":[{"role":"user","content":"Why is the sky blue?"}],"stream":true}'
```

Without `"stream":true` the answer comes in one piece. The model thinks before it answers; that part is
`reasoning_content`, the answer is `content`. Fields you will use:

| Field | |
|---|---|
| `reasoning_effort` | `low`, `high` (default) or `max`. with `low` the model thinks less, so the answer usually begins sooner |
| `max_tokens` | the longest answer, thinking included. If it is small, you may get only thoughts |
| `temperature` | 0 always takes the most likely word. Without it the values the vendor recommends are used |
| `seed` | the same seed repeats the random numbers used for sampling. With [`--copy-blocks`](device-profile.md), a change in load can still change the answer |

## Connect your programs

MoE speaks the interface of OpenAI. Any program that lets you enter an address of your own can use it:

| Setting | Value |
|---|---|
| Base URL | `http://127.0.0.1:8080/v1` |
| API key | anything, or the key you set with `MOE_API_KEY` |
| Model | the name of the model directory, here `mistral5-nano`. `curl -s http://127.0.0.1:8080/v1/models` shows it |

With Python:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
answer = client.chat.completions.create(
    model="mistral5-nano",
    messages=[{"role": "user", "content": "Why is the sky blue?"}],
)
print(answer.choices[0].message.content)
```

**Chat interfaces** such as Open WebUI, and coding assistants: in their settings, add a connection of the kind "OpenAI compatible" with these
values. We have not tried every program. Three things help:

- **Add it as an address of its own,** not as the service of the model's vendor. Some programs leave the thinking out for
  vendors that do not take it back, and then long answers are read again.
- **If a program gets an error 400,** the message names the field MoE does not support, for example a
  `frequency_penalty` other than 0. Switch that off in the program.
- **Web pages that ask from inside the browser** need your permission: name the address of the page as the browser shows it, for
  example `MOE_CORS_ORIGINS=http://localhost:3000`. Off by default. Programs with a server of their own do not need it.

### From another computer, or from a container

MoE listens only on its own machine unless you say otherwise. To open it to the network, set a key:

```sh
MOE_HOST=0.0.0.0 MOE_API_KEY='a long random text' moe serve --model "$MODEL" --device-profile radeon-8060s --kernel-cache "$CACHE"
```

Without a key it refuses to start this way. `scripts/serve.sh` always stays on the own machine. The connection is not
encrypted, so keep it inside your network or put a proxy with TLS in front. The base URL is then
`http://<address of the machine>:8080/v1`. A chat interface in a Docker container needs this too, also on the same machine:
`127.0.0.1` inside the container is the container itself.

## Several users

```sh
moe serve --model "$MODEL" --device-profile radeon-8060s --kernel-cache "$CACHE" --users 4 --max-context 32768
```

`--users` is the largest number of answers written at the same time. Further requests wait in a queue. Each conversation may be
`--max-context` tokens long. With `--copy-blocks`, a change in load can move block boundaries and change individual words,
even with the same seed.

| Option | When |
|---|---|
| `--join-prompts 8` | several people ask at the same moment. Prompts are read together; the first one waits a little longer, the last one much shorter |
| `--first-token-first on` | off by default, not measured on a device. Several people ask at the same moment and the first answer should begin sooner: its first token does not wait while the next prompt is read. With reasoning on that token is not visible yet, and with `--join-prompts 8` there is often no difference. [What to expect](several-users.md#who-waits-for-whom) |
| `--expect-reasoning on` | off by default, not measured on a device. The first visible text should come sooner with reasoning on: the marker before it is checked in the same pass. The largest effect is with two to four people who ask at the same moment, alone it is one pass. Not with `--draft off`. [What to expect](several-users.md#the-first-visible-text) |
| `--pass-rule cost --probe-widths` | the server's initial estimates keep some users waiting while others write. The server occasionally tries a pass with all writers (up to eight), one row each, to learn what it costs. New in 0.3.1, off by default, not measured on a device. [How it decides](several-users.md#trying-wider-passes) |
| `--priority asked` | you write while agents work. Requests with `"service_tier":"priority"` begin sooner |
| `--background auto` | requests with `"service_tier":"flex"` run only while nobody else needs the machine |

How much memory each combination takes, and what has been measured: [several users](several-users.md).

## Long conversations

Finished conversations stay in memory, so a follow-up question reads only what is new. Memory holds only a few long ones;
any other is read again when you go back to it, which can take minutes. For long conversations, put `--disk` in front:

```sh
scripts/serve.sh --disk ~/models/mistral5-nano
```

Conversations can then have up to 262,144 tokens, and those that do not fit into memory go to
`~/.local/share/moe-conversations` and come back from there.

- **The text of your conversations is then on the disk.** It is encrypted, only you can open the directory, and the key is only in
  memory: after a stop nobody can read the files, and the next start with `--disk` removes them. Without `--disk` nothing of
  a conversation is written.
- **It does not grow without end:** at most 100 GB, and at most half of what is free when you start. What was used longest
  ago makes room. At most 200 GB are written per day, to spare an SSD.
- **Another disk:** add `--disk-dir /path/of/your/own`. A hard disk is enough.
- **A request waits up to an hour for its turn** and not one minute, because those before it can take long. Your client has to wait
  as long: until then it gets nothing. `MOE_QUEUE_TIMEOUT_S=600 scripts/serve.sh --disk …` sets another time, also for the service that
  `--disk --unit` writes. [More](server.md#limits-and-the-queue).
- **To go on after a restart,** add `--disk-keep restarts`. The key then lies beside the files: whoever can read your files, or a
  backup of them, can read the conversations. After an update they are read again once. **Up to 0.3.1, remove everything (next
  point) before you exchange the files of the model:** the server does not notice, and the answers would be wrong.
- **To remove everything:** stop the server, then `scripts/serve.sh --clear-disk`, with the directory behind it if you named one.
- In a container: [a disk for conversations](../container/README.md#a-disk-for-conversations).

`serve.sh` does not turn this on by itself, because it writes what you said to disk. By hand:

```sh
moe serve --model "$MODEL" --device-profile radeon-8060s --kernel-cache "$CACHE" \
  --grow-context --max-context 262144 --disk-dir ~/moe-conversations
```

- `--grow-context` gives a conversation memory as it gets longer. `--max-context` is then also
  131072, 262144, 524288 or 1048576.
- `--disk-dir` moves conversations that no longer fit to disk, encrypted, and brings them back. Without it they are read
  again, which takes minutes for a long one.
- `--disk-bytes` and `--disk-bytes-per-day` are the limits, 100 GB and 200 GB unless you set them. `moe` itself does not look at
  how much is free unless you add `--disk-keep-free 20G`.
- 16 GB of memory stay free for everything else (`--keep-free`).

**These options are new and have never run on a device.** Try them with conversations you can do without. Example for agents,
all limits and what to watch: [long conversations](server.md#long-conversations).

## Choose the accuracy

To be fast, MoE stores most matrices with fewer bits than the original. You choose how many:

| Option | Distance from our exact mode | Price |
|---|---|---|
| none, or `--accuracy fast` | mean KL divergence 0.007 while writing | about 1 % slower than `plain`, a file of 2.8 GB |
| `--accuracy near` | 0.004 | about 5 to 6 % slower than `plain`, 0.4 GB more memory, a file of 3.1 GB |
| `--accuracy close` | 0.002 | about 12 % slower than `plain`, 1 GB more memory, a file of 3.7 GB |
| `--accuracy plain` | 0.015, the answers of 0.2.0 to 0.2.5 | no file |
| `--prompt-weights original` | also reads prompts closer to the original | none at run time; not with `--grow-context` |

Smaller is closer, 0 is the same. The exact mode (`--tier exact`) computes with the original weights on the vendor's FP8 grid and is
itself a little away from the published values. Against a reference made from those, on other texts, `fast` has
[0.0086 instead of 0.0067](accuracy.md#computed-the-texts-and-the-reference-of-strixjrebnl), and several other engines are closer. The
distance was computed on a processor and the price from the sizes; neither is measured on a device yet. The file is made once: by `moe prepare --model "$MODEL"` before a start (with `--accuracy near` or `close` for those), or by the
server while nobody asks for anything. Until it is there, a start uses `plain` and says so; it is used **from the next start on**, and
a running server never changes its weights. With `--disk-keep restarts`, conversations saved with other weights are read again
from their text, once.
More: [accuracy](accuracy.md#computed-fast-near-and-close).

## Make it faster: `moe tune`

MoE has switches that should make it faster on this chip and are off, because no device has tried them. `moe tune` measures
them on yours and remembers those that help:

```sh
moe tune  --model "$MODEL" --kernel-cache "$CACHE" --quick        # up to 15 minutes; without --quick up to 45
moe serve --model "$MODEL" --kernel-cache "$CACHE" --device-profile radeon-8060s --tuned
```

Stop the server first. **It puts the GPU and the memory under full load, and MoE does not watch the temperature.** Ctrl-C ends it at
any time, and the same command goes on from there. The answers stay the same unless you add `--allow-rounding`.
[All about tuning](tuning.md). Your result would [help us a lot](help-us-test.md).

If your client shows the model files with line numbers and lets it write whole files again, `--copy-numbered` (off by
default, not measured on a device) can copy the lines without their numbers. It gains most together with `--copy-blocks`, which
`scripts/serve.sh` adds; single words can then differ. Versions up to 0.3.2 refuse the two together, and with those the script
leaves out the `--copy-blocks` it would add.
[How it works](device-profile.md).

## Stop

Ctrl-C, or `SIGTERM` from a service manager. The server takes no new requests and lets running answers finish for up to 30
seconds (`MOE_SHUTDOWN_GRACE_S`). A second Ctrl-C ends it at once.

## See what it does

```sh
curl -s http://127.0.0.1:8080/health       | python3 -m json.tool     # settings, limits, who is waiting
curl -s http://127.0.0.1:8080/v1/moe/stats | python3 -m json.tool     # counters
```

| In the statistics | |
|---|---|
| `active`, `queued` | requests being served and waiting |
| `engine.first_token` | how long requests waited for their first token |
| `engine.prefill.tokens_per_s` | how fast prompts are read |
| `cached_tokens_total` | prompt tokens that did not have to be read again |
| `engine.held_conversations` | finished conversations in memory |

Every answer also has `timings`: `prompt_per_second` for reading and `predicted_per_second` for writing. The log has one line per
request with times and counts, and never any text of yours.

## Frequent questions

**Does MoE send anything anywhere?** No. The server opens no connection of its own, and there is no telemetry. `moe tune` and
`moe-bench` print their results; you decide what happens with them.

**Does it run on another GPU, on Windows or on a Mac?** Not in a useful way. The device profile accepts only the Radeon 8060S on
Linux. Without a profile there is an exact but very slow way on the processor, meant for development.

**Which models work?** Mistral 5 Nano, from the files of the vendor. No GGUF. [Others are planned](../ROADMAP.md#more-models).

**Why does it take so long before I see something?** The model thinks first. Try `"reasoning_effort":"low"`. The first question after a
start also has to read the system prompt of your program; `--read-first FILE` does that before the server opens.

**Why is a follow-up question slow?** Something near the beginning of the conversation has changed, often a date or time in the
system prompt. Then everything behind it is read again. `cached_tokens` in the answer says how much was reused.

**Can it read pictures?** The engine can (`--vision`), the device profile cannot yet, so in practice no.

**Can it force JSON?** Yes, if you start the server with `MOE_STRUCTURED_OUTPUT=1`: JSON by `response_format`, forced tool calls
and strict tool arguments. It is off by default because it has not run on a device yet. Without it such a request is refused, so
that you do not rely on something that is not checked. See [structured output](server.md#structured-output).

**I get 503 or 429.** All places are busy. 503 means that a request waited longer than 60 seconds (an hour with
`scripts/serve.sh --disk`), 429 that the queue is full. Start with more `--users`, or raise `MOE_QUEUE_TIMEOUT_S` or `MOE_MAX_QUEUE`.

**My answer ended when the laptop went to sleep.** If a client takes nothing for two minutes, its connection is closed
(`MOE_WRITE_TIMEOUT_S`). Ask again; what was read before is reused.

**How do I run it in the background?** `scripts/serve.sh --unit` writes a service for systemd:

```sh
mkdir -p ~/.config/systemd/user
scripts/serve.sh --unit "$MODEL" > ~/.config/systemd/user/moe.service
systemctl --user daemon-reload
systemctl --user start moe               # the log: journalctl --user -u moe -f
```
