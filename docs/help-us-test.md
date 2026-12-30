# Help us test

**We have no machine to measure on at the moment.** Our test machine switched off under load during one of our measurements and does
not turn on any more. Since then we have built switches that should make MoE faster, and nobody knows whether they do. If you
have the right machine, an hour of it would tell us more than we can compute.

The version to test is **0.3.1**. It has never run on a real device. [What was checked without one, and what is open](verification-0.3.1.md).

## Read this first

> - **It is full load for the GPU and the memory, for up to 45 minutes.** We do not know why our machine failed, and we cannot rule out
>   that the load had a part in it.
> - **Do not do it on a machine you cannot do without.** Save your work, close everything else, and make sure the cooling is good.
> - **MoE does not watch the temperature.** That is left to the firmware. Keep an eye on it, for example with `sensors`, and stop with
>   Ctrl-C whenever you do not like what you see.
> - The new parts have run on a software driver or on processors only, never on this GPU. A piece of work that takes longer than 0.3
>   seconds stops the engine, but a hanging GPU can still take the desktop with it.
> - You do this at your own risk; the [license](../LICENSE) excludes any warranty.

## The right machine

AMD Ryzen AI Max+ with Radeon 8060S and 128 GB, Linux, and RADV of Mesa 26.3.2. `scripts/install.sh --dry-run` tells you whether yours fits;
[the container](install.md#2c-in-a-container) brings the right Mesa. Please not with Linux 7.3 to 7.3.10 or a release candidate of 7.4.

## What to do

Every step alone is already useful. Stop wherever you like.

1. **[Install](install.md) and start it** with `scripts/serve.sh`, which turns nearly all switches on. Run
   `scripts/serve.sh --prepare` once before; without it the first start uses other weights (`--accuracy plain`). Does it start, and
   does it answer? If not, the message it ends with is what we need, and whether `scripts/serve.sh --switches-off` does.
2. **Ask it something** and look at `timings` in the answer.
3. **Measure this start,** with the server running and nobody else using it. If you have the time, do the same after a start with
   `scripts/serve.sh --switches-off`, and say which numbers belong to which:

   ```sh
   ~/.local/share/moe/current/moe-bench run --url http://127.0.0.1:8080 --model mistral5-nano \
     --scenarios decode-short,decode-long,agent-code,prefill-8k --languages en
   ```

4. **Stop the server and let MoE try its switches:**

   ```sh
   MODEL=~/models/mistral5-nano
   CACHE=~/.local/share/moe/current/moe-kernel-cache-radeon-8060s/kernel-cache
   moe tune --model "$MODEL" --kernel-cache "$CACHE" --quick      # up to 15 minutes
   moe tune --model "$MODEL" --kernel-cache "$CACHE"              # up to 45, goes on with what is left
   ```

   It loads the model once, tries each switch against the same work without it, and checks that the answers keep the same
   words. Ctrl-C ends it at any time; what was measured stays. [How it decides](tuning.md#what-it-does).

If you have more time:

- `moe tune` with `--users 8 --quick` measures the switch we expect most of.
- **What is new in 0.3.1 is not in `moe tune`.** For `prefill.compact_experts` and `prefill.direct_kv` the first question is whether the
  output stays the same, then the time: [how to try them](device-profile.md#trying-compact_experts-and-direct_kv). For `--probe-widths` we need
  a server with several people writing, with and without it, and `width_probes` from
  [`/v1/moe/stats`](server.md#engine-counters).

## How to send it

`moe tune` prints a text at the end that is made for this: device, driver, version, power, clock and the gain of each switch. It holds
no names, paths or addresses. **Nothing is sent by the program.** Paste it into the form
**[Test report](https://github.com/KR3EW/master-of-engines/issues/new?template=test-report.yml)**. A report that says "it did not start",
"it became slower" or "I stopped it because it got too hot" helps as much as a good one.

If you measured with `moe-bench` and filled in a manifest, you can also put the result on the
[leaderboard](../leaderboard/README.md#submitting-a-result).

## What happens with it

We publish what comes in, good or bad. Switches that help on several machines and keep every word can become the default, and the
[forecast](expected-speed.md) is replaced by measured values.
