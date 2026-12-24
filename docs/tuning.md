# Finding the switches that help on your machine

`moe` has switches for the Radeon 8060S that should make it faster and are off. **None of them has ever run
on a device.** Their results were compared bit by bit on a software driver or on a processor, their gains are only
counted or computed. Whether they help, nobody knows. `moe tune` finds out on your machine and writes down the ones that do.

```sh
moe tune  --model "$MODEL" --kernel-cache "$CACHE"           # up to 45 minutes
moe serve --model "$MODEL" --kernel-cache "$CACHE" --device-profile radeon-8060s --tuned
```

Stop other `moe` processes first: the model fits into the memory once. Leave the machine alone meanwhile, because
everything else that runs makes the measurement less certain.

| Option | |
|---|---|
| `--quick` | the three most promising switches for prompts and the three for writing, up to 15 minutes |
| `--users 2`, `4`, `8` | what matters with several users at the same time; run it without the option first |
| `--minutes N` | another time limit |
| `--allow-rounding` | also switch on `small_experts`, which rounds differently: answers may have other tokens |
| `--fresh` | forget what earlier calls measured for this number of users |

The times are computed from the speed of 0.2.0, not measured. Near the limit nothing new begins, and the
next call goes on with what is left. If the file of `--head-screen` is missing, `moe tune` makes it first, once, and
loads the model again; that takes some minutes and is not part of the limit.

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
4. **All winners together** against none of them. If they are not good together, the weakest is left out and the rest
   is measured again. The small ones count as one.

A switch is only on if all of this holds:

- Every answer has the same tokens as without it.
- The gain reaches the threshold of the switch, and at least 1 %.
- Both measurements with it are better than both without.
- The gain is larger than the spread between equal measurements of the same run explains.
- Prompts, writing or editing did not get slower.

With `--users`, everybody writes English first and then everybody German, and both are measured and shown apart, because
drafts are accepted at other rates. A switch such as `--pass-rule cost` wins if one language reaches the threshold and the
other does not get clearly slower.

A small real gain can fail this. That is intended: without the fourth rule, a switch without any effect would win in
about one of six cases. With it, simulated switches without effect won in at most one of twenty. The same holds for the
small ones as one. If they win, each of them is on, also one that does nothing by itself: which of them it was, the
measurement does not say.

`mul_add` and `copy_blocks` are left alone, because they can change tokens.

## The file

The result is `tuned-<key>.json` in `$XDG_CACHE_HOME/moe` or `~/.cache/moe`: the switches, where each is set, and
everything that was measured. It holds for one device, driver, version of `moe` and power setting (the platform
profile and the power limit of the GPU). `moe serve` uses it only with `--tuned`, and only for a number of users that was
measured. If something does not fit, the server starts without it, and the log says why:

```json
{"event":"tuned","used":false,"reason":"another power setting: `performance, limit 120 W` then, `balanced, limit 90 W` now"}
```

What you name on the command line wins over the file. Delete the file whenever you like.

## Stopping

Ctrl-C ends it after the work on the device; a second one ends it at once. What was measured stays, and the same command goes
on from there. If the device fails or a submission takes too long, `moe tune` ends, and the switch that was being
measured is not tried again (`--fresh` does). Temperature is not looked at: that is the job of the firmware. Power
and clock are only written down.

## Sharing

At the end it prints a text with the device, the driver, the version, power, clock and the gains. It has no names, no paths and no
addresses. **Nothing is sent.** If you want to help others, post it as an
[issue](https://github.com/KR3EW/master-of-engines/issues): so far there is not one measurement of these switches.
