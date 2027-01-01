# What the benchmark tool records, and what it never records

A result file is published in a public repository under CC0 and stays there. This document says exactly what goes
into such a file.

> **Status: first implementation.** The benchmark tool is the crate `moe-bench` (binary `moe-bench`). Its tests run
> against its built-in toy server on macOS and Linux. Three parts enforce the rules below: the tool's self-check
> before it writes, the file format in
> [leaderboard/schema/result-0.4.schema.json](../leaderboard/schema/result-0.4.schema.json), which has no field for
> anything on the "never" list, and the validator in `leaderboard/tools/validate.py`, which rejects any file that
> contains such data anyway.

## The short version

- The tool records what describes the **class** of your machine: which processor, how much memory, which driver. It
  records nothing that identifies **your** machine, your network or you.
- The only personal identifier in a file is your **GitHub account name**, and only because you type it in yourself.
- The tool opens **exactly one kind of network connection**: to the address of the engine you give it (`--url`), to
  measure it. It contacts nothing else and uploads nothing. You submit the file yourself, after reading it.
- The tool **reads the host name and the user name** of the machine it runs on, for one purpose: to check that
  neither appears in anything it is about to write. They are never stored, printed or sent. Details below.
- The file has **no free-form fields** except one short optional note with a restricted character set.

## What is recorded

| Group | Fields | Where it comes from |
|---|---|---|
| Engine | name, version, source commit, SHA-256 of the executable, build features; optionally the kernel generation or compute path the engine reports | your manifest file (`moe-bench hash` computes the hash) |
| Model | name, public repository and revision, file names **without directory**, file sizes, SHA-256 of each file | your manifest file (`moe-bench hash` prints name, size and hash without the directory) |
| Processor | vendor, model name, number of cores and threads | the operating system |
| Memory | total size rounded to GiB; type, speed and channel count, either detected or stated by you | the operating system or your input |
| Graphics | vendor, model name, memory size, whether memory is shared | the driver |
| Device | form factor (mini PC, laptop, ...), product or board **model name** | system information; the board name can be switched off |
| Power | mains or battery, power profile | the operating system |
| Software | operating system name and version, kernel release, driver names and versions, CPU governor | the operating system |
| Device profile (optional) | measured read bandwidth of the memory, the name of the program that measured it, power limit in watts, driver name and version | your manifest file |
| Settings | tier, approximation switches (name, kind and value), whether the whole model is computed, rounding class, backend, thread count, context size, engine switches; whether context lookup is on | your manifest file; context lookup from the health route of the engine if it says so |
| Conditions | power limit in watts or "unknown"; base CPU load as a number; temperature before and after if measured; throttling as true, false or unknown (the tool writes unknown: it does not measure it yet) | the operating system |
| Session | attempt counter, number of aborted runs | the tool |
| Measurements | per scenario and language of the task texts (`en`, `de`): every raw run, median, minimum, maximum, spread, the sampling preset, marks such as `token-not-visible`; token counts by origin, by phase (reasoning, answer) and by read or reused prompt, or "not reported"; drafting statistics if the engine reports them | the tool, from the answers and the counters of the engine |
| Accuracy | deviation from the published reference on the reading and the generating path, or the statement "not measured" | your manifest file (the engine's own tooling measures it) |
| Deterministic run | a hash of the output generated from a fixed public prompt; the 256 token ids too if the engine sends them, never the text | the tool |
| Time | start of the session in UTC, **truncated to the full hour** | the system clock |
| Submitter | your GitHub account name | you, as a command-line argument |
| Challenge | a commit hash of this repository | you, as a command-line argument |

## What is never recorded, stored or sent

| Never | Note |
|---|---|
| Host name, domain name | Read for the self-check only, see the next section. The kernel release is recorded without the node name. |
| User name, user id, home directory | The user name is read for the self-check only, see the next section. The user id and the home directory are not read. |
| The address of the engine (`--url`) | Used to connect, never written or printed, also not in error messages. |
| Absolute paths of the model, the binary or the working directory | File names only, without any directory. |
| IP addresses, MAC addresses, network interfaces, wireless network names, VPN or overlay-network names | The tool reads no network information about the machine at all. |
| Serial numbers and unique identifiers: board, drives, system UUID, machine id, volume ids | From the system information at most the product and board model name. |
| Environment variables | Not read. Proxy settings from the environment are ignored on purpose. |
| Kernel command line, kernel log, process list, names of other running programs | The base load is recorded as one number. |
| Time zone, system language, keyboard layout | Time is recorded in UTC only. The language in a result file is the language of the benchmark's own task texts, chosen with `--languages`, not a setting of your machine. |
| The exact time | Truncated to the hour. |
| Prompts or outputs other than the fixed public corpus | Of the deterministic run only a hash, and the token ids if the engine sends them. Generated text is kept in memory during the run and written only with `--keep-texts`, to a file of its own (below). |
| Mail address, Git identity | |
| A random device identifier | Deliberately not: it would be a new way to recognise a machine, and anyone who wants to cheat would simply delete it. |

Two machines with the same equipment produce files that differ in the measurements and in nothing else. A result
cannot be traced to a device.

### The generated text, only with `--keep-texts`

The detail report counts the words of the generated text and how many of them are common English or German words. It
never has the text itself, and neither has a result file. If you want to read what the engine wrote, `--keep-texts`
writes it to `moe-bench-texts-<label>.json` beside the report. That works only for the tasks of the suite: with
`messages` in `--extra-body` the tool stops before it sends anything. This one file does **not** go through the
self-check, because an answer about networks or files has addresses and paths of its own. Nothing is sent, and the
validator refuses the file. Read it before you give it to anybody.

### The file of scripts/measure.sh

`scripts/measure.sh` puts the reports of several calls of `moe-bench` into one file. It opens no connection but the one to the
server it starts on this machine, and sends nothing. The file has the format `moe-measure` 0.1; it is not a result for the
leaderboard. It holds:

| Field | What it is |
|---|---|
| `created_utc` | the time of the call in UTC, truncated to the hour |
| `moe`, `mesa` | versions; Mesa is `unknown` if it was not found |
| `weights` | `prepared`, or `plain` with `--plain` |
| `system_warnings`, `time_limit_min`, `max_temp_c` | how many warnings the look at the system gave (not their text), and the limits; no temperature (`null`) if it cannot be read |
| `max_temp_from` | where the limit for the temperature comes from: `option`, `gpu`, `default` or `no-sensor` |
| `machine` | what `moe-bench machine` records, see the table above; `null` if that could not be written without private data |
| `starts` | one entry per start: |
| `name`, `profile`, `options` | `defaults` or `switches`, the file name of the device profile, and the options of the server without paths and port |
| `result`, `reason`, `exit_status` | how it ended, in fixed words, for example `complete`, `too-hot`, `no-temperature` or `did-not-start` |
| `ready_s`, `gpu_temp_c` | seconds until the first answer; temperature of the GPU before and at most, in whole degrees |
| `tasks` | for each task its name, whether all its runs counted, and the detail report of `moe-bench` |

The log of the server is never in it. If a start fails, the log stays in a directory beside the file, and its last lines are shown on
the screen: **they can have paths in them, so look before you copy them.** The script passes none of your `MOE_` variables to the server.

## What the tool reads but never keeps: host name and user name

An earlier version of this document said the host name is never read. That is not what the tool does, and this
section describes what it does.

Before the tool writes or prints a description of the machine or a result, it checks every string in it. Patterns
catch addresses and paths, but they cannot know what your machine is called or what your account on it is called. A
host name can end up in a kernel release string of a self-built kernel, a user name in a board or driver label. To
catch that, the tool needs the two names to compare against:

- **Host name:** read from `/proc/sys/kernel/hostname` on Linux, otherwise from the command `hostname`. The full name
  and the part before the first dot are used.
- **User name:** read from the command `id -un`.

What happens to them:

- They exist only in the memory of the running tool, in lower case, as a list to compare strings with. Names shorter
  than three characters are dropped, because they would match by accident.
- They are **never written** to a file, **never printed**, not even in an error message, and **never sent**
  anywhere. If a string matches, the tool stops and names the *field* that matched and the rule ("host name or user
  name of this machine"), never the value.
- The GitHub account name you pass is exempt from this comparison, because it may well be the same as your local user
  name, and it is the one identifier you chose to publish.
- A test of the tool runs its commands, collects everything they print and every file they write, and fails if the
  host name or the user name of the test machine appears anywhere.

If you do not want the tool to run `hostname` and `id` at all, do not run it; there is no switch for skipping the
self-check, because a check that can be skipped protects nobody.

## Safeguards

1. **You see the file before anyone else does.** The tool writes its files into the directory you name and prints
   only their names. `moe-bench run --dry-run` sends nothing and writes nothing: it shows the plan and every captured
   value with its source. `moe-bench machine` shows what is captured about the machine.
2. **Self-check before writing.** Before the file is written, every string in it is tested against the same patterns
   the repository's validator uses: private address ranges (10/8, 172.16/12, 192.168/16, 100.64/10, link-local), local
   IPv6 addresses, MAC addresses, home-directory and system paths, host names from local networks, mail addresses,
   URLs, and against the host name and user name of the machine (see above). On a match the tool stops and names the
   field.
3. **Closed format.** The schema rejects unknown fields everywhere and restricts every string to a plain character
   set. There is no place in the file where a path or an address would be a legal value. Markup and quotes are not
   legal anywhere.
4. **Custom kernels.** A kernel release string can contain a self-chosen suffix. The field allows only letters,
   digits and `. + _ -`, up to 64 characters, and the self-check stops if it contains the host name or the user name.
   Any other self-chosen suffix is recorded as it is: read the file before you submit it.
5. **Second check in the repository.** Every submitted file is validated again, with the validator from the main
   branch, before it is merged, and again on every later change to the leaderboard.
6. **The validator does not repeat values.** Its messages name the position and the rule, so a rejected file does not
   leak into a public CI log through the error message.

## What a result still reveals

Be aware of what is public by design:

- **Your GitHub account name**, linked to the hardware class you measured. If you do not want an account associated
  with owning a particular class of machine, submit from an account you are comfortable with.
- **The hour** in which the session started.
- **Your hardware and software configuration** at the level of model names and versions. For very rare hardware, the
  combination can be distinctive even though no single field is.
- **The optional note**, if you write one. Do not put anything private there.

## If something private got in anyway

Do not open a public issue. Use the private form under **Security → Report a vulnerability** on the repository. The
file will be removed, and so will its traces as far as that is possible. Be aware that anything that was public once
may have been copied; removal lowers visibility, it does not undo publication.

## Checking a file yourself

```sh
python3 leaderboard/tools/validate.py <file>
```

The validator needs Python 3.9 or newer and nothing else, makes no network connection and changes nothing.
