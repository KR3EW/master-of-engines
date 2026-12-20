# What the benchmark tool records, and what it never records

A result file is published in a public repository under CC0 and stays there. This document says exactly what goes
into such a file.

> **Status: specification.** The benchmark tool `moe bench` is planned for version 0.1.0 and does not exist yet. The
> rules below are the requirements it is built against. Two parts exist already and enforce them today: the file format
> in [leaderboard/schema/result-0.1.schema.json](../leaderboard/schema/result-0.1.schema.json), which has no field for
> anything on the "never" list, and the validator in `leaderboard/tools/validate.py`, which rejects any file that
> contains such data anyway.

## The short version

- The tool records what describes the **class** of your machine: which processor, how much memory, which driver. It
  records nothing that identifies **your** machine, your network or you.
- The only personal identifier in a file is your **GitHub account name**, and only because you type it in yourself.
- The tool **opens no network connection**. It uploads nothing. You submit the file yourself, after reading it.
- The file has **no free-form fields** except one short optional note with a restricted character set.

## What is recorded

| Group | Fields | Where it comes from |
|---|---|---|
| Engine | name, version, source commit, SHA-256 of the executable, build features | the engine binary |
| Model | name, public repository and revision, file names **without directory**, file sizes, SHA-256 of each file | the model files |
| Processor | vendor, model name, number of cores and threads | the operating system |
| Memory | total size rounded to GiB; type, speed and channel count, either detected or stated by you | the operating system or your input |
| Graphics | vendor, model name, memory size, whether memory is shared | the driver |
| Device | form factor (mini PC, laptop, ...), product or board **model name** | system information; the board name can be switched off |
| Power | mains or battery, power profile | the operating system |
| Software | operating system name and version, kernel release, driver names and versions, CPU governor | the operating system |
| Settings | tier, backend, thread count, context size, engine switches from a fixed allow-list | the benchmark invocation |
| Conditions | base CPU load as a number, temperature before and after, whether throttling occurred | sensors |
| Session | attempt counter, number of aborted runs | the tool |
| Measurements | every raw run, median, minimum, maximum, spread | the tool |
| Accuracy | deviation from the published reference | the tool |
| Deterministic run | 256 token ids generated from a fixed public prompt, and their hash | the tool |
| Time | start of the session in UTC, **truncated to the full hour** | the system clock |
| Submitter | your GitHub account name | you, as a command-line argument |
| Challenge | a commit hash of this repository | you, as a command-line argument |

## What is never read, recorded or stored

| Never | Note |
|---|---|
| Host name, domain name | The tool asks the system for the kernel release only, never for the node name. |
| User name, user id, home directory | |
| Absolute paths of the model, the binary or the working directory | File names only, without any directory. |
| IP addresses, MAC addresses, network interfaces, wireless network names, VPN or overlay-network names | The tool reads no network information at all. |
| Serial numbers and unique identifiers: board, drives, system UUID, machine id, volume ids | From the system information at most the product and board model name. |
| Environment variables | Engine switches come from a fixed allow-list. |
| Kernel command line, kernel log, process list, names of other running programs | The base load is recorded as one number. |
| Time zone, language, keyboard layout | Time is recorded in UTC only. |
| The exact time | Truncated to the hour. |
| Prompts or outputs other than the fixed public corpus | Only the token ids of the deterministic run. |
| Mail address, Git identity | |
| A random device identifier | Deliberately not: it would be a new way to recognise a machine, and anyone who wants to cheat would simply delete it. |

Two machines with the same equipment produce files that differ in the measurements and in nothing else. A result
cannot be traced to a device.

## Safeguards

1. **You see the file before anyone else does.** The tool writes one JSON file into the current directory and prints
   what it contains. A dry-run mode writes nothing.
2. **Self-check before writing.** Before the file is written, every string in it is tested against the same patterns
   the repository's validator uses: private address ranges (10/8, 172.16/12, 192.168/16, 100.64/10, link-local), local
   IPv6 addresses, MAC addresses, home-directory and system paths, host names from local networks, mail addresses,
   URLs. On a match the tool stops and names the field.
3. **Closed format.** The schema rejects unknown fields everywhere and restricts every string to a plain character
   set. There is no place in the file where a path or an address would be a legal value. Markup and quotes are not
   legal anywhere.
4. **Custom kernels.** A kernel release string can contain a self-chosen suffix. The field allows only letters,
   digits and `. + _ -`, up to 64 characters. If the kernel is not a distribution kernel, the tool asks before
   recording it.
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
