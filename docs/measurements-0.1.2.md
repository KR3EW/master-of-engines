# MoE 0.1.2: all measured tasks

These are the values of an earlier version, kept because the [comparison with other engines](comparison.md) was made
with it. Newer: [measurements of 0.2.0](measurements-0.2.0.md).

Measured over HTTP with `moe-bench` on December 23, 2026, with the `moe` and the kernel cache attached to release 0.1.2.
Tasks: [methodology](methodology.md).

| | Value |
|---|---|
| Device | Ryzen AI Max+ 395, Radeon 8060S, 128 GB, RADV (Mesa 26.3.2) |
| Power limit | about 90 W; 90 W package power while generating, 87 W while reading (medians, driver sensor) |
| GPU clock | 2,512 MHz while generating, 2,399 MHz while reading (medians) |
| Program version | 0.1.2, commit `ef761402940c` |

| Generation, tokens per second | English tasks | German tasks (additional series) |
|---|---:|---:|
| `decode-short` | 91.0 (75.9 to 96.2) | 91.8 (75.2 to 96.5) |
| `decode-long` | 75.9 (73.5 to 81.7) | 74.2 (71.4 to 77.0) |
| `agent-prose` | 67.8 (65.9 to 71.1) | 64.5 (61.5 to 67.5) |
| `agent-code` | 73.0 (70.5 to 80.1) | 70.8 (68.7 to 81.3) |
| `agent-extract` | 80.3 (73.2 to 86.9) | 75.1 (74.2 to 82.4) |
| **Mean of the medians** | **77.6** | **75.3** |

**Correction, December 26, 2026:** These rates are mostly for reasoning, not for answers. The model reasons first, and the
runs stop after 128 to 2,048 tokens: 99.7 % of the tokens written in the English tasks and 93 % in the German tasks were
reasoning. The texts of these runs were not kept. In other runs we did keep, the model reasoned about German questions
mostly in English. So the second column is for German tasks, not for German text. Free German prose has not been measured
on the device.

| Reading a prompt, tokens per second | English | German (additional series) |
|---|---:|---:|
| `prefill-2k` | 1,343 (1,321 to 1,398) | 1,317 (1,294 to 1,511) |
| `prefill-8k` | 1,454 (1,398 to 1,498) | 1,439 (1,387 to 1,724) |
| `prefill-18k` | 1,424 (1,391 to 1,491) | 1,402 (1,375 to 1,488) |

| Users at once, English | All together, from the first word of anybody to the last | All together over the whole round | Slowest user while writing | First token, 95th percentile |
|---:|---:|---:|---:|---:|
| 2 | **106.7** (103.3 to 117.7) | 90.0 (88.2 to 98.0) | 54.5 | 1.0 s |
| 4 | **119.0** (118.5 to 120.2) | 107.9 (107.5 to 108.8) | 30.5 | 2.1 s |
| 8 | **122.1** (120.4 to 123.4) | 116.0 (114.4 to 117.3) | 16.0 | 4.5 s |

Medians, with the slowest and the fastest run in brackets: 10 runs for English `decode-short`,
`decode-long`, `prefill-8k` and the rounds with several users, 6 for the rest, half of them after a second start of the
server hours later.
A round with several users: each sends a prompt of about 256 tokens at the same moment and gets 256 tokens.
The server was started with `--users 8` for every row, also for one user, and every request asked for
`reasoning_effort: high`. `moe-bench` was an earlier build than the attached one, with the same version of the task list.
Prompt lengths were not fitted to the tokenizer. Because of these differences the values cannot be set against the tables
of earlier versions.

Release 0.1.2 was tagged after the measurement. Between the two only documents and one test changed: `moe` and the
kernel cache of 0.1.2 are the measured bytes. Reading speed varies from start to start with the memory clock the
system chooses: see the [device profile](device-profile.md).
