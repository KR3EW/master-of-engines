# Expected speed of 0.2.6

> **Calculated, not measured.** Nothing new in 0.2.2 or later has run on a device, and the table below was not measured. It is a forecast.
> Measured values are in the [comparison](comparison.md) (0.1.2) and in [measurements of 0.2.0](measurements-0.2.0.md).

**We do not expect 0.2.6 to be faster than 0.2.5.** Its new default, [`--accuracy fast`](device-profile.md#accuracy), is closer to the
original model and costs about 1 % when one user writes.

One AMD Radeon 8060S with 128 GB. In brackets: the range we think possible.

| Tokens per second | Out of the box | Best switches, same tokens | Plus switches that can change single tokens |
|---|---:|---:|---:|
| Writing a long answer, one user (mostly reasoning) | 81 | 81 to 82 | no value |
| Writing free English prose, one user | 65 to 68 | 65 to 69 | no value |
| Writing free German prose, one user | 59 to 64 | 59 to 65 | no value |
| Editing a file, one user | 140 | 147 (142 to 150) | **191 (186 to 196)** |
| Reading 8k tokens, one user | 1,710 | 1,750 to 1,800 | 1,970 (1,760 to 2,260) |
| 2 users, together | no value | 113 (106 to 115) | no value |
| 4 users, together | 120 | 143 (134 to 144) | 146 (142 to 154) |
| 8 users, together | 126 | **169 (149 to 175)** | 178 (163 to 190) |
| Writing in a conversation of 250,000 tokens | 58 | 63 | not calculated |
| Writing in a conversation of 533,000 tokens | 47 | 50 to 54 | not calculated |

- **How we got there:** the values of 0.2.5, minus what `--accuracy fast` costs. Those came from times measured on the device with
  0.1.x and 0.2.0, and from counting what the new parts save. The tasks are those of the [comparison](comparison.md). Unless a row
  says otherwise, English text.
- **What `--accuracy fast` costs:** 0.8 to 1.1 % for one user and 0.4 % for eight, calculated from the sizes of the matrices and from
  kernel times. For two and four users we did not calculate it and took the range from 0.4 to 1.1 %. Reading prompts costs
  nothing more: there the same kernels work on copies of the same size.
- **Before the weights are packed** a server answers with `--accuracy plain`; then the values of 0.2.5 hold, about 1 % higher.
  [`moe prepare`](install.md) packs them before the first start. `--accuracy near` is 5 to 6 % slower than `plain` for one user and 3 to
  4 % for eight, also calculated.
- **One new switch is in the second column:** `write.fast.ahead` = `tables`, off by default. It saves 0.10 to
  0.25 ms per step for one user, about as much as `fast` costs, and nothing for several users or beyond 65,536 tokens.
- **Three more are not in the table, because they stay off:** `write.fast.ahead` = `draft` would save another 0 to 0.09 ms per step of
  writing, `prefill.experts_beside` could change the reading of prompts by -0.6 to +2.8 %, and `write.fast.expert_start` = `all`
  a step of writing by about nothing (0.4 ms shorter to 0.5 ms longer).
- **"Out of the box" is `moe serve` with the device profile, about the speed of 0.2.0.** The gains need switches that are off by
  default. `scripts/serve.sh` and the container turn nearly all of them on, `write.fast.ahead` = `tables` and those of the last
  column too, without having measured anything. `moe tune` measures them on your machine and keeps only what helps; those of the
  last column need `--allow-rounding`, the last two rows `--long`.
- **Two and more users** are counted from the first word of the first user, when others may still be waiting for theirs. Counted like
  that, 0.1.2 reached 106.7 with two users (measured). In German two users get about 100.
- **Four and eight users gain mostly because all of them begin to write sooner,** not because each one writes faster.
- **It can turn out lower.** Before, some parts that looked good in a calculation brought nothing on the device. We
  will replace this table with measured values, whatever they are.

If you have such a machine, [you can measure it](help-us-test.md).
