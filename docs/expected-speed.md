# Expected speed of 0.2.5

> **Calculated, not measured.** Nothing new in 0.2.5 has run on a device. This page is a forecast. Measured values are in the
> [comparison](comparison.md) (0.1.2) and in [measurements of 0.2.0](measurements-0.2.0.md).

One AMD Radeon 8060S with 128 GB. In brackets: the range we think possible.

| Tokens per second | Out of the box | Best switches, same tokens | Plus switches that can change single tokens |
|---|---:|---:|---:|
| Writing a long answer, one user (mostly reasoning) | 82 | 82 | no value |
| Writing free English prose, one user | 66 to 69 | 66 to 69 | no value |
| Writing free German prose, one user | 60 to 65 | 60 to 65 | no value |
| Editing a file, one user | 141 | 148 (144 to 151) | **193 (188 to 198)** |
| Reading 8k tokens, one user | 1,710 | 1,750 to 1,800 | 1,970 (1,760 to 2,260) |
| 2 users, together | no value | 114 (107 to 116) | no value |
| 4 users, together | 121 | 144 (136 to 145) | 147 (144 to 155) |
| 8 users, together | 127 | **170 (150 to 176)** | 179 (164 to 191) |
| Writing in a conversation of 250,000 tokens | 59 | 64 | not calculated |
| Writing in a conversation of 533,000 tokens | 47 | 51 to 55 | not calculated |

- **How we got there:** from times measured on the device with 0.1.x and 0.2.0, and from counting what the new parts
  save. The tasks are those of the [comparison](comparison.md). Unless a row says otherwise, English text.
- **These are the values of 0.2.4, with one new row.** The two switches that are new in 0.2.5 are not in it: we do not
  know what they bring.
- **New: two users.** For 0.2.4 we gave no value because our calculation did not fit what we had measured. It used
  texts that were harder to predict than those of the comparison. With texts as easy to predict as those, it gives 109
  for 0.1.2 where we measured 111, while both were writing. Like the rows below it, this row counts from the first
  word of the first user, when the second one may still be waiting for its own; counted like that, 0.1.2 reached 106.7
  (measured). In German it is about 100.
- **"Out of the box" is about the speed of 0.2.0.** The gains need switches that are off by default. `moe tune`
  measures them on your machine and keeps only what helps; those of the last column need `--allow-rounding`, the last
  two rows `--long`.
- **Four and eight users gain mostly because all of them begin to write sooner,** not because each one writes faster.
- **It can turn out lower.** Before, some parts that looked good in a calculation brought nothing on the device. We
  will replace this table with measured values, whatever they are.

If you have such a machine, [you can measure it](help-us-test.md).
