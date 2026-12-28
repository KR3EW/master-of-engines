# MoE 0.2.0: old and new defaults

The last version with measured speed. 0.2.2 and later are not measured. The device: Ryzen AI Max+ 395, Radeon 8060S, 128 GB,
about 90 W, RADV (Mesa 26.3.2).

One program with the defaults of 0.1.2 and with those of 0.2.0, on December 23, 2026, one user, one start after the
other in the order old, new, new, old. The two values of a cell are the two starts.

| One user, tokens per second | Old defaults | New defaults | Change |
|---|---:|---:|---:|
| Writing prose (2 tasks) | 79.2 and 79.3 | 84.7 and 85.6 | +7 to 8 % |
| Changing given text (8 tasks) | 113.7 and 113.6 | 130.3 and 124.6 | +10 to 14 % |
| Reading prompts of 8k and 18k tokens (4 prompts) | 1,390 and 1,474 | 1,683 and 1,671 | +13 to 21 % |

All 24 answers of every start had the same tokens. English and German tasks, greedy, about 90 W.
These are texts of their own, so the values cannot be set against the [comparison](comparison.md).

- **The program attached to 0.2.0 has not run on the device yet.** The measured one is the build before the last
  changes; the [changelog](../CHANGELOG.md) lists them. We have no machine for tests at the moment.
- **The new defaults are not measured with several users.**

**In absolute terms:** prompts of 8k and 18k tokens are read at about 1,680 tokens per second with one user.

What these gains would mean in the comparison with other engines, and why we do not mix the two tables:
[comparison](comparison.md#what-we-know-about-moe-020). Every task of 0.1.2 with its spread:
[measurements of 0.1.2](measurements-0.1.2.md).
