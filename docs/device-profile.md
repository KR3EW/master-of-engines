# Radeon 8060S profile

The optional `radeon-8060s` profile selects both prompt processing and generation
for Mistral 5 Nano on RADV (Mesa 26.3.2). Use the matching, trusted kernel cache
from the binary package, not an empty directory. From a writable directory:

```sh
moe serve --model "$MODEL" --device-profile radeon-8060s --plan-only
moe serve --model "$MODEL" --device-profile radeon-8060s --kernel-cache "$CACHE" --port 8080
moe batch --model "$MODEL" --device-profile radeon-8060s --kernel-cache "$CACHE" --runs runs.json --out results.jsonl
```

A minimal `runs.json` is `{"runs":[{"name":"example","prompt":"Count to five."}]}`.
Use `--draft off` on the server or `"draft":"off"` in a run to disable proposals.
The preset uses a one-row draft chain at depth one, a shortlist, joined GDP input
and quad GDP state. All proposed tokens are verified. No environment settings are required. Instead
of the preset name, `--device-profile` accepts a copy of the
[profile JSON](../crates/moe-cli/src/radeon-8060s.json). Only use settings with a
matching cache. The preset does not silently fall back to another device.

## Computation

`fast-v0` weights are shared by both paths. Prompt products use the `device-f16`
class: FP16 operands on cooperative matrices with FP32 accumulators. The error
check is a per-product bound, not a promise of bit equality to scalar FP32.
Paired experts also have a different reduction order from the list path. They
read the generation layout directly, changing the word addresses rather than
repacking expert weights. Dense panels stay resident. The indexer uses the p64
union. For fewer than 4096 new prompt tokens the chunk limit is 4096; otherwise
it is 8192. `--prefill-chunk 4096` caps both cases. Prefix hits count only the
remaining input. These limits do not pad the last chunk.

## Admission and memory

The default context is 24576. Other supported lengths: 8192 (4096 chunks only),
16384, 20480, 32768, 49152 and 65536. The plan includes the draft head, context,
workspace and resident panels. At 24576 it requires about 69.6 GB plus 4 GB of
free device headroom. The live heap budget is checked before weight upload.
The profile runs one active request at a time.

Startup checks and pins every listed module before submitting any work. No
runtime compiler is used. Two isolated passes and a half-budget pass exercise
short and long prefixes before the server listens. The 300 ms submission limit
also applies during loading. Use `--submission-trace FILE` to record each submission in a new file.
Without it the guard, fences, limits and admission counters still run. `SIGTERM` drains and
stops the server. Keep the memory plan and trace if admission fails.
