# moe-vk

Vulkan backend of the MoE engine: device and capability check, memory
arenas, pre-recorded command sequences, a kernel generator, every kernel of
the forward pass, and `VkBackend`, the whole forward pass on the device as an
implementation of the backend interface of `moe-core`.

The scalar twins of the kernels (the same operations in the same order on
the CPU) and the deterministic elementary functions live in the crate
`moe-twin`, which depends on nothing but `std`.

Only core Vulkan 1.2 is used by default. The crate runs on RADV, on software
Vulkan (lavapipe) and on MoltenVK. Kernels that use subgroup operations state
what they need, and a device that lacks it runs the standard kernels with the
same bits; the rounding class `device-f16` of the prefill path is a choice
that needs `VK_KHR_cooperative_matrix`.

## Layout

| Module | Content |
|---|---|
| `device` | device selection, capability check list, buffers, pipelines, pipeline cache, replay of recorded sequences with wall-clock timing; a device opened for a walk over a kernel cache, which compiles kernels and runs none (`CacheWalk`); the upper bound of the abort limit (`AbortBound`) |
| `arena` | layout plan for buffers below 4 GiB (a tensor may span buffers, cut between whole units), upload modes |
| `seq` | planning: stages are cut into chunks and packed into submissions below the time budget; dispatches take their counts from a control buffer |
| `kernelgen` | GLSL kernels assembled from format decoders, product skeletons and plan parameters; one key per kernel |
| `compile`, `kernels` | GLSL to SPIR-V through `glslc` at run time, cached in memory and on disk; pipelines cached by key |
| `dense`, `expert` | host side of the kernels |
| `pack`, `expert_ref` | storage layouts and scalar references (re-exported from `moe-twin`) |
| `tune` | grid search over plan parameters, persistent store keyed by device, driver, power mode and kernel form |
| `selftest`, `synth` | self test against the references, short measurements, synthetic data |
| `counters` | weight bytes read, dispatches, submissions and their durations |
| `mathfn` | deterministic `exp`, `tanh`, `sigmoid`, `softplus`, reciprocal and reciprocal square root: one sequence of operations as a GLSL block and as Rust, bit-equal on the device (re-exported from `moe-twin`) |
| `trunkgen` | kernels of the dense trunk: stream read with RMSNorm, product with an epilogue (convolution with window, activation, stream write), GDP state step |
| `trunk`, `norm`, `gdp`, `ffn` | host side of the trunk: work buffer, parameters and row table, stages per sublayer, state slots of the rows (private until committed) |
| `trunk_run`, `trunk_ref`, `trunk_selftest` | a run of trunk sublayers as one recorded program, its scalar twin, self test and measurement |
| `kvstore` | key/value and indexer-key store of an attention layer as pages: page table per conversation, pending slots per row of a pass, shared prefixes, export and import |
| `attn`, `indexer` | sparse multi-query attention sublayer: projections, indexer scores and exact choice of the best positions on the device, attention over the chosen rows, output projection; host twin |
| `head` | output head as its own stage: full logits, drawing on the device with keyed noise, exactly presorted head from a low-resolution copy, short-list draft head |
| `mtp` | the MTP draft block: one step per draft depth, draft tokens with confidence |
| `mathfn_attn` | keyed noise and binary64 arithmetic emulated with 32-bit integers (GLSL block and Rust), bound tables for the noise |
| `attn_selftest` | self test and short measurement of the attention sublayer and the head |
| `moe_block` | mixture-of-experts sublayer with the router on the device: paired stream read, `[gate; down]` product, router (keys, best experts, weights, item table, dispatch counts), shared expert, routed experts by indirect dispatch, mix with latent norm, up-projection plus shared expert with the stream write |
| `model` | loading a checkpoint into the arena: dense tensors per precision class (`exact`, bfloat16 as stored, `fast`), experts reordered on all cores |
| `backend` | `VkBackend`: the pass as one recorded program per row stage (commit of the previous pass, embedding, blocks, final read, head, MTP block), state of the rows, checkpoints, export and import, MTP drafts, counters |
| `variant`, `variant2`, `variant3`, `variant4` | kernel variants of the device searches, each with the summation order of its standard kernel or with its own scalar twin |
| `hazard` | check of every recorded sequence for a read of what an earlier command wrote without a barrier in between (on in builds with debug assertions and with `MOE_VK_CHECK_BARRIERS=1`) |
| `kernel_choice`, `choice_expert` | which kernel variant runs per kernel kind, row stage and matrix form: a tuning file, a name or the built-in profile of the device (`VkOptions::kernels`, `--kernel-tuning`); the report names the generation of the expert kernels |
| `requires` | what a kernel variant needs from the device, as data (smallest subgroup, subgroup operations, workgroup memory), and the same read back from a kernel's source; a choice the device cannot honour is an error when it was asked for and falls back to the standard kernels when it came from a built-in profile |
| `guard` | the kernel of the submission guard: every submission ends with a word the host checks after the fence (`DeviceConfig::submission_guard`, on by default) |
| `acceptance` | the rule that judges a run against the scalar reference (`vk_generate --compare-ref`) |
| `pvariant` | kernel variants of the prefill path and their search on a device |

## Rules built in

* No submission is planned above 0.3 s (configurable); longer work is split
  along its unit axis. A submission measured above the abort limit (1 s,
  configurable: `DeviceConfig::abort_s`, `vk_generate --abort-after`,
  `moe --abort-after`) stops the run with an error. The limit holds from
  the first submission on: neither the library nor the tools raise it on
  their own, also not for the upload of a model. A caller that allows more
  for the submissions that use something for the first time (the upload,
  fresh pages, new kernels) says so with `--first-use-abort-after` (`moe`,
  `vk_generate`); the limits are set back after the first use, also when it
  failed, and the tools name both in their report.
* A submission the driver reports complete although its last command did not
  run is an error, not wrong numbers: the host checks a guard word after
  every fence (`MOE_VK_SUBMISSION_GUARD=0` switches the check off).
* Buffers stay below 4 GiB.
* A pass is recorded once per shape and replayed; it runs against the live
  number of rows and items, never against the capacity.
* Weights can be uploaded so that the device, not the CPU, wrote or touched
  the pages last (`UploadMode`).
* The order of summation of a kernel depends on format, shape and its
  summation parameters only. A row gives the same bits alone and in any
  bundle; the zero-skipping down-projection gives the same bits as the dense
  one.

## Rules for kernel authors

* A kernel whose bits are promised (bit-equal to its twin in `moe-twin`,
  except for the sign of a zero and subnormal numbers) uses no division, no
  square root and no built-in elementary function of the driver; it takes
  them from `mathfn`.
* A scalar that multiplies a vector is widened first (`vec4(s) * v`): the
  vector-times-scalar operation is not kept apart from a following addition
  on every translation path, even in a `precise` variable.
* `local_size` and the rows per workgroup of a kernel are part of its order
  of summation and fixed per kernel; a tuner may vary only parameters that
  change no bit (grid width, stagger, read-ahead).
* Every kernel has a twin in `moe-twin` and a test that compares them bit
  for bit.

## The whole pass

`VkBackend` cuts the rows of a call of `forward` into sub-passes of up to
eight rows. A sub-pass replays one recorded program for its row stage, in
one submission when it fits the time budget:

```text
commit copies of the previous pass (one dispatch per pool buffer and store)
embedding
per block: [paired read, router logits, router]        (mixture of experts)
           mixer (GDP: 3 or 4 dispatches; attention)
           feed-forward (dense: 3; mixture of experts: 6)
final read, head (logits and/or the draw on the device), MTP block
```

The host writes the tokens and the row table and reads the results the
interface asks for: hidden states, logits of the rows that want them, or
token and confidence of a draw (`forward_draw`). Router choices, indexer
selection and commits stay on the device. A draft step of the MTP block is
one submission.

## Reading prompts

A conversation whose rows in a pass form one chain of at least
`VkOptions::prefill_threshold` rows (default 32), continuing its committed
state, is read through the prefill path (`prefill`): chunks of up to
`prefill_chunk` rows (default 2048) with kernels built for many rows, every
row computed with the order of operations of the write kernels, so the
result has the same bits as reading the tokens one by one (up to the sign
of a zero): hidden states, logits and draws, GDP state, keys, values,
indexer keys and the rows of the MTP block. Shorter bundles, trees, traced
passes and FP8 stores stay on the write path.

```text
embedding
per block: router per row, counts, scan and stable placement by expert
           GDP: read, input projections (tiled), convolution and state over
                the rows of the chunk (sequential per head), output
           attention: read, projections, keys into a copy of the context,
                indexer scores in tiles of query rows, exact selection,
                attention per query batch, output, rows into the pages
           feed-forward: tiled products; routed experts grouped by expert
                (tiles of 16 rows), weighted sum, shared expert, up-projection
final read, MTP rows (pair of norms, linear, attention keys)
```

Every expert chosen in a chunk is read once per chunk. A planner cuts a
chunk into submissions below the time budget (along tiles or rows) and
follows the measured times; no submission gets more work than fits half the
abort limit at the slowest rate measured for its kernels. Through the
backend interface
(`prefill_begin`, `prefill_step`, `prefill_abort`) a prompt is read one step
at a time: recording a chunk is one step, every submission another, and the
caller runs write passes of other conversations in between (one prompt at a
time takes the prefill path; another one meanwhile reads through the write
path). Checkpoints at the lengths the caller names come out as soon as their
chunk is done; an aborted prefill keeps the state of the last one. The
prompt is committed at its end. `VkBackend::prefill_conversation` does the
same with a hook. A second kernel family with cooperative
matrices (FP16 inputs, FP32 sums) is a choice
(`PrefillOptions::rounding`, `--prefill-rounding device-f16`), never the
default: it computes with a different rounding, so a prompt read with it
does not have the bits of the write path.

## Dense trunk

A GDP mixer sublayer is four dispatches (read, input projections with
convolution, state step, output projection with stream write), a dense
feed-forward three (read, `w1` with activation, `w2` with stream write), for
1 to 8 rows alike; every matrix is read once per pass. The six input
projections of a GDP mixer are stored as one matrix
`[wq | wk | wv | wo_gate | w_decay | w_beta]`.

The recurrent state of a row lives in a private slot of a pool: a row reads
the slot of its parent row (or the committed slot of its conversation) and
writes its own. The rows of a pass run in order inside each dispatch, so a
chain of rows needs no extra dispatch. Committing replaces the committed
slot index of the conversation, discarding returns the slots; neither runs
anything on the device. Slots can be exported, imported and copied.

The trunk kernels use no built-in elementary function and no division:
`mathfn` provides them from additions and multiplications without
contraction, and `trunk_ref` repeats every kernel operation for operation on
the CPU. The self test compares the two bit for bit (the sign of a zero and
subnormal numbers are outside the contract).

## Sparse attention, output head, draft block

The store of an attention layer keeps keys, values and indexer keys in pages
of 256 tokens. Rows of a pass write into pending slots; committing copies
one record per accepted token on the device. Full pages are never written
again and can be shared between conversations.

The indexer reads every key once per pass for all rows that see it and picks
the best positions on the device (three histogram levels on an
order-preserving key, then an ordered compaction; among equal scores the
lower position wins). While a context is not longer than the selection size
nothing is scored.

The head ends in one resolver kernel that applies the sampler to a list of
candidates with exact logits; the methods differ in how the list is made.
The noise of a token is a pure function of seed, position and token id and
is evaluated with emulated binary64 arithmetic, so a device without 64-bit
floats returns the token the host sampler returns. `top_p` and
log-probabilities need the logit rows on the host.

Draft tokens of the MTP block can come from a short list per conversation
(`Backend::set_draft_shortlist`, up to 4,096 tokens): the head then reads
only the rows of the listed tokens of the output matrix. The verification
does not change, so the output is the same with and without the list. In
the library the list is off by default (`VkOptions::draft_shortlist`):
without a list of frequent tokens it holds only the tokens of the
conversation, and drafts drawn from it are accepted far less often, which
costs more than the smaller head saves. `moe generate` and `moe serve` bring
a list of frequent tokens and switch the short list on for the packed tiers
(`--draft-shortlist on|off|auto`).

With a precision recipe, the packed dense weights can come from a cache file
of `moe-pack` instead of being packed while loading
(`LoadOptions::pack_cache`; the file is found by its key: recipe hash, format
and codec revision, fingerprints of the checkpoint files). The row records
are the same bits.

## Build and test

Building needs neither a Vulkan device nor a shader compiler.

```sh
cargo test -p moe-vk
```

Tests that need a device or `glslc` skip themselves with a `SKIP` line.
To run them:

* macOS: `brew install molten-vk vulkan-loader shaderc`
* Debian/Ubuntu: `apt-get install glslc libvulkan1 mesa-vulkan-drivers`
  (the last one provides lavapipe, a software device)

The golden tests (`tests/gdp_golden.rs`, `tests/backend_golden.rs` and the
other `backend_*` tests) also need `MOE_TINY_MODEL_DIR`, the directory of
the public tiny checkpoint.

Environment: `MOE_VULKAN_LIB` (path of the loader library), `MOE_VK_DEVICE`
(device index), `GLSLC` (compiler program), `MOE_VK_CACHE_DIR` (SPIR-V cache
used by the tests; a filled cache replaces the compiler), `MOE_VK_MAX_ABORT_S`
(an upper bound in seconds of the abort limit per submission, for a shared
device whose owner allows only short submissions: every device is opened
under it and no later change of the limit goes above it; it only ever
tightens, and a value that is not a positive number is an error). The abort
limit is the caller's: loading a model changes no limit, its upload
submissions run under the one that is set.

## Filling and checking a kernel cache

A machine without a shader compiler needs every kernel of its configuration
in the kernel cache. A walk goes through the programs of a configuration the
way a run does, looks every kernel up in the cache and, where a compiler is
there, compiles what is missing into it. It runs no kernel: a device opened
for a walk (`DeviceConfig::cache_walk`) refuses every run, the backend on it
skips its submissions, and everything it hands out is void. The tools write
no results of a walk, only the list of kernels.

```sh
# Fill: the cache of this machine's device, for the runs of a list.
moe batch --model /path/to/model --runs runs.json --out walk.jsonl \
    --kernel-cache /path/to/cache --kernel-cache-for this
# For another device (the backend reports its identity and so makes its
# choices of kernels, plans and tiles); the same for vk_generate.
cargo run --release -p moe-vk --example vk_generate -- /path/to/model \
    --runs runs.json --out walk.jsonl --cache-dir /path/to/cache \
    --kernel-cache-for radeon-8060s-radv
# Check: the same command without a compiler (GLSLC=/nonexistent) lists the
# kernels the cache lacks and fails if there are any.
```

The walk finds the kernels of the steps it is given: the runs should be
those of the configuration (the same tier, context, kernel tuning and
options, prompts of the lengths in use). What the choice of a kernel depends
on beyond the identity a walk reports (name, driver, subgroup size and
operations, workgroup memory) is taken from the machine the walk runs on.

## Self test and short measurement on a device

```sh
cargo run --release -p moe-vk --example vk_selftest -- --out report.json
cargo run --release -p moe-vk --example vk_selftest -- \
    --full --dense-rows 9216 --copies 16 --experts 512 --rounds 9 \
    --zero-share 0.88 --tune --tune-store tune.json --cache-dir /path/to/cache
```

A model directory with one command (prompt, generation with the draw on
the device, optional comparison with the reference backend):

```sh
cargo run --release -p moe-vk --example vk_generate -- /path/to/model \
    --prompt 64 --gen 32 --mtp --compare-ref --cache-dir /path/to/cache --out run.json
```

The self-test program prints the capability check list, checks every kernel against
the CPU reference, then measures weight gigabytes per second per kernel and
row stage. The report is JSON and contains no host names or paths.
Exit code 0: all checks passed; 1: a check failed or a safety stop; 2: no
usable device or no shader compiler.
