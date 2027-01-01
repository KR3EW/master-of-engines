# Radeon 8060S profile

The optional `radeon-8060s` profile selects both prompt processing and generation
for Mistral 5 Nano on RADV (Mesa 26.3.2). It needs the kernel cache of exactly this
version of `moe`; see [The kernel cache](#the-kernel-cache) for where it comes from, and
[Versions of the driver](#versions-of-the-driver) for why no other version of Mesa is accepted.
`moe doctor` says whether the version of Linux is known to hang this GPU, and whether a container limits the memory.
From a writable directory:

```sh
moe serve --model "$MODEL" --device-profile radeon-8060s --plan-only
moe serve --model "$MODEL" --device-profile radeon-8060s --kernel-cache "$CACHE" --port 8080
moe batch --model "$MODEL" --device-profile radeon-8060s --kernel-cache "$CACHE" --runs runs.json --out results.jsonl
```

A minimal `runs.json` is `{"runs":[{"name":"example","prompt":"Count to five."}]}`.
Use `--draft off` on the server or `"draft":"off"` in a run to disable proposals.

The profile has these on. None of them changes a token, and each can be switched off in a copy of
the [profile JSON](../crates/moe-cli/src/radeon-8060s.json):

| In the profile | What it does |
|---|---|
| `awake` | one processor core wakes now and then while the GPU computes |
| `prefill.sieve` | a quick estimate leaves out most of the exact scores in long prompts |
| `load_readers`: 8 | reads the weight files in order |
| `copy_rows`: 8, `copy_edits` | copies longer passages at once and repeats a change |
| `head_screen` | [screens the output matrix](#screening-the-output-matrix), from the second start on |

With the build before the last changes of 0.2.0, all of them on and all of them off in two starts each, one user
got 85 instead of 79 tokens per second for prose, 125 to 130 instead of 114 while changing given text, and
prompts were read at 1,670 to 1,680 instead of 1,390 to 1,470 tokens per second. All answers had the same
tokens. With several users the switches are not measured, and neither is anything that came after that build.

**Two switches need no measurement to be safe.** `moe serve --ready-switches on` (default `off`) adds them to the built-in
profile before `moe tune` has run:

| Switch | What it does | What it can cost |
|---|---|---|
| `--join-prompts 8` | reads up to eight short prompts that wait together at once | the first of several answers begins later: calculated up to 1.1 s with eight prompts at the same moment, 0.4 s with four. A request to an idle server waits 4 ms |
| `write.fast.draft_group` = `kept` | keeps packed rows of the draft head while conversations take turns | 7 MB of memory of the process |

- **The tokens are the same,** and no kernel runs that the profile does not use anyway. Tests compare the kernels and the
  plans of the passes with and without.
- **They are the only ones.** Other switches keep every bit too, but may be slower: they bring other kernels, move work on
  the GPU or change drafts. Those wait for a measurement.
- **They are not measured on a device.** Most of what they gain comes from `--join-prompts`, and only where several short prompts
  arrive together. If requests come one by one, expect next to nothing from it.
- **What was measured wins:** if `--tuned` finds results for this number of users, they decide alone. Options you name win too:
  `--join-prompts 1` switches that one off again. A profile file stays as it is.
- With `--copy-blocks` none of them is on, because another schedule can then change tokens. With `--accuracy close` only
  `--join-prompts` is.
- With `--disk-keep restarts`, conversations saved without them are read once more, and the other way round.

The log says what is on (`"event":"ready_switches"`).

The switches further down that are off by default have never run on a device. [`moe tune`](tuning.md) measures them on
yours, and `--tuned` switches on the ones that helped. Two it does not measure:
[`compact_experts` and `direct_kv`](#trying-compact_experts-and-direct_kv).

While the output repeats the conversation (edited files, corrected or quoted text), up to
eight rows per pass verify the copied tokens. A chain starts after eight repeated tokens and
ends with the first wrong one; close behind a changed word it starts again after three. The
rows take the write path, so the output does not change. One writing user can fill all of them.
Two or three copy within their share of the pass, from four on there is no room for it
([Several users](#several-users)). `"draft": false` in a request keeps it out. `--copy-rows` (or `"copy_rows"` in a run, or
`copy_rows` in a profile) sets the rows, 0 turns it off. The counters are under
`copied_chains`.

With 8, as in the profile, one conversation that writes alone gets eight rows where they pay: the share of copied
tokens that were right lately is weighed against the measured time of such a pass. Where edits
are dense, or eight rows are too slow, it stays with four. Several conversations share four.

`--copy-edits` (`"copy_edits":true` in a run or a profile) repeats a change while copying: once
a word was renamed or a field added, the same change is proposed where the source has the same
tokens again. It counts the places that stayed unchanged and stops as soon as more of its
proposals were wrong than right. The profile has it on.

`--copy-numbered` of `moe serve` is for clients that show the model files with line numbers. An
answer that writes such a file again leaves the numbers out, so every line used to end the copy.
With the switch, at least four lines that count up (`12| text`, `12|text`, `12: text`, `12<tab>text`
or `12→text`) in a message of the user or the result of a tool can be copied without their numbers,
as plain text and as a string in the arguments of a tool call. Up to 0.3.2 only the forms with a bar
and a tab are found. Where a file is there in several versions, the newest one is copied. Line ends
stay as they were shown: where the file came with CRLF and the answer writes LF, less is gained. Listings within JSON are found where the text is JSON
as a whole, as many tools answer. JSON in the middle of other text, or with text before or behind
it, is not taken apart. System messages, earlier answers and pictures are left alone.

The server searches up to 1 MiB per request, newest messages first. It parses a text part as JSON
only up to 512 KiB. It takes at most 64 files and 256 KiB in total, for this request only. The copy
index has room for 131,072 extra tokens, counting both forms of the files and a separator per form.
It works back from the newest file and stops at the first form that does not fit. A large file can
therefore leave older files out of the index. None of these limits shortens the prompt.

The prompt stays as it was sent, and every token is verified as before. **Without `--copy-blocks`**
the output is the same as without the switch, with otherwise the same settings (weights, profile,
switches).

**With `--copy-blocks`** long passages of such a file are checked in blocks as well. Blocks round
differently, and now more of an answer goes through them, so single tokens can differ from those with
`--copy-blocks` alone, as they can differ between that and no blocks. The accuracy of a block is the
same either way. For a conversation that writes alone and undisturbed, the same request still has its
blocks in the same places. In a replay without the model, answers that wrote a whole numbered file
again took far less time with both than with either of the two, and those with nothing to copy took
the same passes ([expected speed](expected-speed.md#--copy-numbered)). Versions up to 0.3.2 refuse the
two together. The server refuses the switch where drafts are off (`--draft off`, or `MOE_DRAFT=off`
without a profile), because nothing is copied then.

The switch helps where whole files are written again, which is rare in most sessions, and has not
been measured on a device; it is off by default. `text_rows` and `accepted_text_rows` under
`copied_chains` count what came from there.

`--copy-blocks` (`"copy_blocks":true` in a profile) is the one switch here that **can change the
output**. Where copies hold long enough to pay for it, 32 to 128 tokens are verified at once on
the path that reads prompts, which makes long unchanged passages much faster. That path rounds
differently from the one that writes. On 672 positions of ordinary German and English text its
divergence from the exact weights was 0.01398 nats, that of the writing path 0.01380: 0.00018
more (95 percent range 0.00003 to 0.00033), and 5 of the 672 most likely tokens differed. A
single token can therefore come out differently than without the switch, and what follows it
too. For a conversation writing alone with enough memory and no interruptions, the text determines
where blocks begin, not the time taken by earlier passes. Reading a prompt, sharing a pass or running
short of memory can shorten a chain and shift later blocks. Repeating the request under a different
load can therefore change the output. Since 0.3.1, requests at temperature 0 with a valid `top_p` below 1 and no logit
bias can also use the block head. Their answers can differ from those of 0.3.0. The switch is off by default in `moe serve`;
`scripts/serve.sh` usually adds it.

Three more switches with the same output either way; the preset has the second:

- `--sure-source` (`"sure_source":true` in a run) leaves out the step of the draft head
  where the text so far names the next token with a learned rate of at least 75 percent.
- `--keep-shortlist` (`"keep_shortlist":true`, also in a profile) never switches the draft short list off.
  The rule that does it counts the list alone, not the panel of frequent rows the
  preset scores with it.
- `write.fast.mtp_context` = `rows` computes the context rows of the draft block with kernels for
  the rows of the pass. Without it they are always those for eight rows, and the product of the
  block's input loads its activations again for every matrix row. The bits are the same.
- `write.fast.eight_rows` = `quad8` or `quad4` in a profile computes the dense products of passes
  with five to eight rows by waves in which four lanes share a block of the matrix: every code
  is decoded once for all rows, not once for every four. The number is that of matrix rows per
  wave. Needs waves of 64 lanes; elsewhere the usual kernels run. The bits are the same.
- `write.fast.gdp_waves` = `w32` runs the tiled GDP input (passes of two and more rows) in waves of
  32 lanes instead of the 64 the driver chooses. The module and the bits are the same. With
  `eight_rows` the GDP input keeps this form and the other products take the shared blocks. Not
  measured on a device yet.
- `write.fast.draft_order` = `chains` runs the routed experts of the draft block beside its
  attention instead of behind it: the same kernels with eleven barriers less per draft step. The
  bits are the same.
- `write.fast.draft_group` = `kept` or `together` is about two to four conversations that draft
  after the same pass. The draft head reads packed rows of frequent tokens and puts the rare tokens
  of a conversation among them, so every change of conversation packs those rows again. `kept`
  keeps rows it packed once on the host; the bits are the same. `together` computes the drafts of
  all of them in one step, with a row for each: the weights are read once, and every conversation
  has a place of its own for its rare tokens. It takes about 80 MB more memory. In rare cases a draft is
  another token than alone, because no frequent token has to make room; what is written is the
  same, because every draft is verified. What cannot go together (more than one draft step, a
  sampler with `top_p`) is drafted one after the other. Not measured on a device yet.
- `write.fast.moe_up` = `first` lets the product of the routed experts' sum run beside the first
  product of the shared expert in passes of two and more rows; the second one then writes the
  layer. One step less in each of the 28 layers with experts. The bits are the same.
- `write.fast.expert_start` = `early` starts the routed experts of 20 layers beside the input
  projections of the GDP mixer instead of behind them, in passes of five to eight rows. With so many
  rows the projections mostly compute and the experts mostly read weights, so each uses what the
  other leaves free. No new kernel, the same bits, and two steps more in each of these layers.
  Needs `decode_order` = `wide`, as in the preset. Not measured on a device yet.
  `all` does it in passes of two to four rows too, those of one user with drafts and of a few users. There
  both mostly read weights and share the memory, so little or nothing may be gained, and it can be slower: let
  `moe tune` decide.
- `write.fast.wave_load` = `ahead` lets a wave ask for the weights of all its matrix rows at once instead
  of waiting for each row, in the products with 5 and 6 bits of the shared experts, the dense layers and the
  attention in passes of three rows. The other kernels already load early enough, those of `mul_add` too. The bits
  are the same.
- `write.fast.weight_loads` = `stream` tells the driver that the weights a pass loads are not needed again soon. What
  becomes of it depends on the driver. Mesa 26.3.2, which the profile asks for, and 26.3.3 pass it on to the two inner
  caches of the GPU only (GL1 and L2); in the 32 MB memory-side cache the weights can still take the place of other data.
  Mesa's development branch includes that cache since December 2026; no release did when this was written. So a
  measurement with 26.3.2 says something about the inner caches and nothing about the large one. The hint stands in the
  load instructions of the products, the experts, the output matrix and the draft head. Nothing else changes and the
  bits are the same.
  It can also be slower, where a pass reads the same weights in more than one step. The kernels in this form are those of
  the preset with `--accuracy fast` and the screened head. With other weights, or with switches that change a product, such
  as `mul_add`, the kernels that have no such form run as they are; `kernels.weight_loads_not_streamed` in the memory plan
  names them, some of which are made and never run. Not with `--accuracy close`. Off by default, not measured on a device yet.
- `write.fast.head_scan` = `copy` and `write.fast.attn_uniform` = `cast` load what all lanes of a
  wave read once instead of once per lane. The bits are the same.
- `write.fast.head_rank` = `free` lets the [screened output matrix](#screening-the-output-matrix) serve `top_k` and `top_p`.
- `write.fast.draft_filter` = `free` draws the drafts of requests with `top_p` below 1 without that filter. They then
  use the short list on the GPU like all other drafts, instead of the whole draft head and a draw on the CPU. The pass that
  checks a draft keeps `top_p`, so no token of an answer changes; drafts may be refused a little more often. Requests with
  `logit_bias` stay as they are. With `join` and with `ahead` = `draft` these drafts run by themselves. No new kernel. Off by
  default, not measured on a device yet.
- `write.fast.index_sieve` = `coarse` makes writing in long conversations read less: see
  [the index of long conversations](#the-index-of-long-conversations).
- `write.fast.host_read` = `lean` in a profile reads the hidden states of a pass from a
  cached buffer and skips the counters of the kernels, so the statistics have no number for the
  bytes of the experts. Until 0.2.4 passes of five and more rows still read the hidden states from the memory of
  the GPU.
- `write.fast.ahead` = `tables` makes the page tables of the next step while the GPU computes this one, for
  every number of tokens that may be accepted. A step takes them only if they are for exactly this step, else
  it makes them as before, so no bit of an answer depends on it. For one conversation that writes; with
  several nothing changes. `write_times` in the [counters](server.md#engine-counters) says how long the GPU
  waits and how many tables were ready. No new kernel. Not measured on a device yet.
- `write.fast.ahead` = `draft` does that too, and the pass takes the draft behind it with it: both go to the
  GPU in one submission, and two small kernels in between find out how many tokens were accepted and choose
  what the draft reads. One wait less for each pass. The draft is the one it would have been, but for the list of
  words it chooses from, which is one pass older. An answer keeps its tokens, because every draft is verified.
  It does so after two drafts with the same number of steps. A draft nobody asks for, as at the end of an answer,
  was for nothing (`drafts_unused`), and the next eight passes then go alone. For one conversation that writes with
  drafts of the model. With `join`, a draft that is ready goes first. Not measured on a device yet.

The preset proposes one or two draft rows per pass, whichever its confidence and the measured
times make faster, with a shortlist, tiled GDP input and quad GDP state. The draft head scores a compact panel of 32768 frequent rows
plus the tokens of the conversation, then draws from the 64 best original rows.
All proposed tokens are verified, so these approximations never reach the output. No environment settings are required. Instead
of the preset name, `--device-profile` accepts a copy of the
[profile JSON](../crates/moe-cli/src/radeon-8060s.json). Only use settings with a
matching cache. The preset does not silently fall back to another device.

## Computation

Both paths read the same weights, chosen by [`--accuracy`](#accuracy). The recipe `fast-v0`, that of `plain`, converts
them in memory while they load:

| Weights | Format |
|---|---|
| routed experts, token embedding | as published |
| inputs of the GDP mixers | 4 bits |
| dense layers, shared experts, projections around the routed experts | 5 bits |
| outputs of the GDP mixers, sparse attention, output head | 6 bits |
| router, indexer, input projection of the draft head | 8 bits |

Norms and other small tensors keep their values. Prompt products use the `device-f16`
class: FP16 operands on cooperative matrices with FP32 accumulators. The error
check is a per-product bound, not a promise of bit equality to scalar FP32.
Paired experts also have a different reduction order from the list path. They
read the generation layout directly, changing the word addresses rather than
repacking expert weights. Dense panels stay resident. The indexer uses the
`p64m` union. With `prefill.sieve` the matrix instructions only decide which positions are scored exactly.
Vulkan promises no accuracy for them; AMD documents that they compute in FP32. The margin covers the
worst that sums in FP32 can do, in any order and with every step rounded to either side, so the lists
are those of the exact scores. For fewer than 4096 new prompt tokens the chunk limit is 4096; otherwise
it is 10240. `--prefill-chunk` accepts 4096, 8192, 10240 and 12288. Every chunk reads
nearly all experts once, so a larger limit can save a pass, but it needs more
workspace: at 65,536 tokens, 12288 may fit with `compact_experts` where it otherwise exceeds
memory. Check `--plan-only` for your user count, switches and accuracy setting. Prefix hits count
only the remaining input. These limits do not pad the last chunk.

`prefill.direct_kv` packs earlier keys and values directly from their pages. It skips an intermediate
copy, not the allocation: new rows and the draft layer still use the buffer. It needs `p64` or `p64m`.
The direct path is for one conversation per chunk, `f32` pages covering the whole prefix in at most
64 contiguous runs per layer, and no audit. Other chunks still copy the prefix. With the option on,
`--prefill-trace` reports `direct_kv.page_rows`, `kv_bytes_copied` and `fallback` for each finished chunk.
`kv_bytes_written_back` counts bytes written back to pages, not bytes avoided. A first chunk with no prefix
has no old rows to pack. This option is off by default and has not been timed on a device.

The attention joins four rows at a time, counted from the start of the unread input.
All chunk limits are multiples of four for this reason. They gave the same
bits on the full model for every prompt compared. Reading the same tokens after a prefix
whose length is not a multiple of four can round differently.
`moe serve` with the profile therefore continues prompts only at multiples of four and reads short
rests on the same path. So reuse rounds as a cold read does.

**Reading speed varies on this machine.** The rate follows the memory and fabric clocks, which the
system chooses itself under the power limit. The same prompt of 18,071 tokens, read nine times in three
starts of the server, took 1,405 to 1,674 tokens per second. Compare two reading rates only with
the same prompt and at the same memory clock.

With `prefill.pdense_x` prompt operands are written as packed FP16 in the pass that
produces them. `prefill.pair` selects the expert products: `h128v` by default, or
`h128x` and `h128r`. `h128r` and `h128v` need `pdense_x`.

Three more switches build on `pdense_x` and keep every output bit: `pdense_wide` uses
taller tiles for the resident dense products and spaces the rows between paired ones,
`attn_merged` joins the weight sums of the attention with its products and spaces their
rows, and `gdp_fold` prepares the GDP convolution in one pass. All are on by default.

Four switches change who computes what and when, not the products, and are off by default.
`pdense_live` leaves out the rows past the end of a prompt in the last tile of the dense products
when they are many, which concerns short prompts. `moe_beside` runs the shared expert of a layer
beside its routed experts instead of before and after them: one computes while the others wait for
memory.
`gdp_beside` runs convolution and state of a GDP layer beside its input product, a stretch
of rows behind it; prompts of at least 768 tokens use it. `experts_beside` runs the first product of
the routed experts beside convolution and state of the GDP layer in front of them, because the experts
read the streams before that layer writes them. The state fills one gap only, so in the 20 layers this
concerns `gdp_beside` does nothing then; it keeps the 12 others. `moe_beside` has the second product of
the experts left to go beside. `moe tune` measures the three in this order, each on top of those that
have won. None of this has run on a device.

`small_experts`, off by default too, computes expert tiles of at most eight rows as a generation
pass does, without the matrix instructions. A tile costs almost the same however few rows it has,
and in a short prompt most experts serve only a few tokens. The sums of these tiles are rounded in
another order, so the last bits of a prompt can differ from those without the switch. On the
processor, over 3,240 positions, the divergence from the exact weights did not grow. No speed is
measured.

`prefill.small_experts_rows` (768 or 3072; 0, the default, is off) does the same only in chunks of at
most this many rows. A chunk is what is read in one piece: a short prompt, the new part of a long
conversation, or the rest of a long prompt. Two prompts read together count together. Longer chunks
keep the experts they have without it, so it goes together with `expert_space`, which then applies to
them alone. It does not go together with `small_experts` or `compact_experts`. It needs no more memory
and no kernel that the two forms do not have. The warm-up reads one more prompt of this length per
round. The rows of a chunk up to the limit round as with `small_experts`, those of a longer one do not
change. Saved conversations go on only with the same limit. `pdense_live` needs no such limit: it
already looks at the rows of each chunk. No speed is measured.

`prefill.half_gdp` and `prefill.half_streams`, off by default, store as FP16 what one kernel of the
prompt path leaves in memory for the next: the first the input projections of a GDP layer and what its
preparation writes over them, the second the residual streams and the outputs added to them. Half the
bytes move. Every value is rounded once when it is stored, to the nearest and ties to even; decay and
beta of a GDP layer stay FP32, because a decay next to one would become one. Everything between a load
and the next store is computed in FP32 as before, and the writing path does not change. The last bits of
a prompt differ from those without the switches. `half_gdp` needs `pdense_wide` and `gdp_fold`,
`half_streams` needs `pdense_x`; both need 16-bit values in buffers and a driver that keeps subnormal FP16
numbers, and the start is refused without. The outputs of the few dense layers stay FP32
too: they are the only ones that come near the largest FP16 number. On the processor, over 7,496 positions of 24
texts, the divergence from the exact weights did not grow. No speed is measured.

`prefill.half_experts`, off by default, does the same for the outputs of the routed experts, one row for
every expert a token chose, until they are weighted and added in FP32. It needs `h128v` and what the two
above need. On the same texts the divergence did not grow either, and the largest of these outputs was 259.
No speed is measured.

`prefill.expert_space` leaves 384 spare values between the packed inner rows of the experts, which
otherwise lie 8 KiB apart and compete for the same places of the cache. It needs `h128v`, takes no
more memory and keeps every output bit. It is off by default and does not go together with
`small_experts`; with `small_experts_rows` it applies to the longer chunks.

`prefill.compact_experts` makes the buffer between the two expert products as large as the packed
inner rows in it. It is sized for unpacked rows otherwise, and half of it is never written, or
45 percent with `expert_space`. With chunks of 10,240 rows and the rest that joins them, that is 881 MB
less, or 798 MB with `expert_space`. For fixed weights only the addresses change, not the order of sums.
The extra room can let the default `fast` fit instead of `plain`, or a requested `near` or `close`
fit instead of falling back to `fast`. That can change answers, sometimes only after the next restart
when the packed weights are ready. Compare with `--accuracy plain` on both sides and check the
weight recipe in the startup log. `--plan-only` checks a memory budget, not output equality.
It needs `h128v`, is off by default and cannot be used with `small_experts`, `small_experts_rows` or an audit.
Restart to change it or, while it is on, to change `expert_space`. Neither output equality nor
speed has been tested on a device.

`prefill.expert_lean` changes how the paired expert products come to their operands. Weights are
decoded with a product of two FP16 numbers instead of a sum in the exponent field, no lane asks
whether its matrix row exists, and the first product loads four blocks of activations together. Same
operands, same order of the sums, same bits. It needs `h128v` and a driver that keeps subnormal
FP16 numbers, as RADV does; the start is refused where the driver does not report that. It goes
together with `expert_space`, `small_experts` and `even_rows`.

`prefill.expert_blocks` packs the activations of the first expert product in blocks of 16 x 16, the
order in which a matrix register takes them. In rows, a load touches 16 cache lines and uses a
quarter of each; a block is four whole lines in one piece. The values take the same room, and every
output bit stays. It needs `h128v`, is off by default and goes together with all switches of the
experts. How much less is read from the caches is counted; no speed is measured.

`prefill.dense_blocks` keeps the FP16 copies of the input and output of a GDP layer, of the
attention inputs and of the second products of the dense and shared layers in blocks of 16 x 16, the
order in which a matrix register takes them, and multiplies straight from there: nothing goes
through workgroup memory. The copies are as large as before. It needs `pdense_wide` and keeps every
output bit.

`write.fast.attn_fetch` = `together` lets a lane of the attention kernel for one and two rows read
the addresses of its four records once and their values together, instead of waiting for each. Same
bits.

All three are off by default: they are counted in machine code, not measured.

`write.fast.index_select` = `one` chooses the 2,048 best positions of a row and looks up where their
records lie in one kernel, with one workgroup per row. Without it five kernels run one after the other, each
behind a barrier, in all eight attention layers. It compares and counts whole numbers only, so the
positions, and with them every bit, stay the same. It applies to contexts of up to 32,768 tokens without
`--grow-context` and changes something once a conversation is longer than 2,048 tokens. Any other start
keeps the separate kernels and says so in the log (`"event":"index_select"`, `"used":false`). Off by default, not measured; `moe tune` does not measure it, because its texts are shorter.

`prefill.even_rows` puts 16 spare bytes instead of 8 between the rows of the operands that the
products of the prompt path stage in workgroup memory. Vulkan asks for a multiple of 16 bytes there
(VUID-RuntimeSpirv-OpCooperativeMatrixLoadKHR-08986). No output bit depends on it. It is off by
default because its speed is not measured yet: more rows start in the same bank of that memory.
Without it 30 of the 31 kernels with matrix instructions that the built-in profile uses to read prompts
break the rule. A driver may then compute something else without an error; RADV of Mesa 26.3.2,
the only one the profile accepts, loads at most 8 bytes at once from that memory, and the kernels compared on the device gave
the right bits. Not all of the 30 were. The switch costs at
most 3 KB of workgroup memory per kernel, no buffer and no reads. By a calculation reading prompts takes up to
about 12 % longer, or no longer at all. With `dense_blocks` up to half of that goes away. It is the only switch of
`prefill` that goes with `--accuracy close`, so there it costs the most; `scripts/serve.sh --accuracy close` turns it on
from 0.3.2 on, and `--switches-off` leaves it out. Without a profile, `--prefill-even-rows` does the
same for `--prefill-rounding device-f16`. Generating text uses no matrix instructions.

The planner learns the rates of the device from what ran. Copies and fills alone teach
nothing, and a slow submission with a short estimate counts only when a second one
confirms it. Otherwise one late fence would cut every later chunk into tiny pieces.

Two-row generation passes join the shared products with the experts. With
`"one": true` startup folds each write pass of one to four rows (and of eight with
several users) into fewer submissions. A folded plan is admitted only if eight counted rehearsals in a row give
identical bits and three times the longest submission of each stays below 99 ms. Two warm
passes run before them, because the first pass after a new recording follows a pause of
the device and is often slower. They must give the same bits, and twice their time must
stay below 99 ms. With `patient_rehearsal`, as in the profile: after a slow rehearsal the plan needs two clean series in direct
succession, within five in total and under the same limits. If only slow rehearsals stood in
the way, one more round runs at the end of the warm-up, before any request; it always needs
two clean series, and what was proved before stays. Without the switch there are at
most three series, and the last one decides. Other bits, a pass above half the limit
or a device error are never repeated. Without a proof the previous
plan stays. The log has a `decode-one series` line with all times of each series. The
commands and their order do not change. `startup.write_plans` in the memory plan event
lists the submissions for each count of rows and whether they are folded. A later pass
above half that limit returns to the unfolded plan.

Two-row passes run in the order `chains`, passes of three to eight too with `wide`
(`write.fast.decode_order`): the mixer and the routed experts of a block run side by side. The preset also has the kernels for three rows
and the faster products that come with them. A profile of its own may
change these settings; the output bits are the same with each:

- `radeon-8060s.wide.json` holds the order `wide` and the kernels for passes of up to eight
  rows. Take all entries of that file, on top of `radeon-8060s.rows3.json`, or none.
- `radeon-8060s.any.json` holds the products for two to four rows that keep the activations in
  registers. Take all entries, on top of `radeon-8060s.wide.json`, or none.
- Without `decode_order` two-row passes keep the plain order.
- `write` as in `radeon-8060s.write.json` has neither the order nor the kernels of
  `radeon-8060s.rows3.json`. Take all entries of that file or none.
- `"draft": 2` proposes two draft rows; `"one_or_two": true` with it chooses between one
  and two in every pass, from the confidence of the draft head and the measured times.

### Trying `compact_experts` and `direct_kv`

Both are new in 0.3.1, off everywhere, also in `scripts/serve.sh`, and have never run on a device. They need a profile file of your own.
`scripts/serve.sh` takes none, so call `moe serve` yourself. In a checkout of this version:

```sh
python3 - <<'EOF'
import json
profile = json.load(open("scripts/radeon-8060s-all-0.3.2.json"))
profile["prefill"]["compact_experts"] = True      # or direct_kv; one at a time
json.dump(profile, open("trial.json", "w"), indent=2)
EOF
moe serve --model "$MODEL" --device-profile trial.json --kernel-cache "$CACHE" --accuracy plain --plan-only
```

- **Look at the plan first,** then start without `--plan-only`. Compare with the unchanged file, also with `--accuracy plain`: else the
  freed memory can bring other weights, and you compare those.
- **Check the output before the time.** [`moe logits`](measure-accuracy.md) with each of the two files has to give the same `sha256` for
  every window. For `direct_kv` the first position must lie more than one chunk into the text, else there is nothing earlier to
  pack: use `--prefill-chunk 4096` and more than 8,192 tokens in front of it. `--prefill-trace FILE` says whether the pages were used.
- **Keep `even_rows` on,** as in that file. Without it the rows some of these kernels stage in workgroup memory are not at the multiple of 16 bytes
  Vulkan asks for, as in the built-in profile.
- **To go back,** start with the profile you had before. Version 0.3.0 refuses a file that has either key, even with `false`.

## Versions of the driver

What a kernel computes and how long it takes depends on what the driver makes of it. The profile
therefore starts only on versions it was checked with, to the letter; there is no "or later".

| Driver | State |
|---|---|
| RADV of Mesa 26.3.2 | accepted: measured on the device |
| RADV of Mesa 26.3.3 | **not accepted yet.** It gives all 1494 kernels of 0.2.2 and 0.2.3 the same machine code as 26.3.2, but its run on the device is missing. The kernels that 0.2.4 and later versions changed or added are not compared yet |
| every other | refused |

The list is in [`drivers.rs`](../crates/moe-vk/src/drivers.rs). A version with the same machine code
needs less proof, not none: barriers and submissions are the driver's own work. It is accepted for
the list of kernels that was compared, after a short run on the device with the same tokens, and only
without `RADV_DEBUG`, `RADV_PERFTEST` and `RADV_EXPERIMENTAL`. RADV with LLVM as its compiler reports
another version and is refused.

What `moe` keeps names the driver with its build, so two packages of one version count as two
drivers. After a change conversations of `--disk-dir` are read again from their text, and `--tuned`
asks for a new measurement.

## The kernel cache

`moe` contains the [list](../crates/moe-cli/src/radeon-8060s.keys) of the SPIR-V modules
the profile may run, each with its size and SHA-256. The cache directory must hold
exactly these: a changed, missing or additional `.spv` file ends `moe` with exit code 2
before the device is opened. Lists in the earlier format with 64-bit stamps are refused.

Matching caches are meant to be attachments of the
[releases](https://github.com/KR3EW/master-of-engines/releases), named
`moe-kernel-cache-radeon-8060s-<commit>.tar.xz`. A version whose release has no such
attachment, or that has no release, cannot use the profile; run `moe` without
`--device-profile` then, which needs `glslc`. Another version of `glslc` gives other bytes,
and the check refuses them.

```sh
sha256sum --check --ignore-missing SHA256SUMS
tar -xf moe-kernel-cache-radeon-8060s-*.tar.xz
CACHE="$PWD/moe-kernel-cache-radeon-8060s/kernel-cache"
moe batch --model "$MODEL" --device-profile radeon-8060s --kernel-cache "$CACHE" --runs runs.json --out results.jsonl --verify-cache-only
```

The last command only checks the cache. It opens no device and loads no weights.

### Where the modules come from

Every kernel source is generated by `moe`. `moe kernels --out SOURCES` goes through every
setting the profile accepts and writes the source of every kernel that is asked for. It
opens no GPU and needs no model, no weights and no shader compiler. A second table,
[radeon-8060s.origin.json](../crates/moe-cli/src/radeon-8060s.origin.json), names for each
module the SHA-256 of its source, its generator keys and the release of
[shaderc](https://github.com/google/shaderc) whose `glslc` gives its bytes. The archive of a
release holds the sources too, and `ORIGIN.json` names for each module its source, generator
keys, commit and release of shaderc.

A third table, [radeon-8060s.access](../crates/moe-cli/src/radeon-8060s.access), has what each
module reads and writes, taken from its SPIR-V. With it `moe kernels` also checks, on any
machine, that no command of any setting reads what another one wrote without a barrier in
between. A module without a line there is an error once the check is asked for
(`MOE_VK_CHECK_BARRIERS=1`), and a test takes single barriers away and expects to be told.

A fourth table, [radeon-8060s.rows](../crates/moe-cli/src/radeon-8060s.rows), says for each module
with matrix instructions whether the rows it loads and stores lie a multiple of 16 bytes apart, also taken from the
SPIR-V, and which push constants have to be multiples of four for that. `moe kernels` compares them with
every dispatch of every setting, and refuses a setting with `even_rows` that still uses a kernel with odd distances.
A test fails if a listed kernel with odd distances has no twin for `even_rows`.

CI generates the sources again and fails if a module has no origin, if its source has
changed, or if the list and the generated kernels are not the same. CI checks the sources,
not yet the translated bytes.

### Building the modules yourself

One command goes from source code to the bytes of the list. Run it in a checkout of the
version you want to check:

```sh
python3 crates/moe-cli/scripts/kernel_cache.py verify
```

It gets the two releases of shaderc the origins name (2026.1 and 2026.5) at fixed revisions,
builds `glslc` from them, generates the sources, translates them and compares every module
with the list. It needs git, cmake, a C++ compiler, Python 3, Rust and the network, but no
GPU and no model. `--moe PROGRAM` uses a `moe` program instead of building one. At the end
`kernel-rebuild/modules` is a complete kernel cache for `--kernel-cache`, so the attachment of
the release is a convenience and not something you have to trust.

The command gave all listed bytes on macOS (arm64) and on Linux (x86-64), and so did the
packages of Homebrew (2026.5) and Fedora 44 (2026.1). The workflow
[kernel-rebuild](../.github/workflows/kernel-rebuild.yml) repeats it once a month.

For maintainers: after a change of the kernels `kernel_cache.py record` writes the first two
tables, `moe kernels --modules DIR` the other two (`access.txt` and `rows.txt` in its output), and
`kernel_cache.py pack` makes the archive. `pack` translates every module again and stops
at the first difference.

## Admission and memory

On an integrated AMD GPU page tables can only live in the small fixed part of the memory that
the firmware sets aside (VRAM, often 512 MiB or 1 GiB). When it is full the driver cannot map new
buffers and reports nothing, and the next submission can lose the device. MoE therefore takes its
buffers from system memory there, which is the same physical memory, and checks the room
before the weights are uploaded and again before the working buffers: 256 MiB of the fixed part,
the memory plan plus 4 GB for the GPU, and the plan plus 16 GB of available system memory. A
start waits up to 60 seconds for an earlier process to give its memory back. After that it ends
with `not started:` and the reason. The numbers come from the driver under `/sys`; where it
reports none, only the heap budget is checked.

With `prefill_first`, as in the profile, the buffers of the prompt path are made right after
the weights, before the memory of the conversations.

`"load_readers": N` in a profile lets N threads read the weight files in their order, up to
4 GiB ahead of their use, instead of leaving it to the page faults of many threads. That helps
where the files are not in the page cache, most of all on hard disks; 8 is a good number. Parts
that are in the page cache are not read again. The weights are the same bytes either way, and
each thread takes 16 MiB of memory while the model is loaded. The profile has 8, 0 is off. `startup` in the
memory plan event has `read_wait_s`, the time the load waited for the readers, and `read_bytes`,
what they had to read.

`--pack-cache DIR` keeps the packed dense weights in a file of about 2.8 GB. They are packed on the
first start, which takes as long as any start without the file; later starts read them instead.
The routed experts are not in it. The file belongs to one checkpoint, one recipe and one version of
the codec, and its checksums are compared at every start: a damaged file is made anew, and where
none can be written the model loads as without the option. Files of other checkpoints or versions
are removed, the one used longest ago first, while all together take more than 11 GB, and the log names each. That is room for `fast`, `near` and `close` together. Nothing else
in the directory is touched. In `startup`, `pack_s` is the time for this file, and `expert_wait_s`
the time the upload waited for the next experts.

`--check-weights` notices damaged weight files before anything is computed with them. Every piece
of 16 MiB that a load reads is compared with its SHA-256; a piece that differs ends the start with
the name of the file and the tensors in it. Off by default.

- **The first start** takes the checksums and keeps them, about 300 KB, in the directory of
  `--pack-cache` or in `$XDG_CACHE_HOME/moe` or `~/.cache/moe`. It also compares the whole files
  with the checksums they were published with: from a `SHA256SUMS` beside them, or from what the
  Hugging Face client leaves there. Without either it can only remember what it saw; then damage
  from before stays unnoticed, and `as_published` in the log says so.
- **Later starts** compare what they read. A file with a new date is a new file.
- `weights_checked` in `startup` has the bytes compared and the seconds all threads together spent.
  `moe check DIR` does the same without a device and reads all files.
- It covers the files on their way into memory, not the memory itself.

While the weights load, up to eight threads have the driver translate the kernels of the cache,
so that the first start after an update of program or driver does not do it one kernel after the
other. `kernels_ahead` in `startup` is their number, `kernels_wait_s` the time the load waited
for the last ones. No kernel runs before the warm-up, which stays the same.

`moe serve --open-at N` opens the server before the whole warm-up is over: as soon as
conversations of up to N tokens are proven (at least 4096, fewer than `--max-context`). Off by
default.

- **The proof stays the same.** Every kernel runs alone twice and then as in use, at N tokens
  before the server opens and once more at the full context. The backend refuses every row
  beyond the proven length, and kernels count as proven for the full context only by the later
  rounds.
- **Rounds and requests never overlap.** The three later rounds run when no request has come for
  three seconds. A request that arrives during a round waits for its end. A longer prompt, or an
  answer that grows beyond N, starts the rounds that are left at once, and all requests wait for
  them.
- **If a later round fails, the server ends** with the message of a failed start, also in the
  middle of an answer.
- `GET /health` has `status: ok` from the start and says in `ready_up_to_tokens` how long
  conversations may be without waiting. The log has `ready` and `proof` events.
- Until the last round is over, one place more than there are users is kept free among the
  finished conversations. Without that room the server opens after the whole warm-up, and the
  log says so.
- **With `--grow-context` only `--open-at 24576` goes.** Up to there the warm-up before the server opens is
  the same as without the option, write passes and drafts included. What comes later are the prompts for the
  longer sizes of the buffers for reading (131,072 tokens and the full context), three rounds as well. The
  memory for them is kept free of conversations until then. If other programs take it, finished
  conversations go first; if that is not enough, an idle server tries again, and a request that needs more
  than 24,576 tokens ends with an error that says so. The others go on.

With `awake`, as in the profile, one core of the processor wakes for `awake_us` microseconds
every `every_us` while the GPU computes. With an idle processor the
clocks of memory and fabric fall on this machine, and long prompts depend on them. The thread rests as soon as no request is computed, and no output bit depends on it.
Leave the entry out to switch it off.

`final_stretch_us` (0, the default, to 5000) is for the thread that waits for a pass. It sleeps
until that long before the expected end and then asks for the rest of the time, so that it does
not start the next pass on a core that just woke up. It costs that much time of one core per
pass. Deadlines stay the same, and no output bit depends on it.

The default context is 24576. Other supported lengths: 8192 (4096 chunks only),
16384, 20480, 32768, 49152 and 65536. The plan includes the draft head, context,
workspace and resident panels. At 24576 it requires at least 71.5 GB plus 4 GB of
free device headroom, and up to 85 GB where that much is free, for finished conversations. The live heap budget is checked before weight upload.
The profile runs one active request at a time unless `--users` says otherwise.

## The index of long conversations

The attention keeps the 2048 best positions of a conversation. To find them, each write pass reads
the index keys of **all** positions, 4 KiB for every token of the conversation. At 500,000 tokens that
is 2 GB in every pass.

`write.fast.index_sieve` = `coarse` (off by default, never run on a device) keeps a copy of these keys
in 8 bits. A pass reads the copies, computes for every position between which two numbers its score
lies, and scores exactly only what can be among the best. The answers have the same tokens: the two
numbers hold for every input, with the worst rounding Vulkan allows, and are no estimate. What is left
is scored by a second kernel with the same operations. Vulkan does not promise that two kernels then give
the same bits, so before the first use the device scores the same keys with both, for each number of rows. If
one bit differs, the log says `index_sieve_off` and the passes stay as they are without the switch.

- **When.** Only with `--grow-context` and conversations kept in `f32`, and only for conversations of at
  least 65,536 tokens. Below that the copies are not even made.
- **What it reads.** In recorded conversations of up to 97,626 tokens, about 3,500 positions were left for
  the exact score, whatever the length. At 500,000 tokens that is a quarter of the bytes. Counted, not
  timed.
- **Memory.** 109 MB for each 100,000 tokens, 5 % more than the conversation takes without it.
- **Copies.** A copy is made when 256 tokens are complete, in the pass after it. After a long prompt the
  first passes make them in portions, so the sieve starts after some passes.
- **If it does not pay.** A conversation in which nearly every position could be among the best would be read
  twice. Then the sieve pauses for 256 passes.

## Screening the output matrix

`--head-screen [DIR]` reads about half of the bytes of the output matrix in most write passes.
On with the profile (`head_screen`), `--head-screen off` switches it off. The matrix is stored a second time in rotated coordinates with two and four
bits; an upper bound of every logit then rules out the tokens that cannot win. The bound holds for every state,
with all rounding counted in, whether the driver keeps subnormal numbers or not. What is left is
computed with the ordinary weights and drawn as always, so the tokens are the same with and
without it. Rows whose list becomes too long use the full matrix.

- **The file.** It is made on this machine from the checkpoint and is not part of a release:
  `head-screen-<key>.bin`, 535 MB, in `DIR`, or without `DIR` in `$XDG_CACHE_HOME/moe` or
  `~/.cache/moe`. The key names the checkpoint, the recipe and the version of the form. The file
  of 0.2.0 is converted at the start, in some seconds and without rounding, and used until the next start has a new one.
- **First start.** Nothing takes longer: the server starts without the file and is ready as
  always. When no request has come for 20 seconds it reads 40 short built-in texts, one writing
  pass at a time, then computes the file on four cores. A request interrupts both. The log says
  what happens and how far it is (`"event":"preparation"`), and the file is used from the next
  start on. It takes about three minutes of idle time and up to 2.5 GB of host memory meanwhile.
  `moe prepare` makes it before a start, together with the weights of [`--accuracy`](#accuracy).
  Texts of users are never used.
- **Later starts** check size, SHA-256, checkpoint and recipe, and compare the file with the
  matrix on the device. A damaged file is made again in the same way.
- **If it cannot be made,** because the directory cannot be written or the disk is full, the log
  says so and the server goes on without it.
- **Space.** What `moe` keeps in the directory takes at most 12.5 GB together with the cache of packed
  weights there; the files used longest ago go first, none that was used within a day.
- **Device memory.** 0.6 GB, part of the memory plan (`head_screen`).
- **Not used** when a row needs every logit, for example for `logprobs` or `logit_bias`.
  In the usual mode, sampling with an effective `top_k` or with `top_p` below 1 bypasses the
  screen. At temperature zero neither filter applies. The draft path keeps its previous restrictions,
  unless `write.fast.draft_filter` = `free`.

With `write.fast.head_rank` = `free` (off by default, never run on a device), passes in which at most three rows have a
`top_k` or a `top_p` use it too. The token is drawn without them first. Then every token whose bound reaches the logit of
the drawn one is computed exactly, which gives its rank and the weight before it. If it is among the first `top_k` and
inside the nucleus, it is the token the filters would have led to. If not, or if that cannot be shown, the whole matrix is
computed as before. The bounds are the same proven ones, so the tokens do not change.

## Accuracy

`--prompt-weights original` reads prompts with the published weights instead of the packed ones;
answers are still written with the packed ones. Speed and memory stay, answers change; what it gives is in
[accuracy.md](accuracy.md#prompts-read-with-the-original-weights). The start converts 6.9 GB of the published files,
which takes a few seconds of computing. With `--pack-cache` they have to be read for it as well: about 11 seconds more
from hard disks at 0.65 GB/s, less from an SSD. It goes with `--accuracy`, not with `--grow-context`.
Conversations saved with `--disk-dir` are kept apart: those of another choice are not continued.

`--accuracy` chooses how close the answers are to the original model. It goes with the profile and
is the only switch for it: weights, kernels and memory plan follow. **Since 0.2.6 the profile has `fast`
without it;** `--accuracy plain` gives the weights and answers of 0.2.0 to 0.2.5.

| `--accuracy` | Weights | Bytes read per pass | Speed |
|---|---|---|---|
| `fast` (default) | `fast-v1`: as `fast-v0`, but 8 bits for the projections around the routed experts; rounded for the inputs they get | 50 MB more | not measured; by the bytes alone under 1 % slower for one user |
| `near` | `near-v0`: as `fast-v1`, but 5 bits for the inputs of the recurrent layers and 8 bits for their outputs; rounded for its inputs | 315 MB more | not measured; calculated 5 to 6 % slower for one user, 3 to 4 % for eight |
| `close` | `close-v0`: what the vendor ships in FP8 stays on that grid, most of the rest gets 5 to 8 bits, rounded for its inputs | 800 MB more | not measured; by the bytes alone 12 % slower for one user |
| `plain` | `fast-v0`, rounded without looking at inputs | as in 0.2.0 | as in 0.2.0, with its answers |

What they give, against our exact mode and against the published weights, is in [accuracy.md](accuracy.md#computed-fast-near-and-close).

- **`moe prepare --model DIR`** makes the file, and that of `--head-screen`, before a start: without a
  device, with all cores, and with an error if something is missing in the end. What is there and right
  is not made again. `--accuracy`, `--pack-cache` and `--head-screen` mean what they mean for the server.
- **The first start waits for nothing.** `fast`, `near` and `close` need a file that is made on this machine
  from the checkpoint. Without it `moe serve` starts with the weights it has: the usual packing, or
  for `near` and `close` the file of `fast` if there is one. While nobody asks for anything, built-in texts go
  through the exact model on four processor cores with low priority, and every matrix is rounded
  for the inputs it gets. A request interrupts this within some ten milliseconds. **The next start
  uses the file.** The weights never change while a server runs.
- **How long it takes.** Not measured on the machine of the profile. On an Apple M5 `moe prepare` made both files of the
  real model in 7,600 seconds of processor time, with 3.7 GB of its own memory; beside other work that was 48
  minutes. Four free cores of that kind would need about 32 minutes, so expect 20 to 40 minutes of idle time for a
  server, once. `moe prepare` takes all cores; how much shorter that is on this machine is not measured. If either
  ends before the file is there, the next one begins anew.
- **Whatever is wrong with the file, the server starts.** Missing, cut short, damaged, made by
  another version or for another model: it is made again. If the directory cannot be written or the
  disk has no room (checked before the work), or if the work fails, the start goes on without it.
  The log has a line for each case: `"event":"accuracy"` with the `state` `used`, `checking`, `rejected`,
  `waiting`, `packing`, `done`, `skipped` or `failed`, and a sentence.
- **Another model in the same directory is noticed.** A small file beside the packed weights holds the times of the weight files and a
  checksum of what was packed; if the times differ, as after a copy, the start reads about 7 GB once more and says so, and packs again only
  if the content differs or cannot be compared.
- **Packed weights of 0.3.1 and older have no such file.** They are used if they were made after the last change of the weight files. The
  server starts with them and then reads what they were packed from once, about 7 GB, in the background: on a few cores with low
  priority, and not while it computes. `moe prepare` does that before it ends. The log has `"event":"accuracy"` with the `state`
  `recording` when it begins, with the `bytes` to read, `recorded` when the file is written, and `not_recorded` with the reason if that
  failed. The weights are used all the same then, and the next start tries again.
- **`fast` changed after 0.2.1-rc.1.** There its projections around the experts had 5 bits. A file made by that version is
  noticed, not used, and a new one is made beside it. The log says so.
- **All switches of the write path work with `fast`.** `eight_rows`, `mul_add` and `moe_up` have kernels for its two
  8-bit matrices, for every number of rows. Their bits were compared on the processor, not on the device. `wave_load`
  leaves these two as they are: it exists for 5 and 6 bits.
- **Space.** 2.8 GB for `fast`, 3.1 GB for `near` and 3.7 GB for `close`, in the directory of `--pack-cache`, or in
  `$XDG_CACHE_HOME/moe` or `~/.cache/moe`. The work needs 8 GB of free host memory. Nothing is
  downloaded, and no weights are part of a release.
- **Device memory.** `fast` takes 0.12 GB more than `plain`. Where that does not fit and nobody asked for
  `fast` by name, the start goes on with `plain` and says so. `near` takes 0.39 GB more than `plain`; where that is too much, the start
  goes on with `fast` ([where that is](several-users.md#context-and-memory)). `close` takes 1.0 GB more. Every number of users and every context of the
  profile fits, except eight users with 65536 tokens each: there the start goes on with `fast`.
- **Both files in one idle time.** A server makes the file of `--head-screen` first, in about three minutes, and
  then the weights. So whoever restarts in between has the first already. `moe prepare` needs one pass over the texts
  for both. The file of `--head-screen` serves every choice here.
- **Other commands** (`moe generate`, `moe batch`) make a missing file first if `--accuracy` is named. Without it they use
  the file if it is there, else `plain`, and say so. `moe tune` makes it first, so that it measures what a server has later, and ends with the reason if it cannot.
- **`near` goes with every switch of the profile,** also with all of `scripts/radeon-8060s-all-0.3.2.json`, and with
  `--prompt-weights original`.
- **`close` goes with the kernels of the preset.** With a profile file that changes `prefill` or
  `write` it is refused, except for `prefill.even_rows` (from 0.3.2 on).
- **Repeatable.** The same checkpoint, recipe and revision give the same bytes; neither the
  number of processor threads nor an interruption matters.

## Several users

Start lines, memory for each number of users and what is reused between requests:
[Serving several users](several-users.md).

`moe serve --users N` (1, 2, 4 or 8) writes up to N conversations at the same time, each up
to `--max-context` tokens long. State, pages and resume points of all of them are created
at startup and counted by the memory plan, which refuses what does not fit. The plan has room for
65536 tokens each with every number of users; with eight it then holds one finished conversation.

Every write pass holds at most one row per user, plus one draft row each if drafts are on.
`--pass-rule` says how the users share it:

- `count` (default): by the number of writing users. Up to two draft one row each, three
  share one draft in turn, and from four on nobody drafts. Up to six write with at most four
  per pass and take turns, so that everybody gets the same number of rows; seven and more
  write in one pass.
- `limits`: `--pass-users` (default 4) is the largest number of users in a pass; with more
  writing they take turns, so nobody waits longer than one round. `--draft-users` (default
  1, at most 4) is the largest number of writing users with whom drafts are computed. All
  drafting users get the same depth, and only if eight rows hold them all. Either option
  alone selects this rule.
- `cost`: by the pass times measured so far. As many users write in one pass as give the most
  tokens per second together; if fewer than all do so by more than 3 %, they take turns. A user
  drafts only while the drafted row and the draft step have lately brought more than their time,
  and the surest rows get the places, up to eight rows in all. Where drafts do not pay, all
  users draft once in 64 passes to notice when they do. Separately, [the optional `--probe-widths`
  switch](several-users.md#trying-wider-passes) occasionally tries all writers together, up to eight,
  and [`--probe-drafts`](several-users.md#finding-out-whether-drafts-pay) tries drafts with two to four of them.

With `--copy-blocks`, changing the schedule can change individual tokens through rounding.

An answer that takes longer than `--long-answer-after` seconds (off by default, counted from
the start of its request) gets a token in every pass, one answer at a time, the oldest first.
With more than four writing users a pass then has four rows, and the others take turns in the
three that are left. Clients often wait a fixed time for a long answer, a summary of a whole
conversation for example; the others write more slowly meanwhile.
Such an answer is not left out for one with `--priority` either (`docs/server.md`).

A request can override the choice of drafts with `"draft": true` or `false`. Where a text is
copied from the conversation, two users get the copied token as their draft row, and with
three the one draft row goes to the user who copies. From four on there is no room for it.
`"pass_rule"` in a request replaces the setting while every writing request carries the same
value.

Prompts are read one at a time in the order of arrival, but with several users a long one lets those pass that
have at most a quarter of its tokens left to read (`--read-in-turns off`: it does not). While others write, reading goes on
for up to `--read-pause-ms` milliseconds (default 200, half of it for a prompt above 2048
tokens); then each of them gets a token. A longer pause shortens the wait for the first
token and makes the gaps of the writing users longer. 0 writes a pass after every
submission of a prompt.

`--join-prompts N` (2 to 8, default 1: off) reads up to N prompts together that wait at the
same time. A chunk reads nearly all experts however few rows it has, so short prompts share
that work. Prompts with at most 1,024 tokens left to read take part, up to 4,096 tokens in all,
and only if they have at most 512 tokens in common that nobody holds yet: a longer common
beginning is read once, by the first, and the others go on from there.

All of them get their first tokens together. **Whoever would have been read first waits longer.**
Calculated for eight prompts of 270 tokens that arrive at the same moment, not measured yet:
everybody after about 1.6 s. One after the other it is 0.5 to 0.7 s for the first, about 1 s for
the second, about the same as together for the third, and more than 4 s for the last. If only the
fastest first answer counts, leave the option off. A prompt that arrives alone does not wait for
others that come while it is read; those are read together after it.

While prompts are read together the others write twice as often as `--read-pause-ms` says.
When nothing runs, a request waits 4 ms for others. A request that is stopped while its prompt
is read with others ends when they are read. The answers are the same.

Startup rehearses rows of different conversations that share no page: every count of rows up
to eight, twice isolated and once at half the budget.

Startup checks and pins every listed module before opening the device. No
runtime compiler is used. Two isolated passes and a half-budget pass exercise
short and long prefixes before the server listens. The 300 ms submission limit
also applies during loading. Use `--submission-trace FILE` to record each submission in a new file.
Its `path` field separates `prompt` from `write` submissions.
Without it the guard, fences, limits and admission counters still run. `SIGTERM` drains and
stops the server. Keep the memory plan and trace if admission fails.

## Not covered by the CI

The CI runs the kernels on lavapipe, a Vulkan driver in software. It has 8 lanes per subgroup instead of the 32 of the
Radeon 8060S, and no matrix instruction for products of 16 x 16 x 16 in FP16 with sums in f32. **A green CI therefore says
nothing about these kernels on a Vulkan driver:**

| Kernels | Used by | What the CI checks instead | On the device |
|---|---|---|---|
| Matrix kernels that read prompts | every prompt with the profile | `tests/live_rows.rs`: with plain loops in place of the instruction. Translation and list of modules | No test of their own. Those of 0.2.0 run there in every start; the forms behind switches that came later and those of `--accuracy near` never did |
| Matrix path of the picture encoder | `--vision` | the path without the instruction, and both on the processor | `the_matrix_instruction_multiplies_known_numbers` and `the_matrix_kernels_match_the_reference_and_repeat` in `tests/vision.rs`; not run yet |
| Products of FP8 by whole waves | `--accuracy close` with two and more rows | the same products on the processor | `waves_of_fp8_match_the_twin` in `tests/close_kernels.rs`; not run yet |

[`moe tune`](tuning.md) checks the matrix instruction and the FP8 products on the device before it measures, with the kernels of the
release and without `glslc`. The kernels for pictures are not in the kernel cache yet, so only the test covers them.

`prefill.direct_kv` packs its rows without matrix instructions, so its test, `tests/direct_kv.rs`, can run on lavapipe. The kernels of
`prefill.compact_experts` do use them and belong to the first row of the table: `tests/compact_experts.rs` checks how large the
buffers are and what is refused, not what the kernels compute.

The three tests named in the table skip themselves on lavapipe. The CI allows that for exactly these three and these reasons
(`ALLOW_SKIP` in `.github/workflows/ci.yml`); any other skipped test fails it. On a device with 32 lanes, `glslc` and the
matrix instruction they run, and a line that starts with `SKIP` means that they did not:

```sh
cargo test -p moe-vk --test vision the_matrix_ -- --show-output
cargo test -p moe-vk --test close_kernels waves_of_fp8_match_the_twin -- --show-output
```
