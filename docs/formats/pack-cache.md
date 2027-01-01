# Pack cache format (`.moepack`), version 2

The pack cache holds the dense tensors of a model in compact block formats.
It is built **once, locally**, from the original checkpoint and a *recipe*
(which tensor gets which format) and is stored next to the model. Recipes are
distributed; weights never are.

The routed experts are not part of the cache. They ship in MXFP4, stay in the
checkpoint and are read from there. The same holds for every tensor a recipe
does not repack (norm gains, gates, the embedding table).

Implementation: crate `moe-pack` (`crates/moe-pack`). This document is the
normative description; the crate's tests check it.

All integers are little-endian. "GB" in this document is 10^9 bytes, "GiB"
2^30 bytes. Section numbers refer to the sections of this document.

Version history: version 2 (codec revision 2) stores the block scale of the
integer formats in 8 bits instead of BF16 (section 3.2), adds the per-tensor
field `scale_exp` and aligns the rows of the scale plane to 8 instead of 64
bytes. Readers reject version 1 files; they are rebuilt from the checkpoint.

## 1. Files

A cache consists of one or more **part files** in one directory:

```
<recipe name>-<first 16 hex digits of the key id>.p<NN>.moepack     NN = 00, 01, ...
```

* Every part is self-contained: it has its own preamble, header and tensor
  table and can be validated alone.
* A part file is at most 4 GiB (configurable when packing), so the data region
  of a part fits into one GPU buffer. A tensor is never split across parts.
* Part 0 is the entry point; its header says how many parts there are.
* Parts are written under a temporary name (`.<final name>.tmp-<pid>-<n>`),
  synced, and renamed into place, part 0 last. A cache whose part 0 exists is
  complete. Part files are never modified after the rename.
* Beside them lies `<recipe name>-<16 hex digits>.sources.json`, written before
  part 0 is renamed: what the cache was made from. `files` holds name, size, time of the last
  change and ctime of every weight file, `tensors` a SHA-256 over the source bytes of all packed
  tensors, `cache` one over the header checksums of the parts it belongs to. If the
  times differ, a reader reads those tensors and compares them before it uses the
  cache. Without this file a cache is used only if it came into being after the last change of
  every weight file.

## 2. Layout of a part

```
offset 0      preamble, 128 bytes
offset 128    header: UTF-8 JSON, header_len bytes
              zero padding
data_offset   data region (first multiple of 4096 at or after 128 + header_len)
file_len      end of file
```

### 2.1 Preamble

| Offset | Size | Field | Value |
|---:|---:|---|---|
| 0 | 8 | magic | `4D 4F 45 50 41 43 4B 00` (`"MOEPACK\0"`) |
| 8 | 4 | format version | `2` |
| 12 | 4 | preamble length | `128` |
| 16 | 8 | `header_len` | length of the header JSON in bytes |
| 24 | 8 | `data_offset` | must equal `128 + header_len` rounded up to a multiple of 4096 |
| 32 | 8 | `file_len` | must equal the actual length of the file |
| 40 | 32 | header checksum | SHA-256 of the `header_len` header bytes |
| 72 | 56 | reserved | zero |

Every field is checked. Because `data_offset` and `file_len` are fully
determined by the other fields and the file, and the header is covered by its
checksum, a single flipped bit anywhere in preamble or header is detected.

### 2.2 Header

One JSON object in compact form, followed by spaces (`0x20`) up to
`header_len`. The packer fixes `header_len`, and with it every offset of the
file, before it reads a weight; the only field whose text length is not known
then is `scale_exp`, so the header is planned with its widest value (`-180`)
and padded. The padding is covered by the header checksum.

```json
{
  "key": {
    "format_version": 2,
    "codec_revision": 2,
    "recipe_hash": "<64 hex digits>",
    "fingerprint_mode": "quick",
    "sources": [
      {"file": "params.json", "size": 3908, "digest": "<64 hex digits>"},
      {"file": "consolidated-00001-of-00004.safetensors", "size": 19998636842, "digest": "<64 hex digits>"}
    ]
  },
  "key_id": "<64 hex digits>",
  "recipe": { "name": "fast-v0", "description": "...", "scale_search": "mse", "rules": [ ... ] },
  "part_index": 0,
  "part_count": 1,
  "tensors": [
    {
      "name": "layers.1.ffn.ffn.w1.weight",
      "format": "int5",
      "shape": [20480, 5120],
      "code_offset": 0,
      "code_length": 65536000,
      "code_row_stride": 3200,
      "scale_offset": 65536000,
      "scale_length": 3276800,
      "scale_row_stride": 160,
      "scale_exp": -31,
      "sha256": "<64 hex digits>"
    }
  ]
}
```

* `tensors[].name` is the name of the weight tensor in the source checkpoint;
  `shape` is its logical shape there.
* Offsets are relative to `data_offset` and are multiples of 4096.
* `scale_exp` is the exponent offset of the block scales of an integer format
  (section 3.2), an integer in `-180..=108`; it is `0` for `fp8-e4m3` and
  `mxfp4`.
* `sha256` is the checksum of both planes (row padding included, the padding
  between planes excluded). It is a two-level hash so that it can be computed
  on all cores:
  `SHA-256("moe-pack planes v1" || code_length (u64) || scale_length (u64) || d_1 || ... || d_n)`,
  where the `d_i` are the SHA-256 digests of the consecutive 4 MiB pieces
  (4194304 bytes, the last one of a plane may be shorter) of the code plane
  followed by those of the scale plane.
* `recipe` is the recipe the cache was built with, for inspection. Its hash
  must equal `key.recipe_hash`.
* Tensors are listed in the order they are stored (ascending name).

A reader must reject a part if: the JSON does not parse; `key_id` is not the
identifier of `key`; the recipe does not hash to `key.recipe_hash`;
`part_index >= part_count`; a name occurs twice; a format is `keep`; a length
or stride differs from what format and shape require (section 3); `scale_exp`
is outside its range or non-zero for a format without it; an offset is not a
multiple of 4096; a plane lies outside the data region; two planes overlap.

## 3. Packed tensors

A tensor of shape `[d0, ..., dn]` is stored as a matrix of
`rows = d0 * ... * d(n-1)` rows with `cols = dn` elements (one-dimensional:
one row; scalar: one element). **Blocks** are runs of 32 consecutive elements
of a row; `blocks_per_row = ceil(cols / 32)`. A last block with fewer than 32
elements is completed with zero elements.

Each tensor has two **planes**:

| Plane | Row content | Row stride |
|---|---|---|
| code plane | `blocks_per_row` blocks of `code_bytes` each | `blocks_per_row * code_bytes` rounded up to a multiple of 64 |
| scale plane | `blocks_per_row` scales of one byte each | `blocks_per_row` rounded up to a multiple of 8 |

`plane length = rows * row stride`. Padding bytes are zero. Both planes start
at a multiple of 4096 in the file, so every code row starts at a multiple of
64 bytes, every scale row at a multiple of 8 bytes, and the code block of
every format is a whole number of 32-bit words.

| Format | Code bits per element | `code_bytes` per block | Scale (1 byte per block) | Bits per weight |
|---|---:|---:|---|---:|
| `fp8-e4m3` | 8 | 32 | E8M0 exponent | 8.25 |
| `int8` | 8 | 32 | scale code (3.2) | 8.25 |
| `int6` | 6 | 24 | scale code | 6.25 |
| `int5` | 5 | 20 | scale code | 5.25 |
| `int4` | 4 | 16 | scale code | 4.25 |
| `mxfp4` | 4 | 16 | E8M0 exponent | 4.25 |

"Bits per weight" excludes row padding. Padding matters only for short code
rows: a row of 768 elements in `int5` takes 5.58 instead of 5.25 bits per
weight. Over all packed tensors of Mistral 5 Nano it adds 0.10 % (recipe
`fast-v0`). `PackPlan` computes the exact sizes from the checkpoint headers
alone.

All formats decode by arithmetic on the element's own bits and its block
scale. There are no tables indexed per element.

### 3.1 `fp8-e4m3`: the vendor's FP8 grid

Only for tensors that ship with a `qscale_weight` sidecar (one F32 power of two
per 32 elements). This is the *normative weight* of the model specification
(the vendor's load-time rounding), stored in one byte per weight.

```
value = E4M3(code) * 2^(scale - 127)
```

* `code`: `s eeee mmm`. `e = 0`: `(m / 8) * 2^-6`; `e = 1..15`:
  `(1 + m / 8) * 2^(e - 7)`. Largest finite magnitude 448 (`0x7E`).
  The encoder never emits the NaN codes `0x7F`, `0xFF`.
* `scale`: E8M0, the exponent of the checkpoint's block scale plus 127.

Encoding, exactly as the specification describes the vendor's load step: for
the stored BF16 value `w` and its block scale `s`,
`code = e4m3(clamp(w / s, -448, +448))`, where `e4m3` rounds to the nearest
E4M3 value, ties to the even mantissa. The division is exact (power of two).
Scales that are not powers of two in the E8M0 range are an error.

### 3.2 `int8`, `int6`, `int5`, `int4`: integers with a block scale

```
value = q * s
```

* `q`: two's complement integer of `b` bits. Element `i` of a block occupies
  bits `i * b .. (i + 1) * b` of the block, where bit `k` of the block is bit
  `k mod 8` of byte `k div 8`. Equivalently: read the block as `b`
  little-endian 32-bit words `w[0..b]`; then
  `raw = (w[(i*b) >> 5] >> ((i*b) & 31)) | (w[((i*b) >> 5) + 1] << (32 - ((i*b) & 31)))`
  (second term only if the element crosses a word boundary), and
  `q = (raw << (32 - b)) >>arithmetic (32 - b)`.
* `s`: the block scale, one byte `c` per block. It is a small float with a
  4-bit exponent field and a 4-bit mantissa field, shifted by the tensor's
  `scale_exp` from the header:

  ```
  s = (16 + (c & 15)) * 2^(scale_exp + (c >> 4))
  ```

  The grid has 256 scales over 16 octaves; neighbours differ by 3.1 to 6.25 %.
  There is no code for zero and none is needed: a block of zeros has `q = 0`
  everywhere (the encoder writes `c = 0`).
* `scale_exp` is one integer per tensor. The packer derives it from the
  largest magnitude `m` of the tensor's target values (3.4):
  `scale_exp = floor(log2(m / (2^(b-1) - 1))) - 18`, clamped to `-180..=108`
  and `0` for a tensor of zeros. The scale that maps `m` to the largest integer
  then has the exponent field 14, which leaves a factor of at least 1.9 above
  it and 14 octaves below. A block whose values are more than 2^14 times
  smaller than the largest block of its tensor is stored with the smallest
  scale of the grid, that is with an absolute error of at most half of it.
* `q * s` is exact in binary32 (at most 7 + 5 significant bits) unless it
  falls below the normal range, so every decoder produces the same values
  whatever the order of its operations.
* The encoder emits `|q| <= 2^(b-1) - 1`. Decoders must accept `-2^(b-1)` too.

Compared with a BF16 scale (format version 1) the 8-bit scale saves 0.25 bits
per weight, 136 MB per token over trunk and head of Mistral 5 Nano in recipe
`fast-v0` (the smaller scale rows included). The price, measured on the tiny
checkpoint with `pack_report`: 1 to 4 % more squared weight error on tensors
stored in BF16, and 1 to 27 % on tensors whose target is the FP8 grid (the
largest value for `int6` on the sparse attention; such targets sit on a coarse
grid of their own, which a 16-bit scale could follow more closely). The effect
on the logits of the real model is not measured yet.

### 3.3 `mxfp4`

Identical to the routed experts of the checkpoint (the format the vendor
publishes them in):
two E2M1 codes per byte, the element with the even index in the low nibble;
`value = E2M1(code) * 2^(scale - 127)` with magnitudes
`0, 0.5, 1, 1.5, 2, 3, 4, 6` and bit 3 as sign.

### 3.4 What the lossy formats approximate, and scale choice

The target of `int*` and `mxfp4` is the normative weight: for a tensor with a
`qscale_weight` sidecar the FP8-rounded value of 3.1, otherwise the stored
value. The deviation of a lossy tier is therefore measured against tier `exact`.

The block scale is chosen by the recipe's `scale_search`:

* `max`: the smallest scale of the grid that is not below
  `max|x| / (2^(b-1) - 1)`, so nothing is clipped; for `mxfp4` the exponent
  `floor(log2(max|x|)) - 2` of the OCP MX specification.
* `mse` (default): the candidate with the smallest squared error of the block.
  Candidates for `int*`: the `max` scale, that scale times fixed clip factors
  (`int8`: 1, 0.98, 0.96; `int6`: 1 to 0.8 in steps of 0.05; `int5`: 1 to 0.7;
  `int4`: 1 to 0.6), and for each the least-squares scale
  `sum(x*q) / sum(q*q)` of the integers it produces, each rounded to the
  nearest scale of the grid before it is evaluated; finally the two grid
  neighbours of the best candidate so far. Candidates for `mxfp4`: the `max` exponent and its two
  neighbours. Ties keep the earlier candidate, the `max` scale first, so `mse`
  is never worse than `max` on any block.
* `feedback-2`: matrices with an `int*` format whose inputs are known are rounded with error
  feedback; all others as with `mse`. Columns are rounded one after the other, and each makes
  up for the errors of the earlier ones, weighted with the second moments of the inputs (GPTQ,
  Frantar et al. 2022, in the LDL form of Chee et al. 2023). Layout and size do not change.
  The number is the revision of the method **and** of the built-in texts the inputs come from
  (`eval/calibration/`). It is part of the recipe hash, so another revision is another file.

Integers are `q = clamp(round_half_even(x / s))`. Non-finite source values are
an error. The encoders are deterministic; chunking and thread count do not
change the output. For `feedback-2` this includes the pass over the texts: it runs on the
processor with a fixed order of sums, without fused operations and without the maths library
of the system.

## 4. Recipes

A recipe is data:

```json
{
  "name": "fast-v0",
  "description": "free text",
  "scale_search": "mse",
  "rules": [
    {"select": {"class": "gdp-input"}, "format": "int4"},
    {"select": {"name": "layers.*.attention.wo.weight"}, "format": "int6"},
    {"select": "fp8-scales", "format": "fp8-e4m3"},
    {"select": "any", "format": "keep"}
  ],
  "measured": {"kld_mean": 0.0, "top1_agreement": 1.0, "tokens": 0, "note": ""}
}
```

* The first rule that matches a tensor decides; a tensor no rule matches is
  kept (`keep`).
* Selectors: `{"class": C}` (a tensor class: `embedding`, `output-head`,
  `gdp-input`, `gdp-output`, `gdp-small`, `attention`, `indexer`, `dense-ffn`,
  `router`, `latent-projection`, `shared-expert`, `routed-expert`, `small`,
  `mtp-linear`, `vision`, `other`), `{"name": P}` (tensor name pattern, `*`
  matches any run of characters), `"fp8-scales"` (tensors with a
  `qscale_weight` sidecar), `"any"`.
* Routed experts (MXFP4 in the checkpoint) can only be kept. `fp8-e4m3` can
  only be given to tensors with a sidecar.
* `name`: 1 to 48 characters of `a-z 0-9 - _ .`, not starting with a dot.
* `measured` is optional and informational.

**Recipe hash:** SHA-256 of the canonical text

```
moe-pack recipe v1
codec <codec revision>
scale-search <mse|max>
rule <selector> -> <format>          one line per rule, in order
```

with `<selector>` one of `class <label>`, `name <pattern>`, `fp8-scales`,
`any`, and every line terminated by `\n`. Name, description and measurement
do not enter the hash: the hash covers exactly what determines the packed
bytes. A measured deviation (KLD against tier `exact`) is recorded next to the
recipe, in `measured` or in a separate result file, and never changes a cache
key. Example: the recipe `exact` has the canonical text
`moe-pack recipe v1\ncodec 2\nscale-search mse\nrule fp8-scales -> fp8-e4m3\n`
and the hash `ac40ee95f8edab506a9590ebfa275df51874f5c6e55c0ebde34e8bb145722131`.

Built-in recipes (also as files in `crates/moe-pack/recipes/`, a starting
point for own recipes):

| Name | Content |
|---|---|
| `exact` | tensors with FP8 block scales on the vendor grid (`fp8-e4m3`); everything else as stored. This is what the vendor reference computes with. |
| `close-v0` | FP8 scales: `fp8-e4m3`; GDP inputs `int5`, in eight layers `int6`; GDP outputs, router, indexer, latent projections `int8`; output head `int6`; draft head as in `fast-v0` |
| `near-v0` | what `moe serve --accuracy near` packs: as `fast-v1`, but GDP inputs `int5`, GDP outputs `int8`; draft head as in `fast-v0` |
| `dense8-v0` | as `exact`, plus `int8` for the remaining dense trunk matrices and the output head |
| `fast-v1` | what `moe serve --accuracy fast` packs: as `fast-v0`, but latent projections `int8`; draft head as in `fast-v0` |
| `fast-v0` | first proposal for the fast tier: GDP inputs `int4`; dense FFN, shared experts, latent projections `int5`; GDP outputs, sparse attention, output head `int6`; router, indexer, `mtp_linear` `int8` |

## 5. Cache key

A cache is valid for exactly one key:

| Part | Meaning |
|---|---|
| `format_version` | version of this document |
| `codec_revision` | revision of the encoders; changes whenever an encoder may produce different bytes |
| `recipe_hash` | section 4 |
| `fingerprint_mode` | `quick` or `full` |
| `sources` | `params.json` (always SHA-256 of the whole file), then every weight file in catalog order: file name without directory, size, digest |

Weight file digests:

* `full`: SHA-256 of the file.
* `quick`: SHA-256 over the text `moe-pack quick fingerprint v1`, the file
  size (u64), the header region of the safetensors file (length prefix and
  JSON), and 16 samples of 4096 bytes at the offsets
  `header_bytes + i * (data_len - 4096) / 15`, `i = 0..15` (integer division).
  A data region shorter than 65536 bytes is hashed completely. This detects
  another model, revision, export or a truncated download in milliseconds, but
  not a deliberate edit between the samples.

**Key id:** SHA-256 of the canonical text

```
moe-pack key v1
format <format_version>
codec <codec_revision>
recipe <recipe_hash>
fingerprint <quick|full>
source <size> <digest> <file>         one line per source, in order
```

The first 16 hex digits of the key id are part of the file name, so caches for
different recipes or model revisions coexist in one directory.

## 6. Reading

1. Compute the key of the checkpoint and recipe at hand, derive the name of
   part 0, open it. No such file: there is no cache; pack.
2. Validate preamble, header and tensor table (sections 2 and 3). This reads
   only the header.
3. Compare the key in the header field by field with the expected key and
   reject a mismatch, naming the first differing field (format version, codec
   revision, recipe, fingerprint mode, source file).
4. Open parts `1..part_count` the same way; each must carry the same key and
   its own index.
5. Map the files. The planes can be used in place.
6. Optional: verify the per-tensor checksums (reads all data).

A damaged file must lead to an error, never to a crash or to out-of-bounds
access; after step 2 every plane is known to lie inside its file.
