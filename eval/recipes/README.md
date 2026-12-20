# Precision recipes for measurements

Recipe files that are measured with `moe-eval` but are not built into `moe-pack`. A recipe file
is passed wherever a recipe name is accepted:

```sh
moe-eval compare --model /path/to/model --candidate eval/recipes/fast-v0-attn8.json --out a.json
```

| File | What it is |
|---|---|
| `fast-v0-attn8.json` | `fast-v0` with the attention projections in `int8` instead of `int6`. With 8-bit block scales the attention projections lost more precision than any other class compared with 16-bit scales (relative squared weight error +27 % on the tiny checkpoint); this recipe measures what `int8` there buys in the output distribution. |
