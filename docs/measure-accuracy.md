# Measure the accuracy yourself

`moe logits` writes every logit MoE computes at the places you name, so that you can compare them with the original model or
with another engine. What we measured and computed ourselves is in [accuracy](accuracy.md).

***New in 0.2.6 and, like everything since 0.2.1, never run on a device.** On a processor, with a tiny test model, the files hold
bit for bit what the model gives in one pass over the whole text.*

## In short

```sh
moe logits --model "$MODEL" --device-profile radeon-8060s --kernel-cache "$CACHE" \
  --input sequences.jsonl --out logits/fast
```

Stop the server first: the command loads the model itself.

- **It goes the way of the server.** What stands before the first position is read as a prompt, all but its last token. That token and
  all that follow are computed one by one on the path that writes answers, with your next token instead of a drawn one.
- **The options are those of `moe serve`** for weights, kernels and memory: `--accuracy`, `--prompt-weights`, `--max-context`,
  `--grow-context`, `--device-profile` with a profile file. To measure with all switches for speed, name
  `scripts/radeon-8060s-all-0.3.3.json` as the profile (with another version the file with its number).
- **The weights are those you asked for, or it is an error.** A server answers with the usual weights as long as the file of
  `--accuracy fast` is missing. This command makes the file first (that can take an hour; `moe prepare` does it beforehand).
- **It goes on after an interruption.** Finished files stay, the same call computes the rest. With other options, another version or
  another input the directory is refused, so that two measurements never mix. That holds for weight files that were replaced,
  copied or moved since, too.

## The input

One JSON object per line, or one JSON array of them:

```json
{"ids": [1, 4380, 1261, 2587], "positions": [2, 3, 4]}
```

| Field | Meaning |
|---|---|
| `ids` | The token ids of a sequence, exactly as they are to be read. Nothing is added: if it should begin with `<s>` (id 1), put it there |
| `positions` | Ascending numbers from 1 to the number of tokens. For `P` you get the logits after the first `P` tokens: the prediction of `ids[P]`, counted from 0. Without the field: all of them |

Other fields are ignored. Every sequence begins with an empty memory. The first position decides how much is read as a prompt:
prompts of fewer than 32 tokens are read on the path that writes.

## The output

| File | Content |
|---|---|
| `window-000.f32`, `window-001.f32`, … | one file per sequence, in the order of the input: a matrix without a header, one row per position, one column per token id, 32-bit floats, little-endian |
| `manifest.json` | `complete`, the `positions`, number of rows and SHA-256 of each file, and under `settings` what was measured: version, backend, driver, profile, weights with the hash of their recipe, names and sizes of the model files, a fingerprint and the times of each, SHA-256 of the input |

The values are raw logits, before temperature and any filter. For this model a row has 262,144 values, so it takes 1 MiB;
10,240 rows are 10.7 GB. The command checks before loading whether they fit, and leaves 1 GB free.

`moe check "$MODEL"` compares the model files with their published checksums.

## Compare two of them

The mean KL divergence in nats, with NumPy. The first directory is the reference:

```python
import json, sys
import numpy as np

def rows(directory):
    manifest = json.load(open(f"{directory}/manifest.json"))
    assert manifest["complete"], f"{directory} is not complete"
    vocab = manifest["settings"]["vocab"]
    for w in manifest["windows"]:
        yield w["positions"], np.memmap(f"{directory}/{w['file']}", "<f4", "r", shape=(w["rows"], vocab))

def log_softmax(x):
    x = x.astype(np.float64)
    x -= x.max()
    return x - np.log(np.exp(x).sum())

one, other = list(rows(sys.argv[1])), list(rows(sys.argv[2]))
assert len(one) == len(other), "another number of sequences"
kl, same = [], []
for (at, p), (at_q, q) in zip(one, other):
    assert at == at_q, "other positions"
    for a, b in zip(p, q):
        a, b = log_softmax(a), log_softmax(b)
        kl.append((np.exp(a) * (a - b)).sum())
        same.append(a.argmax() == b.argmax())
print(f"{len(kl)} positions, KL {np.mean(kl):.6f}, median {np.median(kl):.6f}, "
      f"largest {np.max(kl):.4f}, same best token {100 * np.mean(same):.2f} %")
```

**To compare two switches, keep the weights the same:** name one `--accuracy` for both, for example `plain`. If a switch should change
no bit, compare the `sha256` of the files in the two `manifest.json` instead: they have to be equal.

**The reference** has to come from somewhere:

- Another engine that computes the published weights exactly and can write its logits, with the same token ids.
- MoE itself on the processor: the same command with `--backend reference --tier exact` in place of the profile. That is the model as
  [accuracy.md](accuracy.md#the-two-sides) describes it. It is a simple program and slow, and how long it takes with the real
  model is not measured; begin with a few positions.

## How to read the result

- **Find out first how far the reference is from itself.** Read the same text in other pieces, or on another backend: sums are
  rounded in another order then. One [published reference](accuracy.md#computed-the-texts-and-the-reference-of-strixjrebnl) for this model
  moved by 0.0015 that way. Smaller differences between two engines say nothing.
- **Ask which weights the reference reads.** The published files hold most dense matrices in BF16 with scales for FP8. Using the BF16
  values as they are, or rounding them to the FP8 grid first as MoE does, makes a difference of about 0.003.
- **Give the uncertainty over texts, not over positions.** The positions of one text are not independent.
- **A mean hides single bad positions.** Look at the largest value too.
- **Always name the version, `--accuracy`, and the profile.** They are in `manifest.json`.

What this way does not show, because it computes one conversation without drafts:

- Passes with drafts have several rows, and their kernels add in another order. `--rows 4` computes four tokens per pass, as a
  verified draft of three does.
- `--copy-blocks`, which checks long copied passages on the path of prompts, has no effect here.
- Several users at the same time.
