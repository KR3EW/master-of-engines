# MoE evaluation corpus

Texts for measuring how far a backend or precision tier deviates from the reference
(`docs/accuracy.md`). The corpus is small on purpose: it has to run on a slow scalar reference,
and it has to be the same for everyone.

## Licence

Everything in this directory is dedicated to the public domain under
[CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/). All texts were written
for this project. They contain no third-party text, no private data and no real persons; names
of people, places, vessels, shops and products are invented.

## What is in it

| Directory | Files | Content |
|---|---:|---|
| `prose-de/` | 5 | German prose: story, portrait, letter, news report, essay |
| `prose-en/` | 5 | English prose: story, description, essay, news report, memoir |
| `technical/` | 6 | Explanatory technical text, three German and three English |
| `chat/` | 5 | Conversations with a system message; one with tool calls |
| `code/` | 8 | Source code in Rust, Python, C and TypeScript, two files each |
| `structured/` | 4 | JSON data, a tool-calling exchange, JSON lines, a JSON schema |
| `tables/` | 4 | Markdown with tables, lists, check boxes, code fences |
| `numbers/` | 4 | Arithmetic with worked steps, unit conversions, a cash report, number tables |
| `mixed/` | 4 | German and English mixed, a four-language phrase book |
| `long/` | 3 | Long texts for context effects (see below) |

Regular texts have roughly 300 to 800 words. The three long texts:

- `long/01-muehle.txt`: a German story in twelve chapters with recurring persons, objects and
  amounts (about 1,400 words).
- `long/02-logbook.txt`: an English harbour logbook with 120 entries; every entry refers back to
  the previous call of the same vessel, and summaries and an index repeat facts from far above
  (about 4,400 words).
- `long/03-inventar.md`: a German inventory with 110 items, a log of 90 moves and the resulting
  room lists (about 4,100 words).

The last two are produced by `../tools/make_long_texts.py` from invented names and a fixed
pseudo-random sequence; running the script again gives the same bytes. All other files were
written by hand. The code files are reading material for a model, not part of any build; they
are not compiled or tested here.

## Sets

| Set | Files | Use |
|---|---:|---|
| `small` | 12 | Continuous integration and slow references: one or two texts of every category, no long text |
| `full` | 48 | Published numbers |

A result always names the set and its digest.

## Manifest and integrity

`manifest.json` lists every file with size, word count and SHA-256, and every set with its
**set digest**: the SHA-256 over the lines `<sha256 of file>  <path>\n` of the files of the set,
in manifest order (ascending path). The set digest is the `corpus_sha256` of a result.

`moe-eval` refuses to load a set if any file differs from the manifest. Files are stored with
LF line endings and without conversion (`.gitattributes`).

Changing a text changes every number measured on it. If a text must change, bump `revision`
in the manifest and rewrite the hashes:

```sh
cargo run -p moe-eval --example corpus_manifest -- eval/corpus --refresh
```

Without `--refresh` the same command only verifies.

## Chats

A chat is a JSON document `{"messages": [...]}` with `role`, `content` and optional `tool_calls`.
With a model's tokenizer file `moe-eval` encodes it the way the model sees a conversation (for
Mistral 5 Nano the prompt format v15 with its control tokens). Without one, it flattens the chat
into a neutral transcript (`<role>` on a line, the content, one line of JSON per tool call).

## Tokens

The manifest counts bytes and words, not tokens: the token count depends on the tokenizer of the
model. As a rule of thumb the full set is some tens of thousands of tokens.
