# Benchmark data

Scenario definitions and task texts of the benchmark tool `moe-bench` (crate `crates/moe-bench`). They are data, not
code, and are compiled into the binary so that the tool measures the same thing everywhere. How the numbers are taken
is described in [docs/methodology.md](../docs/methodology.md).

| Path | Content |
|---|---|
| `suite.json` | The scenarios: kind, nominal prompt size, generated tokens, sampling preset, sets, and the mapping to the scenario ids of the leaderboard format. Also the seed, the sampling presets and the noise limits. |
| `tasks.json` | The task texts in English and German: continue a text, read a text, prose, code, extract with quotes, copy word for word, follow-up turns, the prompt of the deterministic run. |
| `system/agent-system.en.md`, `system/agent-system.de.md` | A long system text in the style of an agent's operating handbook (rules, a tool catalogue, procedures, tables, questions, a glossary). About 18,000 tokens; the exact count depends on the tokenizer of the model under test. |
| `tools/generate_system_text.py` | Generates the two system texts from word lists with a fixed seed. `--check` fails if the files differ. |

Everything here was written for this project. Nothing is taken from another benchmark, book, website or model output.
The workshop, its assistant and every name in the texts are invented.

Changing any of these files changes what is measured. That needs a new `suite_version`.

```sh
python3 bench/tools/generate_system_text.py --check
cargo run -p moe-bench -- list
```
