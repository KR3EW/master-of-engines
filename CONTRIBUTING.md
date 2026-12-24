# Contributing

Thanks for your interest. The project is at a very early stage; the rules below already apply.

## Ways to contribute

| You have | Where it goes |
|---|---|
| An idea, a technique, a paper, a model or hardware you would like to see supported | Issue form **Idea or feature request** |
| A bug: a crash, wrong output, behaviour that differs from the documentation | Issue form **Bug report** |
| A benchmark result | Pull request that adds one file under `leaderboard/results/`, or the issue form **Benchmark submission**. See [leaderboard/README.md](leaderboard/README.md). |
| Doubts about a published result | Issue form **Benchmark dispute** |
| A question, or thoughts on methodology and hardware classes | [Discussions](https://github.com/KR3EW/master-of-engines/discussions) |
| A security problem, a leaked credential or private data in the repository | Private report, see [SECURITY.md](SECURITY.md). Never a public issue. |

Ideas, bug reports and benchmark results are very welcome and need no prior agreement.

**Code contributions: please open an issue first.** Describe what you want to change and wait for an answer before you
write a pull request. The engine is written under a strict clean-room policy and its design is still moving, so an
unannounced code pull request may be declined even if the code is good, or its idea may be implemented again from
scratch instead of being merged. Small documentation fixes are fine without an issue.

Please follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Clean room

MoE is written from scratch. Do not submit code copied or translated from other inference engines or libraries, even
if their license would allow it. Describing a technique in an issue and linking to a paper or public documentation is
welcome. If you have read another engine's source closely, say so in your pull request.

## No secrets, no private data

Never commit API keys, tokens, passwords, private IP addresses, host names, user names or home directory paths.
Benchmark submissions come from the `moe-bench` tool, which is designed not to collect such data (see
[docs/bench-privacy.md](docs/bench-privacy.md)). Use
placeholders such as `<server-ip>` in documentation.

## Commits

- [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `perf:`, `docs:`, ...).
- One logical change per commit. Performance claims come with numbers and the command that produced them.
- Benchmark result files use the type `data:`.

## Before you open a pull request

The CI runs the following; run it locally first.

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo deny check                      # licenses, advisories, banned crates (needs cargo-deny)
```

Some tests need a tiny public test model (about 68 MB). Without it they skip themselves and say so. To run them:

```sh
bash .github/scripts/fetch-tiny-model.sh /path/to/tiny-model     # downloads and verifies checksums
export MOE_TINY_MODEL_DIR=/path/to/tiny-model
```

If you changed something under `leaderboard/`:

```sh
python3 -m unittest discover -s leaderboard/tools/tests -t leaderboard/tools
```

The CI also runs the tests of `moe-vk` on a software Vulkan device (lavapipe, Linux) with the tiny test model;
locally they need a Vulkan driver and `glslc` (see [crates/moe-vk/README.md](crates/moe-vk/README.md)).
What that device cannot run is listed under
[Not covered by the CI](docs/device-profile.md#not-covered-by-the-ci).

New dependencies need a permissive license (MIT, Apache-2.0, BSD, ISC, Unicode, Zlib) and a reason. Machine-learning,
tokenizer and model-format libraries are not accepted: writing that code is the point of the project. `deny.toml`
checks both.

Pull requests from outside run in CI with a read-only token and without secrets, and a maintainer has to approve the
run first.

## Benchmarks

Speed numbers without an accuracy number are not accepted. Every result states the deviation from the reference
model alongside tokens per second.

How results are measured is described in [docs/methodology.md](docs/methodology.md), what a result file contains and
never contains in [docs/bench-privacy.md](docs/bench-privacy.md), and how results are submitted, reproduced and
disputed in [leaderboard/README.md](leaderboard/README.md). Result files are dedicated to the public domain under
CC0 1.0.


## License

By contributing you agree that your contribution is licensed under Apache-2.0. Benchmark result files under
`leaderboard/results/` are the exception: they are dedicated to the public domain under CC0 1.0, see
[leaderboard/LICENSE](leaderboard/LICENSE).
