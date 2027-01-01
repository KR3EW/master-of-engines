# Contributing

Thanks for your interest. The project is young, and the most useful thing right now needs no code: **if you have a Strix Halo
machine with 128 GB, [help us test](docs/help-us-test.md).**

## Ways to contribute

| You have | Where it goes |
|---|---|
| An idea, a technique, a paper, a model or hardware you would like to see supported | Issue form **Idea or feature request** |
| A Strix Halo machine with 128 GB, and an hour | Issue form **Test report**, see [Help us test](docs/help-us-test.md) |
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

If you changed a document, check its links (add `--online` for web addresses):

```sh
python3 .github/scripts/check_links.py
```

If you changed something under `leaderboard/`:

```sh
python3 -m unittest discover -s leaderboard/tools/tests -t leaderboard/tools
```

The CI also runs the tests of `moe-vk` on a software Vulkan device (lavapipe, Linux) with the tiny test model;
locally they need a Vulkan driver and `glslc` (see [crates/moe-vk/README.md](crates/moe-vk/README.md)).
Without them these tests skip themselves, and cargo still counts them as passed: look for `SKIP` with `-- --show-output`.
What that device cannot run is listed under
[Not covered by the CI](docs/device-profile.md#not-covered-by-the-ci).

The workflow `validation` runs the same tests under the Khronos validation layer. It fails for everything the layer
says, except what [.github/validation-known.json](.github/validation-known.json) lists. If it is red, look at the step
"Judge what the layer said": it names the kernels, the test and the message. Repair the cause. An entry in the list is
right only if the layer is wrong, for example for two kernels that write different parts of one buffer. It names that
one pair and says why. To look at it on your own machine, install the layer and set `MOE_VK_VALIDATION_LOG` to a file.

New dependencies need a permissive license (MIT, Apache-2.0, BSD, ISC, Unicode, Zlib) and a reason. Machine-learning,
tokenizer and model-format libraries are not accepted: writing that code is the point of the project. `deny.toml`
checks both.

Pull requests from outside run in CI with a read-only token and without secrets, and a maintainer has to approve the
run first.

## Waiting in the engine

One thread serves everybody ([crates/moe-engine](crates/moe-engine/src/worker.rs)). If it waits for something that never
comes, or lets a request wait for it, nobody gets an answer and nothing is in the log. So:

**Whatever waits has somebody who surely ends the wait. If that cannot be sure, it has a time limit, and running into it is
logged.**

| Waiting | Ended by | If that never comes |
|---|---|---|
| request for a free place | the end of another request | every answer has a `max_tokens` |
| request for memory | the end of a request, or a conversation that was written to disk | looked at in every round: is the one it waits for still there? |
| request for its conversation on disk | the answer of the disk thread; every question gets one | 30 seconds of silence, then the prompt is read, with a line in the log |
| the same, behind one that stops because its client left | the disk thread, at its next page | 30 seconds of silence, then the prompt is read, with a line in the log |
| the same, for memory to put it in | the end of a request; the background gives way at once | as for the first line |
| idle conversation to be written | the answer of the disk thread | time limit, then it goes without, with a line in the log |
| paused answer | memory that comes free | the one that came last gives its memory up and is computed again; one that is alone ends with `length` |
| request in the background | nobody else is there | it waits as long as others come, and gets a pass now and then |
| long prompt that lets others pass | the others are read | at most half as long as it was read itself |
| disk thread with pages nobody takes | the worker takes them, or says that nobody wants them | stopping and giving up both say so |
| stopping the server | the answers and the disk | `MOE_SHUTDOWN_GRACE_S`, then less than two seconds for the disk |

What went wrong here before had one of three forms:

- **The one that is waited for is gone.** Do not keep only its number; look whether it is there and still on its way.
- **Two wait for each other.** The next request often sets them free, so it does not show under load. Think of the moment when
  nobody else comes.
- **Something was tried again and left a trace every time.** Whatever a try makes has to go when the try fails.

A new wait needs a line in this table and a run of `tests/interplay`. It plays random scenes with several users, a bad disk and
little memory on a clock of its own, in seconds, and the same seed gives the same run:

```sh
cargo test -p moe-engine --test interplay                                                        # what the CI runs
MOE_INTERPLAY_RUNS=20000 cargo test -p moe-engine --test interplay -- --nocapture                # before a release
MOE_INTERPLAY_WIDER=1 MOE_INTERPLAY_RUNS=20000 cargo test -p moe-engine --test interplay -- --nocapture  # and the wider scenes
MOE_INTERPLAY_FROM=126 MOE_INTERPLAY_RUNS=1 cargo test -p moe-engine --test interplay -- --nocapture  # one of them again
```

A seed of the wider scenes needs `MOE_INTERPLAY_WIDER=1` to be played again.

If you repair something it did not find, take the repair out again and extend the scenes until it does.

These scenes leave `--probe-widths` off. If you change who writes in a pass or what a pass is expected to cost, run its tests too:

```sh
cargo test -p moe-draft --test probe
cargo test -p moe-engine --test probe_widths
```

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
