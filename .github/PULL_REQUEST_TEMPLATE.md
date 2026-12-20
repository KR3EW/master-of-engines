_Thank you for contributing. Code changes are discussed in an issue before a pull request is opened; please link
that issue. Result files and small documentation fixes need no issue. Replace the lines in italics with your text._

## What does this change?

_One or two sentences. Link the issue, for example "Closes #123"._

## Kind of change

- [ ] Benchmark result (only adds files under `leaderboard/results/`)
- [ ] Documentation
- [ ] Code (discussed in issue #…)
- [ ] CI, tooling or repository settings

## Checklist

- [ ] **Clean room:** this pull request contains no code copied or translated from another inference engine or library. If I have read another engine's source closely, I say so below.
- [ ] **No private data:** no keys, tokens or passwords, no private IP addresses, host names, user names or home-directory paths, neither in files nor in commit messages.
- [ ] **Tests:** `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings` and `cargo test --workspace` pass locally (code changes only).
- [ ] **New dependencies:** none, or each one is named below with its license and purpose.
- [ ] **Commits** follow Conventional Commits (`feat:`, `fix:`, `perf:`, `docs:`, …).
- [ ] **Performance claims** come with numbers, the accuracy next to the speed, and the command that produced them.

## For benchmark results

- [ ] The file is the unmodified output of the benchmark tool, and `submission.github` is my account.
- [ ] This pull request changes nothing outside `leaderboard/results/`.
- [ ] I dedicate the result file to the public domain under CC0 1.0 (`leaderboard/LICENSE`).

## Notes for the reviewer

_Anything else: prior reading of other engines, open questions, how you tested._
