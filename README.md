# MoE - Master of Engines

An inference engine built for one thing: running Mixture-of-Experts language models as fast as the hardware allows.

> **Status: pre-alpha.** Work in progress. Version 0.1 has not been released yet.

## Goals

- **Speed first.** Every design decision is judged by tokens per second on real hardware.
- **MoE only.** No dense models. The engine is shaped around expert routing and what that means for memory traffic.
- **Bring the public checkpoint.** MoE loads the weights the model vendor (or the community) already publishes.
  Nobody should have to host or download an engine-specific repack.
- **Honest numbers.** The fastest mode is the default, and its deviation from the reference model is always measured
  and reported next to the speed. A community-verified leaderboard lives in this repository.
- **Start narrow, stay open.** First target: AMD Strix / Strix Halo / Gorgon class machines with unified memory.
  First model: Mistral 5 Nano. The backend and model interfaces are kept open for more hardware and models.

## Clean-room policy

MoE is written from scratch. Other engines are a source of ideas, not of code. Contributions must not contain code
copied from other projects, regardless of their license. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Apache-2.0, see [LICENSE](LICENSE).
