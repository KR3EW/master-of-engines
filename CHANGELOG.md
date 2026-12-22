# Changelog

## 0.1.0

The first release: Mistral 5 Nano on one class of machine, from the published checkpoint.

### What it does

- `moe serve`: an HTTP server with OpenAI-compatible chat completions, streaming, reasoning
  effort and tool calls. `moe batch` runs a list of prompts, `moe generate` a single one,
  `moe inspect` shows a checkpoint.
- Reads the safetensors files of the published checkpoint as they are. No repacked download.
- The device profile `radeon-8060s` runs prompt and generation on the GPU with the weight
  tier `fast-v0`. Drafting with the prediction head of the model: every proposed token is
  verified by the model before it is given out.
- A context of up to 65536 tokens; 24576 by default. Held conversations keep their state.
- Safety on a shared GPU: no submission may run longer than 0.3 seconds, every kernel is
  checked by SHA-256 before the device is opened, and the memory plan is checked before
  weights are uploaded.
- `moe-bench` measures a server and writes result files for the leaderboard. `moe-eval`
  measures the deviation from a scalar reference.

### What it does not do

- One user at a time: the profile runs one request, others wait in a queue.
- One model: Mistral 5 Nano. Text only, no images.
- One class of GPU: AMD Radeon 8060S (Strix Halo) with the Vulkan driver RADV of Mesa
  26.3.2. The profile refuses other devices and other driver versions.
- No GGUF, no container image, no binaries for Windows or macOS.
- No output that is forced into a JSON schema.

### Known limitations

- The profile needs the kernel cache attached to this release. Most of its modules have not
  been translated again from recorded sources; `BUILD-INFO.json` in the archive counts them.
- `fast-v0` and the `device-f16` arithmetic of the prompt path deviate from the reference.
- After a held prefix whose length is not a multiple of four, reading the rest of a prompt
  can round differently from reading the whole prompt again.
- Prompt chunks of 10240 and 12288 rows have not been compared with 8192 on the full model.
- Loading takes minutes: weights are uploaded and every kernel is rehearsed before the
  server listens.
