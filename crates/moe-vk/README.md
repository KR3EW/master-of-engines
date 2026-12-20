# moe-vk

Vulkan compute foundation of the MoE engine: device and capability check,
memory arenas, pre-recorded command sequences, a kernel generator, and the
first verified kernels (dense product, routed-expert block with and without
skipping of zero columns) for 1 to 8 rows per pass.

Only core Vulkan 1.2 is used. The crate runs on RADV, on software Vulkan
(lavapipe) and on MoltenVK.

## Layout

| Module | Content |
|---|---|
| `device` | device selection, capability check list, buffers, pipelines, pipeline cache, replay of recorded sequences with wall-clock timing |
| `arena` | layout plan for buffers below 4 GiB (a tensor may span buffers, cut between whole units), upload modes |
| `seq` | planning: stages are cut into chunks and packed into submissions below the time budget; dispatches take their counts from a control buffer |
| `kernelgen` | GLSL kernels assembled from format decoders, product skeletons and plan parameters; one key per kernel |
| `compile`, `kernels` | GLSL to SPIR-V through `glslc` at run time, cached in memory and on disk; pipelines cached by key |
| `dense`, `expert` | host side of the kernels |
| `pack`, `expert_ref` | storage layouts and scalar CPU references (element decoding by `moe-format`) |
| `tune` | grid search over plan parameters, persistent store keyed by device, driver, power mode and kernel form |
| `selftest`, `synth` | self test against the references, short measurements, synthetic data |
| `counters` | weight bytes read, dispatches, submissions and their durations |

## Rules built in

* No submission is planned above 0.3 s (configurable); longer work is split
  along its unit axis. A submission measured above the abort limit (1 s)
  stops the run with an error.
* Buffers stay below 4 GiB.
* A pass is recorded once per shape and replayed; it runs against the live
  number of rows and items, never against the capacity.
* Weights can be uploaded so that the device, not the CPU, wrote or touched
  the pages last (`UploadMode`).
* The order of summation of a kernel depends on format, shape and its
  summation parameters only. A row gives the same bits alone and in any
  bundle; the zero-skipping down-projection gives the same bits as the dense
  one.

## Build and test

Building needs neither a Vulkan device nor a shader compiler.

```sh
cargo test -p moe-vk
```

Tests that need a device or `glslc` skip themselves with a `SKIP` line.
To run them:

* macOS: `brew install molten-vk vulkan-loader shaderc`
* Debian/Ubuntu: `apt-get install glslc libvulkan1 mesa-vulkan-drivers`
  (the last one provides lavapipe, a software device)

Environment: `MOE_VULKAN_LIB` (path of the loader library), `MOE_VK_DEVICE`
(device index), `GLSLC` (compiler program), `MOE_VK_CACHE_DIR` (SPIR-V cache
used by the tests; a filled cache replaces the compiler).

## Self test and short measurement on a device

```sh
cargo run --release -p moe-vk --example vk_selftest -- --out report.json
cargo run --release -p moe-vk --example vk_selftest -- \
    --full --dense-rows 9216 --copies 16 --experts 512 --rounds 9 \
    --zero-share 0.88 --tune --tune-store tune.json --cache-dir /path/to/cache
```

The program prints the capability check list, checks every kernel against
the CPU reference, then measures weight gigabytes per second per kernel and
row stage. The report is JSON and contains no host names or paths.
Exit code 0: all checks passed; 1: a check failed or a safety stop; 2: no
usable device or no shader compiler.
