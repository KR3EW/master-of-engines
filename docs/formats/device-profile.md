# Device profile format, version 0.1

A device profile says what one class of device can do and what it costs, **measured, not assumed**: how fast it
reads memory, what a kernel launch and a round trip with the CPU cost, how fast it multiplies matrices, how much a
further row in a pass costs, its power limit, its drivers and its known traps. The engine plans and the cost gate
decides from these numbers instead of constants in the code, and the leaderboard computes the bandwidth bound of a
result from the read bandwidth. Someone with the same device can start from a shared profile.

- Schema: [leaderboard/schema/device-profile-0.1.schema.json](../../leaderboard/schema/device-profile-0.1.schema.json)
  (JSON Schema 2020-12, unknown fields are rejected).
- Validator: `python3 leaderboard/tools/validate_formats.py <file>` (Python standard library only).
- Example (synthetic, not a measurement): [examples/example-device-profile.json](examples/example-device-profile.json).
- A result file carries a short form of it in `device_profile` (read bandwidth, method, power limit, driver); see
  [leaderboard/README.md](../../leaderboard/README.md#format-03).

**A profile describes a class of machines, never one machine.** It has no field for serial numbers, host names,
user names, network addresses or paths, and the validator rejects any string that looks like one (the same
patterns as for result files) and any field named like one.

> Status: format only. No program writes this file yet. It is not the file `moe serve --device-profile` takes: that one holds
> the settings of the engine, see the [Radeon 8060S profile](../device-profile.md).

## Fields

| Field | Mandatory | Content |
|---|---|---|
| `format`, `format_version` | yes | `moe-device-profile`, `0.1` |
| `class_id` | yes | Hardware class as in result files, for example `amd-strix-halo-128g` |
| `measured_utc` | yes | When the measurements were taken, truncated to the hour |
| `tool` | yes | `name`, `version`, optionally `commit` of the program that measured |
| `device` | yes | `vendor`, `model`, optionally `compute_units`; `memory`: `total_gib`, `shared` (CPU and GPU use the same memory), optionally `type`, `bus_bits`, `speed_mts`, `theoretical_gb_s` (bus width times transfer rate) |
| `software` | yes | `backend` (for example `vulkan`), `drivers` (name and version), optionally `os`, `kernel` (release string only), `api_version` |
| `power` | no | `limit_w`, `source` (`measured` or `declared`), optionally `profile` |
| `memory_read` | yes | Read bandwidth per size of the data read: `bytes` and `gb_s` (10^9 bytes per second, median of the repetitions), sizes ascending. The largest value is the one used for bounds. |
| `memory_read_method` | no | Name of the program or kernel that measured the read rate |
| `dispatch` | no | `launch_us`: cost of one more kernel launch inside one submission; `sync_us`: one round trip with the CPU (submit and wait) |
| `matrix_rate` | no | Per number `format`: measured `tflops` of matrix products |
| `row_cost` | no | Time of a pass with `rows` rows relative to one row (`relative_time`), for the weights of one model: what drafting and several conversations per pass cost |
| `memory_available_gib` | no | Memory free for the engine when the profile was measured |
| `tuning_file` | no | `name` and `sha256` of the file with the best kernel parameters for this device, driver and kernel shape |
| `pitfalls` | no | Known traps of this device and driver, each an `id` and a short `text` (for example a size limit per buffer) |
| `notes` | no | Short plain text |

## The bound computed from it

For a model card with `bytes_per_token` (bytes of weights read per generated token), the bandwidth bound of one
conversation with one token per pass is

    bound [tokens/s] = max(memory_read[].gb_s) × 10^9 / bytes_per_token

The `memory_read_gb_s` of a result file is this largest value. It is the rate if reading the weights were the only
cost; drafting several tokens per pass or storing the weights
more compactly can exceed it. See the [methodology](../methodology.md#the-three-numbers-next-to-the-long-generation-rate).

## Rules the validator checks beyond the schema

- `measured_utc` is a real date and not in the future.
- Read sizes are distinct and ascending; a read of 64 MiB or more is not faster than `theoretical_gb_s` (plus 5 %).
  Smaller reads may be, because caches serve them.
- Row counts, matrix formats, pitfall identifiers and driver names are unique.
- `memory_available_gib` does not exceed the memory of the device.
