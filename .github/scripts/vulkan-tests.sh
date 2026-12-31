#!/usr/bin/env bash
# Run one part of the Vulkan tests on a software device (lavapipe).
#
# Usage: vulkan-tests.sh <part>
#
# Used by the job `vulkan` of ci.yml and by validation.yml, so that both run the same tests.
# The parts are split by the name of the test file; ci.yml describes them. Every test file
# belongs to exactly one part, a new one lands in a part by its name.
#
# The part `bounds` is another one: programs that belong to the other parts too, and that
# lavapipe survives when the validation layer has instrumented their kernels. validation.yml
# says why it is not all of them.
#
# Without a device or without glslc the tests of moe-vk print a line that starts with SKIP
# (followed by the name of the test, or by a colon) and pass. Where this script runs both
# are installed, so such a line is an error, except for the tests that need buffers of a
# real model, of matrix products lavapipe does not have, and of 32 lanes (it has 8). Those
# run on the device of the profile only.
set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "usage: $0 <part>" >&2
  exit 2
fi
PART="$1"

export FORBID='^SKIP[ :]'
export ALLOW_MISSING=MOE_NANO_SYNTH_DIR
export ALLOW_SKIP='^SKIP ((nano_shape_prefill_equals_the_write_path|nano_shape_g_slice_128_prefill_equals_the_write_path|a_chunk_of_2048_runs_in_a_few_dozen_submissions): no usable Vulkan device \(device capability missing: buffer-256-mib: [^;]*\)|slices_of_128_match_the_twin_in_the_real_widths: MOE_NANO_SYNTH_DIR is not set|(the_matrix_instruction_multiplies_known_numbers|the_matrix_kernels_match_the_reference_and_repeat): device capability missing: the matrix kernels need 16 x 16 x 16 products of FP16 with sums in f32|(waves_of_fp8|waves_that_load_ahead)_match_the_twin: subgroups of at least 32 lanes \(the device has 8\))$'

targets=()
package=moe-vk
if [ "$PART" = kernels ]; then
  targets+=(--lib)
elif [ "$PART" = bounds ]; then
  targets+=(--lib)
  for name in commit_full compact_experts direct_kv draft_window fuse_forms gdp_mathfn live_prompts \
    live_rows live_units load_limits prefill_f16 prompt_pages submission_guard tables_ahead unfinished_work; do
    targets+=(--test "$name")
  done
elif [ "$PART" = engine ]; then
  package=moe-engine
  export RUST_TEST_THREADS=1 MOE_VK_CHECK_BARRIERS=1
fi
for file in crates/"$package"/tests/*.rs; do
  name="$(basename "$file" .rs)"
  case "$package/$name" in
    moe-engine/*_vk) part=engine ;;
    moe-engine/*) part=none ;;
    moe-vk/variant3* | moe-vk/variant4*) part=variants-trunk ;;
    moe-vk/vision*) part=pictures ;;
    moe-vk/grow | moe-vk/draft_window | moe-vk/joined_draft | moe-vk/index_coop | moe-vk/index_sieve) part=long ;;
    moe-vk/v*) part=variants-expert ;;
    moe-vk/k*) part=choice ;;
    moe-vk/prefill_gdp* | moe-vk/prefill_f16* | moe-vk/pvariant*) part=prefill-kernels ;;
    moe-vk/p*) part=prefill ;;
    moe-vk/backend_*) part=backend ;;
    *) part=kernels ;;
  esac
  if [ "$part" = "$PART" ]; then
    targets+=(--test "$name")
  fi
done
if [ "${#targets[@]}" -eq 0 ]; then
  echo "no test target for part $PART" >&2
  exit 2
fi
echo "part $PART: ${targets[*]}"
bash .github/scripts/test-no-skips.sh cargo test --locked --no-fail-fast -p "$package" "${targets[@]}" -- --show-output
