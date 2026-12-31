#!/usr/bin/env bash
# Prove that a run under the validation layer goes red, before the real tests rely on it.
#
# Usage: validation-canaries.sh <sync | bounds>
#
# Runs the programs of crates/moe-vk/tests/validation_layer.rs, each in a process and with a
# log of its own, and judges the logs exactly as those of the real tests are judged: the one
# with the mistake has to be refused for that mistake and for nothing else, its healthy twin
# has to pass. Expects the environment of the check in question (validation.yml).
set -euo pipefail

case "${1:-}" in
  sync)
    canary=canary_read_without_a_barrier
    expect='SYNC-HAZARD-READ-AFTER-WRITE: canary-write -> canary-copy'
    ;;
  bounds)
    canary=canary_read_behind_the_end
    expect='VUID-vkCmdDispatch-storageBuffers-06936: .*'
    ;;
  *)
    echo "usage: $0 <sync | bounds>" >&2
    exit 2
    ;;
esac

logs="$(mktemp -d)"

# run <test> <report arguments...>
run() {
  local name="$1"
  shift
  echo "== $name"
  # The check of the crate itself would refuse the list without the barrier first.
  MOE_VK_VALIDATION_LOG="$logs/$name.jsonl" MOE_VK_CHECK_BARRIERS=0 \
    cargo test --locked -p moe-vk --test validation_layer -- --ignored --exact "$name" \
    | tee "$logs/$name.txt"
  grep -q '^test result: ok. 1 passed' "$logs/$name.txt"
  python3 .github/scripts/validation_report.py "$@" "$logs/$name.jsonl"
}

run healthy_read_behind_a_barrier
run "$canary" --expect "$expect"
echo "canaries: the check '$1' notices its mistake and nothing else"
