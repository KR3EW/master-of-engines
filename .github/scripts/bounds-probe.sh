#!/usr/bin/env bash
# Look at why lavapipe crashes with instrumented kernels. This is no check and never fails.
#
# Usage: bounds-probe.sh
#
# Runs three programs that died of SIGSEGV under the check `bounds`: as they are, with a much
# larger stack for every thread (those of Rust and those of the driver), and once under gdb for
# the place of the crash. Expects the environment of that check (validation.yml).
set -uo pipefail

export MOE_VK_VALIDATION_LOG="${RUNNER_TEMP:-/tmp}/bounds-probe.jsonl"
STACK_KIB=262144

sudo apt-get install --yes --no-install-recommends gdb > /dev/null || echo "no gdb"

for name in dense attn_synth gdp_kernels; do
  program="$(cargo test --locked -p moe-vk --test "$name" --no-run --message-format=json \
    | jq -r 'select(.profile.test == true and .executable != null) | .executable' | tail -n 1)"
  echo "== $name: $program"
  cd crates/moe-vk || exit 0
  timeout 600 "$program" --test-threads=1 > /dev/null 2>&1
  echo "PROBE $name, stack as it is: status $?"
  (
    ulimit -s "$STACK_KIB" || echo "the limit of the stack cannot be raised"
    RUST_MIN_STACK=$((STACK_KIB * 1024)) timeout 600 "$program" --test-threads=1 > /dev/null 2>&1
    echo "PROBE $name, stack of $STACK_KIB KiB: status $?"
  )
  # shellcheck disable=SC2016 # $rip is a register of gdb.
  timeout 600 gdb -batch -ex run -ex 'info registers rip rsp' -ex 'x/i $rip' -ex 'bt 25' -ex 'bt -8' \
    --args "$program" --test-threads=1 2>&1 | tail -n 60
  cd ../..
done
echo "== kernel log"
sudo dmesg | grep -i segfault | tail -n 20
exit 0
