#!/usr/bin/env bash
# Run a test command and fail if a test skipped itself because something was missing.
#
# Usage: [ALLOW_MISSING="VAR ..."] [FORBID="<extended regex>"] [ALLOW_SKIP="<extended regex>"]
#        test-no-skips.sh <command> [args...]
#
# Tests that need a model directory read it from an environment variable and return early
# with a hint that names the variable when it is not set ("skipped: MOE_TINY_MODEL_DIR is
# not set"). Locally that is convenient. In CI it would turn a missing download into a
# green run that tested nothing, so here such a hint is an error.
#
# - The command runs with its output shown and recorded. Its own failure is kept.
# - A recorded line that contains "skip" in any spelling and the name of a MOE_ variable
#   fails the run, unless every MOE_ variable in that line is listed in ALLOW_MISSING
#   (variables that another job provides).
# - A recorded line that matches FORBID fails the run as well (for hints without a
#   variable name), unless it also matches ALLOW_SKIP (the few tests a job can not run,
#   named exactly); such lines are listed.
#
# Pass `-- --show-output` to `cargo test`: the test harness hides what passing tests
# print, and most hints are printed by tests that then pass.
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "usage: $0 <command> [args...]" >&2
  exit 2
fi

log="$(mktemp)"
trap 'rm -f "$log"' EXIT

status=0
"$@" 2>&1 | tee "$log" || status=$?

# Only plain characters reach the summary: test output is not trusted text.
plain() {
  printf '%s' "$1" | tr -c 'A-Za-z0-9 ._:,()/=-' '?' | cut -c 1-200
}

skipped=0
while IFS= read -r line; do
  [ -n "$line" ] || continue
  allowed=1
  for name in $(printf '%s\n' "$line" | grep -oE 'MOE_[A-Z0-9_]+' | sort -u); do
    case " ${ALLOW_MISSING:-} " in
      *" $name "*) ;;
      *) allowed=0 ;;
    esac
  done
  if [ "$allowed" -eq 0 ]; then
    echo "error: a test skipped itself: $(plain "$line")" >&2
    skipped=$((skipped + 1))
  fi
done < <(grep -aE '[Ss][Kk][Ii][Pp].*MOE_[A-Z0-9_]+' "$log" || true)

if [ -n "${FORBID:-}" ]; then
  while IFS= read -r line; do
    [ -n "$line" ] || continue
    echo "error: a test skipped itself: $(plain "$line")" >&2
    skipped=$((skipped + 1))
  done < <(grep -aE -- "$FORBID" "$log" | { if [ -n "${ALLOW_SKIP:-}" ]; then grep -avE -- "$ALLOW_SKIP"; else cat; fi; } || true)
  if [ -n "${ALLOW_SKIP:-}" ]; then
    while IFS= read -r line; do
      [ -n "$line" ] || continue
      echo "allowed skip: $(plain "$line")"
    done < <(grep -aE -- "$FORBID" "$log" | grep -aE -- "$ALLOW_SKIP" || true)
  fi
fi

if [ "$status" -ne 0 ]; then
  echo "error: the command failed with status $status" >&2
  exit "$status"
fi
if [ "$skipped" -ne 0 ]; then
  echo "error: $skipped skip hint(s) in the output; in CI every test must really run" >&2
  exit 1
fi
echo "no test skipped itself"
