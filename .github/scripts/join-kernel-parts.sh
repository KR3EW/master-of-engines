#!/usr/bin/env bash
# Say whether the parts of the walk over all kernels are together the whole walk.
#
# Usage: join-kernel-parts.sh <number of parts> <list of modules> < <lines of the parts>
#
# Each part of moe-cli/tests/kernel_sources.rs (MOE_KERNEL_PART=K/N) prints a line
#
#   kernel part K/N: <settings> of <all settings> settings, made <digits>
#
# with one digit for every generator key of every listed module, 1 if the part made it. This
# fails unless every part is there exactly once, their settings add up to all settings, and
# every digit is 1 in some part. The parts themselves have checked that what they made is as
# listed; so together they say what the test says without parts.
set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "usage: $0 <number of parts> <list of modules>" >&2
  exit 2
fi

modules="$(grep -c '\.spv ' "$2")"
awk -v parts="$1" -v modules="$modules" '
  function wrong(text) { print "error: " text > "/dev/stderr"; failed = 1; exit 1 }
  /^[[:space:]]*$/ { next }
  {
    if ($0 !~ /^kernel part [0-9]+\/[0-9]+: [0-9]+ of [0-9]+ settings, made [01]+$/)
      wrong("not the line of a part: " substr($0, 1, 80))
    split($3, of, /[\/:]/)
    k = of[1] + 0
    if (of[2] + 0 != parts || k < 1 || k > parts) wrong("part " k " of " of[2] ", expected " parts)
    if (k in seen) wrong("part " k " is there twice")
    seen[k] = 1
    count++
    walked += $4
    if (count == 1) { all = $6; digits = length($9) }
    if ($6 != all || length($9) != digits) wrong("the parts are not of the same version")
    for (i = 1; i <= digits; i++) if (substr($9, i, 1) == "1") made[i] = 1
  }
  END {
    if (failed) exit 1
    if (count != parts) wrong(count + 0 " parts, expected " parts)
    if (walked != all || all == 0) wrong(walked " settings in the parts, " all " in all")
    if (digits < modules) wrong(digits " generator keys for " modules " modules")
    for (i = 1; i <= digits; i++) if (!(i in made)) missing++
    if (missing) wrong(missing " of " digits " generator keys were made by no part")
    print parts " parts, " all " settings, all " digits " generator keys of " modules " modules"
  }
'
