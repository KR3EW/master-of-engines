#!/usr/bin/env bash
# Say whether the parts of the starts with the device profile are together all of them.
#
# Usage: join-start-parts.sh <number of parts> <number of users>... < <lines of the parts>
#
# Each part of moe-cli/tests/rehearse.rs (MOE_REHEARSE_PART=K/N) prints two lines
#
#   rehearsed K/N, users U, starts <digest of the list>: <digits>
#   rehearsed K/N, users U, switching <digest of the list>: <digits>
#
# with one digit for every entry of the list of all starts for U users: 1 if this part went
# through it. This fails unless for every number of users every part is there exactly once, all
# parts had the same list, and every entry was gone through by exactly one part. Every number of
# users has to have as many starts as the others.
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "usage: $0 <number of parts> <number of users>..." >&2
  exit 2
fi
parts="$1"
shift

awk -v parts="$parts" -v users="$*" '
  function wrong(text) { print "error: " text > "/dev/stderr"; failed = 1; exit 1 }
  BEGIN {
    numbers = split(users, user, " ")
    for (i = 1; i <= numbers; i++) expected[user[i]] = 1
  }
  /^[[:space:]]*$/ { next }
  {
    if ($0 !~ /^rehearsed [0-9]+\/[0-9]+, users [0-9]+, (starts|switching) [0-9a-f]+: [01]+$/)
      wrong("not the line of a part: " substr($0, 1, 80))
    split($2, of, /[\/,]/)
    k = of[1] + 0
    u = $4 + 0
    what = u " users, " $5
    if (of[2] + 0 != parts || k < 1 || k > parts) wrong(what ": part " k " of " of[2] ", expected " parts)
    if (!(u in expected)) wrong(what ": nobody asked for this number of users")
    if ((what, k) in seen) wrong(what ": part " k " is there twice")
    seen[what, k] = 1
    count[what]++
    if (count[what] == 1) { list[what] = $6; entries[what] = length($7) }
    if (list[what] != $6 || entries[what] != length($7)) wrong(what ": the parts had different lists")
    for (i = 1; i <= length($7); i++) if (substr($7, i, 1) == "1") times[what, i]++
  }
  END {
    if (failed) exit 1
    for (n = 1; n <= numbers; n++) {
      line = user[n] " users:"
      for (w = 1; w <= 2; w++) {
        kind = w == 1 ? "starts" : "switching"
        what = user[n] " users, " kind
        if (count[what] != parts) wrong(what ": " count[what] + 0 " parts, expected " parts)
        for (i = 1; i <= entries[what]; i++)
          if (times[what, i] != 1) wrong(what ": entry " i " was gone through " times[what, i] + 0 " times")
        line = line " " entries[what] " " kind
      }
      first = user[1] " users, starts"
      if (entries[user[n] " users, starts"] != entries[first]) wrong(user[n] " users: another number of starts")
      print line ", each by exactly one of " parts " parts"
    }
  }
'
