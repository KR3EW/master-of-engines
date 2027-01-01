#!/usr/bin/env bash
# What scripts/serve.sh makes of a call, for the versions it has switches for, and whether the
# examples for the container are the same. Needs no network, no GPU, no model and no release: the
# program is a stand-in that says its version and with what it was called.
#
# usage: test-serve.sh
set -euo pipefail
export LC_ALL=C
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
W="$(mktemp -d)"
# A copy, so that no character of the way here changes how a command is written.
S="$W/scripts"
cp -R "$ROOT/scripts" "$S"
export HOME="$W/home"
unset XDG_DATA_HOME XDG_CACHE_HOME MOE_HOST MOE_QUEUE_TIMEOUT_S
M="$HOME/model"
mkdir -p "$M"
echo '{}' >"$M/params.json"
n=0

fail() {
  echo "FAILED: $*" >&2
  exit 1
}
passed() {
  n=$((n + 1))
  echo "PASSED $n: $*"
}
# An installation of this version that is none.
for version in 0.2.0 0.2.3 0.2.5 0.2.6 0.3.0 0.3.1 0.3.2 0.3.3 0.3.10; do
  at="$W/$version/v"
  mkdir -p "$at/moe-kernel-cache-radeon-8060s/kernel-cache"
  ln -s v "$W/$version/current"
  cat >"$at/moe" <<EOF
#!/bin/sh
if [ "\$1" = --version ]; then echo "moe $version"; else echo "CALLED \$*"; fi
[ -z "\$SEEN" ] || echo "\${MOE_QUEUE_TIMEOUT_S-none}" >"\$SEEN"
case "\$* $version" in "serve --help "0.[12].* | "serve --help 0.3."[01]) ;; "serve --help "*) echo "      --disk-keep-free <BYTES>" ;; esac
case "\$* $version" in "serve --help "0.[12].* | "serve --help 0.3."[012]) ;; "serve --help "*) printf '      %s\n' "--ready-switches <READY_SWITCHES>" --probe-drafts ;; esac
case "\$* $version" in "serve --help "0.[12].* | "serve --help 0.3."[012]) ;; "serve --help "*) printf '          %s\n' "are the same. Goes together with" "\\\`--copy-blocks\\\`: then more" ;; esac
EOF
  chmod +x "$at/moe"
done
use() {
  export MOE_INSTALL_DIR="$W/$1"
  kernels="--kernel-cache $W/$1/current/moe-kernel-cache-radeon-8060s/kernel-cache"
}
# Calls serve.sh, which has to end with this status: $out is its output, $err what it says beside it.
call() {
  local want="$1" got=0
  shift
  out="$("$S/serve.sh" "$@" 2>"$W/err" </dev/null)" || got=$?
  err="$(cat "$W/err")"
  [ "$got" = "$want" ] || fail "status $got, expected $want: serve.sh $* $out $err"
}
# The options from the profile on, which is all that serve.sh decides.
options() { [ "$out" = "MOE_HOST=127.0.0.1 ${2:-}$MOE_INSTALL_DIR/current/moe serve --model $M --device-profile $1" ] || fail "not ${2:-}$1: $out"; }

# What was there before must stay as it is, for every version: services name these files and options.
file_of() { if [ "$1" = 0.2.5 ]; then echo radeon-8060s-all.json; else echo "radeon-8060s-all-$1.json"; fi; }
for version in 0.2.5 0.2.6 0.3.0 0.3.1 0.3.2 0.3.3; do
  use "$version"
  all="$S/$(file_of "$version") $kernels"
  call 0 --print "$M"
  options "$all --pass-rule cost --join-prompts 8 --copy-blocks"
  call 0 --print "$M" --users 4
  options "$all --pass-rule cost --join-prompts 8 --copy-blocks --users 4"
  call 0 --print "$M" --users=4 --join-prompts=1 --pass-users=3
  options "$all --copy-blocks --users=4 --join-prompts=1 --pass-users=3"
  for growing in "--grow-context" "--users 2 --grow-context"; do
    # shellcheck disable=SC2086 # several words on purpose
    call 0 --print "$M" $growing
    options "$all --pass-rule cost --join-prompts 8 $growing"
  done
  call 0 --print "$M" --grow-context --copy-blocks
  options "$all --pass-rule cost --join-prompts 8 --grow-context --copy-blocks"
  call 0 --unit "$M"
  start="ExecStart=\"$MOE_INSTALL_DIR/current/moe\" \"serve\" \"--model\" \"$M\" \"--device-profile\" \"$S/$(file_of "$version")\""
  start="$start \"--kernel-cache\" \"${kernels#* }\" \"--pass-rule\" \"cost\" \"--join-prompts\" \"8\" \"--copy-blocks\""
  grep -qxF -- "$start" <<<"$out" || fail "another service for $version: $out"
  for off in "--switches-off --print|" "--print|--tuned" "--print|--users 4 --tuned" "--switches-off --print|--accuracy close"; do
    # shellcheck disable=SC2086 # several words on purpose
    call 0 ${off%|*} "$M" ${off#*|}
    more="${off#*|}"
    # Off is off there, also what the program could take into its profile by itself.
    case "$version $off" in "0.3.3 --switches-off"*) more="--ready-switches off${more:+ $more}" ;; esac
    options "radeon-8060s $kernels${more:+ $more}"
  done
done
for version in 0.2.0 0.3.10; do
  use "$version"
  call 0 --print "$M" --users 4
  options "radeon-8060s $kernels --users 4"
done
call 0 --switches-off --print "$M" --users 4
options "radeon-8060s $kernels --ready-switches off --users 4"
call 0 --switches-off --print "$M" --ready-switches on
options "radeon-8060s $kernels --ready-switches on"
sum() { if command -v sha256sum >/dev/null; then sha256sum; else shasum -a 256; fi | cut -d ' ' -f 1; }
[ "$(sum <"$S/radeon-8060s-all.json")" = 41c4161e82879341b1be0005ebed6099e0887351019ffef66794e31e56564768 ] &&
  [ "$(sum <"$S/radeon-8060s-all-0.2.6.json")" = a6fdf306bb00d53465ced376d81668a6d2ae4d3c7d090df82247311b62f022aa ] ||
  fail "the switches of a released version were changed; put new ones into a file for a newer version"
for version in 0.3.0 0.3.1 0.3.2 0.3.3; do
  cmp -s "$S/radeon-8060s-all-0.2.6.json" "$S/$(file_of "$version")" || fail "$version has other settings than 0.2.6"
done
passed "0.2.5, 0.2.6 and 0.3.0 to 0.3.3 get their switches and their service, 0.2.0 and 0.3.10 none"

# A version without a file of its own starts without switches and says so. One that has a file says
# nothing of the kind, and what is new in 0.3.0 or later is on only for who names it.
off="so they stay off"
use 0.2.0
call 0 "$M"
grep -qF -- "0.2.5, 0.2.6 and 0.3.0 to 0.3.3, $off" <<<"$err" || fail "no word that the switches stay off: $err"
# These scripts can know a version before install.sh installs it, but never the other way round.
default="$(sed -n 's/^DEFAULT_VERSION="\(.*\)"$/\1/p' "$S/install.sh")"
case "$default" in
0.3.0 | 0.3.1 | 0.3.2 | 0.3.3) ;;
*) fail "install.sh installs ${default:-nothing known}, and this test does not know its switches" ;;
esac
grep -qF -- "scripts/install.sh installs a version that has them" <<<"$err" || fail "no word about how to get the switches: $err"
if grep -qF "Nearly all switches" <<<"$err"; then fail "it says that nearly all switches are on: $err"; fi
for version in 0.2.5 0.2.6 0.3.0 0.3.1 0.3.2 0.3.3; do
  use "$version"
  for mode in --print --unit start; do
    if [ "$mode" = start ]; then call 0 "$M"; else call 0 "$mode" "$M"; fi
    if grep -qF -- "$off" <<<"$err"; then fail "the switches are said to be off, $version $mode: $err"; fi
    if grep -q -e --copy-numbered -e --first-token-first -e --probe-widths -e --probe-drafts -e --ready-switches <<<"$out"; then fail "an option nobody named, $version $mode: $out"; fi
  done
  call 0 "$M"
  [ "$out" = "CALLED serve --model $M --device-profile $S/$(file_of "$version") $kernels --pass-rule cost --join-prompts 8 --copy-blocks" ] ||
    fail "another start of $version: $out"
  grep -qF "Nearly all switches" <<<"$err" || fail "no word that the switches are on, $version: $err"
done
for version in 0.3.0 0.3.1 0.3.2 0.3.3; do
  use "$version"
  call 0 --print "$M" --first-token-first on
  options "$S/$(file_of "$version") $kernels --pass-rule cost --join-prompts 8 --copy-blocks --first-token-first on"
done
if grep -l -e compact_experts -e direct_kv -e index_select "$S"/*.json; then fail "a setting that is new in 0.3.1 or 0.3.3 is in a file above"; fi
cmp -s "$S/radeon-8060s-close-0.3.2.json" "$S/radeon-8060s-close-0.3.3.json" || fail "--accuracy close has other settings in 0.3.3 than in 0.3.2"
passed "a start has the switches of its version, and nothing new by itself"

# Versions that have "moe prepare" say so as long as its weights are not there. 0.2.5 does not have it.
closer="run scripts/serve.sh --prepare first"
for version in 0.2.6 0.3.0 0.3.1 0.3.2 0.3.3; do
  use "$version"
  for more in "" "--users 4" "--tuned"; do
    # shellcheck disable=SC2086 # several words on purpose
    call 0 "$M" $more
    [ "$(grep -cF -- "$closer" <<<"$err")" = 1 ] || fail "no word about --prepare, $version $more: $err"
  done
  for more in "--accuracy near" "--pack-cache $W/packs" "--tier exact" --plan-only; do
    # shellcheck disable=SC2086 # several words on purpose
    call 0 "$M" $more
    if grep -qF -- "$closer" <<<"$err"; then fail "a word about --prepare nobody needs, $version $more: $err"; fi
  done
done
for version in 0.2.0 0.2.5; do
  use "$version"
  call 0 "$M"
  if grep -qF -- "$closer" <<<"$err"; then fail "$version has no --prepare: $err"; fi
done
packs="$W/cache/moe"
mkdir -p "$packs"
: >"$packs/fast-v1-0.moepack"
for version in 0.2.6 0.3.0 0.3.1 0.3.2 0.3.3; do
  use "$version"
  export XDG_CACHE_HOME="$W/cache"
  call 0 "$M"
  unset XDG_CACHE_HOME
  if grep -qF -- "$closer" <<<"$err"; then fail "the weights are there, $version: $err"; fi
done
passed "0.2.6 and 0.3.0 to 0.3.3 say when --prepare was not run yet"

# One user stays the default, and a start says so. A command or a service that is only written does not.
hint="further requests wait"
for version in 0.2.5 0.2.6 0.3.0 0.3.1 0.3.2 0.3.3; do
  use "$version"
  for more in "" "--port 9000" "--tuned" "--accuracy=close" "--grow-context"; do
    # shellcheck disable=SC2086 # several words on purpose
    call 0 "$M" $more
    [ "$(grep -cF "$hint" <<<"$err")" = 1 ] || fail "no word about --users: serve.sh $more"
    grep -q '^CALLED serve ' <<<"$out" || fail "nothing was started: $out"
    if grep -q -e --users <<<"$out"; then fail "a number of users nobody asked for"; fi
  done
  for more in "--users 1" "--users=1" "--users 4" "--users=4" --plan-only --help; do
    # shellcheck disable=SC2086 # several words on purpose
    call 0 "$M" $more
    if grep -qF "$hint" <<<"$err$out"; then fail "a hint nobody needs: serve.sh $more"; fi
  done
  for only in --print --unit "--prepare --print" --prepare; do
    # shellcheck disable=SC2086 # several words on purpose
    call 0 $only "$M"
    [ -z "$err" ] || fail "serve.sh $only says: $err"
    if grep -qF "$hint" <<<"$out"; then fail "the hint is in the output of $only"; fi
  done
done
passed "a start without --users says that one answer is written at a time"

# --accuracy close needs the kernels of the built-in profile. How users share passes and prompts goes
# with it and changes no token; --copy-blocks does, and takes memory, so it stays off.
for version in 0.2.5 0.2.6 0.3.0 0.3.1; do
  use "$version"
  preset="radeon-8060s $kernels"
  for close in "--accuracy close" "--accuracy=close" "--users 4 --accuracy close" "--accuracy=close --grow-context --users=2"; do
    # shellcheck disable=SC2086 # several words on purpose
    call 0 --print "$M" $close
    options "$preset --pass-rule cost --join-prompts 8 $close"
  done
  for own in "--pass-rule=count" "--pass-rule count" "--draft-users 2" "--pass-users=3"; do
    # shellcheck disable=SC2086 # several words on purpose
    call 0 --print "$M" --accuracy close $own
    options "$preset --join-prompts 8 --accuracy close $own"
  done
  for own in "--join-prompts 1" "--join-prompts=4"; do
    # shellcheck disable=SC2086 # several words on purpose
    call 0 --print "$M" --accuracy close $own
    options "$preset --pass-rule cost --accuracy close $own"
  done
  # Without switches is without these two as well.
  call 0 --switches-off --print "$M" --accuracy close
  options "$preset --accuracy close"
  for off in "--tuned --accuracy close" "--accuracy=close --tuned"; do
    # shellcheck disable=SC2086 # several words on purpose
    call 0 --print "$M" $off
    options "$preset $off"
  done
  call 0 --unit "$M" --accuracy close
  grep -qF -- '"radeon-8060s" "--kernel-cache" ' <<<"$out" || fail "another profile in the service: $out"
  grep -qF -- '"--pass-rule" "cost" "--join-prompts" "8" "--accuracy" "close"' <<<"$out" || fail "the service lacks two options: $out"
  call 0 "$M" --accuracy close
  if grep -q "Nearly all switches" <<<"$err"; then fail "it says that nearly all switches are on"; fi
  grep -qF "only --pass-rule cost and --join-prompts" <<<"$err" || fail "no word about what is on: $err"
  # An option that is named can leave only one of the two, or none.
  while IFS='|' read -r on own; do
    # shellcheck disable=SC2086 # several words on purpose
    call 0 "$M" --accuracy close $own
    if [ "$on" = none ]; then
      grep -qF "With --accuracy close and these options no switch of this script is on." <<<"$err" || fail "not that nothing is on with $own: $err"
      if grep -q -e "only --" -e "--switches-off" <<<"$err"; then fail "it says that something is on with $own: $err"; fi
    else
      grep -qE "only $on (is|are) on, for several users" <<<"$err" || fail "not that only $on is on with $own: $err"
    fi
  done <<'EOF'
none|--pass-rule=count --join-prompts=1
none|--join-prompts 1 --pass-rule count --users 4
none|--pass-users 3 --join-prompts=1
--join-prompts|--pass-rule=count
--join-prompts|--draft-users=2 --join-prompts=4
--pass-rule cost|--join-prompts 1
--pass-rule cost|--join-prompts=1 --pass-rule=cost
--pass-rule cost and --join-prompts|--pass-rule cost --join-prompts 4
EOF
  # --copy-blocks is never added here, but who names it has it, and it is the one that can change words.
  while IFS='|' read -r on own; do
    # shellcheck disable=SC2086 # several words on purpose
    call 0 --print "$M" --accuracy close $own
    [[ "$out" = *" --accuracy close $own" ]] || fail "the options are not passed on as they are: $out"
    # shellcheck disable=SC2086 # several words on purpose
    call 0 "$M" --accuracy close $own
    [ "$(grep -cE -- "--copy-blocks is on.*, because you named it. It can round differently" <<<"$err")" = 1 ] || fail "no word about --copy-blocks with $own: $err"
    if grep -qF "no switch of this script" <<<"$err"; then fail "it says that nothing is on with $own: $err"; fi
    if [ "$on" = none ]; then
      grep -qF "only --copy-blocks is on" <<<"$err" || fail "not that only --copy-blocks is on with $own: $err"
      if grep -qF -e "--switches-off" <<<"$err"; then fail "--switches-off would change nothing with $own: $err"; fi
    else
      grep -qE ", $on (is|are) on, for several users" <<<"$err" || fail "not that $on is on with $own: $err"
      if grep -qF "only --" <<<"$err"; then fail "it says that nothing else is on with $own: $err"; fi
    fi
  done <<'EOF'
--pass-rule cost and --join-prompts|--copy-blocks
--pass-rule cost and --join-prompts|--users 4 --copy-blocks --copy-rows=4
--join-prompts|--pass-rule=count --copy-blocks
--pass-rule cost|--copy-blocks --join-prompts 1
none|--copy-blocks --pass-rule count --join-prompts 1
none|--pass-users=3 --join-prompts=1 --copy-blocks
EOF
  # Without copied rows there are no blocks.
  for own in "--copy-blocks --copy-rows 0" "--copy-rows=0 --copy-blocks"; do
    # shellcheck disable=SC2086 # several words on purpose
    call 0 "$M" --accuracy close $own
    grep -qF "only --pass-rule cost and --join-prompts are on" <<<"$err" || fail "not that only two are on with $own: $err"
    if grep -qF -e "--copy-blocks" <<<"$err"; then fail "it says that --copy-blocks is on with $own: $err"; fi
  done
  call 0 "$M" --accuracy near
  grep -q "Nearly all switches" <<<"$err" || fail "no word about the switches: $err"
done
use 0.2.0
call 0 --print "$M" --accuracy close
options "radeon-8060s $kernels --accuracy close"
passed "--accuracy close keeps --pass-rule cost and --join-prompts, unless they are named or nothing is wanted"

# From 0.3.2 on --accuracy close goes with one setting for kernels, prefill.even_rows, and serve.sh has a
# file with it.
for version in 0.3.2 0.3.3; do
  ready=""
  [ "$version" = 0.3.2 ] || ready=" --ready-switches off"
  use "$version"
  all="$S/$(file_of "$version") $kernels"
  even="$S/radeon-8060s-close-$version.json $kernels"
  call 0 --print "$M" --accuracy near
  options "$all --pass-rule cost --join-prompts 8 --copy-blocks --accuracy near"
  for close in "--accuracy close" "--users 4 --accuracy=close" "--accuracy=close --grow-context --users=2"; do
    # shellcheck disable=SC2086 # several words on purpose
    call 0 --print "$M" $close
    options "$even --pass-rule cost --join-prompts 8 $close"
  done
  call 0 --unit "$M" --accuracy close
  grep -qF -- "\"--device-profile\" \"${even%% *}\"" <<<"$out" || fail "another profile in the service: $out"
  call 0 --switches-off --print "$M" --accuracy close
  options "radeon-8060s $kernels$ready --accuracy close"
  call 0 --print "$M" --accuracy close --tuned
  options "radeon-8060s $kernels --accuracy close --tuned"
  for own in "" "--pass-rule=count --join-prompts=1" "--copy-blocks"; do
    # shellcheck disable=SC2086 # several words on purpose
    call 0 "$M" --accuracy close $own
    [ "$(grep -cF "prefill.even_rows" <<<"$err")" = 1 ] || fail "no word about even_rows with $own: $err"
    if grep -qF "no switch of this script" <<<"$err"; then fail "it says that nothing is on with $own: $err"; fi
  done
  mv "${even%% *}" "$W/away"
  call 1 --print "$M" --accuracy close
  grep -qF "is missing" <<<"$err" || fail "not that the file is missing: $err"
  mv "$W/away" "${even%% *}"
done
use 0.3.1
call 0 "$M" --accuracy close
if grep -qF even_rows <<<"$out$err"; then fail "0.3.1 refuses this setting: $out $err"; fi
passed "--accuracy close reads prompts with even_rows from 0.3.2 on"

# Calls that contradict themselves end here, before minutes of loading or as a service that never starts.
refused() {
  local why="$1" mode
  shift
  for mode in --print --unit start; do
    if [ "$mode" = start ]; then call 2 "$@"; else call 2 "$mode" "$@"; fi
    [ -z "$out" ] || fail "something was written or started: $out"
    grep -qF -- "$why" <<<"$err" || fail "not the reason, $why: $err"
  done
}
for version in 0.2.5 0.2.6 0.3.0 0.3.1 0.3.2 0.3.3; do
  use "$version"
  for limit in "--pass-users 3" "--draft-users=2"; do
    for rule in "--pass-rule cost" --pass-rule=cost --pass-rule=count; do
      # shellcheck disable=SC2086 # several words on purpose
      refused "belong to --pass-rule limits" "$M" $rule $limit
    done
    # shellcheck disable=SC2086 # several words on purpose
    call 0 --print "$M" --pass-rule=limits $limit
  done
  for many in "--users 2" --users=8; do
    # shellcheck disable=SC2086 # several words on purpose
    refused "--copy-blocks does not go with --grow-context" "$M" --copy-blocks $many --grow-context
    # shellcheck disable=SC2086 # several words on purpose
    call 0 --print "$M" --copy-blocks $many --grow-context --copy-rows 0
  done
  for one in "" "--users 1" --users=1; do
    # shellcheck disable=SC2086 # several words on purpose
    call 0 --print "$M" --copy-blocks --grow-context $one
  done
  refused "--users is there twice" "$M" --users 2 --users=4
  refused "--accuracy is there twice" "$M" --accuracy=close --port 9000 --accuracy near
  refused "--tuned is there twice" "$M" --tuned --tuned
  # Behind the directory it would go to the server, with everything still on.
  refused "--switches-off has to come before" "$M" --switches-off
  refused "--switches-off has to come before" --users 4 --switches-off
  call 2 "$M" --users 4 --unit
  call 2 "$M" --print
  call 2 --prepare "$M" --print
  [ -z "$out" ] || fail "something was started: $out"
done
passed "calls that contradict themselves are refused, also for a command and a service"

# Up to 0.3.2 --copy-numbered and --copy-blocks do not go together, so the script leaves out the one it adds.
for version in 0.2.5 0.2.6 0.3.0 0.3.1 0.3.2; do
  use "$version"
  all="$S/$(file_of "$version") $kernels"
  for more in "--copy-numbered" "--users 4 --copy-numbered" "--copy-numbered --copy-rows=4" "--grow-context --copy-numbered"; do
    # shellcheck disable=SC2086 # several words on purpose
    call 0 --print "$M" $more
    options "$all --pass-rule cost --join-prompts 8 $more"
  done
  call 0 --print "$M" --accuracy close --copy-numbered
  preset=radeon-8060s
  [ "$version" != 0.3.2 ] || preset="$S/radeon-8060s-close-0.3.2.json"
  options "$preset $kernels --pass-rule cost --join-prompts 8 --accuracy close --copy-numbered"
  call 0 --unit "$M" --copy-numbered
  grep -q -- '^ExecStart=.* "--join-prompts" "8" "--copy-numbered"$' <<<"$out" || fail "another service with --copy-numbered: $out"
  for both in "--copy-numbered --copy-blocks" "--copy-blocks --users 4 --copy-numbered" "--accuracy=close --copy-blocks --copy-numbered" "--tuned --copy-numbered --copy-blocks"; do
    # shellcheck disable=SC2086 # several words on purpose
    refused "--copy-numbered does not go with --copy-blocks" "$M" $both
  done
  call 2 --switches-off --print "$M" --copy-numbered --copy-blocks
done
passed "--copy-numbered goes without --copy-blocks, and both by name are refused"

# A program that takes both says so in its help, whatever its version. Then the script adds what it always adds.
use 0.3.3
all="$S/$(file_of 0.3.3) $kernels"
for more in "--copy-numbered" "--users 4 --copy-numbered"; do
  # shellcheck disable=SC2086 # several words on purpose
  call 0 --print "$M" $more
  options "$all --pass-rule cost --join-prompts 8 --copy-blocks $more"
done
call 0 --unit "$M" --copy-numbered
grep -q -- '^ExecStart=.* "--join-prompts" "8" "--copy-blocks" "--copy-numbered"$' <<<"$out" || fail "another service with both: $out"
# Where it adds no blocks otherwise, it adds none here.
call 0 --print "$M" --copy-numbered --copy-rows=4
options "$all --pass-rule cost --join-prompts 8 --copy-numbered --copy-rows=4"
call 0 --print "$M" --grow-context --copy-numbered
options "$all --pass-rule cost --join-prompts 8 --grow-context --copy-numbered"
call 0 --print "$M" --accuracy close --copy-numbered
options "$S/radeon-8060s-close-0.3.3.json $kernels --pass-rule cost --join-prompts 8 --accuracy close --copy-numbered"
call 0 --print "$M" --copy-numbered --copy-blocks
options "$all --pass-rule cost --join-prompts 8 --copy-numbered --copy-blocks"
call 0 --switches-off --print "$M" --copy-numbered --copy-blocks
refused "--copy-blocks does not go with --grow-context" "$M" --copy-numbered --copy-blocks --users 4 --grow-context
passed "a program that takes --copy-numbered and --copy-blocks together gets both"

# The versions released so far do not know --copy-numbered. The script says so and changes nothing else.
since="--copy-numbered is there from moe 0.3.0 on"
for version in 0.2.0 0.2.5 0.2.6; do
  use "$version"
  for mode in --print --unit start; do
    if [ "$mode" = start ]; then call 0 "$M" --copy-numbered; else call 0 "$mode" "$M" --copy-numbered; fi
    [ "$(grep -cF -- "$since, and moe $version does not start with it" <<<"$err")" = 1 ] || fail "no word about the version, $version $mode: $err"
    if grep -qF -- "$since" <<<"$out"; then fail "the word about the version is in the output of $mode"; fi
    call 0 --print "$M"
    if grep -qF -- "$since" <<<"$err"; then fail "a word about an option nobody named: $err"; fi
  done
done
for version in 0.3.0 0.3.1 0.3.2; do
  use "$version"
  call 0 --print "$M" --copy-numbered
  options "$S/$(file_of "$version") $kernels --pass-rule cost --join-prompts 8 --copy-numbered"
  if grep -qF -- "$since" <<<"$err"; then fail "$version is said not to know --copy-numbered: $err"; fi
done
call 0 --help
grep -qF -- "--copy-numbered from 0.3.0 on" <<<"$out" || fail "the help does not say from which version on --copy-numbered is there"
passed "a version without --copy-numbered is named, 0.3.0 and later are not"

# --probe-widths is there from 0.3.1 on and only for --pass-rule cost, which is on unless something else is named.
since="--probe-widths is there from moe 0.3.1 on"
for version in 0.2.0 0.2.5 0.2.6 0.3.0; do
  use "$version"
  for mode in --print --unit start; do
    if [ "$mode" = start ]; then call 0 "$M" --probe-widths; else call 0 "$mode" "$M" --probe-widths; fi
    [ "$(grep -cF -- "$since, and moe $version does not start with it" <<<"$err")" = 1 ] || fail "no word about the version, $version $mode: $err"
    if grep -qF -- "$since" <<<"$out"; then fail "the word about the version is in the output of $mode"; fi
  done
done
use 0.3.1
all="$S/$(file_of 0.3.1) $kernels"
call 0 --print "$M" --users 4 --probe-widths
options "$all --pass-rule cost --join-prompts 8 --copy-blocks --users 4 --probe-widths"
if grep -qF -- "$since" <<<"$err"; then fail "0.3.1 is said not to know --probe-widths: $err"; fi
call 0 --print "$M" --pass-rule=cost --probe-widths
options "$all --join-prompts 8 --copy-blocks --pass-rule=cost --probe-widths"
call 0 --print "$M" --accuracy close --probe-widths
options "radeon-8060s $kernels --pass-rule cost --join-prompts 8 --accuracy close --probe-widths"
# What "moe tune" found can bring the rule, so the program decides.
call 0 --print "$M" --tuned --probe-widths
options "radeon-8060s $kernels --tuned --probe-widths"
call 0 --switches-off --print "$M" --pass-rule cost --probe-widths
options "radeon-8060s $kernels --pass-rule cost --probe-widths"
for other in "--pass-rule count" --pass-rule=limits "--pass-users 3" --draft-users=2 "--tuned --pass-rule=count"; do
  # shellcheck disable=SC2086 # several words on purpose
  refused "--probe-widths belongs to --pass-rule cost" "$M" --users 4 --probe-widths $other
done
call 2 --switches-off --print "$M" --probe-widths
grep -qF -- "--probe-widths belongs to --pass-rule cost" <<<"$err" || fail "not the reason: $err"
refused "--probe-widths is there twice" "$M" --probe-widths --users 4 --probe-widths
call 0 --help
grep -qF -- "--probe-widths" <<<"$out" || fail "the help does not name --probe-widths"
passed "--probe-widths is off, goes with --pass-rule cost only, and older versions are named"

# --probe-drafts the same. Which version has it, the version says itself.
lacks="does not have --probe-drafts and does not start with it"
for version in 0.3.1 0.3.2; do
  use "$version"
  call 0 --print "$M" --users 4 --probe-drafts
  options "$S/$(file_of "$version") $kernels --pass-rule cost --join-prompts 8 --copy-blocks --users 4 --probe-drafts"
  [ "$(grep -cF -- "moe $version $lacks" <<<"$err")" = 1 ] || fail "nobody says that $version does not know --probe-drafts: $err"
  call 0 --print "$M" --users 4
  if grep -qF -- "$lacks" <<<"$err"; then fail "a word about an option nobody named: $err"; fi
done
use 0.3.3
call 0 --print "$M" --users 4 --probe-drafts
options "$S/$(file_of 0.3.3) $kernels --pass-rule cost --join-prompts 8 --copy-blocks --users 4 --probe-drafts"
[ -z "$err" ] || fail "0.3.3 knows --probe-drafts: $err"
use 0.3.10
call 0 --print "$M" --users 4 --pass-rule cost --probe-drafts
options "radeon-8060s $kernels --users 4 --pass-rule cost --probe-drafts"
if grep -qF -- "$lacks" <<<"$err"; then fail "0.3.10 is said not to know --probe-drafts: $err"; fi
use 0.3.1
call 2 --switches-off --print "$M" --probe-drafts
grep -qF -- "--probe-drafts belongs to --pass-rule cost" <<<"$err" || fail "not the reason: $err"
refused "--probe-drafts belongs to --pass-rule cost" "$M" --users 4 --probe-drafts --pass-rule count
refused "--probe-drafts is there twice" "$M" --probe-drafts --users 4 --probe-drafts
passed "--probe-drafts goes with --pass-rule cost only, and older versions are named"

# --disk keeps conversations on disk with limits that fit the disk. How much is free there says a
# stand-in, and so does the kind of the file system, where one is asked for.
mkdir "$W/bin"
cat >"$W/bin/df" <<'EOF'
#!/bin/sh
echo "Filesystem 1024-blocks Used Available Capacity Mounted on"
echo "/dev/a disk 9999999999 1 $FREE_KB 1% /"
EOF
cat >"$W/bin/stat" <<'EOF'
#!/bin/sh
echo "${FILE_SYSTEM:-ext2/ext3}"
EOF
if ! command -v flock >/dev/null; then
  # shellcheck disable=SC2016 # for perl
  printf '#!/bin/sh\nexec perl -e '"'"'open(F, "<&=", 9) or die; exit(flock(F, 6) ? 0 : 1)'"'"'\n' >"$W/bin/flock"
fi
chmod +x "$W/bin/"*
export PATH="$W/bin:$PATH"
gb=1048576 # in KB, as moe reads the G behind a number
kept="$HOME/.local/share/moe-conversations"
export FREE_KB=$((1000 * gb))
use 0.3.1
all="$S/$(file_of 0.3.1) $kernels"
grown="--grow-context --max-context 262144"
longer="MOE_QUEUE_TIMEOUT_S=3600 "
call 0 --disk --print "$M"
options "$all --pass-rule cost --join-prompts 8 $grown --disk-dir $kept --disk-bytes 100G --disk-bytes-per-day 200G" "$longer"
[ -z "$err" ] || fail "--print says: $err"
[ ! -e "$kept" ] || fail "--print made a directory"
call 0 --disk "$M" --plan-only
[ ! -e "$kept" ] || fail "--plan-only made a directory"
# Half of what is free, and from the first version that can look itself, a rest that others may not take either.
for free in "150 75 20" "60 30 15" "20 10 5"; do
  read -r now most rest <<<"$free"
  export FREE_KB=$((now * gb))
  use 0.3.1
  call 0 --disk --print "$M"
  [[ "$out" = *" --disk-bytes ${most}G --disk-bytes-per-day 200G" ]] || fail "not $most of $now GB: $out"
  use 0.3.10
  call 0 --disk --print "$M"
  [[ "$out" = *" --disk-bytes ${most}G --disk-bytes-per-day 200G --disk-keep-free ${rest}G" ]] || fail "not $rest GB to stay free: $out"
done
use 0.3.1
passed "--disk takes at most 100 GB and at most half of what is free"

# What is named wins.
export FREE_KB=$((1000 * gb))
own="--users 2 --grow-context --max-context=524288 --disk-dir $W/my/disk --disk-bytes=300G --disk-bytes-per-day 1T --disk-keep restarts"
mkdir "$W/my"
# shellcheck disable=SC2086 # several words on purpose
call 0 --disk --print "$M" $own
options "$all --pass-rule cost --join-prompts 8 $own" "$longer"
for more in "--accuracy close" "--tuned"; do
  # shellcheck disable=SC2086 # several words on purpose
  call 0 --disk --print "$M" $more
  [[ "$out" = *" $more $grown --disk-dir $kept --disk-bytes 100G --disk-bytes-per-day 200G" ]] || fail "another call with $more: $out"
done
call 0 --switches-off --disk --print "$M"
options "radeon-8060s $kernels $grown --disk-dir $kept --disk-bytes 100G --disk-bytes-per-day 200G" "$longer"
# Without --disk nothing of it is there, and whoever wrote the options by hand gets what was there before.
call 0 --print "$M" --grow-context --disk-dir "$W/my/disk"
options "$all --pass-rule cost --join-prompts 8 --grow-context --disk-dir $W/my/disk"
call 0 "$M"
if grep -q -e --disk <<<"$out$err"; then fail "a disk nobody asked for: $out $err"; fi
passed "an option for the disk that is named wins, and without --disk nothing changes"

# With long conversations a request can wait for many minutes, and the server gives it up after 60 seconds.
# So --disk sets a longer time, unless there is one.
export SEEN="$W/seen"
waits() {
  call 0 --disk --print "$M"
  [[ "$out" = "MOE_HOST=127.0.0.1 MOE_QUEUE_TIMEOUT_S=$1 $MOE_INSTALL_DIR/"* ]] || fail "--print does not say $1 s: $out"
  call 0 --disk --unit "$M"
  [ "$(grep -e QUEUE_TIMEOUT <<<"$out")" = "Environment=MOE_QUEUE_TIMEOUT_S=$1" ] || fail "the service does not wait $1 s: $out"
  call 0 --disk "$M"
  [ "$(cat "$SEEN")" = "$1" ] || fail "the server waits $(cat "$SEEN") and not $1 s"
  grep -qF "waits up to $1 seconds" <<<"$err" || fail "not said that it waits $1 s: $err"
}
waits 3600
MOE_QUEUE_TIMEOUT_S="" waits 3600
for own in 60 0 7200.5; do MOE_QUEUE_TIMEOUT_S=$own waits "$own"; done
# What a service could not start with is said before it is written.
for wrong in 1h "60 60" 86401 $'60\nExecStart=x'; do
  MOE_QUEUE_TIMEOUT_S=$wrong call 2 --disk --unit "$M"
  [ -z "$out" ] || fail "a service was written: $out"
  grep -qF "MOE_QUEUE_TIMEOUT_S" <<<"$err" || fail "not the reason: $err"
done
# Without --disk all is as it was, also for who wrote the options by hand.
for own in none 90; do
  for more in "" "--grow-context --disk-dir $W/my/disk"; do
    if [ "$own" = none ]; then unset MOE_QUEUE_TIMEOUT_S; else export MOE_QUEUE_TIMEOUT_S=$own; fi
    for mode in --print --unit start; do
      # shellcheck disable=SC2086 # several words on purpose
      if [ "$mode" = start ]; then call 0 "$M" $more; else call 0 "$mode" "$M" $more; fi
      if grep -q QUEUE_TIMEOUT <<<"$out$err"; then fail "$mode without --disk names the queue: $out $err"; fi
    done
    [ "$(cat "$SEEN")" = "$own" ] || fail "without --disk the server waits $(cat "$SEEN") and not $own"
  done
done
unset MOE_QUEUE_TIMEOUT_S SEEN
rmdir "$kept" # of the services
passed "with --disk a request waits up to an hour for its turn, or as long as was set"

# A start says where the conversations go, how many, and who can read them.
call 0 --disk "$M"
for word in "$kept" "at most 100 GB" "200 GB a day" "1000 GB are free" "only in memory" "never run on a device"; do
  grep -qF -- "$word" <<<"$err" || fail "not said: $word: $err"
done
call 0 --disk "$M" --disk-keep=restarts
grep -qF "whoever can read your files can read the conversations" <<<"$err" || fail "no word about the key: $err"
if grep -qF "only in memory" <<<"$err"; then fail "the key is said to be only in memory: $err"; fi
# Up to 0.3.1 a saved conversation goes on although the files of the model were exchanged. So --disk never
# keeps them over a restart by itself, and who asks for it is told.
swapped="exchange the files of the model"
for version in 0.2.5 0.2.6 0.3.0 0.3.1 0.3.2 0.3.3 0.3.10; do
  use "$version"
  for mode in --print --unit start; do
    if [ "$mode" = start ]; then call 0 --disk "$M"; else call 0 --disk "$mode" "$M"; fi
    if grep -q -e '--disk-keep[^-]' -e restarts <<<"$out"; then fail "$version keeps conversations over a restart, $mode: $out"; fi
    if grep -qF "$swapped" <<<"$err"; then fail "a warning nobody needs, $version $mode: $err"; fi
    if [ "$mode" = start ]; then call 0 --disk "$M" --disk-keep restarts; else call 0 --disk "$mode" "$M" --disk-keep=restarts; fi
    want=1
    case "$version" in 0.3.2 | 0.3.3 | 0.3.10) want=0 ;; esac
    [ "$(grep -cF "$swapped" <<<"$err")" = "$want" ] || fail "not $want warnings about other weights, $version $mode: $err"
  done
done
rmdir "$kept" # of the services
use 0.3.1
call 0 "$M" --grow-context
[ "$(grep -cF -- "scripts/serve.sh --disk" <<<"$err")" = 1 ] || fail "no word about --disk: $err"
for quiet in "--grow-context --disk-dir $W/my/disk" "--grow-context --plan-only" "--users 4"; do
  # shellcheck disable=SC2086 # several words on purpose
  call 0 "$M" $quiet
  if grep -qF -- "scripts/serve.sh --disk" <<<"$err"; then fail "a hint nobody needs with $quiet: $err"; fi
done
passed "a start with --disk says where, how much and who can read it"

# What cannot work ends here, before minutes of loading, and nothing is written or started.
no_disk() {
  local want="$1" why="$2" mode
  shift 2
  for mode in --print --unit start; do
    if [ "$mode" = start ]; then call "$want" --disk "$@"; else call "$want" --disk "$mode" "$@"; fi
    [ -z "$out" ] || fail "something was written or started: $out"
    grep -qF -- "$why" <<<"$err" || fail "not the reason, $why: $err"
  done
}
FREE_KB=$((19 * gb)) no_disk 1 "only 19 GB are free" "$M"
[ ! -e "$kept" ] || fail "a directory was made on a full disk"
FREE_KB=$((19 * gb)) call 0 --disk --print "$M" --disk-bytes 5G
FREE_KB=unknown no_disk 1 "--disk-bytes" "$M"
FILE_SYSTEM=tmpfs no_disk 1 "is in memory" "$M"
mkdir "$W/my/open" "$W/my/shut"
chmod 755 "$W/my/open"
no_disk 1 "chmod 700" "$M" --disk-dir "$W/my/open"
chmod 700 "$W/my/open"
call 0 --disk --print "$M" --disk-dir "$W/my/open"
echo >"$W/my/file"
no_disk 1 "is not a directory" "$M" --disk-dir "$W/my/file"
if [ "$(id -u)" != 0 ]; then
  chmod 500 "$W/my/shut"
  no_disk 1 "cannot write" "$M" --disk-dir "$W/my/shut"
  no_disk 1 "cannot write" "$M" --disk-dir "$W/my/shut/new/one"
  chmod 700 "$W/my/shut"
fi
no_disk 2 "has to begin with /" "$M" --disk-dir here
no_disk 2 "--disk-dir is there twice" "$M" --disk-dir "$W/my/a" --disk-dir="$W/my/b"
for old in 0.2.0 0.2.3; do
  use "$old"
  no_disk 1 "0.2.4 or newer" "$M"
done
use 0.3.1
call 2 --disk --prepare "$M"
call 2 "$M" --disk
grep -qF -- "--disk has to come before" <<<"$err" || fail "not the reason: $err"
passed "a full disk, one in memory, missing rights and versions with errors are refused before the start"

# A service names the directory and does not start without it: if the disk is not mounted, the
# conversations would fill the one below.
strange="$W/my/a b%c"
call 0 --disk --unit "$M" --disk-dir "$strange"
grep -qxF "AssertPathIsDirectory=${strange//%/%%}" <<<"$out" || fail "the service starts without its disk: $out"
[ -d "$strange" ] || fail "the directory was not made"
case "$(ls -ld "$strange")" in drwx------*) ;; *) fail "others can read it: $(ls -ld "$strange")" ;; esac
call 0 --unit "$M"
if grep -q AssertPath <<<"$out"; then fail "a service without --disk changed: $out"; fi
passed "a service with --disk does not start while its disk is missing"

# --clear-disk removes what the server wrote, and nothing else.
name="$(printf '0123456789abcdef%.0s' 1 2 3 4)"
filled() {
  mkdir -p "$1"
  chmod 700 "$1"
  for file in shelf.lock shelf.key written-today "p-$name" "s-$name" "h-$name" "p-$name.tmp" "p-${name}0" p-mine notes.txt; do echo x >"$1/$file"; done
}
filled "$kept"
call 0 --clear-disk
[ "$(cd "$kept" && echo *)" = "notes.txt p-${name}0 p-mine shelf.lock written-today" ] || fail "left or gone: $(ls "$kept")"
filled "$W/my/disk"
call 0 --clear-disk "$W/my/disk"
[ ! -e "$W/my/disk/shelf.key" ] && [ -e "$W/my/disk/notes.txt" ] || fail "left or gone: $(ls "$W/my/disk")"
call 0 --clear-disk "$W/my/disk"
# Not while a server uses it.
filled "$W/my/disk"
exec 9<>"$W/my/disk/shelf.lock"
flock -n 9
exec 8>&9 9>&-
call 1 --clear-disk "$W/my/disk"
grep -qF "stop it first" <<<"$err" || fail "not the reason: $err"
[ -e "$W/my/disk/shelf.key" ] || fail "it was cleared under a running server"
exec 8>&-
call 0 --clear-disk "$W/my/disk"
call 0 --clear-disk "$W/my/none"
[ ! -e "$W/my/none" ] || fail "--clear-disk made a directory"
call 1 --clear-disk "$HOME"
[ -f "$M/params.json" ] || fail "--clear-disk went through another directory"
call 2 --clear-disk "$W/my/disk" more
call 2 --clear-disk --print
call 2 --clear-disk --disk "$W/my/disk"
passed "--clear-disk removes the conversations and nothing else, and not under a running server"

# The container has no script that chooses, so its file and the examples beside it have to say the
# same as serve.sh would, for the version that install.sh puts into it. One option per line, sorted.
use "$default"
for file in container/Containerfile container/compose.yaml container/README.md .github/workflows/install.yml docs/install.md; do
  images="$(grep -oE 'moe:[0-9]+[.][0-9]+[.][0-9]+' "$ROOT/$file" | sort -u)"
  [ "$images" = "moe:$default" ] || fail "$file names another image: $images"
done
files="$(file_of "$default")"
close="${files/-all-/-close-}"
if [ "$close" != "$files" ] && [ -f "$S/$close" ]; then files="$files $close"; fi
grep -qx "COPY install.sh $files /usr/local/share/moe/" "$ROOT/container/Containerfile" ||
  fail "the image does not get the switches of $default"
of_serve() {
  # shellcheck disable=SC2086 # several words on purpose
  case "$1" in --switches-off | --disk) call 0 "$1" --print "$M" ;; *) call 0 --print "$M" $1 ;; esac
  sed -e 's/^.* --device-profile /--device-profile /' -e "s# $kernels##" -e "s#$S/##" -e 's/ --/\n--/g' <<<"$out" | tr ' ' '=' | sort
}
of_yaml() { sed -n -E 's/^ *- (--[^ ]+)$/\1/p' | sed 's#/usr/local/share/moe/##' | grep -vE '^--(model|model-id|kernel-cache)=' | sort; }
same() { [ "$2" = "$3" ] || fail "$1: the container has"$'\n'"$2"$'\n'"and serve.sh"$'\n'"$3"; }
same compose.yaml "$(of_yaml <"$ROOT/container/compose.yaml")" "$(of_serve "")"
# The limits can be set from outside there, and the directory is a mount.
same disk.yaml "$(of_yaml <"$ROOT/container/disk.yaml" | sed -E 's/[$][{][A-Z_]+:-([^}]+)[}]/\1/')" \
  "$(of_serve --disk | sed "s#^--disk-dir=.*#--disk-dir=/conversations/moe#")"
call 0 --disk --print "$M"
longer="$(sed -n 's/^.* MOE_QUEUE_TIMEOUT_S=\([0-9]*\) .*$/\1/p' <<<"$out")"
# shellcheck disable=SC2016 # for compose
grep -qxF "      MOE_QUEUE_TIMEOUT_S: \"\${MOE_QUEUE_TIMEOUT_S:-$longer}\"" "$ROOT/container/disk.yaml" ||
  fail "a request waits another time in the container than the $longer s of serve.sh"
examples=0
while IFS= read -r like; do
  example="$(awk -v head="# like scripts/serve.sh $like" '$0 == head { on = 1; next } /^(#|```|$)/ { on = 0 } on' "$ROOT/container/README.md")"
  same "container/README.md, $like" "$(of_yaml <<<"$example")" "$(of_serve "$like")"
  examples=$((examples + 1))
done < <(sed -n 's/^# like scripts\/serve.sh //p' "$ROOT/container/README.md")
for need in "--accuracy close" --tuned --grow-context --pass-users --switches-off; do
  grep -q -e "^# like scripts/serve.sh .*$need" "$ROOT/container/README.md" || fail "container/README.md has no example with $need"
done
passed "the container of $default starts as serve.sh does, and so do the $examples examples in its README"

echo "ALL $n PASSED"
