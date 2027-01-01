#!/usr/bin/env bash
# Installs a release for real, starts its programs, and removes it again. For install.yml: runs in a
# fresh container of a distribution, as a user without rights, and needs the network.
#
# usage: test-install.sh <directory with install.sh, serve.sh and get-model.sh> all <tiny test model>
#        test-install.sh <directory> refuses     where the C library is too old for the programs
#
# The tiny model is the one of fetch-tiny-model.sh. "moe prepare" wants 8 GB of free memory for it too;
# with less this test fails, it never leaves the step out.
set -euo pipefail
export LC_ALL=C
S="$(cd "$1" && pwd)"
WHAT="${2:-all}"
case "$WHAT" in
all) TINY="$(cd "${3:?the directory of the tiny test model is missing}" && pwd)" ;;
refuses) ;;
*)
  echo "all or refuses, not $WHAT" >&2
  exit 2
  ;;
esac
W="$(mktemp -d)"
export HOME="$W/home"
unset XDG_DATA_HOME XDG_CACHE_HOME MOE_INSTALL_DIR MOE_HOST
mkdir "$HOME"
D="$HOME/.local/share/moe"
n=0

fail() {
  echo "FAILED: $*" >&2
  exit 1
}
passed() {
  n=$((n + 1))
  echo "PASSED $n: $*"
}
# Runs a command that has to end with this status; its output is in $out.
out=""
expect() {
  local want="$1" got=0
  shift
  echo "+ $*"
  out="$("$@" 2>&1 </dev/null)" || got=$?
  printf '%s\n' "$out" | sed 's/^/    /'
  [ "$got" = "$want" ] || fail "status $got, expected $want: $*"
}
says() { grep -qF -- "$1" <<<"$out" || fail "the output does not have: $1"; }
empty_home() { [ -z "$(find "$HOME" -mindepth 1 | head -n 1)" ] || fail "something was written: $(find "$HOME" | head)"; }

if [ "$WHAT" = refuses ]; then
  expect 1 "$S/install.sh"
  says "is too old"
  empty_home
  passed "an old C library is refused and nothing is written"
  exit 0
fi

expect 0 "$S/install.sh" --dry-run
says "would install 0.3.3"
empty_home
passed "--dry-run writes nothing"

expect 2 "$S/install.sh" --version 0.1.0
expect 2 "$S/install.sh" --frobnicate
expect 2 "$S/install.sh" --dir /tmp/../etc
expect 1 "$S/install.sh" --uninstall
empty_home
passed "wrong calls"

# The list of checksums is not the one that is written down.
sed "s/^    SUMS_SHA256=.*/    SUMS_SHA256=\"$(printf '%064d' 0)\"/" "$S/install.sh" >"$W/wrong-sum.sh"
cmp -s "$S/install.sh" "$W/wrong-sum.sh" && fail "the copy is not changed"
expect 1 bash "$W/wrong-sum.sh"
says "SHA256SUMS is not the one of the release"
[ ! -e "$D" ] || fail "something is left of a refused installation"
passed "another list of checksums is refused, nothing is left"

mkdir -p "$W/theirs"
echo precious >"$W/theirs/file"
expect 1 "$S/install.sh" --dir "$W/theirs"
says "is not from this script"
expect 1 "$S/install.sh" --uninstall --dir "$W/theirs"
[ "$(cat "$W/theirs/file")" = precious ] || fail "a file of somebody else was touched"
passed "a directory of somebody else is left alone"

# What must survive everything below.
mkdir -p "$HOME/.cache/moe" "$HOME/models/m" "$HOME/.local/share/moe-models"
for f in .cache/moe/x models/m/params.json .local/share/moe-models/y; do echo keep >"$HOME/$f"; done

expect 0 "$S/install.sh"
says "Installed"
[ "$("$HOME/.local/bin/moe" --version)" = "moe 0.3.3" ] || fail "the link does not start the program"
passed "0.3.3 is installed and starts"

M="$D/current/moe"
expect 0 "$M" doctor
expect 0 "$M" serve --help
expect 0 "$D/current/moe-bench" --help
passed "the programs run: doctor, serve --help, moe-bench --help"

expect 0 "$S/install.sh"
says "is installed already"
passed "a second time changes nothing"

expect 0 "$S/serve.sh" --print "$HOME/models/m" --users 4
says "$D/current/moe serve --model $HOME/models/m --device-profile $S/radeon-8060s-all-0.3.3.json --kernel-cache"
says "--pass-rule cost --join-prompts 8 --copy-blocks --users 4"
expect 0 "$S/serve.sh" --print "$HOME/models/m" --grow-context --pass-rule=count
says "--join-prompts 8 --grow-context --pass-rule=count"
expect 0 "$S/serve.sh" --print "$HOME/models/m" --tuned
says "--device-profile radeon-8060s --kernel-cache $D/current/moe-kernel-cache-radeon-8060s/kernel-cache --tuned"
expect 0 "$S/serve.sh" --print "$HOME/models/m" --accuracy=close
says "--device-profile $S/radeon-8060s-close-0.3.3.json --kernel-cache"
says "--pass-rule cost --join-prompts 8 --accuracy=close"
expect 0 "$S/serve.sh" --switches-off --print "$HOME/models/m" --users 4
says "--device-profile radeon-8060s --kernel-cache $D/current/moe-kernel-cache-radeon-8060s/kernel-cache --ready-switches off --users 4"
says "MOE_HOST=127.0.0.1"
expect 1 env MOE_HOST=0.0.0.0 "$S/serve.sh" --print "$HOME/models/m"
expect 2 "$S/serve.sh" --print "$HOME/models/m" --model /x
expect 1 "$S/serve.sh" "$HOME/none"
mkdir -p "$HOME/models/a b%c"
echo keep >"$HOME/models/a b%c/params.json"
expect 0 "$S/serve.sh" --unit "$HOME/models/a b%c" --save-on-stop 90
says "TimeoutStopSec=106"
says "\"$HOME/models/a b%%c\""
expect 0 "$S/serve.sh" --unit "$HOME/models/m"
says "TimeoutStopSec=45"
expect 0 "$S/serve.sh" --prepare --print "$HOME/models/a b%c" --accuracy close
says "prepare --model"
says "--accuracy close"
expect 2 "$S/serve.sh" --prepare --unit "$HOME/models/m"
passed "serve.sh: command and service"

# The real program with a model that is none: it has to say so and end.
got=0
timeout 60 "$S/serve.sh" "$HOME/models/m" </dev/null >"$W/none.log" 2>&1 || got=$?
sed 's/^/    /' "$W/none.log" | tail -n 5
grep -q "closer weights are not made yet" "$W/none.log" || fail "no word about --prepare before the first start"
[ "$got" -ne 0 ] && [ "$got" -ne 124 ] || fail "a model that is none ended with $got"
passed "a model that is none is refused by the server (status $got)"

# The released program makes the weights, without a GPU. The other file, that of --head-screen, does not
# exist for a model this small.
grep MemAvailable /proc/meminfo 2>/dev/null || true
packs() { (cd "${XDG_CACHE_HOME:-$HOME/.cache}/moe" && find . -name '*.moepack' | sort | xargs ls -i && find . -name '*.moepack' | sort | xargs sha256sum); }
one_pack() {
  [ "$(find "$HOME/.cache/moe" -name "$1-*.moepack" -size +0 | wc -l)" -eq 1 ] || fail "not one file of $1: $(ls -l "$HOME/.cache/moe")"
}
expect 0 "$S/serve.sh" --prepare "$TINY" --head-screen off
says '"event":"prepared"'
says '"made":true,"name":"fast-v1"'
one_pack fast-v1
fast="$(packs)"
printf '%s\n' "$fast"
expect 0 "$M" prepare --model "$TINY" --head-screen off
says '"made":false,"name":"fast-v1"'
[ "$(packs)" = "$fast" ] || fail "a second call wrote something: $(packs)"
expect 0 "$M" prepare --model "$TINY" --head-screen off --accuracy near
says '"made":true,"name":"near-v0"'
one_pack near-v0
one_pack fast-v1
both="$(packs)"
printf '%s\n' "$both"
while read -r line; do
  grep -qxF -- "$line" <<<"$both" || fail "near changed the file of fast: $line"
done <<<"$fast"
expect 0 "$M" prepare --model "$TINY" --head-screen off --accuracy near
says '"made":false,"name":"near-v0"'
[ "$(packs)" = "$both" ] || fail "a second call wrote something: $(packs)"
passed "moe prepare makes the weights of fast and near, and a second call nothing"

# The real program takes what the script makes of these calls: it gets as far as the model, which is none.
# That covers the parser and what is checked before the model is loaded. It does not cover share_passes,
# which runs only after loading and refuses --pass-users and --draft-users beside --pass-rule cost or count.
# serve.sh refuses these itself; for that and more about the calls: test-serve.sh.
# More options to try can be named; $plain is what the program says about the model.
plain=""
takes_the_options() {
  local more
  expect 1 "$S/serve.sh" "$HOME/models/m" --plan-only
  plain="$(tail -n 1 <<<"$out")"
  for more in "--users 4" "--accuracy close" "--users 4 --accuracy=close" "--accuracy close --pass-users 3" \
    "--grow-context" "--users 2 --grow-context" "--grow-context --copy-blocks" "--users 4 --tuned" "$@"; do
    # shellcheck disable=SC2086 # several words on purpose
    expect 1 "$S/serve.sh" "$HOME/models/m" --plan-only $more
    [ "$(tail -n 1 <<<"$out")" = "$plain" ] || fail "refused for its options: $more"
  done
}
takes_the_options --copy-numbered "--users 4 --copy-numbered" "--first-token-first on" --probe-widths "--users 4 --probe-widths" \
  "--users 4 --probe-drafts" "--copy-numbered --copy-blocks"
expect 0 "$S/serve.sh" --print "$HOME/models/m" --copy-numbered
says "--copy-blocks --copy-numbered"
expect 1 "$S/serve.sh" --switches-off "$HOME/models/m" --plan-only
[ "$(tail -n 1 <<<"$out")" = "$plain" ] || fail "refused for its options: --switches-off"
# With little space on the machine that runs this, only a named size gets through.
expect 1 "$S/serve.sh" --disk "$HOME/models/m" --plan-only --disk-bytes 1G
[ "$(tail -n 1 <<<"$out")" = "$plain" ] || fail "refused for its options: --disk"
passed "0.3.3 takes the options serve.sh gives it"

# From 0.3.2, 0.3.1, 0.3.0 and 0.2.6: with these scripts each keeps its own switches. After the update a service that was
# written for it still starts, and the weights it made are used again.
# All these files have the same contents, but a service names the one of its version, so none may change or go.
for before in 0.3.2 0.3.1 0.3.0 0.2.6; do
  switches="$S/radeon-8060s-all-$before.json"
  export XDG_CACHE_HOME="$W/update-$before"
  mkdir "$XDG_CACHE_HOME"
  expect 0 "$S/install.sh" --version "$before"
  says "before: 0.3.3"
  [ "$("$HOME/.local/bin/moe" --version)" = "moe $before" ] || fail "$before is not in use"
  expect 0 "$S/serve.sh" --print "$HOME/models/m" --users 4
  says "--device-profile $switches --kernel-cache"
  says "--pass-rule cost --join-prompts 8 --copy-blocks --users 4"
  if [ "$before" != 0.2.6 ]; then
    takes_the_options --copy-numbered "--users 4 --copy-numbered" "--first-token-first on"
  else
    takes_the_options
  fi
  if [ "$before" = 0.3.2 ] || [ "$before" = 0.3.1 ]; then
    takes_the_options --probe-widths "--users 4 --probe-widths"
  else
    # What is new in 0.3.1 it refuses by itself, and the script says why.
    expect 2 "$S/serve.sh" "$HOME/models/m" --plan-only --probe-widths
    says "--probe-widths is there from moe 0.3.1 on"
  fi
  [ "$(sha256sum <"$switches" | cut -d ' ' -f 1)" = a6fdf306bb00d53465ced376d81668a6d2ae4d3c7d090df82247311b62f022aa ] ||
    fail "the file of $before was changed; put new switches into that of a newer version"
  expect 0 "$S/serve.sh" --prepare "$TINY" --head-screen off
  says '"made":true,"name":"fast-v1"'
  old="$(packs)"
  expect 0 "$S/install.sh"
  says "before: $before"
  [ "$("$HOME/.local/bin/moe" --version)" = "moe 0.3.3" ] || fail "0.3.3 is not in use after the update"
  expect 0 "$S/serve.sh" --print "$HOME/models/m"
  says "--device-profile $S/radeon-8060s-all-0.3.3.json --kernel-cache"
  expect 1 "$S/serve.sh" "$HOME/models/m" --plan-only
  plain="$(tail -n 1 <<<"$out")"
  expect 1 "$M" serve --model "$HOME/models/m" --device-profile "$switches" \
    --kernel-cache "$D/current/moe-kernel-cache-radeon-8060s/kernel-cache" --pass-rule cost --join-prompts 8 --copy-blocks --plan-only
  [ "$(tail -n 1 <<<"$out")" = "$plain" ] || fail "0.3.3 does not take what a service of $before gives it"
  expect 0 "$S/serve.sh" --prepare "$TINY" --head-screen off
  says '"made":false,"name":"fast-v1"'
  [ "$(packs)" = "$old" ] || fail "the weights of $before were made again: $(packs)"
  expect 0 "$S/install.sh" --uninstall --version "$before"
  unset XDG_CACHE_HOME
  passed "$before with these scripts gets its own switches; the update to 0.3.3 keeps its weights and its service"
done

# An older version: it does not start with a switch it does not know, so it has to get
# its own file. A service that was written for it names that file, which therefore stays as it is.
expect 0 "$S/install.sh" --version 0.2.5
[ "$("$HOME/.local/bin/moe" --version)" = "moe 0.2.5" ] || fail "0.2.5 is not in use"
expect 0 "$S/serve.sh" --print "$HOME/models/m" --users 4
says "--device-profile $S/radeon-8060s-all.json --kernel-cache"
says "--copy-blocks --users 4"
takes_the_options
[ "$(sha256sum <"$S/radeon-8060s-all.json" | cut -d ' ' -f 1)" = 41c4161e82879341b1be0005ebed6099e0887351019ffef66794e31e56564768 ] ||
  fail "the file of 0.2.5 was changed; put new switches into that of a newer version"
expect 1 "$S/serve.sh" --prepare "$HOME/models/m"
says "has no such command"
expect 0 "$S/install.sh"
says "before: 0.2.5"
says "serve.sh --prepare"
expect 0 "$S/install.sh" --uninstall --version 0.2.5
passed "0.2.5 with these scripts gets its own switches; the update to 0.3.3"

expect 0 "$S/install.sh" --version 0.2.0
says "before: 0.3.3"
[ "$("$HOME/.local/bin/moe" --version)" = "moe 0.2.0" ] || fail "0.2.0 is not in use"
expect 0 "$S/serve.sh" --print "$HOME/models/m" --users 4
says "moe 0.2.0 is installed"
says "--device-profile radeon-8060s --kernel-cache $D/current/moe-kernel-cache-radeon-8060s/kernel-cache --users 4"
if grep -qF -e --copy-blocks -e 8060s-all <<<"$out"; then fail "0.2.0 gets switches it does not know"; fi
expect 0 "$S/serve.sh" --switches-off --print "$HOME/models/m"
if grep -qF "is installed" <<<"$out"; then fail "a note nobody needs"; fi
expect 0 "$S/install.sh"
[ "$("$HOME/.local/bin/moe" --version)" = "moe 0.3.3" ] || fail "0.3.3 is not in use again"
passed "to the old version and back"

echo mine >"$D/versions/0.2.0/mine.txt"
echo changed >>"$D/versions/0.2.0/NOTICE"
expect 0 "$S/install.sh" --uninstall --version 0.2.0
says "was changed after the installation"
[ -f "$D/versions/0.2.0/mine.txt" ] && [ -f "$D/versions/0.2.0/NOTICE" ] || fail "a file of the user is gone"
[ ! -e "$D/versions/0.2.0/moe" ] || fail "the program is still there"
[ "$("$HOME/.local/bin/moe" --version)" = "moe 0.3.3" ] || fail "the other version suffered"
expect 1 "$S/install.sh" --version 0.2.0
says "Nothing was changed"
passed "--uninstall leaves files that were added or changed"

# A list that leads out of the directory is not followed.
cp "$D/versions/0.3.3/installed.sha256" "$W/list"
printf '%064d  ../../../../../models/m/params.json\n' 0 >>"$D/versions/0.3.3/installed.sha256"
expect 0 "$S/install.sh" --uninstall --version 0.3.3
says "has no sound list"
[ -e "$D/versions/0.3.3/moe" ] || fail "files were removed by a list that is not sound"
cp "$W/list" "$D/versions/0.3.3/installed.sha256"
passed "a list that leads out of its directory is refused"

if [ -d /proc/self ]; then
  # Something in the directory that runs for a while.
  cp "$BASH" "$D/versions/0.3.3/busy"
  "$D/versions/0.3.3/busy" -c 'while :; do sleep 1; done' &
  sleeper=$!
  sleep 1
  expect 1 "$S/install.sh" --uninstall --version 0.3.3
  says "is running"
  kill "$sleeper"
  wait "$sleeper" 2>/dev/null || true
  rm -f "$D/versions/0.3.3/busy"
  passed "nothing is removed while it runs"
fi

rm -f "$D/versions/0.2.0/mine.txt" "$D/versions/0.2.0/NOTICE" "$D/versions/0.2.0/installed.sha256"
rmdir "$D/versions/0.2.0"
expect 0 "$S/install.sh" --uninstall --dry-run
[ -x "$M" ] || fail "--dry-run removed something"
expect 0 "$S/install.sh" --uninstall
[ ! -e "$D" ] || fail "left: $(find "$D" | head)"
[ ! -L "$HOME/.local/bin/moe" ] || fail "the link is left"
for f in .cache/moe/x models/m/params.json .local/share/moe-models/y; do
  [ "$(cat "$HOME/$f")" = keep ] || fail "$f was touched"
done
passed "--uninstall removes all of it and nothing else"

mkdir -p "$HOME/.local/bin"
echo theirs >"$HOME/.local/bin/moe"
expect 0 "$S/install.sh" --dir "$HOME/with space/moe"
says "was left as it is"
expect 0 "$S/install.sh" --uninstall --dir "$HOME/with space/moe"
[ "$(cat "$HOME/.local/bin/moe")" = theirs ] || fail "a command of somebody else was replaced"
[ ! -e "$HOME/with space/moe" ] || fail "left: $(find "$HOME/with space" | head)"
passed "another command of the same name is left alone; a path with a space"

# The model: only its three small files, by a copy of the script without the others.
grep -vE '^[0-9a-f]{64} [0-9]{8,} ' "$S/get-model.sh" |
  sed 's/consolidated.safetensors.index.json$/&"/' >"$W/small.sh"
G="$W/model"
expect 0 "$S/get-model.sh" --dry-run "$G"
says "63.3 GB"
[ ! -e "$G" ] || fail "--dry-run made the directory"
expect 1 bash "$W/small.sh" "$G"
says "no terminal"
[ ! -e "$G" ] || fail "loaded without being asked to"
expect 0 bash "$W/small.sh" --yes "$G"
says "Mistral 5 Ecosystem Open-Weight License"
expect 0 bash "$W/small.sh" --check "$G"
passed "the small files of the model are loaded and right"

I="$G/consolidated.safetensors.index.json"
cp "$I" "$W/index"
head -c 1000000 "$W/index" >"$I.partial"
rm -f "$I"
expect 0 bash "$W/small.sh" --yes "$G"
cmp "$I" "$W/index" || fail "the resumed file differs"
[ ! -e "$I.partial" ] || fail "the partial file is left"
passed "an interrupted load goes on"

rm -f "$I"
{ echo "not the beginning"; head -c 1000018 "$W/index" | tail -c 1000000; } >"$I.partial"
expect 1 bash "$W/small.sh" --yes "$G"
says "was thrown away"
[ ! -e "$I" ] && [ ! -e "$I.partial" ] || fail "a wrong file is left"
sed 's/a/b/' "$G/params.json" >"$W/params"
cp "$W/params" "$G/params.json"
expect 1 bash "$W/small.sh" --yes "$G"
says "It was left as it is"
cmp "$G/params.json" "$W/params" || fail "a file of the user was replaced"
expect 1 bash "$W/small.sh" --check "$G"
passed "wrong contents are noticed, and a file of the user is not replaced"

echo "ALL $n PASSED"
