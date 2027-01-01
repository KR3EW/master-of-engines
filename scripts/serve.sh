#!/usr/bin/env bash
# Starts the server of an installation made by scripts/install.sh, for this machine only.
#
# See usage() below, or run: scripts/serve.sh --help
set -euo pipefail

usage() {
  cat <<'EOF'
Starts moe serve with the device profile radeon-8060s and nearly all its switches for speed on, on
127.0.0.1 only.

usage: scripts/serve.sh [--switches-off] [--disk] [--print | --unit] [MODEL_DIR] [options of moe serve]
       scripts/serve.sh --prepare [--print] [MODEL_DIR] [options of moe prepare]
       scripts/serve.sh --clear-disk [DIR]

  MODEL_DIR   the directory of the model (default: the one of scripts/get-model.sh)
  --switches-off
              the profile as it is in the program. The switches have never run on a device: if the
              server does not start, gets slower or writes nonsense, try this first
  --disk      for long conversations: up to 262144 tokens each, and those that do not fit into memory
              go to disk and come back from there instead of being read again. More below
  --clear-disk
              remove the conversations --disk has written, and end. Stop the server first
  --prepare   make the files the server otherwise makes while it is idle, and end: closer weights
              (3 GB) and a file for faster writing (0.5 GB). Takes ten minutes to an hour with all
              cores (estimated, not measured), once; do it before the first start. Needs moe 0.2.6
  --print     only show the command
  --unit      write a systemd user service for the command to the output, start nothing
  --help      this text; those of the server: moe serve --help

The switches are in scripts/radeon-8060s-all-0.3.3.json (0.3.2, 0.3.1, 0.3.0 and 0.2.6 have files of the same kind
with their number, 0.2.5 has radeon-8060s-all.json), --pass-rule cost, --join-prompts and --copy-blocks.
Some of them round differently, so single words of an answer can differ from those without.
  - With --tuned or another version than 0.2.5, 0.2.6 and 0.3.0 to 0.3.3 they stay off.
  - With --accuracy close only --pass-rule cost and --join-prompts are on, and from 0.3.2 on
    prefill.even_rows, from scripts/radeon-8060s-close-0.3.3.json. They change no token.
  - With --grow-context all but --copy-blocks are on. It rounds differently; for one user you can
    add it yourself.
  - With --copy-numbered, --copy-blocks stays on where moe takes both, which it says in
    "moe serve --help". Up to 0.3.2 it does not: there --copy-blocks stays off, and naming both is
    refused. moe has --copy-numbered from 0.3.0 on; 0.2.5 and 0.2.6 do not start with it.
  - --copy-numbered and --first-token-first, both new in 0.3.0, are on only if you name them.
  - All three switches that are new in 0.3.1 are off. --probe-widths is on if you name it; it needs
    --pass-rule cost. compact_experts and direct_kv are settings of a device profile and in none of
    the files here: docs/device-profile.md.
  - What is new in 0.3.2 is off too, except prefill.even_rows with --accuracy close, see above.
  - What is new in 0.3.3 is off as well. --probe-drafts is on if you name it; it needs
    --pass-rule cost. index_select is a setting of a device profile and in none of the files here.
  - An option you name yourself wins.

The server writes one answer at a time, and further requests wait. For more people add --users 2, 4
or 8; it then keeps fewer finished conversations in memory.

With --disk the text of conversations is written to disk, encrypted, which moe does not do otherwise.
It adds --grow-context, --max-context 262144 and these options:
  - --disk-dir ~/.local/share/moe-conversations. Another one has to be yours alone (chmod 700).
  - --disk-bytes: 100 GB, or half of what is free there if that is less. What was used longest ago
    makes room. With less than 20 GB free --disk is refused.
  - --disk-bytes-per-day 200G, to spare an SSD. Above it nothing is written until the next day (UTC).
  - --disk-keep-free, if this version of moe has it: up to 20 GB stay free, whoever fills the disk.
It also sets MOE_QUEUE_TIMEOUT_S=3600, unless you have set it: a request waits up to an hour for its turn
and not 60 seconds, after which it gets 503. Your client needs as much patience: nothing comes before
its turn. At most MOE_MAX_QUEUE requests (16) wait; further ones get 429 at once.
The key is only in memory: after a stop nobody can read the files, and the next start removes them.
With --disk-keep restarts, which you add yourself, conversations outlive a restart. The key then lies
beside them, and whoever can read your files, or a backup of them, can read the conversations. Up to
0.3.1 call --clear-disk before you exchange the files of the model: the server does not notice, and
the answers would be wrong.

Everything after MODEL_DIR goes to moe serve as it is, for example:

  scripts/serve.sh ~/models/mistral5-nano --plan-only         the memory plan, loads nothing
  scripts/serve.sh ~/models/mistral5-nano --users 4 --port 9000

As a service that runs in the background:

  mkdir -p ~/.config/systemd/user
  scripts/serve.sh --unit ~/models/mistral5-nano > ~/.config/systemd/user/moe.service
  systemctl --user daemon-reload
  systemctl --user start moe               # its log: journalctl --user -u moe -f

Variables: MOE_INSTALL_DIR, if scripts/install.sh was called with --dir. Those of the server
(MOE_API_KEY, MOE_MAX_QUEUE and others) reach it as they are, but not a service: set them there with
"systemctl --user edit moe". Only MOE_QUEUE_TIMEOUT_S is written into it, with --disk. MOE_HOST can
only be 127.0.0.1 here.
EOF
}
die() {
  printf 'error    %s\n' "$*" >&2
  exit 1
}
wrong_call() {
  printf 'error    %s\nTry: scripts/serve.sh --help\n' "$*" >&2
  exit 2
}

MODE=start
SWITCHES=1
OFF=0
CLOSE=0
PREPARE=0
DISK=0
CLEAR=0
while :; do
  case "${1:-}" in
  --print | --unit) MODE="${1#--}" ;;
  --prepare) PREPARE=1 ;;
  --switches-off) SWITCHES=0 OFF=1 ;;
  --disk) DISK=1 ;;
  --clear-disk) CLEAR=1 ;;
  -h | --help)
    usage
    exit 0
    ;;
  *) break ;;
  esac
  shift
done

[ -n "${HOME:-}" ] || die "HOME is not set"
data="${XDG_DATA_HOME:-$HOME/.local/share}"
conversations="$data/moe-conversations"

# Removes the files of moe serve --disk-dir, by their names, and nothing else. The count of bytes
# written today stays: the disk has not forgotten them either.
clear_disk() {
  local dir="$1" h="[0-9a-f]" name="" i
  if [ ! -d "$dir" ]; then
    echo "There are no conversations in $dir."
    return
  fi
  [ -f "$dir/shelf.lock" ] || die "$dir is not a directory of moe serve --disk-dir: it has no shelf.lock"
  command -v flock >/dev/null || die "this needs flock, from the package util-linux"
  # The server holds this lock as long as it runs.
  exec 9<>"$dir/shelf.lock"
  flock -n 9 || die "a server uses $dir; stop it first"
  # The key first: without it the rest is unreadable.
  rm -f -- "$dir/shelf.key"
  for ((i = 0; i < 64; i++)); do name="$name$h"; done
  LC_ALL=C find "$dir/" -maxdepth 1 -type f \( -name "[psh]-$name" -o -name "[psh]-$name.tmp" \) -exec rm -f -- {} +
  echo "The conversations in $dir are removed."
}
if [ "$CLEAR" = 1 ]; then
  [ "$MODE$SWITCHES$PREPARE$DISK" = start100 ] || wrong_call "--clear-disk goes with no other option"
  case "$#:${1:-}" in
  0:) ;;
  1:-* | 1:) wrong_call "--clear-disk takes a directory, or nothing" ;;
  1:*) conversations="$1" ;;
  *) wrong_call "--clear-disk takes one directory" ;;
  esac
  clear_disk "$conversations"
  exit 0
fi

model="$data/moe-models/NemoChonk-Nano-95B-A7B-Preview"
case "${1:-}" in
-* | '') [ "$#" -eq 0 ] || [ -n "$1" ] || wrong_call "the directory of the model has no name" ;;
*)
  model="$1"
  shift
  ;;
esac

for option in "$@"; do
  case "$option" in
  --switches-off | --print | --unit | --prepare | --disk | --clear-disk) wrong_call "$option has to come before the directory of the model and all other options" ;;
  esac
done

install="${MOE_INSTALL_DIR:-$data/moe}"
# "current" stays in the path, so that a service goes on with the version of an update.
[ -d "$install/current" ] || die "no installation in $install. scripts/install.sh makes one;" \
  "if it was called with --dir, set MOE_INSTALL_DIR"
moe="$(cd -- "$install" && pwd)/current/moe"
cache="${moe%/moe}/moe-kernel-cache-radeon-8060s/kernel-cache"
[ -x "$moe" ] && [ -d "$cache" ] || die "the installation in $install is not complete"
[ -f "$model/params.json" ] || die "no model in $model. scripts/get-model.sh loads it"
model="$(cd -- "$model" && pwd)"

if [ "$PREPARE" = 1 ]; then
  [ "$DISK" = 0 ] || wrong_call "--disk belongs to a start, not to --prepare"
  [ "$MODE" != unit ] || wrong_call "--prepare is done once, not by a service"
  "$moe" prepare --help >/dev/null 2>&1 ||
    die "$("$moe" --version 2>/dev/null || echo "this version") has no such command; scripts/install.sh installs a newer one"
  command=("$moe" prepare --model "$model" "$@")
  if [ "$MODE" = print ]; then
    printf '%q ' "${command[@]}"
    echo
    exit 0
  fi
  exec "${command[@]}"
fi

case "${MOE_HOST:-127.0.0.1}" in
127.0.0.1) ;;
*)
  die "this script serves this machine only, and MOE_HOST is $MOE_HOST. To be reached from others," \
    "call moe serve yourself and read 'Binding outside loopback' in docs/server.md first"
  ;;
esac
for option in "$@"; do
  case "$option" in
  --model | --model=* | --device-profile | --device-profile=* | --kernel-cache | --kernel-cache=*)
    wrong_call "${option%%=*} is set by this script; to change it, call moe serve yourself"
    ;;
  esac
done

version="$("$moe" --version 2>/dev/null || true)"

# Whether an option is in the call, and its value.
value_of() {
  local name="$1" option previous="" found=1
  shift
  value=""
  for option in "$@"; do
    case "$option" in
    "$name="*) value="${option#*=}" found=0 ;;
    "$name") found=0 ;;
    *) [ "$previous" != "$name" ] || value="$option" ;;
    esac
    previous="$option"
  done
  return "$found"
}

# --disk: a directory that works, and limits that fit the disk it is on. What cannot work ends here.
# moe itself opens the directory only after minutes of loading (0.3.1 and older).
disk_dir=""
disk_says=""
queue=""
if [ "$DISK" = 1 ]; then
  case "$version" in
  "" | "moe 0.1."* | "moe 0.2."[0-3] | "moe 0.2."[0-3]-*)
    die "--disk needs moe 0.2.4 or newer, and ${version:-an unknown version} is installed. Those before have no" \
      "such option, or one that could lead to wrong answers. scripts/install.sh installs a newer one"
    ;;
  esac
  more=()
  value_of --grow-context "$@" || more+=(--grow-context)
  value_of --max-context "$@" || more+=(--max-context 262144)
  if value_of --disk-dir "$@"; then
    disk_dir="$value"
  else
    disk_dir="$conversations"
    more+=(--disk-dir "$disk_dir")
  fi
  case "$disk_dir" in /*) ;; *) wrong_call "--disk-dir has to begin with /, so that a service finds it too" ;; esac

  # The server makes the directory. Until then the one above it says what is possible.
  at="$disk_dir"
  while [ ! -e "$at" ] && [ ! -L "$at" ]; do at="$(dirname -- "$at")"; done
  [ -d "$at" ] || die "$at is not a directory"
  [ -r "$at" ] && [ -w "$at" ] && [ -x "$at" ] || die "you cannot write to $at, where the conversations should go"
  used=0
  if [ "$at" = "$disk_dir" ]; then
    [ -O "$at" ] || die "$at belongs to another user"
    rights="$(ls -ld -- "$at/")"
    [ "${rights:4:6}" = "------" ] || die "others can open $at. The conversations need a directory of their own that is" \
      "yours alone: chmod 700, or name another one with --disk-dir"
    used="$(du -sk -- "$at/" 2>/dev/null | cut -f 1 || true)"
    [[ "$used" =~ ^[0-9]+$ ]] || used=0
  fi
  case "$(stat -f -c %T -- "$at" 2>/dev/null || true)" in
  tmpfs | ramfs) die "$at is in memory, not on a disk. Name another directory with --disk-dir" ;;
  esac

  # In KB; what the conversations take already counts as free for them.
  free=""
  line="$(LC_ALL=C df -Pk -- "$at" 2>/dev/null | tail -n 1 || true)"
  if [[ "$line" =~ [[:space:]]([0-9]+)[[:space:]]+[0-9]+%[[:space:]] ]]; then free="${BASH_REMATCH[1]}"; fi
  gb() { echo $(($1 / 1048576)); } # as moe reads the G behind a number
  keep=20
  if [ -n "$free" ]; then
    half="$(gb $(((free + used) / 2)))"
    if [ $((half / 2)) -lt "$keep" ]; then keep=$((half / 2)); fi
  fi
  if value_of --disk-bytes "$@"; then
    most="$value"
  else
    [ -n "$free" ] || die "how much is free in $at could not be read. Say how much --disk may take: --disk-bytes 50G"
    [ "$half" -ge 10 ] || die "only $(gb $((free + used))) GB are free in $at, and --disk takes no more than half of that. One long" \
      "conversation alone can take 6 GB. Name another disk with --disk-dir, or set --disk-bytes yourself"
    if [ "$half" -gt 100 ]; then half=100; fi
    most="${half}G"
    more+=(--disk-bytes "$most")
  fi
  if value_of --disk-bytes-per-day "$@"; then
    day="$value"
  else
    day=200G
    more+=(--disk-bytes-per-day "$day")
  fi
  # A version that does not have it would not start.
  if ! value_of --disk-keep-free "$@" && [ "$keep" -gt 0 ] && "$moe" serve --help 2>/dev/null | grep -e --disk-keep-free >/dev/null; then
    more+=(--disk-keep-free "${keep}G")
  fi
  disk_says="Conversations that do not fit into memory go to $disk_dir, encrypted: at most ${most/%G/ GB}, and at most"
  disk_says="$disk_says ${day/%G/ GB} a day."
  if [ -n "$free" ]; then disk_says="$disk_says $(gb "$free") GB are free there now."; fi
  value_of --disk-keep "$@" || true
  if [ "$value" = restarts ]; then
    case "$version" in
    "moe 0.2."* | "moe 0.3."[01])
      echo "warning  $version does not notice if you exchange the files of the model for others of the same names and sizes," \
        "and goes on with saved conversations that do not fit them: wrong answers. Before you do that, stop the server and" \
        "call scripts/serve.sh --clear-disk $disk_dir" >&2
      ;;
    esac
    disk_says="$disk_says They outlive a restart. The key lies beside them: whoever can read your files can read the conversations."
  else
    disk_says="$disk_says The key is only in memory: after a stop nobody can read them, and the next start removes them."
  fi
  # A request waits until those before it are done, and the server gives it up after 60 seconds. With long
  # conversations that is too short: replayed with about ten at a time, 95 of 100 requests waited at most 43 minutes.
  queue="${MOE_QUEUE_TIMEOUT_S:-3600}"
  if [ "$MODE" = unit ] && ! { [[ "$queue" =~ ^([0-9]{1,5})([.][0-9]+)?$ ]] && [ $((10#${BASH_REMATCH[1]})) -le 86400 ]; }; then
    wrong_call "MOE_QUEUE_TIMEOUT_S: not a number of seconds from 0 to 86400"
  fi
  disk_says="$disk_says A request waits up to $queue seconds for its turn (MOE_QUEUE_TIMEOUT_S); your client may give up sooner."
  disk_says="$disk_says This has never run on a device."
  set -- "$@" ${more[@]+"${more[@]}"}
fi

# The switches. An option that is named in the call wins over the one from here.
profile=radeon-8060s
more=()
given=" " # the names of the options, and the call with every value behind a "="
call=""
for option in "$@"; do
  word="${option//[[:space:]]/_}"
  case "$word" in
  -*)
    given="$given${word%%=*} "
    call="$call $word"
    ;;
  *) call="$call=$word" ;;
  esac
done
call="$call "
has() { case "$given" in *" $1 "*) ;; *) return 1 ;; esac }
is() { case "$call" in *" $1 "*) ;; *) return 1 ;; esac }
if has --tuned; then SWITCHES=0; fi
if is --accuracy=close; then CLOSE=1; fi

# moe refuses these as well, but the second only after minutes of loading, and a service all of them
# only when it is started.
for name in --users --accuracy --tuned --grow-context --pass-rule --pass-users --draft-users --join-prompts --copy-rows --copy-blocks --probe-widths --probe-drafts --disk-dir --disk-bytes --disk-bytes-per-day --disk-keep; do
  case "$given" in *" $name "*" $name "* | *" $name $name "*) wrong_call "$name is there twice" ;; esac
done
if { has --pass-users || has --draft-users; } && { is --pass-rule=cost || is --pass-rule=count; }; then
  wrong_call "--pass-users and --draft-users belong to --pass-rule limits"
fi
if has --grow-context && has --copy-blocks && has --users && ! is --users=1 && ! is --copy-rows=0; then
  wrong_call "--copy-blocks does not go with --grow-context for several users"
fi
# Only newer versions take --copy-numbered beside --copy-blocks. Which, the version says itself.
numbered_and_blocks() {
  # shellcheck disable=SC2016 # backquotes as the help has them
  "$moe" serve --help 2>/dev/null | tr -s ' \n' ' ' | grep -F 'Goes together with `--copy-blocks`' >/dev/null
}
if has --copy-numbered && has --copy-blocks && ! numbered_and_blocks; then
  wrong_call "--copy-numbered does not go with --copy-blocks"
fi
# Without a rule in the call it is cost from below. With --switches-off it is not, and with --tuned
# only moe knows.
for name in --probe-widths --probe-drafts; do
  if has "$name" && ! is --pass-rule=cost; then
    if has --pass-rule || has --pass-users || has --draft-users || { [ "$SWITCHES" = 0 ] && ! has --tuned; }; then
      wrong_call "$name belongs to --pass-rule cost"
    fi
  fi
done
# A version does not start with a switch it does not know, so each has a file of its own. The one of
# 0.2.5 never changes: a service that serve.sh --unit wrote for 0.2.5 names it.
switches=""
case "$version" in
"moe 0.3.3") switches=radeon-8060s-all-0.3.3.json ;;
"moe 0.3.2") switches=radeon-8060s-all-0.3.2.json ;;
"moe 0.3.1") switches=radeon-8060s-all-0.3.1.json ;;
"moe 0.3.0") switches=radeon-8060s-all-0.3.0.json ;;
"moe 0.2.6") switches=radeon-8060s-all-0.2.6.json ;;
"moe 0.2.5") switches=radeon-8060s-all.json ;;
*)
  if [ "$SWITCHES" = 1 ]; then
    echo "note     ${version:-an unknown version} is installed. The switches of this script are for moe 0.2.5," \
      "0.2.6 and 0.3.0 to 0.3.3, so they stay off, and it can be slower. scripts/install.sh installs a version that has them" >&2
  fi
  SWITCHES=0
  ;;
esac
# Only a word about these: the option stays in the call, and the program refuses it itself.
case "$version" in
"moe 0.1."* | "moe 0.2."*)
  ! has --copy-numbered ||
    echo "note     --copy-numbered is there from moe 0.3.0 on, and $version does not start with it" >&2
  ;;
esac
case "$version" in
"moe 0.1."* | "moe 0.2."* | "moe 0.3.0")
  ! has --probe-widths ||
    echo "note     --probe-widths is there from moe 0.3.1 on, and $version does not start with it" >&2
  ;;
esac
if has --probe-drafts && ! "$moe" serve --help 2>/dev/null | grep -e --probe-drafts >/dev/null; then
  echo "note     ${version:-this version} does not have --probe-drafts and does not start with it" >&2
fi
EVEN=0
if [ "$SWITCHES" = 1 ]; then
  # --accuracy close is refused with other kernels than those of the built-in profile. From 0.3.2 on one
  # setting goes with it: prefill.even_rows, the same kernels by a rule of Vulkan they break otherwise.
  if [ "$CLOSE" = 1 ]; then
    case "$version" in
    "moe 0.2."* | "moe 0.3."[01]) switches="" ;;
    *) switches="${switches/-all-/-close-}" EVEN=1 ;;
    esac
  fi
  if [ -n "$switches" ]; then
    profile="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/$switches"
    [ -f "$profile" ] || die "$profile is missing. --switches-off does without it"
  fi
  has --pass-rule || has --pass-users || has --draft-users || more+=(--pass-rule cost)
  has --join-prompts || more+=(--join-prompts 8)
  # The two above change no token. This one does, so it is not added where it was not on before:
  # with --grow-context (with several users moe refuses it there) and --accuracy close.
  # Nor beside --copy-numbered where the version does not take both.
  [ "$CLOSE" = 1 ] || has --grow-context || has --copy-blocks || has --copy-rows ||
    { has --copy-numbered && ! numbered_and_blocks; } || more+=(--copy-blocks)
fi

# Off is off: also what a newer version puts into its profile by itself.
if [ "$OFF" = 1 ] && ! has --ready-switches && "$moe" serve --help 2>/dev/null | grep -e --ready-switches >/dev/null; then
  more+=(--ready-switches off)
fi

# Without a name of its own the model would be called like its directory.
command=("$moe" serve --model "$model" --device-profile "$profile" --kernel-cache "$cache"
  ${more[@]+"${more[@]}"} "$@")

# How long a stop may take: running answers get MOE_SHUTDOWN_GRACE_S (30 s), and beside that
# --save-on-stop seconds go to conversations that are not on disk yet. 15 seconds more, so that
# systemd does not end the server while it is about to end by itself.
stop_after() {
  local longest=30 previous="" option value
  for option in "$@"; do
    value=""
    case "$option" in
    --save-on-stop=*) value="${option#*=}" ;;
    *) [ "$previous" != --save-on-stop ] || value="$option" ;;
    esac
    previous="$option"
    [ -n "$value" ] || continue
    [[ "$value" =~ ^([0-9]{1,5})(\.[0-9]+)?$ ]] || wrong_call "--save-on-stop: not a number of seconds: $value"
    value=$((10#${BASH_REMATCH[1]} + 1))
    if [ "$value" -gt "$longest" ]; then longest="$value"; fi
  done
  echo $((longest + 15))
}

# A word for ExecStart=: quoted, and nothing in it means anything to systemd.
unit_word() {
  local w="$1"
  case "$w" in
  *[[:cntrl:]]*) die "a path or option has a control character" ;;
  esac
  w="${w//\\/\\\\}"
  w="${w//\"/\\\"}"
  w="${w//%/%%}"
  w="${w//\$/\$\$}"
  printf '"%s"' "$w"
}

case "$MODE" in
print)
  printf 'MOE_HOST=127.0.0.1'
  [ -z "$queue" ] || printf ' MOE_QUEUE_TIMEOUT_S=%q' "$queue"
  printf ' %q' "${command[@]}"
  echo
  ;;
unit)
  seconds="$(stop_after "$@")"
  line=""
  for word in "${command[@]}"; do
    quoted="$(unit_word "$word")"
    line="$line $quoted"
  done
  needs=""
  if [ "$DISK" = 1 ]; then
    unit_word "$disk_dir" >/dev/null
    # Only now, when nothing else can be wrong. Without its disk the service would write to the one below.
    (umask 077 && mkdir -p -- "$disk_dir") || die "$disk_dir could not be made"
    needs=$'\n'"# Without it the disk is not mounted. The conversations would fill the one below."
    needs="$needs"$'\n'"AssertPathIsDirectory=${disk_dir//%/%%}"
  fi
  waits=""
  if [ -n "$queue" ]; then waits=$'\n'"Environment=MOE_QUEUE_TIMEOUT_S=$queue"; fi
  cat <<EOF
# Written by scripts/serve.sh --unit. For ~/.config/systemd/user/moe.service
[Unit]
Description=MoE, server for Mistral 5 Nano on 127.0.0.1$needs

[Service]
Type=exec
Environment=MOE_HOST=127.0.0.1$waits
ExecStart=${line# }
# Running answers may finish for 30 seconds, and conversations are written for --save-on-stop.
KillSignal=SIGTERM
TimeoutStopSec=$seconds
# On purpose no restart by itself: if the server stopped because the GPU did not answer in time,
# somebody should look first. A loop of starts could hang the machine again and again.
Restart=no
NoNewPrivileges=yes
UMask=0077

[Install]
# "systemctl --user enable moe" starts it at your login. To have it start with the machine and
# go on after you log out as well: loginctl enable-linger
WantedBy=default.target
EOF
  ;;
start)
  echo "Starting on 127.0.0.1. Loading takes minutes; Ctrl-C stops the server." >&2
  if [ "$SWITCHES$CLOSE" = 11 ]; then
    # What is named in the call can turn off one of the two or both, and turn on --copy-blocks.
    cost=1
    join=1
    blocks=0
    only=" only"
    if has --pass-users || has --draft-users || { has --pass-rule && ! is --pass-rule=cost; }; then cost=0; fi
    if is --join-prompts=1; then join=0; fi
    if has --copy-blocks && ! is --copy-rows=0; then
      blocks=1
      only=","
    fi
    case "$cost$join$blocks" in
    11*)
      echo "With --accuracy close$only --pass-rule cost and --join-prompts are on, for several users. They have never" \
        "run on a device; --switches-off starts without them." >&2
      ;;
    001)
      echo "With --accuracy close and these options only --copy-blocks is on, because you named it. It can round differently," \
        "so single words of an answer can differ." >&2
      ;;
    000)
      [ "$EVEN" = 1 ] || echo "With --accuracy close and these options no switch of this script is on." >&2
      ;;
    *)
      if [ "$cost" = 1 ]; then on="--pass-rule cost"; else on="--join-prompts"; fi
      echo "With --accuracy close and these options$only $on is on, for several users. It has never run on a device;" \
        "--switches-off starts without what this script adds." >&2
      ;;
    esac
    if [ "$blocks" = 1 ] && [ "$cost$join" != 00 ]; then
      echo "--copy-blocks is on as well, because you named it. It can round differently, so single words of an answer" \
        "can differ." >&2
    fi
    if [ "$EVEN" = 1 ]; then
      echo "Prompts are read with prefill.even_rows, which keeps to a rule of Vulkan and changes no token. It can make reading" \
        "slower, and has never run on a device; --switches-off starts without it." >&2
    fi
  elif [ "$SWITCHES" = 1 ]; then
    echo "Nearly all switches for speed are on. They have never run on a device; --switches-off starts without them." >&2
  fi
  if ! has --users && ! has --plan-only && ! has --help && ! has -h; then
    echo "For one user: one answer is written at a time, further requests wait. For more people add --users 2, 4 or 8;" \
      "fewer finished conversations then stay in memory." >&2
  fi
  if [ "$DISK" = 1 ]; then
    echo "$disk_says" >&2
  elif has --grow-context && ! has --disk-dir && ! has --plan-only; then
    echo "Long conversations that do not fit into memory are read again, which can take minutes. To keep them on disk," \
      "encrypted, start with scripts/serve.sh --disk; --help says what that means." >&2
  fi
  # Only a hint: whether a file fits this model, the server finds out itself.
  case "$given" in
  *" --accuracy "* | *" --pack-cache "* | *" --tier "* | *" --plan-only "*) ;;
  *)
    if { [ "$version" = "moe 0.2.6" ] || [ "$version" = "moe 0.3.0" ] || [ "$version" = "moe 0.3.1" ] ||
      [ "$version" = "moe 0.3.2" ] || [ "$version" = "moe 0.3.3" ]; } &&
      ! compgen -G "${XDG_CACHE_HOME:-$HOME/.cache}/moe/fast-v1-*.moepack" >/dev/null; then
      echo "The closer weights are not made yet: this start uses others, and the next one gives other answers." \
        "To avoid that, stop here and run scripts/serve.sh --prepare first." >&2
    fi
    ;;
  esac
  export MOE_HOST=127.0.0.1
  [ -z "$queue" ] || export MOE_QUEUE_TIMEOUT_S="$queue"
  exec "${command[@]}"
  ;;
esac
