#!/usr/bin/env bash
# Starts the server of an installation made by scripts/install.sh, for this machine only.
#
# See usage() below, or run: scripts/serve.sh --help
set -euo pipefail

usage() {
  cat <<'EOF'
Starts moe serve with the device profile radeon-8060s and nearly all its switches for speed on, on
127.0.0.1 only.

usage: scripts/serve.sh [--switches-off] [--print | --unit] [MODEL_DIR] [options of moe serve]
       scripts/serve.sh --prepare [--print] [MODEL_DIR] [options of moe prepare]

  MODEL_DIR   the directory of the model (default: the one of scripts/get-model.sh)
  --switches-off
              the profile as it is in the program. The switches have never run on a device: if the
              server does not start, gets slower or writes nonsense, try this first
  --prepare   make the files the server otherwise makes while it is idle, and end: closer weights
              (3 GB) and a file for faster writing (0.5 GB). Takes ten minutes to an hour with all
              cores (estimated, not measured), once; do it before the first start. Needs moe 0.2.6
  --print     only show the command
  --unit      write a systemd user service for the command to the output, start nothing
  --help      this text; those of the server: moe serve --help

The switches are in scripts/radeon-8060s-all-0.3.1.json (0.3.0 and 0.2.6 have files of the same kind
with their number, 0.2.5 has radeon-8060s-all.json), --pass-rule cost, --join-prompts and --copy-blocks.
Some of them round differently, so single words of an answer can differ from those without.
  - With --tuned or another version than 0.2.5, 0.2.6, 0.3.0 and 0.3.1 they stay off.
  - With --accuracy close only --pass-rule cost and --join-prompts are on. They change no token.
  - With --grow-context all but --copy-blocks are on. It rounds differently; for one user you can
    add it yourself.
  - With --copy-numbered, --copy-blocks stays off, and naming both is refused. moe has
    --copy-numbered from 0.3.0 on; 0.2.5 and 0.2.6 do not start with it.
  - --copy-numbered and --first-token-first, both new in 0.3.0, are on only if you name them.
  - All three switches that are new in 0.3.1 are off. --probe-widths is on if you name it; it needs
    --pass-rule cost. compact_experts and direct_kv are settings of a device profile and in none of
    the files here: docs/device-profile.md.
  - An option you name yourself wins.

The server writes one answer at a time, and further requests wait. For more people add --users 2, 4
or 8; it then keeps fewer finished conversations in memory.

Everything after MODEL_DIR goes to moe serve as it is, for example:

  scripts/serve.sh ~/models/mistral5-nano --plan-only         the memory plan, loads nothing
  scripts/serve.sh ~/models/mistral5-nano --users 4 --port 9000

As a service that runs in the background:

  mkdir -p ~/.config/systemd/user
  scripts/serve.sh --unit ~/models/mistral5-nano > ~/.config/systemd/user/moe.service
  systemctl --user daemon-reload
  systemctl --user start moe               # its log: journalctl --user -u moe -f

Variables: MOE_INSTALL_DIR, if scripts/install.sh was called with --dir. Those of the server
(MOE_API_KEY, MOE_QUEUE_TIMEOUT_S and others) reach it as they are, but not a service: set them
there with "systemctl --user edit moe". MOE_HOST can only be 127.0.0.1 here.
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
CLOSE=0
PREPARE=0
while :; do
  case "${1:-}" in
  --print | --unit) MODE="${1#--}" ;;
  --prepare) PREPARE=1 ;;
  --switches-off) SWITCHES=0 ;;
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
  --switches-off | --print | --unit | --prepare) wrong_call "$option has to come before the directory of the model and all other options" ;;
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
for name in --users --accuracy --tuned --grow-context --pass-rule --pass-users --draft-users --join-prompts --copy-rows --copy-blocks --probe-widths; do
  case "$given" in *" $name "*" $name "* | *" $name $name "*) wrong_call "$name is there twice" ;; esac
done
if { has --pass-users || has --draft-users; } && { is --pass-rule=cost || is --pass-rule=count; }; then
  wrong_call "--pass-users and --draft-users belong to --pass-rule limits"
fi
if has --grow-context && has --copy-blocks && has --users && ! is --users=1 && ! is --copy-rows=0; then
  wrong_call "--copy-blocks does not go with --grow-context for several users"
fi
if has --copy-numbered && has --copy-blocks; then
  wrong_call "--copy-numbered does not go with --copy-blocks"
fi
# Without a rule in the call it is cost from below. With --switches-off it is not, and with --tuned
# only moe knows.
if has --probe-widths && ! is --pass-rule=cost; then
  if has --pass-rule || has --pass-users || has --draft-users || { [ "$SWITCHES" = 0 ] && ! has --tuned; }; then
    wrong_call "--probe-widths belongs to --pass-rule cost"
  fi
fi
# A version does not start with a switch it does not know, so each has a file of its own. The one of
# 0.2.5 never changes: a service that serve.sh --unit wrote for 0.2.5 names it.
version="$("$moe" --version 2>/dev/null || true)"
switches=""
case "$version" in
"moe 0.3.1") switches=radeon-8060s-all-0.3.1.json ;;
"moe 0.3.0") switches=radeon-8060s-all-0.3.0.json ;;
"moe 0.2.6") switches=radeon-8060s-all-0.2.6.json ;;
"moe 0.2.5") switches=radeon-8060s-all.json ;;
*)
  if [ "$SWITCHES" = 1 ]; then
    echo "note     ${version:-an unknown version} is installed. The switches of this script are for moe 0.2.5," \
      "0.2.6, 0.3.0 and 0.3.1, so they stay off, and it can be slower. scripts/install.sh installs a version that has them" >&2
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
if [ "$SWITCHES" = 1 ]; then
  # --accuracy close is refused with other kernels than those of the built-in profile.
  if [ "$CLOSE" = 0 ]; then
    profile="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/$switches"
    [ -f "$profile" ] || die "$profile is missing. --switches-off does without it"
  fi
  has --pass-rule || has --pass-users || has --draft-users || more+=(--pass-rule cost)
  has --join-prompts || more+=(--join-prompts 8)
  # The two above change no token. This one does, so it is not added where it was not on before:
  # with --grow-context (with several users moe refuses it there) and --accuracy close.
  # Nor beside --copy-numbered, which it does not go with.
  [ "$CLOSE" = 1 ] || has --grow-context || has --copy-blocks || has --copy-rows || has --copy-numbered || more+=(--copy-blocks)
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
  cat <<EOF
# Written by scripts/serve.sh --unit. For ~/.config/systemd/user/moe.service
[Unit]
Description=MoE, server for Mistral 5 Nano on 127.0.0.1

[Service]
Type=exec
Environment=MOE_HOST=127.0.0.1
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
    000) echo "With --accuracy close and these options no switch of this script is on." >&2 ;;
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
  elif [ "$SWITCHES" = 1 ]; then
    echo "Nearly all switches for speed are on. They have never run on a device; --switches-off starts without them." >&2
  fi
  if ! has --users && ! has --plan-only && ! has --help && ! has -h; then
    echo "For one user: one answer is written at a time, further requests wait. For more people add --users 2, 4 or 8;" \
      "fewer finished conversations then stay in memory." >&2
  fi
  # Only a hint: whether a file fits this model, the server finds out itself.
  case "$given" in
  *" --accuracy "* | *" --pack-cache "* | *" --tier "* | *" --plan-only "*) ;;
  *)
    if { [ "$version" = "moe 0.2.6" ] || [ "$version" = "moe 0.3.0" ] || [ "$version" = "moe 0.3.1" ]; } &&
      ! compgen -G "${XDG_CACHE_HOME:-$HOME/.cache}/moe/fast-v1-*.moepack" >/dev/null; then
      echo "The closer weights are not made yet: this start uses others, and the next one gives other answers." \
        "To avoid that, stop here and run scripts/serve.sh --prepare first." >&2
    fi
    ;;
  esac
  export MOE_HOST=127.0.0.1
  exec "${command[@]}"
  ;;
esac
