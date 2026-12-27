#!/usr/bin/env bash
# Starts the server of an installation made by scripts/install.sh, for this machine only.
#
# See usage() below, or run: scripts/serve.sh --help
set -euo pipefail

usage() {
  cat <<'EOF'
Starts moe serve with the device profile radeon-8060s, on 127.0.0.1 only.

usage: scripts/serve.sh [--print | --unit] [MODEL_DIR] [options of moe serve]

  MODEL_DIR   the directory of the model (default: the one of scripts/get-model.sh)
  --print     only show the command
  --unit      write a systemd user service for the command to the output, start nothing
  --help      this text; those of the server: moe serve --help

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
case "${1:-}" in
--print | --unit)
  MODE="${1#--}"
  shift
  ;;
-h | --help)
  usage
  exit 0
  ;;
esac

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

install="${MOE_INSTALL_DIR:-$data/moe}"
# "current" stays in the path, so that a service goes on with the version of an update.
[ -d "$install/current" ] || die "no installation in $install. scripts/install.sh makes one;" \
  "if it was called with --dir, set MOE_INSTALL_DIR"
moe="$(cd -- "$install" && pwd)/current/moe"
cache="${moe%/moe}/moe-kernel-cache-radeon-8060s/kernel-cache"
[ -x "$moe" ] && [ -d "$cache" ] || die "the installation in $install is not complete"
[ -f "$model/params.json" ] || die "no model in $model. scripts/get-model.sh loads it"
model="$(cd -- "$model" && pwd)"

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

# Without a name of its own the model would be called like its directory.
command=("$moe" serve --model "$model" --device-profile radeon-8060s --kernel-cache "$cache" "$@")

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
  export MOE_HOST=127.0.0.1
  exec "${command[@]}"
  ;;
esac
