#!/usr/bin/env bash
# Loads the checkpoint MoE runs, at one fixed revision, and checks every file: size and SHA-256.
# A load that was interrupted goes on where it stopped.
#
# See usage() below, or run: scripts/get-model.sh --help
set -euo pipefail
export LC_ALL=C

REPO="mistralai/NemoChonk-Nano-95B-A7B-Preview"
REVISION="001e8a39c5a0559a4da5683056bcc5547f0a2a18"
BASE_URL="https://huggingface.co/$REPO/resolve/$REVISION"

# "<sha256> <bytes> <file>", all of this revision. Small files first: if something is wrong with
# the connection, it shows before the big ones.
FILES="\
6fe2ba6703c7530629e338d7e6cbb5e31a3bce8140872798fd75f21f2f70d38b 3010 LICENSE.md
71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297 3908 params.json
9e0350894488e0523c593261ce9a952fb89ef2c8b086ad75cba7943c848bd36c 5169469 consolidated.safetensors.index.json
27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c 33528416 tekken.json
259048d286b6ba23b26c9664336be73976a7d9f296ac975420152c9a26b5bf54 3314684526 consolidated-00004-of-00004.safetensors
f7a6ffbcbe96242076b318ede8d13e9e38564722a32408d8518a8120ba25ba3e 19998636842 consolidated-00001-of-00004.safetensors
6b7d762f3d42c0814af95b8072eeb80cf6fdf84bce5a11872cc76d8d7b5f156e 19978548978 consolidated-00002-of-00004.safetensors
c223213ae9037270e62d21d140c9df7dea0811c7f7cd5586b2cb1eeb59e3e1c5 19998712196 consolidated-00003-of-00004.safetensors"

usage() {
  cat <<EOF
Loads the model $REPO (63 GB) and checks it.

usage: scripts/get-model.sh [--yes] [--dry-run | --check] [DIR]

  DIR         where to put it
              (default: \$XDG_DATA_HOME/moe-models/${REPO##*/}, or in ~/.local/share)
  --yes       do not ask before loading; needed where no terminal is
  --dry-run   only say what is missing; load nothing, check only sizes
  --check     only check the files that are there, with their SHA-256; load nothing
  --help      this text

Files that are there and right are not loaded again. A file of the same name with other contents
is never overwritten. Interrupted? Run the same call again.

Exit status: 0 the model is complete (or --dry-run), 1 an error, 2 a wrong call.
EOF
}

die() {
  printf 'error    %s\n' "$*" >&2
  exit 1
}
wrong_call() {
  printf 'error    %s\nTry: scripts/get-model.sh --help\n' "$*" >&2
  exit 2
}
size_of() { wc -c <"$1" | tr -d ' '; }
gb() { awk -v n="$1" 'BEGIN {printf "%.1f GB", n / 1e9}'; }

# Compares the file with its SHA-256.
right() { [ "$(sha256sum <"$1" | cut -d ' ' -f 1)" = "$2" ]; }

YES=0 MODE=load DIR=""
while [ "$#" -gt 0 ]; do
  case "$1" in
  --yes) YES=1 ;;
  --dry-run | --check)
    [ "$MODE" = load ] || wrong_call "--dry-run and --check do not go together"
    MODE="${1#--}"
    ;;
  -h | --help)
    usage
    exit 0
    ;;
  -*) wrong_call "unknown option: $1" ;;
  '') wrong_call "the directory has no name" ;;
  *)
    [ -z "$DIR" ] || wrong_call "one directory only"
    DIR="$1"
    ;;
  esac
  shift
done
if [ -z "$DIR" ]; then
  [ -n "${HOME:-}" ] || die "HOME is not set; name a directory"
  DIR="${XDG_DATA_HOME:-$HOME/.local/share}/moe-models/${REPO##*/}"
fi
case "$DIR" in
/*) ;;
*) DIR="$PWD/$DIR" ;;
esac
for tool in curl sha256sum awk; do
  command -v "$tool" >/dev/null 2>&1 || die "not installed: $tool"
done

# What is there, by size.
missing=0 total=0
while read -r sum bytes name; do
  total=$((total + bytes))
  if [ -e "$DIR/$name" ]; then
    have="$(size_of "$DIR/$name")"
    [ "$have" = "$bytes" ] ||
      die "$DIR/$name has $have bytes, expected $bytes. It is not from this script or damaged;" \
        "it was left as it is. Move it away and run this again"
  elif [ -e "$DIR/$name.partial" ]; then
    have="$(size_of "$DIR/$name.partial")"
    [ "$have" -le "$bytes" ] || die "$DIR/$name.partial is larger than the file should be. Move it away and run this again"
    missing=$((missing + bytes - have))
    [ "$MODE" = load ] || echo "partly   $name ($(gb "$have") of $(gb "$bytes"))"
  else
    missing=$((missing + bytes))
    [ "$MODE" = load ] || echo "missing  $name ($(gb "$bytes"))"
  fi
done <<<"$FILES"

echo "Model     $REPO"
echo "Revision  $REVISION"
echo "Size      $(gb "$total"), still to load: $(gb "$missing")"
echo "To        $DIR"
if [ "$MODE" = dry-run ]; then
  echo "Nothing was loaded; the contents of files that are there were not checked."
  exit 0
fi

check_all() {
  local sum bytes name wrong=0
  while read -r sum bytes name; do
    if [ ! -f "$DIR/$name" ]; then
      wrong=1
    elif right "$DIR/$name" "$sum"; then
      echo "ok       $name"
    else
      echo "error    $name has other contents than the file of this revision" >&2
      wrong=1
    fi
  done <<<"$FILES"
  return "$wrong"
}
if [ "$MODE" = check ]; then
  check_all || die "the model is not complete or not right"
  echo "The model is complete, and every file is right."
  exit 0
fi

if [ "$missing" -gt 0 ]; then
  cat <<EOF

License   Mistral 5 Ecosystem Open-Weight License, not that of MoE:
          https://huggingface.co/$REPO/blob/$REVISION/LICENSE.md
          It is a modified MIT license. Among other things, a separate license from Mistral is
          needed by whoever offers the model to others as a service, and by companies with
          more than 1 billion US dollars of revenue a year. This is a summary, the text counts.

EOF
  at="$DIR"
  while [ ! -d "$at" ]; do at="$(dirname -- "$at")"; done
  free="$(df -Pk -- "$at" | awk 'NR == 2 {printf "%.0f", $4 * 1024}')"
  # One GB more, so that the disk is not full to the last byte.
  if [ "${free:-0}" -lt $((missing + 1000000000)) ]; then
    die "$(gb "${free:-0}") are free in $at, $(gb $((missing + 1000000000))) are needed"
  fi
  if [ "$YES" = 0 ]; then
    [ -t 0 ] || die "no terminal to ask on; --yes loads without asking"
    read -r -p "Load $(gb "$missing") and accept the license of the model? [y/N] " answer
    case "$answer" in
    y | Y | yes) ;;
    *) die "nothing was loaded" ;;
    esac
  fi
  mkdir -p -- "$DIR"
fi

# Loads the rest of a file. curl alone would begin its own repeats at the old place, so each try
# is a call of its own and begins at the present end of the file.
load() {
  local name="$1" bytes="$2" partial="$DIR/$1.partial" try=0 before now
  while :; do
    before=0
    [ ! -e "$partial" ] || before="$(size_of "$partial")"
    [ "$before" -lt "$bytes" ] || return 0
    curl --proto '=https' --tlsv1.2 --fail --location --show-error --progress-bar \
      --connect-timeout 30 --speed-limit 1000 --speed-time 60 \
      --continue-at - --output "$partial" "$BASE_URL/$name" || true
    now=0
    [ ! -e "$partial" ] || now="$(size_of "$partial")"
    [ "$now" -lt "$bytes" ] || return 0
    # Ten tries in a row that bring nothing are enough.
    if [ "$now" -gt "$before" ]; then try=0; else try=$((try + 1)); fi
    [ "$try" -lt 10 ] || die "$name: no progress any more. Run the same call again later, it goes on from here"
    echo "interrupted at $(gb "$now"), going on" >&2
    sleep "$((try < 5 ? 5 : 30))"
  done
}

while read -r sum bytes name; do
  if [ -e "$DIR/$name" ]; then
    echo "checking $name"
    right "$DIR/$name" "$sum" ||
      die "$DIR/$name has other contents than the file of this revision. It was left as it is." \
        "Move it away and run this again"
    echo "ok       $name"
    continue
  fi
  echo "loading  $name ($(gb "$bytes"))"
  load "$name" "$bytes"
  echo "checking $name"
  if [ "$(size_of "$DIR/$name.partial")" != "$bytes" ] || ! right "$DIR/$name.partial" "$sum"; then
    # It cannot be repaired, and going on from it would only end here again.
    rm -f -- "$DIR/$name.partial"
    die "$name arrived with other contents than expected and was thrown away. Run the same call again"
  fi
  mv -n -- "$DIR/$name.partial" "$DIR/$name"
  echo "ok       $name"
done <<<"$FILES"

echo "The model is complete, and every file is right: $DIR"
echo "Next, once: scripts/serve.sh --prepare \"$DIR\" (closer weights; needs moe 0.2.6)"
echo "Then:       scripts/serve.sh \"$DIR\""
