#!/usr/bin/env bash
# Installs a release of MoE for the user who runs it. Needs no root and changes nothing outside
# the directory of the installation, except one link: ~/.local/bin/moe.
#
# The files come from the release page on GitHub. The SHA-256 of the list of their checksums is
# written down below, so what is installed is what was released, whatever the network says.
#
# See usage() below, or run: scripts/install.sh --help
set -euo pipefail
export LC_ALL=C
umask 022

REPO_URL="https://github.com/KR3EW/master-of-engines"
DEFAULT_VERSION="0.3.3"
# What the device profile was measured with. It takes no other version, not even a later one.
MESA="26.3.2"
CACHE_NAME="moe-kernel-cache-radeon-8060s"
MARKER="installed-by-moe-install-sh"
LIST="installed.sha256"

usage() {
  cat <<EOF
Installs MoE $DEFAULT_VERSION for the user who runs it. Needs no root.

usage: scripts/install.sh [--dry-run] [--version V] [--dir DIR] [--no-link]
       scripts/install.sh --uninstall [--version V] [--dir DIR] [--dry-run]

  --dry-run      look at the system and say what would be done; load and write nothing
  --version V    the version to install or to remove: 0.3.3 (default), 0.3.2, 0.3.1,
                 0.3.0, 0.2.6, 0.2.5, or 0.2.0, the last version whose speed was measured on a device
  --dir DIR      where to install (default: \$XDG_DATA_HOME/moe or ~/.local/share/moe)
  --no-link      do not make the link ~/.local/bin/moe
  --uninstall    remove what this script installed, all versions or the one of --version;
                 the model, ~/.cache/moe and files of others are never touched
  --help         this text

An update is the same call with a newer copy of this script: the new version goes beside the
old one, and DIR/current points to it. To go back, install the old version again.

Exit status: 0 done (warnings are possible), 1 an error, 2 a wrong call.
EOF
}

# The SHA-256 of the file SHA256SUMS of a release, and the name of its kernel cache.
release() {
  case "$1" in
  0.3.3)
    SUMS_SHA256="2c79cac5d77faeb1d3f5f5b0c0e9b7789e45ed0ce35ecf100294114c10d9948a"
    CACHE_FILE="$CACHE_NAME-ee41e9c141ab.tar.xz"
    ;;
  0.3.2)
    SUMS_SHA256="8cc673c2c342a19df7e6cfe437948777dcd827bb39cd4b0398986ef8093fd1df"
    CACHE_FILE="$CACHE_NAME-3d2e94bfc803.tar.xz"
    ;;
  0.3.1)
    SUMS_SHA256="9b98ac1a635cd601361c8bdb85712686cd1bde7d1f210cb820ffa2e4918caa91"
    CACHE_FILE="$CACHE_NAME-970861122b2c.tar.xz"
    ;;
  0.3.0)
    SUMS_SHA256="06dae1d572997eb05ebf2673576dfb451201b87c6cea55a9c6f27b7e8c85f8ec"
    CACHE_FILE="$CACHE_NAME-eac3c562eca1.tar.xz"
    ;;
  0.2.6)
    SUMS_SHA256="d3764136175524504bd2964f5c0465a9005aaea2ef4ffc3b00e47623bfa987a3"
    CACHE_FILE="$CACHE_NAME-38983cb5b211.tar.xz"
    ;;
  0.2.5)
    SUMS_SHA256="dffef10bac3c637e3e38deef024b4648c982f63b17e48ff18e7996d2a4015e5a"
    CACHE_FILE="$CACHE_NAME-18f11af797eb.tar.xz"
    ;;
  0.2.0)
    SUMS_SHA256="ad711c40e2cade6c25d8da31a78d5a941a43e9e2866e70b7226521ea0609ac23"
    CACHE_FILE="$CACHE_NAME-ab0ccb85a273.tar.xz"
    ;;
  *) return 1 ;;
  esac
}

WARNINGS=0
ERRORS=0
ok() { printf 'ok       %s\n' "$*"; }
warn() {
  printf 'warning  %s\n' "$*"
  WARNINGS=$((WARNINGS + 1))
}
bad() {
  printf 'error    %s\n' "$*" >&2
  ERRORS=$((ERRORS + 1))
}
die() {
  printf 'error    %s\n' "$*" >&2
  exit 1
}
wrong_call() {
  printf 'error    %s\nTry: scripts/install.sh --help\n' "$*" >&2
  exit 2
}

# ---------------------------------------------------------------- the system

have() { command -v "$1" >/dev/null 2>&1; }

# Whether version $1 is at least $2. Numbers and dots only.
at_least() {
  local a b i
  IFS=. read -ra a <<<"$1"
  IFS=. read -ra b <<<"$2"
  for i in 0 1 2; do
    if ((10#${a[i]:-0} > 10#${b[i]:-0})); then return 0; fi
    if ((10#${a[i]:-0} < 10#${b[i]:-0})); then return 1; fi
  done
  return 0
}

check_platform() {
  local system machine glibc
  system="$(uname -s)" machine="$(uname -m)"
  if [ "$system" = Linux ] && [ "$machine" = x86_64 ]; then
    ok "Linux on x86-64"
  else
    bad "the programs are for Linux on x86-64, this is $system on $machine"
    return 0
  fi
  glibc="$(getconf GNU_LIBC_VERSION 2>/dev/null | grep -oE '[0-9]+\.[0-9]+' | head -n 1 || true)"
  if [ -z "$glibc" ]; then
    bad "no glibc found; the programs need glibc 2.34 or newer (musl does not do)"
  elif at_least "$glibc" 2.34; then
    ok "glibc $glibc"
  else
    bad "glibc $glibc is too old, 2.34 or newer is needed; the container in container/ brings its own"
  fi
}

check_tools() {
  local tool missing=""
  for tool in curl sha256sum tar xz find xargs awk; do
    have "$tool" || missing="$missing $tool"
  done
  if [ -z "$missing" ]; then
    ok "tools: curl, sha256sum, tar, xz, find, xargs, awk"
  else
    bad "not installed:$missing (packages: curl, coreutils, tar, xz or xz-utils, findutils, gawk)"
  fi
}

check_kernel() {
  local release number
  release="$(uname -r)"
  number="$(printf '%s' "$release" | grep -oE '^[0-9]+(\.[0-9]+)*' || true)"
  if [ -z "$number" ]; then
    warn "the version of Linux is not understood: $release"
  elif { at_least "$number" 7.3 && ! at_least "$number" 7.3.11; } ||
    { [[ "$number" =~ ^7\.4(\.0)?$ ]] && [[ "$release" =~ [^[:alnum:]]rc[0-9] ]]; }; then
    warn "Linux $release: 7.3 to 7.3.10 and the release candidates of 7.4 can hang the GPU of this" \
      "chip (https://github.com/ROCm/amdgpu/issues/251). 7.3.11 and 7.4 repair it; a distribution" \
      "can have the repair under an older number"
  else
    ok "Linux $release: nothing is known against this version"
  fi
}

# Sets GPU to the directory of the first Strix Halo in /sys.
GPU=""
check_gpu() {
  local card node
  for card in /sys/class/drm/card[0-9]*/device; do
    [ -r "$card/vendor" ] && [ -r "$card/device" ] || continue
    if [ "$(cat "$card/vendor")" = 0x1002 ] && [ "$(cat "$card/device")" = 0x1586 ]; then
      GPU="$card"
      break
    fi
  done
  if [ -z "$GPU" ]; then
    warn "no Radeon 8060S (Strix Halo, PCI 1002:1586) found; the device profile runs on no other GPU"
    return 0
  fi
  ok "GPU of a Strix Halo found (the profile needs its variant Radeon 8060S)"
  for node in "$GPU"/drm/renderD*; do
    node="/dev/dri/${node##*/}"
    if [ -r "$node" ] && [ -w "$node" ]; then
      ok "this user may use the GPU ($node)"
    else
      warn "this user may not use $node; often this helps, followed by a new login:" \
        "sudo usermod -aG render,video \"\$USER\""
    fi
    return 0
  done
}

check_mesa() {
  local version="" from=""
  if [ -n "$GPU" ] && have vulkaninfo; then
    version="$(timeout 20 vulkaninfo --summary 2>/dev/null |
      sed -n 's/^[[:space:]]*driverInfo[[:space:]]*=[[:space:]]*Mesa \([0-9][0-9.]*\).*/\1/p' | head -n 1 || true)"
    from="vulkaninfo"
  fi
  if [ -z "$version" ] && have rpm; then
    version="$(rpm -q --qf '%{VERSION}\n' mesa-vulkan-drivers 2>/dev/null | grep -E '^[0-9]' | head -n 1 || true)"
    from="package mesa-vulkan-drivers"
  fi
  if [ -z "$version" ] && have dpkg-query; then
    # shellcheck disable=SC2016 # the braces are for dpkg-query
    version="$(dpkg-query -W -f '${Version}\n' mesa-vulkan-drivers 2>/dev/null | head -n 1 |
      sed -E 's/^[0-9]+://' | grep -oE '^[0-9]+(\.[0-9]+)+' || true)"
    from="package mesa-vulkan-drivers"
  fi
  if [ -z "$version" ] && have pacman; then
    version="$(pacman -Q vulkan-radeon 2>/dev/null | awk '{print $2}' | sed -E 's/^[0-9]+://' |
      grep -oE '^[0-9]+(\.[0-9]+)+' || true)"
    from="package vulkan-radeon"
  fi
  if [ "$version" = "$MESA" ]; then
    ok "Mesa $version ($from)"
  elif [ -n "$version" ]; then
    warn "Mesa $version ($from); the device profile starts with exactly $MESA, not with a later one" \
      "either. The container in container/ brings it"
  else
    warn "no version of Mesa found; the device profile needs the Vulkan driver RADV of Mesa $MESA." \
      "The container in container/ brings it"
  fi
}

check_memory() {
  local total free gpu=0 file
  total="$(awk '/^MemTotal:/{print int($2 * 1024 / 1e9)}' /proc/meminfo 2>/dev/null || true)"
  free="$(awk '/^MemAvailable:/{print int($2 * 1024 / 1e9)}' /proc/meminfo 2>/dev/null || true)"
  if [ -z "$total" ] || [ -z "$free" ]; then
    warn "the size of the memory cannot be read"
  elif [ "$free" -lt 88 ]; then
    warn "memory: $free GB of $total GB are free; the model takes 72 GB or more, and a start leaves" \
      "16 GB to everything else"
  else
    ok "memory: $free GB of $total GB are free"
  fi
  [ -n "$GPU" ] || return 0
  for file in mem_info_vram_total mem_info_gtt_total; do
    [ -r "$GPU/$file" ] && gpu=$((gpu + $(cat "$GPU/$file")))
  done
  gpu=$((gpu / 1000000000))
  if [ "$gpu" -eq 0 ]; then
    warn "how much memory the GPU may use cannot be read; it needs about 75 GB"
  elif [ "$gpu" -lt 75 ]; then
    warn "the GPU may use $gpu GB of memory, about 75 GB are needed; the kernel parameter" \
      "ttm.pages_limit sets how much of the system memory it may take"
  else
    ok "the GPU may use $gpu GB of memory"
  fi
}

check_space() {
  local at="$1" free
  while [ ! -d "$at" ]; do at="$(dirname -- "$at")"; done
  free="$(df -Pk -- "$at" | awk 'NR == 2 {print int($4 / 1024)}')"
  if [ "${free:-0}" -lt 200 ]; then
    bad "only ${free:-0} MB are free in $at, 200 MB are needed"
  elif [ ! -w "$at" ]; then
    bad "this user may not write to $at"
  else
    ok "$free MB are free in $at"
  fi
}

# ---------------------------------------------------------------- the installation

# Whether the directory is one of ours; an empty or missing one will do as well.
ours() {
  [ ! -e "$DIR" ] || [ -f "$DIR/$MARKER" ] ||
    { [ -d "$DIR" ] && [ -z "$(ls -A -- "$DIR")" ]; }
}

# The list of an installed version: nothing in it may lead out of its directory.
sound_list() {
  [ -f "$1" ] && [ ! -L "$1" ] && [ -s "$1" ] &&
    ! grep -qvE '^[0-9a-f]{64}  [A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)*$' "$1" &&
    ! grep -qE '(  |/)\.\.?(/|$)' "$1"
}

unchanged() {
  sound_list "$1/$LIST" && (cd -- "$1" && sha256sum --check --strict --status "$LIST")
}

# The directory for a download. Only what mktemp made here is removed again.
STAGE=""
clean_up() {
  case "$STAGE" in
  "$DIR"/.new-??????) [ -d "$STAGE" ] && [ ! -L "$STAGE" ] && rm -rf -- "$STAGE" ;;
  esac
  STAGE=""
  leave_if_empty
}

# Takes our own directory away again if no version is in it.
leave_if_empty() {
  [ -f "$DIR/$MARKER" ] || return 0
  rmdir -- "$DIR/versions" 2>/dev/null || true
  if [ ! -e "$DIR/versions" ]; then
    rm -f -- "$DIR/$MARKER"
    rmdir -- "$DIR" 2>/dev/null || true
  fi
}

fetch() {
  echo "loading  $1"
  curl --proto '=https' --tlsv1.2 --fail --location --silent --show-error \
    --retry 3 --retry-delay 2 --connect-timeout 30 --output "$2" "$REPO_URL/releases/download/v$VERSION/$1"
}

install_version() {
  local target="$DIR/versions/$VERSION" file got said
  if [ -e "$target" ]; then
    if unchanged "$target"; then
      ok "$VERSION is installed already, all files are as released"
      return 0
    fi
    die "$target exists, but its files are not those of the release. Nothing was changed." \
      "To begin anew: scripts/install.sh --uninstall --version $VERSION, then look at what is left there"
  fi
  mkdir -p -- "$DIR/versions"
  [ -f "$DIR/$MARKER" ] || echo "This directory belongs to scripts/install.sh of $REPO_URL" >"$DIR/$MARKER"
  STAGE="$(mktemp -d "$DIR/.new-XXXXXX")"
  trap clean_up EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM HUP

  fetch SHA256SUMS "$STAGE/SHA256SUMS"
  got="$(sha256sum "$STAGE/SHA256SUMS" | cut -d ' ' -f 1)"
  [ "$got" = "$SUMS_SHA256" ] ||
    die "SHA256SUMS is not the one of the release: expected $SUMS_SHA256, got $got. Nothing was installed"
  for file in moe moe-bench "$CACHE_FILE" LICENSE NOTICE THIRD-PARTY-LICENSES.txt; do
    fetch "$file" "$STAGE/$file"
  done
  (cd -- "$STAGE" && sha256sum --check --strict --quiet SHA256SUMS) ||
    die "a file is not the one of the release. Nothing was installed"
  ok "all files have the checksums of the release"

  tar -xJf "$STAGE/$CACHE_FILE" -C "$STAGE" --no-same-owner
  [ -d "$STAGE/$CACHE_NAME/kernel-cache" ] || die "the kernel cache is not where it should be"
  rm -f -- "$STAGE/$CACHE_FILE"
  chmod 755 "$STAGE" "$STAGE/moe" "$STAGE/moe-bench"
  said="$("$STAGE/moe" --version 2>&1)" || die "the program does not start here: $said"
  [ "$said" = "moe $VERSION" ] || die "the program says '$said', expected 'moe $VERSION'"
  ok "the program starts: $said"
  # shellcheck disable=SC2094 # find leaves the list itself out
  (cd -- "$STAGE" && find . -type f ! -name "$LIST" -print0 | sort -z | xargs -0 sha256sum |
    sed 's,  \./,  ,' >"$LIST")
  sound_list "$STAGE/$LIST" || die "a file of the release has an unexpected name"
  mv -- "$STAGE" "$target"
  STAGE=""
  ok "installed: $target"
}

# Points DIR/current to the version.
use_version() {
  local link="$DIR/current" old=""
  if [ -L "$link" ]; then
    old="$(readlink -- "$link")"
  elif [ -e "$link" ]; then
    die "$link is not a link of this script. It was left as it is"
  fi
  if [ "$old" = "versions/$VERSION" ]; then
    ok "in use: $VERSION"
    return 0
  fi
  ln -sfn -- "versions/$VERSION" "$link"
  ok "in use: $VERSION${old:+ (before: ${old#versions/}, still installed)}"
}

link_command() {
  local link="$BIN/moe"
  if [ -L "$link" ] && [ "$(readlink -- "$link")" = "$DIR/current/moe" ]; then
    ok "command: $link"
  elif [ -e "$link" ] || [ -L "$link" ]; then
    warn "$link exists and is not from this script; it was left as it is. The program: $DIR/current/moe"
    return 0
  else
    mkdir -p -- "$BIN"
    ln -s -- "$DIR/current/moe" "$link"
    ok "command: $link"
  fi
  case ":$PATH:" in
  *":$BIN:"*) ;;
  *) echo "note     $BIN is not in your PATH; a new login often adds it" ;;
  esac
}

# ---------------------------------------------------------------- removing it

# Whether a program from this directory is running.
running_from() {
  local exe
  for exe in /proc/[0-9]*/exe; do
    case "$(readlink -- "$exe" 2>/dev/null || true)" in
    "$1"/*) return 0 ;;
    esac
  done
  return 1
}

remove_version() {
  local at="$DIR/versions/$1" sum name kept=0 gone=0
  if ! sound_list "$at/$LIST"; then
    warn "$at has no sound list of installed files; it was left as it is"
    return 0
  fi
  if running_from "$(cd -- "$at" && pwd -P)"; then
    die "a program from $at is running. Stop it first; nothing of it was removed"
  fi
  if [ "$DRY" = 1 ]; then
    echo "would remove $(wc -l <"$at/$LIST" | tr -d ' ') files in $at"
    return 0
  fi
  # One look at all files at once; only if something differs, one by one.
  local same=0
  if unchanged "$at"; then same=1; fi
  while read -r sum name; do
    if [ ! -e "$at/$name" ] && [ ! -L "$at/$name" ]; then continue; fi
    if [ "$same" = 1 ] || { [ -f "$at/$name" ] && [ ! -L "$at/$name" ] &&
      [ "$(sha256sum <"$at/$name" | cut -d ' ' -f 1)" = "$sum" ]; }; then
      rm -f -- "$at/$name"
      gone=$((gone + 1))
    else
      warn "$at/$name was changed after the installation; it was left there"
      kept=$((kept + 1))
    fi
  done <"$at/$LIST"
  [ "$kept" -gt 0 ] || rm -f -- "$at/$LIST"
  # Directories go only if they are empty.
  find "$at" -depth -type d -exec rmdir -- {} + 2>/dev/null || true
  ok "removed $gone files of $1"
  if [ -d "$at" ]; then
    echo "note     $at is still there: it has files that are not from this script"
  fi
}

uninstall() {
  local at version found=0 link="$DIR/current"
  [ -f "$DIR/$MARKER" ] || die "$DIR was not made by this script. Nothing was removed"
  for at in "$DIR"/versions/*; do
    [ -d "$at" ] && [ ! -L "$at" ] || continue
    version="${at##*/}"
    if [ -z "$WANTED" ] || [ "$WANTED" = "$version" ]; then
      found=1
      remove_version "$version"
    fi
  done
  [ "$found" = 1 ] || warn "${WANTED:-no version} is not installed in $DIR"
  [ "$DRY" = 0 ] || return 0
  if [ -L "$link" ] && [ ! -e "$link/moe" ]; then
    rm -f -- "$link"
    if [ -L "$BIN/moe" ] && [ "$(readlink -- "$BIN/moe")" = "$link/moe" ]; then
      rm -f -- "$BIN/moe"
      ok "removed the link $BIN/moe"
    fi
  fi
  leave_if_empty
  if [ ! -e "$DIR/versions" ]; then
    [ ! -e "$DIR" ] || echo "note     $DIR is still there: it has files that are not from this script"
  elif [ ! -L "$link" ]; then
    echo "note     no version is in use now; scripts/install.sh --version V chooses one"
  fi
  echo "note     not touched: the model, and what moe keeps in ${XDG_CACHE_HOME:-$HOME/.cache}/moe"
}

# ---------------------------------------------------------------- the call

DRY=0 UNINSTALL=0 LINK=1 WANTED="" DIR=""
while [ "$#" -gt 0 ]; do
  case "$1" in
  --dry-run) DRY=1 ;;
  --uninstall) UNINSTALL=1 ;;
  --no-link) LINK=0 ;;
  --version | --dir)
    [ "$#" -ge 2 ] && [ -n "$2" ] || wrong_call "$1 needs a value"
    if [ "$1" = --version ]; then WANTED="${2#v}"; else DIR="$2"; fi
    shift
    ;;
  -h | --help)
    usage
    exit 0
    ;;
  *) wrong_call "unknown option: $1" ;;
  esac
  shift
done

[ -n "${HOME:-}" ] || die "HOME is not set"
[ -n "$DIR" ] || DIR="${XDG_DATA_HOME:-$HOME/.local/share}/moe"
case "$DIR" in
/*) ;;
*) DIR="$PWD/$DIR" ;;
esac
while [ "$DIR" != "${DIR%/}" ]; do DIR="${DIR%/}"; done
[ -n "$DIR" ] || wrong_call "--dir / is not possible"
case "$DIR/" in
*/../* | */./* | *$'\n'*) wrong_call "--dir: please give the path without . and .." ;;
esac
BIN="$HOME/.local/bin"
VERSION="${WANTED:-$DEFAULT_VERSION}"
[[ "$VERSION" =~ ^[0-9]+(\.[0-9]+)+(-rc\.[0-9]+)?$ ]] || wrong_call "not a version: $VERSION"

if [ "$UNINSTALL" = 1 ]; then
  uninstall
  exit 0
fi
release "$VERSION" || wrong_call "this script knows the versions 0.3.3, 0.3.2, 0.3.1, 0.3.0, 0.2.6, 0.2.5 and 0.2.0, not $VERSION"

check_platform
check_tools
check_kernel
check_gpu
check_mesa
check_memory
check_space "$DIR"
ours || bad "$DIR exists and is not from this script; choose another place with --dir"
if [ "$ERRORS" -gt 0 ]; then
  echo "$ERRORS errors, $WARNINGS warnings. Nothing was loaded or changed." >&2
  exit 1
fi
if [ "$DRY" = 1 ]; then
  echo "would install $VERSION to $DIR/versions/$VERSION and point $DIR/current to it"
  if [ "$LINK" = 1 ]; then echo "would make the link $BIN/moe, if nothing is there"; fi
  echo "$WARNINGS warnings. Nothing was loaded or changed."
  exit 0
fi

install_version
use_version
if [ "$LINK" = 1 ]; then link_command; fi
# Reads a few files and opens no device. 0.2.0 does not have it.
if "$DIR/current/moe" doctor --help >/dev/null 2>&1; then
  echo
  "$DIR/current/moe" doctor
fi
echo
if [ "$WARNINGS" -gt 0 ]; then
  echo "Installed, with $WARNINGS warnings above. With them the server may not start."
else
  echo "Installed."
fi
echo "Next: scripts/get-model.sh loads the model (63 GB), if it is not there yet."
if "$DIR/current/moe" prepare --help >/dev/null 2>&1; then
  echo "Then once, while no server runs: scripts/serve.sh --prepare makes closer weights on this machine."
  echo "Without it the first start answers with other weights than all later ones."
fi
echo "Then scripts/serve.sh starts the server."
