#!/usr/bin/env bash
# Fetch the Khronos validation layer of one release and verify it against pinned SHA-256 sums.
#
# Usage: fetch-validation-layer.sh <destination-directory>
#
# The layer comes from the Vulkan SDK for Linux (a large archive, of which two files are
# kept), not from the packages of the distribution: release 1.4.341, which Ubuntu 26.04 has,
# says nothing about two dispatches that both write a buffer, and a kernel that reads and
# writes through one binding counts as one that writes. Files that are present and match
# are kept, so the destination can be a CI cache.
#
# After a successful run, point the Vulkan loader at the layer:
#   export VK_LAYER_PATH=<destination-directory>/share/vulkan/explicit_layer.d
set -euo pipefail

# Update the version and all three sums together, and `--layer` where the report is called.
VERSION="1.4.370.0"
ARCHIVE_SHA256="bb620dd5874ca198e07aebaff9a5824af6dc15074927dc93c43dc525bf42fdc4"
FILES="c5ccffedb458507d03c35cd18126a8ecacd8478ef455e4893c64d1aa927a2b9a  lib/libVkLayer_khronos_validation.so
76f631ae550e2812182e5c00e606af6856f7c89cdfd2e3fbbb2521f010ef75db  share/vulkan/explicit_layer.d/VkLayer_khronos_validation.json"

if [ "$#" -ne 1 ] || [ -z "$1" ]; then
  echo "usage: $0 <destination-directory>" >&2
  exit 2
fi
mkdir -p "$1"
cd "$1"

if sha256sum --check --status - <<< "$FILES" 2>/dev/null; then
  echo "ok (already present): validation layer $VERSION"
  exit 0
fi

archive="$(mktemp)"
trap 'rm -f "$archive"' EXIT
curl --proto '=https' --tlsv1.2 --silent --show-error --fail --location \
  --retry 5 --retry-delay 5 --retry-all-errors --max-time 900 --output "$archive" \
  "https://sdk.lunarg.com/sdk/download/${VERSION}/linux/vulkansdk-linux-x86_64-${VERSION}.tar.xz"
echo "${ARCHIVE_SHA256}  ${archive}" | sha256sum --check -

prefix="${VERSION}/x86_64"
names=()
while read -r _ name; do
  names+=("$prefix/$name")
done <<< "$FILES"
tar --extract --xz --file "$archive" --strip-components=2 "${names[@]}"
sha256sum --check - <<< "$FILES"
echo "validation layer $VERSION ready"
