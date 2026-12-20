#!/usr/bin/env bash
# Fetch the public tiny test model and verify every file against a pinned SHA-256.
#
# Usage: fetch-tiny-model.sh <destination-directory>
#
# The model is a randomly initialised miniature of the first supported architecture
# (about 68 MB in total). It is public, not gated, and needs no token. Files that are
# already present and match their checksum are not downloaded again, so the destination
# can be a CI cache. A present file that does not match is downloaded again; a download
# that does not match is an error and is deleted.
#
# After a successful run, point the test suite at the directory:
#   export MOE_TINY_MODEL_DIR=<destination-directory>
set -euo pipefail

REPO="tiny-random/nemochonk-nano-95b-a7b-preview"
REVISION="1789395cad33d9f67450c1818e44c20fe22aa099"

# "<sha256>  <file name>", one per line. Update together with REVISION.
SUMS="1ff2454824fc342a23ba96cebb31fcfa5f2c391b79bddb1891fbb212e0a0b7f8  consolidated.safetensors
b4e187e28be384cb6f25f5c31a80f68eb573e355ff99c0eb4b6d0f1cee83cba8  params.json
27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c  tekken.json"

if [ "$#" -ne 1 ] || [ -z "$1" ]; then
  echo "usage: $0 <destination-directory>" >&2
  exit 2
fi
DEST="$1"

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d ' ' -f 1
  else
    shasum -a 256 "$1" | cut -d ' ' -f 1
  fi
}

mkdir -p "$DEST"

while read -r want name; do
  [ -n "$name" ] || continue
  target="$DEST/$name"

  if [ -f "$target" ] && [ "$(sha256_of "$target")" = "$want" ]; then
    echo "ok (already present): $name"
    continue
  fi

  echo "downloading: $name"
  partial="$target.partial"
  rm -f "$partial"
  curl --proto '=https' --tlsv1.2 --silent --show-error --fail --location \
    --retry 5 --retry-delay 5 --retry-all-errors --max-time 600 \
    --output "$partial" \
    "https://huggingface.co/${REPO}/resolve/${REVISION}/${name}"

  got="$(sha256_of "$partial")"
  if [ "$got" != "$want" ]; then
    rm -f "$partial"
    echo "error: checksum mismatch for $name" >&2
    echo "  expected $want" >&2
    echo "  got      $got" >&2
    exit 1
  fi
  mv -f "$partial" "$target"
  echo "ok (verified): $name"
done <<EOF
$SUMS
EOF

echo "tiny model ready in: $DEST"
