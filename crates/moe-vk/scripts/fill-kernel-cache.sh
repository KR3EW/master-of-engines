#!/bin/sh
# Fills a kernel cache directory with every kernel the Vulkan backend needs
# for a model of the real form, so that the target machine runs without a
# shader compiler (point MOE_VK_CACHE_DIR or --cache-dir of vk_generate at
# the directory). SPIR-V is independent of the device; the cache can be
# filled on any machine with a Vulkan device and glslc.
#
# usage: fill-kernel-cache.sh <headers-dir> <cache-dir> [work-dir] [max-context...]
#
#   headers-dir  a checkpoint directory of the model (the real files or
#                sparse placeholders that carry the real headers; only the
#                headers and params.json are read)
#   cache-dir    the kernel cache to fill
#   work-dir     where the synthetic checkpoint is written (default: a
#                temporary directory, removed at the end); needs about 7.4 GB
#   max-context  context sizes to fill for (default 8192); kernels of the
#                attention depend on it, so the run on the device must use
#                one of these values for --max-context
#
# What it does: builds `nano_synth` and `vk_generate` (release), writes a
# synthetic checkpoint with the real widths and formats (pattern `M-*EM`
# with the MTP block: every kind of sublayer), runs `vk_generate
# --warm-cache` for the tiers exact, bf16, fast and the recipes fast-v0 and
# dense8-v0 and every context size,
# and finally runs once more with the compiler disabled to show that the
# cache alone suffices.
set -eu

if [ $# -lt 2 ]; then
    sed -n '2,26p' "$0"
    exit 2
fi
HEADERS=$1
CACHE=$2
shift 2
WORK=""
if [ $# -gt 0 ]; then
    WORK=$1
    shift
fi
CONTEXTS=${*:-8192}

HERE=$(cd "$(dirname "$0")/.." && pwd)
cd "$HERE/../.."
cargo build --release -p moe-vk --example nano_synth --example vk_generate
TARGET=${CARGO_TARGET_DIR:-target}
BIN=$TARGET/release/examples

CLEAN=""
if [ -z "$WORK" ]; then
    WORK=$(mktemp -d)
    CLEAN=$WORK
fi
MODEL=$WORK/nano-synth
mkdir -p "$CACHE"
if [ ! -f "$MODEL/params.json" ]; then
    "$BIN/nano_synth" "$HEADERS" "$MODEL" --pattern 'M-*EM' > "$WORK/synth.log"
fi

for ctx in $CONTEXTS; do
    for tier in exact bf16 fast fast-v0 dense8-v0; do
        echo "warming tier $tier, max context $ctx"
        "$BIN/vk_generate" "$MODEL" --tier "$tier" --warm-cache --mtp --quiet \
            --max-context "$ctx" --cache-dir "$CACHE" --out "$WORK/warm-$tier-$ctx.json"
    done
done

echo "checking a run from the cache alone (compiler disabled)"
for ctx in $CONTEXTS; do
    GLSLC=/nonexistent/glslc "$BIN/vk_generate" "$MODEL" --tier exact --prompt 9 --gen 4 \
        --mtp --quiet --max-context "$ctx" --cache-dir "$CACHE" --out "$WORK/check-$ctx.json"
done
echo "kernel cache ready: $(ls "$CACHE" | wc -l | tr -d ' ') files in $CACHE"

if [ -n "$CLEAN" ]; then
    rm -rf "$CLEAN"
fi
