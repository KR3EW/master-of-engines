#!/usr/bin/env bash
# Starts the programs in the container of container/, without a GPU, and lets the server answer with
# the tiny test model on the processor. For install.yml.
#
# usage: test-container.sh <image> <directory of the tiny test model>
set -euo pipefail
IMAGE="$1"
MODEL="$(cd "$2" && pwd)"
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
n=0
fail() {
  echo "FAILED: $*" >&2
  exit 1
}
passed() {
  n=$((n + 1))
  echo "PASSED $n: $*"
}

docker run --rm "$IMAGE"
[ "$(docker run --rm "$IMAGE" --version)" = "moe 0.3.3" ] || fail "another version"
passed "moe doctor and moe --version"

inside="$(docker run --rm --entrypoint bash "$IMAGE" -c '
  rpm -q --qf "%{NAME}-%{VERSION}-%{RELEASE}\n" mesa-vulkan-drivers mesa-filesystem vulkan-loader glibc llvm-libs libdrm
  id -u; ls -l /usr/share/vulkan/icd.d/radeon_icd.x86_64.json; ls /opt/moe/kernel-cache | wc -l')"
printf '%s\n' "$inside"
grep -qx mesa-vulkan-drivers-26.3.2-3.fc44 <<<"$inside" || fail "another Mesa"
grep -qx 1000 <<<"$inside" || fail "not the user 1000"
passed "Mesa 26.3.2, and not root"

switches="$(sed -n 's/^ *- --device-profile=//p' "$HERE/container/compose.yaml")"
docker run --rm --entrypoint cat "$IMAGE" "$switches" | cmp - "$HERE/scripts/${switches##*/}" ||
  fail "the image does not have the switches compose.yaml names: $switches"
docker run --rm --entrypoint cat "$IMAGE" /usr/local/share/moe/radeon-8060s-close-0.3.3.json |
  cmp - "$HERE/scripts/radeon-8060s-close-0.3.3.json" || fail "the image does not have the file for --accuracy=close"
passed "the switches are in the image: ${switches##*/}"

# Every library the driver needs is there.
missing="$(docker run --rm --entrypoint ldd "$IMAGE" /usr/lib64/libvulkan_radeon.so | grep 'not found' || true)"
[ -z "$missing" ] || fail "$missing"
passed "the driver finds its libraries"

compose() { docker compose --file "$HERE/container/compose.yaml" "$@"; }
export MODEL_DIR="$MODEL" RENDER_GID=0
compose config >/dev/null
if (unset MODEL_DIR && compose config >/dev/null 2>&1); then fail "compose does without MODEL_DIR"; fi
if (unset RENDER_GID && compose config >/dev/null 2>&1); then fail "compose does without RENDER_GID"; fi
# There is no GPU here; any device will do to see that the container starts with all its limits.
RENDER_NODE=/dev/null compose run --rm --no-deps moe doctor
RENDER_NODE=/dev/null compose run --rm --no-deps --entrypoint bash moe -c '
  set -e
  touch /cache/x; rm /cache/x
  if touch /model/x 2>/dev/null || touch /opt/moe/x 2>/dev/null; then echo "can write where it should not"; exit 1; fi'
RENDER_NODE=/dev/null MOE_UID=12345 compose run --rm --no-deps --entrypoint bash moe -c 'touch /cache/y && rm /cache/y'
passed "compose.yaml: starts, writes to its cache only, also as another user"

# Conversations on a disk: a directory from outside, in which the server makes its own.
with_disk() { docker compose --file "$HERE/container/compose.yaml" --file "$HERE/container/disk.yaml" "$@"; }
if (unset DISK_DIR && with_disk config >/dev/null 2>&1); then fail "disk.yaml does without DISK_DIR"; fi
DISK_DIR="$(mktemp -d)"
export DISK_DIR
chmod 777 "$DISK_DIR"
with_disk config >disk.txt
grep -q -e '--disk-dir=/conversations/moe' disk.txt || fail "disk.yaml does not name the directory"
if grep -q -e '--copy-blocks' disk.txt; then fail "both lists of options are used"; fi
RENDER_NODE=/dev/null with_disk run --rm --no-deps --entrypoint bash moe -c '
  set -e
  mkdir -m 700 /conversations/moe; touch /conversations/moe/x; rm -r /conversations/moe'
if RENDER_NODE=/dev/null DISK_DIR="$DISK_DIR/none" with_disk run --rm --no-deps --entrypoint true moe 2>/dev/null; then
  fail "disk.yaml makes a directory where the disk is not mounted"
fi
passed "disk.yaml: writes conversations to the directory it is given, and needs one"

# With the profile and without the GPU it has to end by itself, with a reason.
got=0
RENDER_NODE=/dev/null timeout 120 docker compose --file "$HERE/container/compose.yaml" run --rm --no-deps moe \
  serve --model=/model --device-profile=radeon-8060s --kernel-cache=/opt/moe/kernel-cache >profile.txt 2>&1 || got=$?
tail -n 5 profile.txt
[ "$got" -ne 0 ] && [ "$got" -ne 124 ] || fail "the profile without a GPU ended with $got"
passed "without the GPU the profile is refused (status $got)"
compose down --volumes

docker run --detach --name moe-test --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges \
  --publish 127.0.0.1:18080:8080 --volume "$MODEL:/model:ro" --volume moe-test-cache:/cache \
  --env MOE_HOST=0.0.0.0 --env MOE_ALLOW_UNAUTHENTICATED=1 \
  "$IMAGE" serve --model /model --model-id tiny --backend reference >/dev/null
ready=0
for _ in $(seq 120); do
  if curl --silent --fail --output health.json http://127.0.0.1:18080/health; then
    ready=1
    break
  fi
  sleep 1
done
[ "$ready" = 1 ] || { docker logs moe-test; fail "the server does not come up"; }
ask() {
  curl --silent --show-error --fail --max-time 300 http://127.0.0.1:18080/v1/chat/completions \
    --header 'Content-Type: application/json' \
    --data '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":16,"temperature":0}' |
    python3 -c 'import json,sys; a=json.load(sys.stdin); m=a["choices"][0]["message"]; print(a["usage"]["completion_tokens"], [m.get("reasoning_content"), m.get("content")])'
}
first="$(ask)"
second="$(ask)"
echo "$first"
[ "${first%% *}" = 16 ] || fail "not 16 tokens"
[ "$first" = "$second" ] || fail "two equal questions, two answers: $second"
passed "the server answers with the tiny model on the processor, twice the same"

docker stop --time 45 moe-test >/dev/null
got="$(docker inspect --format '{{.State.ExitCode}}' moe-test)"
docker logs moe-test 2>&1 | tail -n 3 | cut -c 1-300
docker rm --volumes moe-test >/dev/null
docker volume rm moe-test-cache >/dev/null
[ "$got" = 0 ] || fail "docker stop: status $got"
passed "docker stop ends it in order"

echo "IMAGE $(docker image inspect --format '{{.Size}}' "$IMAGE" | awk '{printf "%.2f GB", $1 / 1e9}')"
echo "ALL $n PASSED"
