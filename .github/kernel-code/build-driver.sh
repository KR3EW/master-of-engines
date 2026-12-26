#!/usr/bin/env bash
# Builds RADV and the device that does nothing into /opt/mesa, and asks the driver's headers where
# it keeps what in a finished kernel (/opt/mesa/layout.txt).
#
# usage: build-driver.sh <version> <SHA-256 of the release archive>
#        build-driver.sh <any name> commit:<commit of Mesa>
set -euo pipefail
version="$1" proof="$2"
here="$(cd "$(dirname "$0")" && pwd)"
cd "$RUNNER_TEMP"
mkdir mesa
case "$proof" in
commit:*)
  # The commit names its contents.
  git init -q mesa
  git -C mesa fetch -q --depth 1 https://gitlab.freedesktop.org/mesa/mesa.git "${proof#commit:}"
  git -C mesa checkout -q FETCH_HEAD
  [ "$(git -C mesa rev-parse HEAD)" = "${proof#commit:}" ]
  ;;
*)
  curl --proto '=https' --tlsv1.2 -sSfLO --retry 3 "https://archive.mesa3d.org/mesa-$version.tar.xz"
  echo "$proof  mesa-$version.tar.xz" | sha256sum --check
  tar -xf "mesa-$version.tar.xz" -C mesa --strip-components=1
  ;;
esac
cd mesa
patch -p1 < "$here/mesa-strix-halo.patch"
meson setup build --prefix=/opt/mesa --libdir=lib --buildtype=release \
  -Dvulkan-drivers=amd -Dgallium-drivers= -Dtools=drm-shim -Dplatforms= \
  -Dllvm=enabled -Dshared-llvm=enabled -Dopengl=false -Dglx=disabled -Degl=disabled \
  -Dgbm=disabled -Dgles1=disabled -Dgles2=disabled -Dvideo-codecs= -Dvalgrind=disabled > setup.log || { tail -n 60 setup.log; exit 1; }
ninja -C build install > build.log 2>&1 || { tail -n 80 build.log; exit 1; }
python3 "$here/kernel_layout.py" "$PWD" /opt/mesa/layout.txt
