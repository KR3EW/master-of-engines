# Installation

From nothing to the first answer. If you only want the short version, use the script; everything it does can be done by
hand, and both ways are described here.

1. [Check the machine](#1-check-the-machine)
2. Install: [with the script](#2a-with-the-script), [by hand](#2b-by-hand) or [in a container](#2c-in-a-container)
3. [Get the model](#3-get-the-model)
4. [Prepare, once](#4-prepare-once)
5. [Start](#5-start)

Then: [update](#update) · [uninstall](#uninstall) · [help if something goes wrong](#if-something-goes-wrong)

> **Nothing new in 0.2.2 or later has run on a device yet.** [Which version](#which-version) says what that means for you.
> MoE puts the GPU and the memory under full load. Our own test machine switched off during a measurement and never came
> back; we do not know why. Save your work first, and make sure the cooling is good.

## 1. Check the machine

| You need | How to check |
|---|---|
| AMD Ryzen AI Max+ with Radeon 8060S and 128 GB, Linux on x86-64 | `lscpu`, `free -h` |
| glibc 2.34 or newer | `ldd --version` |
| RADV of **Mesa 26.3.2**, exactly | `vulkaninfo --summary`, the line `driverInfo` |
| at least 75.5 GB the GPU may use, better 88 GB | `cat /sys/class/drm/card*/device/mem_info_gtt_total` (bytes) |
| 16 GB of memory left for everything else | `free -h`, the column "available", before the start: about 92 GB or more |
| 63 GB on disk for the model, 5 GB more for files MoE makes (3.5 GB, and 1 GB that has to stay free) | `df -h` |
| a kernel that is not known to hang this GPU | `uname -r`: not 7.3 to 7.3.10, no release candidate of 7.4 |

`scripts/install.sh --dry-run` in this repository looks at most of this and changes nothing. A line that begins with `warning`
does not stop the installation, one with `error` does. Help is [below](#if-something-goes-wrong).

## 2a. With the script

```sh
git clone --depth 1 https://github.com/KR3EW/master-of-engines
cd master-of-engines
scripts/install.sh --dry-run
scripts/install.sh
```

It loads release 0.3.2 (20 MB) from GitHub, compares it with a checksum written in the script and puts it into
`~/.local/share/moe`, with a link `~/.local/bin/moe`. It needs no root and changes nothing else.

| Option | |
|---|---|
| `--version 0.2.0` | the last version with measured speed instead |
| `--version 0.3.1` | the version before this one |
| `--dir DIR` | another directory |
| `--no-link` | no link in `~/.local/bin` |

## 2b. By hand

The seven files of a release belong together. Use the cache from the same release: the list of kernels is
new in 0.3.2, so the cache of 0.3.1 or older does not work with it, even with all new switches off.

In Bash, use a fresh directory. Check the list itself before using it to check the files:

```bash
(
  set -e
  mkdir ~/moe
  cd ~/moe
  B=https://github.com/KR3EW/master-of-engines/releases/download/v0.3.2
  curl -fL --fail-early --remote-name-all "$B"/{SHA256SUMS,LICENSE,NOTICE,THIRD-PARTY-LICENSES.txt,moe,moe-bench,moe-kernel-cache-radeon-8060s-3d2e94bfc803.tar.xz}
  printf '%s  SHA256SUMS\n' 8cc673c2c342a19df7e6cfe437948777dcd827bb39cd4b0398986ef8093fd1df | sha256sum --check -
  sha256sum --check SHA256SUMS
  chmod +x moe moe-bench
  tar -xf moe-kernel-cache-radeon-8060s-3d2e94bfc803.tar.xz
  ./moe --version
  ./moe doctor
)
```

If both checks and `moe doctor` succeeded, run `cd ~/moe` for the next steps.

`moe doctor` says what is known about your version of Linux and whether a container or service limits the memory. It opens
no device.

You do not have to trust our kernel cache: [one command](device-profile.md#building-the-modules-yourself) builds all
modules from source and compares them byte by byte.

## 2c. In a container

The container brings Mesa 26.3.2 with it, so the version on your system does not matter. The kernel and the memory the GPU may
use are still those of your machine. There is no ready image; you build it from this repository. [Get the model](#3-get-the-model)
first.

```sh
docker build -t moe:0.3.2 -f container/Containerfile scripts
export MODEL_DIR=~/models/mistral5-nano RENDER_GID="$(stat -c %g /dev/dri/renderD128)"
docker compose -f container/compose.yaml run --rm moe prepare --model /model    # once, see step 4
docker compose -f container/compose.yaml up
```

- The port is open on `127.0.0.1` of your machine only, the model can only be read. `MOE_PORT` sets another port.
- **Set no memory limit, or a generous one.** Linux ends the server if the limit is too small, and it does not count the
  memory of the GPU there. The start log says what the limit is.
- **It does not start again by itself,** on purpose: if the GPU has hung, nobody should repeat that in a loop.
- For long conversations there is [a second file](../container/README.md#a-disk-for-conversations) that keeps them on a disk.
- Podman, licenses of what is inside and more: [container/README.md](../container/README.md).

## 3. Get the model

MoE loads the files as the vendor published them:
[mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), 63 GB. The model
has a license of its own; read it there.

```sh
scripts/get-model.sh ~/models/mistral5-nano
```

It shows size and license, asks, goes on after an interruption and compares every file with its SHA-256.

Or with the client of Hugging Face:

```sh
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ~/models/mistral5-nano
```

`scripts/get-model.sh --check ~/models/mistral5-nano` compares files you already have. An SSD makes the start shorter, a hard
disk works.

## 4. Prepare, once

```sh
scripts/serve.sh --prepare ~/models/mistral5-nano        # by hand: ./moe prepare --model "$MODEL"
```

This makes two files in `~/.cache/moe`: weights that are rounded for the inputs they get, so that
[answers are closer to the original](accuracy.md#computed-fast-near-and-close) (2.8 GB), and a file with which MoE writes faster
(0.5 GB). It runs on the processor and needs no GPU, but 8 GB of free memory; do it while no server runs. How long it takes on
this machine is not measured (an Apple M5 needed 48 minutes beside other work): expect ten minutes to an hour. It says how far it is, and at the end whether it worked.

**You can leave it out.** Then the first start answers with the usual weights (`--accuracy plain`), makes both files while nobody
asks for anything, and uses them **from the next start on**. A running server never changes its weights.

## 5. Start

With the script:

```sh
scripts/serve.sh ~/models/mistral5-nano --plan-only      # says how much memory it will take, loads nothing
scripts/serve.sh ~/models/mistral5-nano
```

By hand:

```sh
CACHE=~/moe/moe-kernel-cache-radeon-8060s/kernel-cache
MODEL=~/models/mistral5-nano

cd ~/moe
./moe serve --model "$MODEL" --device-profile radeon-8060s --plan-only
./moe serve --model "$MODEL" --device-profile radeon-8060s --kernel-cache "$CACHE"
```

Loading takes minutes. The server is ready when the log has a line with `"event":"start"`. In a second terminal:

```sh
curl -s http://127.0.0.1:8080/health
curl -sN http://127.0.0.1:8080/v1/chat/completions \
  -d '{"messages":[{"role":"user","content":"Hello"}],"stream":true}'
```

It listens on `127.0.0.1` only. How to use it from other programs and machines: [user guide](user-guide.md).

By default MoE takes up to 85 GB, because it keeps finished conversations. `--hold 1` brings that down to 71.5 GB.

## Which version

| Take | If you want |
|---|---|
| [0.3.2](https://github.com/KR3EW/master-of-engines/releases/tag/v0.3.2) | the repairs and all options of this documentation. Nothing new in it has run on a device |
| [0.2.0](https://github.com/KR3EW/master-of-engines/releases/tag/v0.2.0) | the last version with measured speed. It was measured with the build before its last changes |
| [0.1.2](https://github.com/KR3EW/master-of-engines/releases/tag/v0.1.2) | the last version whose attached program was itself measured |

For an older version follow the README of that version; many options here are newer.

## Update

1. Read the upgrade notes in the [changelog](../CHANGELOG.md) for each version, including the one you are installing.
2. Stop the server with Ctrl-C and wait until it has ended.
3. `git pull`, then `scripts/install.sh` again. The new version goes beside the old one; `scripts/install.sh --version 0.3.1` goes
   back. By hand: put the files of the new release into a new directory. Keep each program with its own kernel cache.
4. **From 0.2.5 or older:** run `scripts/serve.sh --prepare` once, as in [step 4](#4-prepare-once). Since 0.2.6 the default is
   `--accuracy fast`, and answers change. `--accuracy plain` keeps those of before and needs no file. From 0.2.6 or later this
   is not needed: 0.3.2 uses the files that are there if they were made after the last change of the model files. Otherwise it packs again.
5. **If `scripts/serve.sh --unit` wrote your service,** write it again. It names the file with the switches of the version it was
   written for.
6. If you use `--tuned`, run `moe tune` again. Its results hold for one version. Until then the server starts without them and
   says so.

`scripts/serve.sh` starts 0.3.2 with the same switches as 0.3.1. What is new is off, with one exception: with `--accuracy close` prompts are
read with `prefill.even_rows`. By a calculation that takes up to about 12 % longer; `--switches-off` leaves it out.

**To go back to 0.3.1:** run `scripts/install.sh --version 0.3.1`, and if `scripts/serve.sh --unit` wrote your service, write it again after
that. The service of 0.3.2 can name options that 0.3.1 does not start with. [All steps](../CHANGELOG.md#to-go-back-to-031)

**A start without `--disk-keep restarts` removes the conversations that setting kept** in the same directory, and the other way round.

Conversations you kept with `--disk-keep restarts` are read again from their text once. The model stays.

## Uninstall

`scripts/install.sh --uninstall` removes what the script installed and nothing else. What is left, you delete yourself:

- `~/moe`, if you installed by hand;
- `~/.cache/moe` (or `$XDG_CACHE_HOME/moe`): files MoE made, 3.5 GB, and 3 to 4 GB more for each other `--accuracy` you use;
- `~/.local/share/moe-conversations`, if you used `scripts/serve.sh --disk`;
- the directory you gave to `--disk-dir` or `--pack-cache`, if you did;
- the model.

MoE writes nowhere else.

## If something goes wrong

`moe` ends with a sentence that says why. The most common ones:

### Another version of Mesa

```
the device profile does not run on the driver radv Mesa 26.3.3: it is prepared, but its check on the device is still missing. Checked: radv Mesa 26.3.2
```

The driver turns our kernels into machine code, and another version can turn them into something slower or wrong. So the
profile starts only on the version we measured. Use the [container](#2c-in-a-container), which has the right one, or a package of
Mesa 26.3.2 for your distribution. There is no switch to skip this check.

### The GPU may use too little memory

```
not started: the GPU can take 43.0 GB more, 75.5 GB are needed (4.0 GB of them stay free)
```

Linux lets the GPU use about half of the memory by default. AMD
[describes how to raise that](https://rocm.docs.amd.com/en/docs-7.2.0/how-to/system-optimization/strixhalo.html). In short:

1. In the firmware (BIOS), set the memory reserved for the GPU to the smallest value, for example 0.5 GB. A large
   fixed part makes less available here.
2. Raise the limit, for example to 100 GiB (counted in pages of 4 KiB), and restart:

   ```sh
   echo 'options ttm pages_limit=26214400' | sudo tee /etc/modprobe.d/ttm.conf
   ```

   If your system loads the graphics driver from the initramfs, build that again first (`update-initramfs -u`, `dracut --force` or
   `mkinitcpio -P`).
3. Look again: `cat /sys/class/drm/card*/device/mem_info_gtt_total`.

If the message is about system memory instead, close other programs. A process that has just ended gives its memory back
with a delay; MoE waits up to 60 seconds for that.

### `kernel cache:` and exit code 2

The path after `--kernel-cache` is missing, points one directory too high (it has to end in `kernel-cache`), or the cache is that
of another version. Nothing was sent to the GPU.

### No Vulkan device is found

Your user may not open the GPU. `ls -l /dev/dri/renderD*` shows the group, usually `render`:
`sudo usermod -aG render "$USER"`, then log in again.

### Linux 7.3 to 7.3.10, or a release candidate of 7.4

These versions [can hang the GPU of this chip](https://github.com/ROCm/amdgpu/issues/251). Use 7.3.11 or later, or 7.4. A
distribution can have the repair under an older number; its list of changes says so. We know of no such report with MoE, but
cannot rule it out.

### The first start is very slow

That is expected. 63 GB are read and packed, and every kernel is tried in small steps before the server opens. With 0.1.2 we
measured 3 to 7 minutes until the first answer, from hard disks. Later starts are shorter if the files are still in memory.

- `--open-at 8192` opens the server sooner and proves longer conversations while nobody asks for anything.
- If you left out [`moe prepare`](#4-prepare-once), the server makes two files while it is idle: first one with which it writes
  faster (about three minutes), then closer weights (some tens of minutes). It uses them **from the next start on**. The log
  says `"state":"ready"` when both are there. Restart it then before you judge its speed or its answers.

### The files cannot be made

`moe prepare` ends with the reason, and a server says it in a line with `"event":"accuracy"` and goes on with the usual
weights. That repeats at every start until it works:

- **No room:** it needs 2.8 GB and 0.5 GB, and 1 GB has to stay free. `--pack-cache DIR` and `--head-screen DIR` name another
  directory, the same for `moe prepare` and `moe serve`.
- **The directory cannot be written:** the same options help, or `XDG_CACHE_HOME`.
- **Less than 8 GB of memory are free:** use `moe prepare` while no server runs.
- **You do not want the files:** `--accuracy plain --head-screen off`.

### The server ends in the middle of loading, without a message

Most likely Linux ended it because a memory limit was reached. The start log has a line `memory_limit` that says what the limit
of the container or service is; `moe doctor` says it too.

### It stops with a message about a submission that took too long

MoE stops itself when a piece of work on the GPU takes longer than 0.3 seconds, because a hanging GPU can take the desktop
with it. Close other programs that use the GPU and try again. If it comes back, please
[report it](https://github.com/KR3EW/master-of-engines/issues/new?template=bug.yml).

Something else? Ask in the [discussions](https://github.com/KR3EW/master-of-engines/discussions).
