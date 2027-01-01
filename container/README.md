# MoE in a container

The device profile of MoE starts with exactly one version of the graphics driver, Mesa 26.3.2, because that is the one
its kernels were measured with. Most distributions have another one. This container brings the right one, and nothing on
your machine is changed.

There is no image to download. You build it yourself, and nothing for that needs the GPU:

```sh
docker build -t moe:0.3.3 -f container/Containerfile scripts
docker run --rm moe:0.3.3                 # moe doctor: opens no device
```

To run the server, see the first lines of [compose.yaml](compose.yaml). Among them is `moe prepare`, once before the first
start: it makes closer weights and a file for faster writing, 3.5 GB in the volume `moe-cache`. `docker compose down
--volumes` removes them, and they have to be made again.

### Other options

Write options for `moe serve` into the list `command` of [compose.yaml](compose.yaml), each once and with `=`. It is for one
user; for more, add `--users=2`, `4` or `8`. Some options do not go with the switches that are there, and the server then
refuses to start. For those, put one of these lists in the place of the four lines from `--device-profile` to `--copy-blocks`:

```yaml
# like scripts/serve.sh --accuracy close
      - --device-profile=/usr/local/share/moe/radeon-8060s-close-0.3.3.json
      - --pass-rule=cost
      - --join-prompts=8
      - --accuracy=close
# like scripts/serve.sh --users 2 --grow-context --max-context 262144
      - --device-profile=/usr/local/share/moe/radeon-8060s-all-0.3.3.json
      - --pass-rule=cost
      - --join-prompts=8
      - --users=2
      - --grow-context
      - --max-context=262144
# like scripts/serve.sh --users 4 --pass-users 3
      - --device-profile=/usr/local/share/moe/radeon-8060s-all-0.3.3.json
      - --join-prompts=8
      - --copy-blocks
      - --users=4
      - --pass-users=3
# like scripts/serve.sh --users 4 --tuned
      - --device-profile=radeon-8060s
      - --users=4
      - --tuned
# like scripts/serve.sh --switches-off
      - --device-profile=radeon-8060s
      - --ready-switches=off
```

- **Numbered files (requires MoE 0.3.0 or later):** up to 0.3.2 replace `--copy-blocks` with `--copy-numbered`; those versions
  refuse both together, also where a profile or `--tuned` switches the blocks on. Newer ones take both: add it. Leave drafts on.
- **`--probe-widths` (requires MoE 0.3.1 or later) and `--probe-drafts` (0.3.3 or later) are off.** They can be added while
  `--pass-rule=cost` is there.
- **Another value for an option that is there,** such as `--join-prompts=1`: change its line. A second one is refused.
- **`--accuracy=close` has weights of its own.** Make them once, before the start: `docker compose -f container/compose.yaml run
  --rm moe prepare --model /model --accuracy close`.
- **`--tuned` uses only what `moe tune` measured** for the same number of users. Stop the server, then call it in the container,
  first without and then with `--users 4` (not tried in a container yet): `docker compose -f container/compose.yaml run --rm moe
  tune --model /model --kernel-cache /opt/moe/kernel-cache`.

## A disk for conversations

Long conversations that do not fit into memory are read again when you go back to them, which can take minutes. With
[disk.yaml](disk.yaml) they go to a disk and come back from there:

```sh
mkdir -p -m 700 /path/on/a/disk
export DISK_DIR=/path/on/a/disk
docker compose -f container/compose.yaml -f container/disk.yaml up
```

- **The text of your conversations is then in `DISK_DIR/moe`,** encrypted. The key is only in memory: after a stop nobody can read
  the files, and the next start removes them.
- **It takes at most 100 GB, and writes at most 200 GB per day.** `DISK_BYTES` and `DISK_BYTES_PER_DAY` set other limits. Set
  `DISK_BYTES` to no more than half of what is free. 20 GB stay free, whoever fills the disk (`DISK_KEEP_FREE`); with less than that nothing is
  written.
- **A request waits up to an hour for its turn,** not one minute. Your client has to wait as long. `MOE_QUEUE_TIMEOUT_S` sets another
  time ([why](../docs/server.md#limits-and-the-queue)).
- **`DISK_DIR` has to be there** and writable for user 1000, or for the one in `MOE_UID`. If the disk is not mounted, the container
  does not start.
- **To go on after a restart,** take the `#` away from `--disk-keep=restarts` in the file. The key then lies beside the files, so
  whoever can read `DISK_DIR`, or a backup of it, can read the conversations. Up to 0.3.1, delete `DISK_DIR/moe` before you
  exchange the files of the model: the server does not notice, and the answers would be wrong.
- **To remove everything,** stop the container and delete `DISK_DIR/moe`.
- **The file brings its own list of options.** What you changed in `command` of compose.yaml, change there too. It starts the same
  server as `scripts/serve.sh --disk`.

More: [conversations on disk](../docs/server.md#conversations-on-disk).

## Good to know

- **The kernel is always that of your machine.** What `moe doctor` says about its version holds in the container too.
- **The port is open on `127.0.0.1` only,** the model is mounted read-only, and the server does not run as root.
- **If only you can read the model** and your number (`id -u`) is not 1000, set `MOE_UID` to it.
- **Podman** builds the same file. Without root, use `--group-add keep-groups` instead of the number of the group.
- **SELinux** (Fedora and others) can keep the container from the GPU or the model. `sudo setsebool -P
  container_use_devices 1` allows the GPU. For the model, prefer `security_opt: ["label=disable"]` to a `:z` on the mount,
  which would relabel your files.

## What is in it, and under which licenses

The Containerfile is part of this repository (Apache-2.0). What it puts together on your machine is not:

| Part | From | License |
|---|---|---|
| `moe`, `moe-bench`, kernel cache | the release on GitHub | Apache-2.0; the parts of others in `/opt/moe/current/THIRD-PARTY-LICENSES.txt` |
| Vulkan driver RADV | Fedora's package of Mesa 26.3.2 | MIT, BSD-3-Clause, SGI-B-2.0 |
| LLVM, libdrm, Vulkan loader | packages of Fedora 44 | Apache-2.0 with the LLVM exception; MIT; Apache-2.0 |
| everything else: glibc, bash, coreutils and so on | the base image of Fedora 44 | several, among them LGPL and GPL |

- **To use it yourself** you need nothing more.
- **If you pass the finished image on,** you distribute all these packages and have to keep their conditions yourself,
  for the GPL and LGPL ones also those about source code. Their texts are in `/usr/share/licenses`. Fedora is a
  trademark; its rules apply to images that carry the name. We therefore do not publish an image.
- **The model is not in it** and has a license of its own, which `scripts/get-model.sh` shows.
