#!/usr/bin/env python3
"""Where the driver keeps what in a finished kernel, asked from its own headers.

  kernel_layout.py <Mesa source tree with a configured build/> <layout.txt>

Compiles a table of offsets with the flags of the driver and writes `<name> <value>` lines.
The numbers belong to one version of the driver and to nothing else.
"""
import json
import shlex
import subprocess
import sys
from pathlib import Path

BINARY = "struct radv_shader_binary_legacy"
CONFIG = ["num_sgprs", "num_vgprs", "num_shared_vgprs", "spilled_sgprs", "spilled_vgprs", "lds_size",
          "scratch_bytes_per_wave", "wgp_mode", "rsrc1", "rsrc2", "rsrc3"]
NUMBERS = {
    "header": f"sizeof({BINARY})",
    "legacy": "RADV_BINARY_TYPE_LEGACY",
    "type": f"offsetof({BINARY}, base.type)",
    "total_size": f"offsetof({BINARY}, base.total_size)",
    **{k: f"offsetof({BINARY}, base.config.{k})" for k in CONFIG},
    **{k: f"offsetof({BINARY}, {k})" for k in ("code_size", "exec_size", "ir_size", "disasm_size", "stats_size", "debug_info_size")},
    "workgroup_size": f"offsetof({BINARY}, base.info.workgroup_size)",
    "wave_size": f"offsetof({BINARY}, base.info.wave_size)",
    "block_size": f"offsetof({BINARY}, base.info.cs.block_size)",
}
# Only some versions have these. Each is asked alone.
# Which user registers hold what: told in the report, not needed to load a kernel.
USER = f"{BINARY}, base.info.user_sgprs_locs"
EXTRA = {
    "symbols_size": f"offsetof({BINARY}, symbols_size)",
    "inline_mask": f"offsetof({BINARY}, base.info.inline_push_constant_mask)",
    "user_set0": f"offsetof({USER}.descriptor_sets)",
    "user_push": f"offsetof({USER}.shader_data[AC_UD_PUSH_CONSTANTS])",
    "user_inline_push": f"offsetof({USER}.shader_data[AC_UD_INLINE_PUSH_CONSTANTS])",
    "user_grid": f"offsetof({USER}.shader_data[AC_UD_CS_GRID_SIZE])",
}


def ask(tree, numbers):
    entries = json.loads((tree / "build/compile_commands.json").read_text())
    entry = next(e for e in entries if e["file"].endswith("radv_shader_object.c"))
    source, obj, raw = (tree / "build" / f"kernel_layout.{e}" for e in ("c", "o", "bin"))
    source.write_text('#include <stddef.h>\n#include "radv_shader_object.h"\n#include "radv_shader_args.h"\n'
                      '__attribute__((used, section("places"))) const unsigned layout[] = {' + ", ".join(numbers.values()) + "};\n")
    args, skip = [], False
    for a in shlex.split(entry["command"]):
        if skip or a in ("-o", "-MF", "-MQ", "-MT"):
            skip = not skip
        elif a not in ("-c", "-MD", "-MMD", entry["file"]) and not a.endswith("radv_shader_object.c"):
            args.append(a)
    # The driver's sources lie beside its headers.
    here = tree / "src/amd/vulkan"
    subprocess.run([*args, "-fno-lto", f"-I{here}", "-c", str(source), "-o", str(obj)], cwd=entry["directory"], check=True)
    subprocess.run(["objcopy", "-O", "binary", "--only-section=places", "--set-section-flags", "places=alloc", str(obj), str(raw)], check=True)
    data = raw.read_bytes()
    assert len(data) == 4 * len(numbers), f"{len(data)} bytes for {len(numbers)} numbers"
    return {k: int.from_bytes(data[4 * i:4 * i + 4], "little") for i, k in enumerate(numbers)}


def main():
    tree, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    found = ask(tree, NUMBERS)
    for name, number in EXTRA.items():
        try:
            found |= ask(tree, {name: number})
        except subprocess.CalledProcessError:
            print(f"this version has no {name}", file=sys.stderr)
    out.write_text("".join(f"{k} {v}\n" for k, v in found.items()))
    print(out.read_text(), end="")


if __name__ == "__main__":
    main()
