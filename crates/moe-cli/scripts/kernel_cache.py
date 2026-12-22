#!/usr/bin/env python3
"""Check, record and pack the kernel cache of the device profile `radeon-8060s`.

Standard library only. The module list in the source tree (radeon-8060s.keys)
decides what belongs into a cache; `moe` refuses every other cache.

  kernel_cache.py list MODULES
      Prints the module list of a directory, for a change of the list.

  GLSLC=/path/to/kernel_cache.py MOE_KERNEL_SOURCES=DIR moe batch ... --kernel-cache-for ...
      Stands in for glslc during a walk over a kernel cache: keeps every source
      in DIR and passes it on to the program in MOE_REAL_GLSLC (default: glslc).

  kernel_cache.py pack --modules MODULES --out DIR [--sources DIR] [--glslc PROGRAM]
                       [--allow-without-source] [--allow-different NAME ...] [--trial]
      Packs the archive of a release. Every module must match the list. Every
      source is translated again and must give the bytes of its module. Modules
      without a source, and those that come out different, stop the command
      unless they are allowed; BUILD-INFO.json in the archive counts them.

The same commit, modules, sources and glslc give the same archive bytes (with the
same version of the xz library). No path, host or user name enters the archive.
"""
import argparse
import concurrent.futures
import hashlib
import io
import json
import lzma
import os
import re
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LIST = ROOT / "crates/moe-cli/src/radeon-8060s.keys"
HEADER = "moe-kernel-list sha256 v1"
NAME = re.compile(r"[0-9a-f]{16}(\.coop)?\.spv")
TOP = "moe-kernel-cache-radeon-8060s"
# Per kind of module: the tag its name is hashed with and the target of glslc, as in
# crates/moe-vk/src/compile.rs and prefill_f16.rs, prefill_coop.rs. A change there that
# is missing here stops `pack`: names or bytes no longer match.
KINDS = {
    ".spv": (b"moe-vk-spv-1", "--target-env=vulkan1.1"),
    ".coop.spv": (b"moe-vk-coop-spv-1", "--target-env=vulkan1.3"),
}


class Problem(Exception):
    """A reason not to pack."""


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def module_name(source, kind):
    value = 0xCBF29CE484222325
    for byte in KINDS[kind][0] + b"\0" + source:
        value = ((value ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return "%016x%s" % (value, kind)


def some(names):
    names = sorted(names)
    return "%d (%s%s)" % (len(names), ", ".join(names[:5]), ", ..." if len(names) > 5 else "")


def list_of(directory):
    lines = [HEADER]
    for file in sorted(Path(directory).glob("*.spv")):
        if not NAME.fullmatch(file.name):
            raise Problem("not a module name: " + file.name)
        data = file.read_bytes()
        lines.append("%s %d %s" % (file.name, len(data), sha256(data)))
    if len(lines) == 1:
        raise Problem("no modules in the directory")
    return "\n".join(lines) + "\n"


def read_modules(directory, text):
    """The modules of `directory`, exactly those of the list `text`."""
    lines = text.splitlines()
    if not lines or lines[0] != HEADER:
        raise Problem("the module list has an unsupported format")
    listed = {}
    for line in lines[1:]:
        name, size, digest = line.split(" ")
        if not NAME.fullmatch(name) or name in listed:
            raise Problem("the module list has an invalid line")
        listed[name] = (int(size), digest)
    found = {f.name: f.read_bytes() for f in Path(directory).glob("*.spv")}
    wrong = {
        "missing": listed.keys() - found.keys(),
        "not on the list": found.keys() - listed.keys(),
        "changed": [
            n for n, d in found.items() if n in listed and listed[n] != (len(d), sha256(d))
        ],
    }
    wrong = ["%s: %s" % (what, some(names)) for what, names in wrong.items() if names]
    if wrong or not listed:
        raise Problem("the modules do not match the list; " + "; ".join(wrong))
    return found


def translate(glslc, source, kind):
    done = subprocess.run(
        [glslc, "-fshader-stage=compute", KINDS[kind][1], "-O", "-o", "-", "-"],
        input=source,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if done.returncode != 0:
        raise Problem("glslc failed: " + done.stderr.decode(errors="replace")[-400:])
    return done.stdout


def rebuild(glslc, directory, modules):
    """Names of the modules with a source: those with equal bytes, those without."""
    jobs = {}
    for file in sorted(Path(directory).iterdir()):
        if file.suffix not in (".glsl", ".comp"):
            continue
        source = file.read_bytes()
        for kind in KINDS:
            name = module_name(source, kind)
            if name in modules:
                jobs[name] = (source, kind)
    with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
        words = pool.map(lambda job: translate(glslc, *job), jobs.values())
        same = {name: data == modules[name] for name, data in zip(jobs, words)}
    return {n for n, ok in same.items() if ok}, {n for n, ok in same.items() if not ok}


def git(*args):
    return subprocess.run(
        ("git", "-C", str(ROOT)) + args, stdout=subprocess.PIPE, check=True, text=True
    ).stdout.strip()


def pack(args):
    text = LIST.read_text() if args.list is None else Path(args.list).read_text()
    modules = read_modules(args.modules, text)
    if args.trial:
        commit, time = "trial", 0
    else:
        if git("status", "--porcelain"):
            raise Problem("the source tree has uncommitted changes; an archive names a commit")
        commit, time = git("log", "-1", "--format=%H %ct").split()
    same, different, version = set(), set(), None
    if args.sources is not None:
        version = subprocess.run(
            [args.glslc, "--version"], stdout=subprocess.PIPE, check=True, text=True
        ).stdout.split("\n\n")[0].splitlines()
        same, different = rebuild(args.glslc, args.sources, modules)
    without = modules.keys() - same - different
    refused = different - set(args.allow_different)
    if refused:
        raise Problem("translated again, these modules differ: " + some(refused))
    if set(args.allow_different) - different:
        raise Problem("allowed as different, but they are not: "
                      + some(set(args.allow_different) - different))
    if without and not args.allow_without_source:
        raise Problem("modules without a source: " + some(without))
    engine = re.search(r'^version = "(.*)"', (ROOT / "Cargo.toml").read_text(), re.M)
    if engine is None:
        raise Problem("no version in Cargo.toml")
    info = {
        "format": 1,
        "profile": "radeon-8060s",
        "moe_version": engine.group(1),
        "source_commit": commit,
        "module_list_sha256": sha256(text.encode()),
        "modules": len(modules),
        "glslc": version,
        "translated_again_equal": len(same),
        "translated_again_different": sorted(different),
        "without_source": len(without),
    }
    files = {"kernel-cache/" + n: d for n, d in modules.items()}
    files["BUILD-INFO.json"] = (json.dumps(info, indent=2) + "\n").encode()
    for name in ("LICENSE", "NOTICE"):
        files[name] = (ROOT / name).read_bytes()
    files["SHA256SUMS"] = "".join(
        "%s  %s\n" % (sha256(files[n]), n) for n in sorted(files)
    ).encode()
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name in sorted(files):
            entry = tarfile.TarInfo(TOP + "/" + name)
            entry.size, entry.mtime, entry.mode = len(files[name]), int(time), 0o644
            tar.addfile(entry, io.BytesIO(files[name]))
    data = lzma.compress(raw.getvalue(), preset=9)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    archive = "%s-%s.tar.xz" % (TOP, commit[:12])
    (out / archive).write_bytes(data)
    (out / (archive + ".sha256")).write_text("%s  %s\n" % (sha256(data), archive))
    print(json.dumps(info, indent=2))
    print("%s: %d bytes, sha256 %s" % (archive, len(data), sha256(data)))
    print("tar inside: sha256 " + sha256(raw.getvalue()))


def stand_in():
    """glslc for a walk: keeps the source, then runs the real program."""
    glslc = os.environ.get("MOE_REAL_GLSLC", "glslc")
    if sys.argv[1:] == ["--version"]:
        return subprocess.run([glslc, "--version"], check=False).returncode
    source = sys.stdin.buffer.read()
    kind = next(k for k, (_, target) in KINDS.items() if target in sys.argv)
    name = module_name(source, kind)
    (Path(os.environ["MOE_KERNEL_SOURCES"]) / (name + ".glsl")).write_bytes(source)
    return subprocess.run([glslc] + sys.argv[1:], input=source, check=False).returncode


def main():
    if "MOE_KERNEL_SOURCES" in os.environ:
        return stand_in()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list").add_argument("modules")
    p = commands.add_parser("pack")
    p.add_argument("--modules", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sources")
    p.add_argument("--glslc", default="glslc")
    p.add_argument("--list", help="another module list (for tests)")
    p.add_argument("--trial", action="store_true", help="name no commit; not for a release")
    p.add_argument("--allow-without-source", action="store_true")
    p.add_argument("--allow-different", nargs="*", default=[], metavar="NAME")
    args = parser.parse_args()
    try:
        if args.command == "list":
            sys.stdout.write(list_of(args.modules))
        else:
            pack(args)
    except Problem as problem:
        print("kernel_cache.py: %s" % problem, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
