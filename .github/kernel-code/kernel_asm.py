#!/usr/bin/env python3
"""Machine code of a kernel to text and back, with the assembler of LLVM.

  kernel_asm.py assemble <text.s> <code.bin> [--wave 32]
  kernel_asm.py round <code or .asm>... [--wave 32] [--out <table.json>] [--write <directory>]

`round` takes the code the driver made (raw, or the driver's own listing with the encoded words),
writes it as text, assembles the text and compares. The driver and LLVM fill fields that an
instruction does not use differently, so three questions are asked for each kernel:

  same     every byte is the same
  equal    the bytes differ, but the new code reads as the same text, line by line
  stable   text and code of the new code no longer change on another round

`--write` keeps the new code. Words LLVM cannot read are kept as they are (`.long`) and counted.
The tools come from $LLVM_BIN, or from the search path.
"""
import argparse
import collections
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

CPU = "gfx1151"


def tool(name):
    where = os.environ.get("LLVM_BIN")
    return str(Path(where) / name) if where else name


def options(wave):
    return ["--triple=amdgcn", f"-mcpu={CPU}", f"-mattr=+wavefrontsize{wave}"]


def assemble(text, wave):
    """Bytes of the text section. Nothing else may come out: no data, no relocations."""
    with tempfile.TemporaryDirectory() as t:
        s, o, b = (Path(t) / n for n in ("a.s", "a.o", "a.bin"))
        s.write_text(text)
        r = subprocess.run([tool("llvm-mc"), *options(wave), "-filetype=obj", str(s), "-o", str(o)], capture_output=True, text=True)
        if r.returncode:
            raise ValueError(r.stderr.strip().splitlines()[0])
        relocations = subprocess.run([tool("llvm-readobj"), "-r", str(o)], capture_output=True, text=True, check=True).stdout
        if "R_AMDGPU" in relocations:
            raise ValueError("the code has relocations")
        subprocess.run([tool("llvm-objcopy"), "-O", "binary", "--only-section=.text", str(o), str(b)], check=True)
        return b.read_bytes()


def read(code, wave):
    """[(text, bytes)] of the code; what LLVM cannot read becomes `.long`."""
    out, at = [], 0
    while at < len(code):
        rest = " ".join(f"0x{b:02x}" for b in code[at:])
        r = subprocess.run([tool("llvm-mc"), *options(wave), "--disassemble", "--show-encoding"], input=rest, capture_output=True, text=True)
        # The place of the first word LLVM cannot read: five characters a byte.
        unknown = re.search(r":1:(\d+): warning: (?:invalid|potentially undefined) instruction encoding", r.stderr)
        stop = at + (int(unknown[1]) - 1) // 5 if unknown else len(code)
        for line in r.stdout.splitlines():
            # The encoding shown is LLVM's own; only its length counts here.
            m = re.match(r"^\t(.*?)\s*(?:;|//) encoding: \[([0-9a-fxA,']+)\]", line)
            if not m:
                continue
            if at >= stop:
                break
            size = len(m[2].split(","))
            out.append((m[1], code[at:at + size]))
            at += size
        if at != stop:
            raise ValueError(f"lost the place at byte {at}, expected {stop}")
        if not unknown:
            break
        # Scalar loads have two words. All else goes on after one.
        size = 8 if int.from_bytes(code[at:at + 4], "little") >> 26 == 0x3D else 4
        raw = code[at:at + size]
        out.append((".long " + ", ".join(f"0x{int.from_bytes(raw[i:i + 4], 'little'):08x}" for i in range(0, len(raw), 4)), raw))
        at += len(raw)
    return out


def listing(path):
    """Raw code from a file: the bytes, or the encoded words of the driver's listing."""
    if path.suffix != ".asm":
        return path.read_bytes()
    words = []
    for line in path.read_text().splitlines():
        repeat = re.search(r"\(then repeated (\d+) times\)", line)
        m = re.search(r"; ((?:[0-9a-f]{8} ?)+)$", line)
        if repeat:
            words += [words[-1]] * int(repeat[1])
        elif m:
            words.append(m[1].split())
    return b"".join(int(w, 16).to_bytes(4, "little") for ws in words for w in ws)


def once(code, wave, keep=None):
    first = read(code, wave)
    text = "\n".join(t for t, _ in first) + "\n"
    new = assemble(text, wave)
    if keep:
        keep.write_bytes(new)
    again = read(new, wave)
    fields = collections.Counter()
    if len(first) == len(again):
        for (t, a), (_, b) in zip(first, again):
            if a != b:
                mask = bytes(x ^ y for x, y in zip(a, b)).hex() if len(a) == len(b) else "length"
                fields[f"{t.split()[0]} {mask}"] += 1
    return {
        "instructions": len(first),
        "unread": sum(t.startswith(".long") for t, _ in first),
        "same": new == code,
        "equal": [t for t, _ in first] == [t for t, _ in again] and len(new) == len(code),
        "stable": assemble("\n".join(t for t, _ in again) + "\n", wave) == new,
        "changed": sum(fields.values()),
        "fields": fields,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(required=True, dest="command")
    a = s.add_parser("assemble")
    a.add_argument("text")
    a.add_argument("code")
    r = s.add_parser("round")
    r.add_argument("files", nargs="+")
    r.add_argument("--out")
    r.add_argument("--write")
    for c in (a, r):
        c.add_argument("--wave", type=int, default=32, choices=(32, 64))
    a = p.parse_args()
    if a.command == "assemble":
        Path(a.code).write_bytes(assemble(Path(a.text).read_text(), a.wave))
        return 0
    table, fields, bad = {}, collections.Counter(), 0
    for f in map(Path, a.files):
        try:
            t = once(listing(f), a.wave, Path(a.write) / f.name if a.write else None)
        except ValueError as e:
            t = {"error": str(e)}
        fields += t.pop("fields", collections.Counter())
        table[f.name] = t
        bad += not (t.get("equal") and t.get("stable"))
    n = len(table)
    total = lambda k: sum(t.get(k, 0) for t in table.values())  # noqa: E731
    print(f"{n} kernels, {total('instructions')} instructions: same {total('same')}, equal {total('equal')}, stable {total('stable')}, "
          f"instructions with other bytes {total('changed')}, words kept {total('unread')}, errors {sum('error' in t for t in table.values())}")
    for k, v in fields.most_common(12):
        print(f"  {v:6} {k}")
    for f, t in table.items():
        if t.get("error") or not t.get("equal"):
            print(f"  {f}: {t}")
    if a.out:
        Path(a.out).write_text(json.dumps({"kernels": table, "fields": fields}, indent=1, sort_keys=True) + "\n")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
