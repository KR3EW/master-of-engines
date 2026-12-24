#!/usr/bin/env python3
"""Counts what the machine code of the kernels does, and compares two sets.

  kernel_code.py count <asm> <sources> --out <directory>     tables of one release
  kernel_code.py compare <old kernels.json> <new kernels.json>   exit status 1 if a kernel got worse

<asm> has a directory per subgroup size, `32` and `64`, as kernel_code writes them: `<module>.asm`,
and `statistics.jsonl` from its output. Every module is there in both sizes; the one the engine
asks for goes into the table.

The counts belong to the loop that holds the most matrix instructions, or, in a kernel without
them, the most multiplications; of two such loops the shorter one. `whole` counts the program.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

CLASSES = ["matrix", "vector", "scalar", "lds_4", "lds_8", "lds_16", "lds_store", "load", "store", "wait", "branch"]


def key_of(source):
    """The name of a kernel, from the first lines of its source."""
    found = re.search(r"^// generated kernel: (.*)$", source, re.M)
    return found[1].strip() if found else ""


def wave(source, key):
    """The subgroup size the engine asks for; it leaves the rest to the driver, which takes 64.

    `narrow32` in a name is the number of outputs of a workgroup, not a subgroup size. The way
    down of the small expert tiles asks for 32 without matrix instructions."""
    asks = "coopMatLoad" in source or key.startswith("pf16/small8/down/") or re.search(r"(?<![a-z])w32", key)
    return 32 if asks else 64


def blocks(text):
    """Basic blocks as (label, instructions, targets of the jumps)."""
    out = [["start", [], []]]
    for line in text.splitlines():
        repeat = re.search(r"\(then repeated (\d+) times\)", line)
        if repeat and out[-1][1]:
            out[-1][1].extend([out[-1][1][-1]] * int(repeat[1]))
            continue
        code = re.split(r"\s*(?:;|//)", line, maxsplit=1)[0].strip()
        label = re.match(r"^(\.?L?BB\d+[_\d]*):", code)
        if label:
            out.append([label[1], [], []])
        elif re.match(r"^[a-z]+_[a-z0-9_]+(\s|$)", code):
            out[-1][1].append(code)
            jump = re.match(r"^s_c?branch\S*\s+(\S+)", code)
            if jump:
                out[-1][2].append(jump[1])
    return out


def count(code):
    n = dict.fromkeys(CLASSES, 0)
    products = 0
    for line in code:
        op = line.split()[0]
        if "wmma" in op:
            n["matrix"] += 1
        elif op.startswith("v_"):
            n["vector"] += 1
            products += bool(re.search(r"fma|mac_f|mad_f|mul_f|dot", line))
        elif re.match(r"ds_(load|read)", op):
            pair = 2 if re.search(r"(load|read)2", op) else 1
            size = re.search(r"_[bui](\d+)", op)
            bits = int(size[1] if size else 32) * pair
            n["lds_16" if bits >= 96 else "lds_8" if bits == 64 else "lds_4"] += 1
        elif op.startswith("ds_"):
            n["lds_store"] += 1
        elif re.match(r"(global|buffer|flat|scratch)_", op):
            n["store" if "store" in op else "load"] += 1
        elif op.startswith("s_wait"):
            n["wait"] += 1
        elif re.match(r"s_c?branch", op):
            n["branch"] += 1
        elif op.startswith("s_"):
            n["scalar"] += 1
    return n, products


def loop(text):
    """The counts of the loop that matters most; None without loops."""
    parts = blocks(text)
    at = {b[0]: i for i, b in enumerate(parts)}
    best, found = None, None
    for end, (_, _, jumps) in enumerate(parts):
        for start in (at[j] for j in jumps if at.get(j, end + 1) <= end):
            code = [c for b in parts[start : end + 1] for c in b[1]]
            n, products = count(code)
            rank = (n["matrix"], products, -len(code))
            if best is None or rank > best:
                best, found = rank, n
    return found


def cmd_count(a):
    asm, out = Path(a.asm), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = {}
    for size in (32, 64):
        for line in (asm / str(size) / "statistics.jsonl").read_text().splitlines():
            s = json.loads(line)
            stats[size, s.pop("module")] = s
    table, missing = {}, []
    for f in sorted(Path(a.sources).glob("*.glsl")):
        module = f.name.removesuffix(".glsl")
        source = f.read_text()
        key = key_of(source)
        size = wave(source, key)
        code = asm / str(size) / f"{module}.asm"
        if (size, module) not in stats or not code.exists():
            missing.append(module)
            continue
        text = code.read_text()
        whole = count([c for b in blocks(text) for c in b[1]])[0]
        inner = loop(text)
        n = inner or whole
        table[module] = {
            "kernel": key,
            "subgroup": size,
            "vector_per_matrix": round(n["vector"] / n["matrix"], 2) if n["matrix"] else None,
            "loop": inner,
            "whole": whole,
            "driver": stats[size, module],
        }
    (out / "kernels.json").write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")
    names = sorted({k for v in table.values() for k in v["driver"]})
    with open(out / "kernels.csv", "w", newline="") as o:
        w = csv.writer(o)
        w.writerow(["module", "kernel", "subgroup", *names, "vector_per_matrix"]
                   + [f"loop_{c}" for c in CLASSES] + [f"whole_{c}" for c in CLASSES])
        for m, v in table.items():
            w.writerow([m, v["kernel"], v["subgroup"], *(v["driver"].get(k) for k in names), v["vector_per_matrix"]]
                       + [(v["loop"] or {}).get(c) for c in CLASSES] + [v["whole"][c] for c in CLASSES])
    print(f"{len(table)} kernels, {sum(1 for v in table.values() if v['whole']['matrix'])} with matrix instructions, "
          f"{len(missing)} without code: {' '.join(missing[:20])}")
    return 1 if missing or not table else 0


def cmd_compare(a):
    old, new = ({v["kernel"]: v for v in json.loads(Path(f).read_text()).values()} for f in (a.old, a.new))
    worse = 0
    for k in sorted(old.keys() & new.keys()):
        o, n = old[k], new[k]
        rows = [f"{p} {f} {(o[p] or {}).get(f, 0)} -> {(n[p] or {}).get(f, 0)}" for p in ("loop", "whole", "driver")
                for f in sorted((o[p] or {}).keys() | (n[p] or {}).keys()) if (o[p] or {}).get(f, 0) != (n[p] or {}).get(f, 0)]
        if rows:
            bad = any(n["driver"][f] > o["driver"].get(f, 0) for f in n["driver"] if re.search("scratch|spill", f, re.I))
            bad |= (n["vector_per_matrix"] or 0) > 1.05 * (o["vector_per_matrix"] or 1e9)
            worse += bad
            print("WORSE" if bad else "     ", k, "|", ", ".join(rows))
    print(f"only before: {len(old.keys() - new.keys())}, only now: {len(new.keys() - old.keys())}, worse: {worse}")
    return 1 if worse else 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(required=True)
    c = s.add_parser("count")
    c.add_argument("asm")
    c.add_argument("sources")
    c.add_argument("--out", required=True)
    c.set_defaults(run=cmd_count)
    c = s.add_parser("compare")
    c.add_argument("old")
    c.add_argument("new")
    c.set_defaults(run=cmd_compare)
    a = p.parse_args()
    sys.exit(a.run(a))


if __name__ == "__main__":
    main()
