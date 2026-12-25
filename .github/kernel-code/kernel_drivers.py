#!/usr/bin/env python3
"""Puts the machine code of the same kernels from several drivers side by side.

  kernel_drivers.py <result> <sources> --out <directory> --drivers <first> <next>...

<result> has `<driver>/<32 or 64>/`, as kernel-drivers.yml writes them: `<module>.asm` and
`statistics.jsonl`. The first driver is the one the others are compared with. Every kernel counts in
the subgroup size the engine asks for; `all.csv` has both sizes.

Code is the same if its encoded words are the same: another disassembler may print them otherwise.
A module a driver did not translate is listed and makes the exit status 1.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kernel_code import CLASSES, blocks, count, key_of, loop, wave  # noqa: E402

# What the driver says itself, and whether more of it is worse.
STATISTICS = [
    ("Instructions", True), ("Code size", True), ("VGPRs", True), ("SGPRs", True),
    ("Spilled VGPRs", True), ("Spilled SGPRs", True), ("Scratch size", True),
    ("Subgroups per SIMD", False), ("Latency", True), ("Inverse Throughput", True),
]
SERIOUS = ("Spilled VGPRs", "Spilled SGPRs", "Scratch size")


def words(text):
    """The encoded instructions, without their names, labels and addresses."""
    out = []
    for line in text.splitlines():
        code = re.search(r"(?:;|//)\s*(?:[0-9A-Fa-f]+:\s*)?((?:[0-9a-fA-F]{8}\s*)+)$", line)
        repeat = re.search(r"\(then repeated (\d+) times\)", line)
        if code:
            out.append(" ".join(code[1].lower().split()))
        elif repeat and out:
            out.extend([out[-1]] * int(repeat[1]))
    return out


def read(directory):
    """{(module, subgroup size): (statistics, words, counts of the loop, counts of the program)}"""
    out = {}
    for size in (32, 64):
        file = directory / str(size) / "statistics.jsonl"
        for line in file.read_text().splitlines() if file.exists() else ():
            s = json.loads(line)
            module = s["module"]
            asm = directory / str(size) / f"{module}.asm"
            if not asm.exists():
                continue
            text = asm.read_text()
            code = words(text)
            if not code:
                sys.exit(f"{asm}: no encoded instructions found")
            whole = count([c for b in blocks(text) for c in b[1]])[0]
            out[module, size] = (s, code, loop(text) or whole, whole)
    return out


def family(key):
    return key.split("/")[0].split("-")[0][:24] or "without a name"


def percent(old, new):
    return "0" if old == new else f"{100 * (new - old) / old:+.2f} %" if old else f"+{new}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("result", type=Path)
    p.add_argument("sources", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--drivers", nargs="+", required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    asked = {}
    for f in sorted(a.sources.glob("*.glsl")):
        source = f.read_text()
        key = key_of(source)
        asked[f.name.removesuffix(".glsl")] = (key, wave(source, key))
    asked = {m if m.endswith(".spv") else m + ".spv": v for m, v in asked.items()}
    if not asked:
        sys.exit("no sources")
    data = {d: read(a.result / d) for d in a.drivers}
    base, failed = a.drivers[0], False

    print(f"# {len(asked)} kernels, {len(a.drivers)} drivers\n")
    for d in a.drivers:
        missing = [f"{m} ({s})" for m in asked for s in (32, 64) if (m, s) not in data[d]]
        failed |= bool(missing)
        print(f"- {d}: {len(data[d])} of {2 * len(asked)} translations" +
              (f", missing: {' '.join(missing[:12])}" if missing else ""))

    fields = [n for n, _ in STATISTICS]
    with open(a.out / "all.csv", "w", newline="") as o:
        w = csv.writer(o)
        w.writerow(["module", "kernel", "subgroup", "asked", "driver", "same_code", *fields]
                   + [f"loop_{c}" for c in CLASSES] + [f"whole_{c}" for c in CLASSES])
        for m, (key, size) in asked.items():
            for s in (32, 64):
                first = data[base].get((m, s))
                for d in a.drivers:
                    x = data[d].get((m, s))
                    if x:
                        same = int(first is not None and first[1] == x[1])
                        w.writerow([m, key, s, int(s == size), d, same, *(x[0].get(f) for f in fields)]
                                   + [x[2][c] for c in CLASSES] + [x[3][c] for c in CLASSES])

    for d in a.drivers[1:]:
        both = [(m, k, data[base][m, s], data[d][m, s]) for m, (k, s) in asked.items()
                if (m, s) in data[base] and (m, s) in data[d]]
        changed = [x for x in both if x[2][1] != x[3][1]]
        print(f"\n## {d} against {base}\n\n{len(changed)} of {len(both)} kernels have other code.\n")
        print("| | sum before | sum now | change | kernels with more | with less |\n|---|---:|---:|---:|---:|---:|")
        for name, _ in STATISTICS:
            v = [(x[2][0].get(name, 0), x[3][0].get(name, 0)) for x in both]
            o, n = sum(i for i, _ in v), sum(j for _, j in v)
            print(f"| {name} | {o:.0f} | {n:.0f} | {percent(o, n)} | {sum(j > i for i, j in v)} | {sum(j < i for i, j in v)} |")
        for c in CLASSES:
            v = [(x[2][2][c], x[3][2][c]) for x in both]
            o, n = sum(i for i, _ in v), sum(j for _, j in v)
            if o != n:
                print(f"| main loop, {c} | {o} | {n} | {percent(o, n)} | {sum(j > i for i, j in v)} | {sum(j < i for i, j in v)} |")

        spills = [x for x in both if any(x[3][0].get(f, 0) != x[2][0].get(f, 0) for f in SERIOUS)]
        print(f"\nSpills or scratch memory changed in {len(spills)} kernels.")
        for m, k, o, n in spills[:20]:
            print(f"- `{m}` {k}: " + ", ".join(f"{f} {o[0].get(f, 0)} -> {n[0].get(f, 0)}" for f in SERIOUS
                                             if o[0].get(f, 0) != n[0].get(f, 0)))

        groups = {}
        for m, k, o, n in both:
            g = groups.setdefault(family(k), [0, 0, 0, 0])
            g[0] += 1
            g[1] += o[1] != n[1]
            g[2] += o[0].get("Inverse Throughput", 0)
            g[3] += n[0].get("Inverse Throughput", 0)
        print("\n| Family | kernels | other code | Inverse Throughput, the driver's estimate |\n|---|---:|---:|---:|")
        for g, v in sorted(groups.items(), key=lambda x: (-x[1][1], x[0]))[:30]:
            print(f"| {g} | {v[0]} | {v[1]} | {percent(v[2], v[3])} |")

        with open(a.out / f"changed-{d}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["module", "kernel"] + [f"{x} {t}" for x in fields for t in ("before", "now")]
                       + [f"loop {c} {t}" for c in CLASSES for t in ("before", "now")])
            for m, k, o, n in changed:
                w.writerow([m, k] + [y[0].get(x) for x in fields for y in (o, n)]
                           + [y[2][c] for c in CLASSES for y in (o, n)])
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
