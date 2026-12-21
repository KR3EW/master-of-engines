#!/usr/bin/env python3
"""Kernel tuning files from the results of the kernel search (`vk_kernsuche`).

usage: kernel-tuning-from-search.py SEARCH.json [MORE.json ...]
           [--out-exact FILE] [--out-generation FILE] [--generation G-slice-128]
           [--expert-data skip88] [--min-gain 0.02]

For every kernel kind (expert, dense, gdp) and row stage (1, 2, 4, 8) the
script picks the fastest variant that passed its check:

* the exact file (`--out-exact`): only variants with the order of summation
  of the standard kernels (`same_bits_as_standard`); a variant must beat the
  standard kernel by `--min-gain` (default 2 %), else the standard kernel
  stays. These choices give the bits of the standard kernels.
* the generation file (`--out-generation`): the expert block in the kernel
  generation `--generation` (variants whose order has exactly that slice of
  the down-projection), the products as in the exact file. The file declares
  the generation; the backend refuses it if the variants do not form it.

Several result files (repeated runs, and both rounds of the search: the
second round adds record layouts) are merged: per variant and stage the
median of the measured times counts. The model loads the expert records in
one layout, so the generation file takes the layout whose best variants are
fastest over the row stages (geometric mean), then per stage the fastest
variant of that layout. The expert block is ranked on the data
set `--expert-data` (default `skip88`, zero columns skipped as in the model).
Variants the model cannot run (8-bit inputs, the fused kernels) are left
out. Results of the trunk search (`vk_rumpfsuche`: dense products per form)
become `dense_by_form` in both files: per form (`<format>/c<columns>`; forms
with 32 lanes per row keep the standard kernel) and row stage the fastest of the variants
the model's product kernels implement (`std`, `mirror`, `tile2`, `tile4`,
`rowvec` as `tile-rowvec`), if it beats the standard by `--min-gain`.
Python 3.9, standard library only.
"""

import argparse
import json
import math
import sys
from collections import defaultdict

STAGES = (1, 2, 4, 8)
NOT_IN_MODEL = ("up-int8dot",)
KIND_OF_FAMILY = {"experts": "expert", "dense": "dense", "gdp": "gdp"}


def median(values):
    v = sorted(values)
    n = len(v)
    if n == 0:
        return None
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def collect(paths, expert_data):
    """(kind, rows, variant) -> dict(time, std_time, exact, order)."""
    acc = defaultdict(lambda: {"t": [], "s": [], "exact": None, "order": None,
                               "generation": None, "layout": "ustd-dstd"})
    devices = []
    for p in paths:
        with open(p) as f:
            d = json.load(f)
        devices.append(d.get("device", {}).get("name"))
        for r in d.get("results", []):
            # Per kind: only the kernel searches (the trunk searches give
            # results per form, taken below).
            if (
                "error" in r
                or not r.get("check", {}).get("ok", False)
                or "lanes_per_row" in r
                or "form" in r
            ):
                continue
            kind = KIND_OF_FAMILY.get(r.get("family"))
            if kind is None:
                continue
            if kind == "expert" and r.get("data") != expert_data:
                continue
            v = r["variant"]
            if v in NOT_IN_MODEL or v.startswith("fused"):
                continue
            e = acc[(kind, r["rows"], v)]
            e["t"].append(r["timing"]["median_s"])
            e["s"].append(r["standard"]["median_s"])
            e["exact"] = bool(r.get("same_bits_as_standard"))
            e["order"] = r.get("order")
            e["generation"] = r.get("generation")
            e["layout"] = r.get("layout", "ustd-dstd")
    out = {}
    for k, e in acc.items():
        out[k] = {
            "time": median(e["t"]),
            "std": median(e["s"]),
            "exact": e["exact"],
            "order": e["order"],
            "generation": e["generation"],
            "layout": e["layout"],
        }
    return out, devices


# Variants of the trunk searches that the model's product kernels implement
# (same work split, decoder and order), by the model's name. Not taken: the
# integer word decoder, padded records, persistent workgroups, shuffles of
# the search and `tile8-bfe` (open finding).
FORM_NAMES = {"std": "std", "mirror": "mirror", "tile2": "tile2", "tile4": "tile4",
              "rowvec": "tile-rowvec", "bfe": "mirror-bfe", "tile4-bfe": "tile4-bfe",
              "rowvec-bfe": "tile-rowvec-bfe", "rowvec-g4-bfe": "rowvec-g4-bfe"}


def collect_forms(paths, min_gain):
    """matrix -> {rows: model variant} from trunk-search results.

    The key is `<format>/c<columns>/m<rows>` (one matrix of the model); a
    variant measured with subgroups of 32 lanes gets the suffix `@w32`."""
    acc = defaultdict(list)
    for p in paths:
        with open(p) as f:
            d = json.load(f)
        for r in d.get("results", []):
            if r.get("family") != "dense" or "lanes_per_row" in r and r["lanes_per_row"] != 64:
                continue
            if "error" in r or not r.get("check", {}).get("ok", True):
                continue
            if not r.get("same_bits_as_standard"):
                continue
            name = FORM_NAMES.get(r.get("variant"))
            if name is None or not r.get("speedup"):
                continue
            shape = r.get("shape", "")
            dims, _, rest = shape.partition("-")
            if not rest.endswith("-l64"):
                continue
            fmt = rest[: -len("-l64")]
            mrows, _, cols = dims.partition("x")
            if r.get("wave", "default") == "wave32":
                if name == "std":
                    continue
                name += "@w32"
            key = f"{fmt}/c{cols}/m{mrows}"
            acc[(key, r["rows"], name)].append(r["speedup"])
    best = defaultdict(dict)
    for (key, rows, name), sp in acc.items():
        m = median(sp)
        cur = best[key].get(rows, ("std", 1.0))
        if m > cur[1]:
            best[key][rows] = (name, m)
    out = {}
    for key, per in best.items():
        stages = {}
        for rows in STAGES:
            name, m = per.get(rows, ("std", 1.0))
            stages[str(rows)] = name if m >= 1.0 + min_gain else "std"
        if any(v != "std" for v in stages.values()):
            out[key] = stages
    return out


def pick(table, kind, rows, accept, min_gain):
    """Fastest accepted variant at a stage, against the standard kernel of
    the same measurements (ABAB pairs): (name, speedup)."""
    best = ("std", 1.0)
    for (k, r, v), e in table.items():
        if k != kind or r != rows or v == "std" or not accept(v, e):
            continue
        if not e["time"] or not e["std"]:
            continue
        speedup = e["std"] / e["time"]
        if speedup > best[1]:
            best = (v, speedup)
    if best[0] != "std" and best[1] < 1.0 + min_gain:
        return ("std", 1.0)
    return best


def slice_of(order, hidden=4096):
    return (order or {}).get("down_slice", hidden)


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("search", nargs="+")
    ap.add_argument("--out-exact", default="kernel-tuning-exact.json")
    ap.add_argument("--out-generation", default="kernel-tuning-generation.json")
    ap.add_argument("--generation", default="G-slice-128")
    ap.add_argument("--expert-data", default="skip88")
    ap.add_argument("--min-gain", type=float, default=0.02)
    a = ap.parse_args(argv)
    if not a.generation.startswith("G-slice-"):
        sys.exit("only expert generations G-slice-<columns> are known")
    gen_slice = int(a.generation[len("G-slice-"):])
    table, devices = collect(a.search, a.expert_data)
    forms = collect_forms(a.search, a.min_gain)
    if not table and not forms:
        sys.exit("no usable results")
    exact = lambda v, e: e["exact"]
    def in_gen(v, e):
        if e["exact"]:
            return False
        if e["generation"] is not None:
            return e["generation"] == a.generation
        return slice_of(e["order"]) == gen_slice and (e["order"] or {}).get("up_lanes", 1) == 1
    # One layout for all stages: the one whose best variants are fastest.
    layouts = sorted({e["layout"] for (k, r, v), e in table.items() if k == "expert" and in_gen(v, e)})
    best_layout, best_score = None, None
    for lay in layouts:
        times = []
        for rows in STAGES:
            ts = [e["time"] for (k, r, v), e in table.items()
                  if k == "expert" and r == rows and in_gen(v, e) and e["layout"] == lay and e["time"]]
            times.append(min(ts) if ts else None)
        if any(t is None for t in times):
            continue
        score = math.exp(sum(math.log(t) for t in times) / len(times))
        if best_score is None or score < best_score:
            best_layout, best_score = lay, score
    in_gen_layout = lambda v, e: in_gen(v, e) and e["layout"] == best_layout
    lines = ["# Kernel tuning from the kernel search", ""]
    lines.append("Device(s): " + ", ".join(sorted({str(d) for d in devices})))
    lines.append("")
    lines.append("| kind | rows | exact choice | speedup | generation choice | speedup |")
    lines.append("|---|---:|---|---:|---|---:|")
    files = {
        "exact": {"moe_kernel_tuning": 1, "name": "search exact", "expert": {}, "dense": {}, "gdp": {},
                  "generation": {"expert": "standard", "dense": "standard", "gdp": "standard"}},
        "gen": {"moe_kernel_tuning": 1, "name": "search " + a.generation, "expert": {}, "dense": {}, "gdp": {},
                "generation": {"expert": a.generation, "dense": "standard", "gdp": "standard"}},
    }
    missing = []
    for kind in ("expert", "dense", "gdp"):
        for rows in STAGES:
            ex = pick(table, kind, rows, exact, a.min_gain)
            files["exact"][kind][str(rows)] = ex[0]
            if kind == "expert":
                g = pick(table, kind, rows, in_gen_layout, -1.0)
                if g[0] == "std":
                    missing.append(rows)
                files["gen"][kind][str(rows)] = g[0]
            else:
                g = ex
                files["gen"][kind][str(rows)] = ex[0]
            lines.append(f"| {kind} | {rows} | {ex[0]} | {ex[1]:.2f} | {g[0]} | {g[1]:.2f} |")
    if forms:
        files["exact"]["dense_by_form"] = forms
        files["gen"]["dense_by_form"] = forms
        lines.append("")
        lines.append("| form | 1 | 2 | 4 | 8 |")
        lines.append("|---|---|---|---|---|")
        for key in sorted(forms):
            lines.append(f"| {key} | " + " | ".join(forms[key][str(r)] for r in STAGES) + " |")
    with open(a.out_exact, "w") as f:
        json.dump(files["exact"], f, indent=2)
        f.write("\n")
    lines.append("")
    lines.append(f"Exact file: `{a.out_exact}`. Layout of the generation file: `{best_layout}`.")
    if missing:
        lines.append(f"No measured variant of {a.generation} at row stages {missing}: no generation file written.")
    else:
        with open(a.out_generation, "w") as f:
            json.dump(files["gen"], f, indent=2)
            f.write("\n")
        lines.append(f"Generation file: `{a.out_generation}`.")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1:])
