#!/usr/bin/env python3
"""Build the static leaderboard page from the result files.

Standard library only, on purpose: the workflow that publishes the page installs nothing.

What it does:

1. Validates every file under leaderboard/results/ with validate.py (schema, consistency,
   plausibility, private data, file location, unique identifiers). If one file has a
   finding, the findings are printed and nothing is written.
   The model cards under leaderboard/models/ are validated too (validate_formats.py).
2. Sorts the results into tables per model and hardware class:
   confirmed, reproduced once, submitted; separately: single devices, results without
   measured accuracy, files of format 0.3 (conditions not fully stated) and 0.2 (task
   language not recorded), disputed results. Withdrawn results are counted, not shown.
3. Writes one page, <out>/index.html: plain HTML and CSS, no JavaScript, no external
   resources, light and dark by the reader's system setting.
   Above the tables stands the comparison of engines from docs/comparison.md, if the
   repository has that file. The page takes the text from there, so the values exist once.
   The comparison is our own measurement and never part of the community tables.

Rankings and every speed column use the English series only. Series in other languages
are shown per row in a collapsed section, never in the order. Next to the long generation
rate each row shows three numbers: the bandwidth bound of the device (measured read
bandwidth from the file's device profile divided by the bytes of weights read per token
from the model card), the best known value of the same model, hardware class and tier, and
the value of this row. The tier and the accuracy of the generating path stand in the same
cell. A row is one result file; the state is the one stored in the file (see
leaderboard/README.md).

A result file is data. Nothing from it is executed, and every value is escaped before it
is written into the page.

Exit status: 0 = page written, 1 = at least one invalid result file, 2 = usage error.
"""

import argparse
import datetime
import html
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import validate  # noqa: E402  (needs the path set up above)
import validate_formats  # noqa: E402

REPOSITORY_URL = "https://github.com/KR3EW/master-of-engines"
# The scenario that orders the tables, and the further speed columns. English series only.
RANK_SCENARIO = ("decode-long", "Generate, long")
SPEED_COLUMNS = (
    ("decode-short", "Generate, short"),
    ("prefill-512", "Read 512"),
    ("prefill-8k", "Read 8k"),
    ("ttft-chat", "First token"),
)
RANKED_LANGUAGE = validate.RANKED_LANGUAGE
# Scenarios for which a bandwidth bound is computed: one conversation, generating.
BOUND_SCENARIOS = ("decode-short", "decode-long")
LANGUAGE_NAMES = {"en": "English", "de": "German", "fr": "French", "es": "Spanish", "it": "Italian"}

# Category -> (heading, explanation). The order is the order on the page.
CATEGORIES = (
    (
        "confirmed",
        "Confirmed",
        "Two other accounts measured the same thing on the same hardware class and landed within the tolerance.",
    ),
    (
        "reproduced-1",
        "Reproduced once",
        "One other account is within the tolerance. One more is needed.",
    ),
    (
        "submitted",
        "Submitted, not independently confirmed",
        "Valid files that nobody else has reproduced yet.",
    ),
    (
        "single-device",
        "Single device",
        "Only one account has submitted for this hardware class. Such results cannot be confirmed and are "
        "never ranked against confirmed ones.",
    ),
    (
        "not-measured",
        "Accuracy not measured",
        "These files say how fast, but not how far the output is from the reference. The speed may have "
        "been bought with any approximation. They can never be confirmed and are not ranked against the "
        "tables above.",
    ),
    (
        "format-0.3",
        "Format 0.3: conditions not fully stated",
        "Files of the older format 0.3 stay valid, but they do not say where the tokens came from, how many "
        "prompt tokens were reused, or under which power limit the session ran. They are shown and not ranked.",
    ),
    (
        "format-0.2",
        "Format 0.2: task language not recorded",
        "Files of the older format 0.2 stay valid, but they do not say in which language the tasks were written. "
        "Rankings compare English series only, so these files are shown and not ranked.",
    ),
    (
        "disputed",
        "Disputed",
        "An open dispute refers to these results. They stay visible until it is settled.",
    ),
)
CATEGORY_NAMES = tuple(name for name, _, _ in CATEGORIES)
# Categories whose rows count for the best known value.
RANKED_CATEGORIES = ("confirmed", "reproduced-1", "submitted", "single-device")


def esc(value):
    """Text for HTML content and for double-quoted attributes."""
    return html.escape(str(value), quote=True)


def number(value, digits):
    """A number with a fixed count of decimals; trailing zeros stay, so columns line up."""
    return "%.*f" % (digits, float(value))


def compact(value):
    """A small positive number with four significant digits, without exponent noise."""
    value = float(value)
    if value == 0:
        return "0"
    text = "%.4g" % value
    if "e" in text:
        text = ("%.8f" % value).rstrip("0").rstrip(".")
    return text


# --------------------------------------------------------------------------------------
# Loading: every file is validated before anything is built
# --------------------------------------------------------------------------------------


def load_results(repo, validator, now, max_bytes, report):
    """Returns the valid documents as [(relative path, document)]; findings go to `report`."""
    root = os.path.join(repo, *validate.RESULTS_DIR.split("/"))
    if not os.path.isdir(root):
        raise validate.UsageError("%s not found in the repository" % validate.RESULTS_DIR)
    documents = []
    seen_ids = set()
    for directory, subdirectories, files in os.walk(root, followlinks=False):
        subdirectories.sort()
        for name in subdirectories:
            if os.path.islink(os.path.join(directory, name)):
                relative = os.path.relpath(os.path.join(directory, name), repo).replace(os.sep, "/")
                report.add(relative, [validate.Finding("file", "/", "symbolic links are not accepted")])
        for name in sorted(files):
            full = os.path.join(directory, name)
            relative = os.path.relpath(full, repo).replace(os.sep, "/")
            if relative == validate.RESULTS_DIR + "/.gitkeep":
                continue
            data, reason = validate.read_result_file(full, max_bytes)
            if reason is not None:
                report.add(relative, [validate.Finding("file", "/", reason)])
                continue
            document, findings = validate.validate_bytes(data, validator, now, relative_path=relative)
            if document is not None:
                if document["result_id"] in seen_ids:
                    findings.append(validate.Finding("id", "/result_id", "identifier is used by another file"))
                seen_ids.add(document["result_id"])
            report.add(relative, findings)
            if document is not None and not findings:
                documents.append((relative, document))
    return documents


# --------------------------------------------------------------------------------------
# Sorting into tables
# --------------------------------------------------------------------------------------


def single_device_classes(documents):
    """Hardware classes for which only one account has submitted (withdrawn files do not count)."""
    accounts = {}
    for _, document in documents:
        if document["submission"]["state"] == "withdrawn":
            continue
        accounts.setdefault(document["hardware"]["class_id"], set()).add(document["submission"]["github"].lower())
    return {class_id for class_id, names in accounts.items() if len(names) == 1}


def category_of(document, single_classes):
    """The table a result belongs to, or None for a withdrawn result (not shown)."""
    state = document["submission"]["state"]
    if state == "withdrawn":
        return None
    if state == "disputed":
        return "disputed"
    if document["schema_version"] in validate.FORMATS_WITHOUT_CONDITIONS:
        return "format-%s" % document["schema_version"]
    if document["accuracy"]["status"] != "measured":
        return "not-measured"
    if document["hardware"]["class_id"] in single_classes:
        return "single-device"
    return state


def language_of(scenario):
    """Language of a series; files of format 0.2 have none and count as unknown."""
    return scenario.get("language")


def scenario_of(document, name, language=RANKED_LANGUAGE):
    """The series of a scenario in one language, or None. Format 0.2 files have no language
    and therefore no series that could be ranked."""
    for scenario in document["scenarios"]:
        if scenario["id"] == name and language_of(scenario) == language:
            return scenario
    return None


def any_language_scenario(document, name):
    """For files without languages (format 0.2): the one series of a scenario."""
    for scenario in document["scenarios"]:
        if scenario["id"] == name:
            return scenario
    return None


def additional_languages(document):
    """Languages other than the ranked one, in order of first appearance."""
    found = []
    for scenario in document["scenarios"]:
        language = language_of(scenario)
        if language is not None and language != RANKED_LANGUAGE and language not in found:
            found.append(language)
    return found


def higher_is_better(unit):
    return unit == "tok/s"


def sort_key(document):
    """Fastest English long generation first; ties in a stable, content-defined order. A rate
    that was mostly copied from the context is no generation rate: it comes last."""
    scenario = scenario_of(document, RANK_SCENARIO[0])
    median = scenario["median"] if scenario else 0.0
    copied = scenario is not None and validate.mostly_copied(scenario)
    return (copied, -float(median), document["engine"]["name"], document["result_id"])


def best_known(documents_with_category):
    """{(model, class, tier, scenario): (median, document)} over the English series of
    the rows that count for a ranking."""
    best = {}
    for category, document in documents_with_category:
        if category not in RANKED_CATEGORIES:
            continue
        for scenario in document["scenarios"]:
            if language_of(scenario) != RANKED_LANGUAGE or validate.mostly_copied(scenario):
                continue
            key = (document["model"]["name"], document["hardware"]["class_id"], document["settings"]["tier"],
                   scenario["id"])
            median = float(scenario["median"])
            current = best.get(key)
            better = current is None or (
                median > current[0] if higher_is_better(scenario["unit"]) else median < current[0]
            )
            if better or (median == current[0] and document["result_id"] < current[1]["result_id"]):
                best[key] = (median, document)
    return best


def bound_basis(document, card):
    """(bytes per token, label of the basis) for the bandwidth bound of a row, or None.

    The model card must describe exactly the files of the row (the same SHA-256 values),
    and the row must carry a measured read bandwidth in its device profile. A recipe of the
    card that states its own bytes per token is used when the row names it.
    """
    if card is None or "device_profile" not in document:
        return None
    card_hashes = {item["sha256"] for item in card["files"] if item["role"] == "weights"}
    file_hashes = {item["sha256"] for item in document["model"]["files"]}
    if None in card_hashes or card_hashes != file_hashes:
        return None
    switches = {item["name"]: item["value"] for item in document["settings"]["approximations"]}
    recipe_name = switches.get("trunk-precision-recipe")
    if recipe_name is None and document["settings"]["tier"] == "exact":
        recipe_name = "exact"
    for recipe in card["recipes"]:
        if recipe["name"] == recipe_name and recipe["bytes_per_token"] is not None:
            return recipe["bytes_per_token"], "recipe %s" % recipe_name
    if "bytes_per_token" in card:
        return card["bytes_per_token"]["value"], "weights as published"
    return None


def bandwidth_bound(document, card):
    """(tokens per second, bytes per token, basis label) or None: read bandwidth / bytes per token."""
    basis = bound_basis(document, card)
    if basis is None:
        return None
    bytes_per_token, label = basis
    gb_s = float(document["device_profile"]["memory_read_gb_s"])
    return gb_s * 1e9 / bytes_per_token, bytes_per_token, label


def arrange(documents):
    """{model: {class_id: {category: [(relative, document)]}}}, the withdrawn count, the
    single-device classes and the best known values."""
    single_classes = single_device_classes(documents)
    tree = {}
    withdrawn = 0
    categorised = [(category_of(document, single_classes), document) for _, document in documents]
    best = best_known(categorised)
    for (relative, document), (category, _) in zip(documents, categorised):
        if category is None:
            withdrawn += 1
            continue
        by_class = tree.setdefault(document["model"]["name"], {})
        by_category = by_class.setdefault(document["hardware"]["class_id"], {})
        by_category.setdefault(category, []).append((relative, document))
    for by_class in tree.values():
        for by_category in by_class.values():
            for rows in by_category.values():
                rows.sort(key=lambda item: sort_key(item[1]))
    return tree, withdrawn, single_classes, best


# --------------------------------------------------------------------------------------
# HTML
# --------------------------------------------------------------------------------------

STYLE = """
:root { color-scheme: light dark; --bg: #ffffff; --fg: #1b1f24; --muted: #5b6470; --line: #d5dae0;
  --head: #f3f5f7; --accent: #0b5cad; --warn: #8a4b00; --ok: #1a6b2d; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #14171a; --fg: #e6e9ec; --muted: #9aa4af; --line: #343b43; --head: #1d2227;
    --accent: #7db7f0; --warn: #f0b060; --ok: #7fd08f; }
}
* { box-sizing: border-box; }
body { margin: 0 auto; padding: 1.5rem 1rem 4rem; max-width: 76rem; background: var(--bg); color: var(--fg);
  font: 16px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
h1 { font-size: 1.7rem; margin: 0 0 0.3rem; }
h2 { font-size: 1.35rem; margin: 2.5rem 0 0.3rem; padding-top: 0.8rem; border-top: 2px solid var(--line); }
h3 { font-size: 1.1rem; margin: 1.8rem 0 0.2rem; }
h4 { font-size: 1rem; margin: 1.3rem 0 0.1rem; }
p { margin: 0.4rem 0; max-width: 62rem; }
a { color: var(--accent); }
code { font: 0.9em ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
.muted, .note { color: var(--muted); }
.note { font-size: 0.9rem; }
.notice { border: 1px solid var(--line); border-left: 4px solid var(--warn); padding: 0.6rem 0.9rem; margin: 1rem 0;
  background: var(--head); }
.scroll { overflow-x: auto; margin: 0.5rem 0 0; }
table { border-collapse: collapse; font-size: 0.88rem; min-width: 100%; }
th, td { border: 1px solid var(--line); padding: 0.35rem 0.55rem; text-align: left; vertical-align: top; }
th { background: var(--head); font-weight: 600; white-space: nowrap; }
td.num { text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }
td.nw { white-space: nowrap; }
td small, th small { display: block; color: var(--muted); font-weight: 400; }
td small .tag { color: inherit; }
.comparison td strong { color: var(--ok); }
.comparison th.own, .comparison td.own { background: var(--head); }
.comparison li { max-width: 62rem; margin: 0.25rem 0; }
details summary { cursor: pointer; white-space: nowrap; }
details ul { margin-top: 0.3rem; }
ul.switches { margin: 0; padding: 0; list-style: none; }
ul.switches li { white-space: nowrap; }
.tag { display: inline-block; border: 1px solid var(--line); border-radius: 0.3rem; padding: 0 0.35rem;
  font-size: 0.8rem; white-space: nowrap; }
.tag.exact { color: var(--ok); border-color: var(--ok); }
.tag.warn { color: var(--warn); border-color: var(--warn); }
dl { margin: 0.5rem 0; max-width: 62rem; }
dt { font-weight: 600; margin-top: 0.6rem; }
dd { margin: 0 0 0 1.2rem; }
footer { margin-top: 3rem; padding-top: 0.8rem; border-top: 1px solid var(--line); color: var(--muted);
  font-size: 0.9rem; }
"""


def series_of(document, name):
    """The series shown in the speed columns: English, or the only one of a 0.2 file."""
    if document["schema_version"] == "0.2":
        return any_language_scenario(document, name)
    return scenario_of(document, name)


def digits_for(unit):
    return 0 if unit == "ms" else 1


def runs_text(scenario, digits):
    """Range, number of counted runs and spread of a value."""
    return "%s to %s, %d runs, spread %s %%" % (
        esc(number(scenario["min"], digits)),
        esc(number(scenario["max"], digits)),
        len(scenario["runs"]),
        esc(number(scenario["cv_pct"], 1)),
    )


def share(part, whole):
    return "%s %%" % number(100.0 * part / whole if whole else 0.0, 1)


def reading_text(reading):
    if reading == validate.NOT_REPORTED:
        return ["reused tokens not reported"]
    return [
        "%s reused" % share(reading["reused"], reading["prompt"]),
        "effective %s tok/s" % number(reading["effective_tok_s"], 1),
    ]


def origin_cell(document):
    """Where the tokens of the long generation came from, and the rates of its two phases."""
    scenario = series_of(document, RANK_SCENARIO[0])
    if scenario is None or "origin" not in scenario:
        return '<td class="muted">not reported</td>'
    origin, writing = scenario["origin"], scenario["writing"]
    if origin == validate.NOT_REPORTED:
        lines = ["origin not reported"]
    else:
        lines = [
            "%s without a draft" % share(origin["normal"], origin["generated"]),
            "%s draft head" % share(origin["mtp"], origin["generated"]),
            "%s lookup" % share(origin["lookup"], origin["generated"]),
        ]
    if writing == validate.NOT_REPORTED:
        lines.append("<small>reasoning and answer not reported</small>")
    else:
        for phase in ("reasoning", "answer"):
            rate = writing[phase].get("tok_s")
            lines.append("<small>%s %s</small>" % (
                phase, "%s tok/s" % esc(number(rate, 1)) if rate is not None else "no rate"))
    return '<td class="nw">%s</td>' % "<br>".join(lines)


def users_cell(document):
    """Several users: the sums, the median and the slowest user, and how long all wrote together."""
    lines = []
    for total, users in validate.USERS_BY_SCENARIO.items():
        scenario = scenario_of(document, total)
        if scenario is None:
            continue
        prefix = total[: -len("total")]
        parts = ["sum %s" % number(scenario["median"], 1)]
        for suffix, label in (("writing", "writing only"), ("stream", "median user"), ("slowest", "slowest")):
            other = scenario_of(document, prefix + suffix)
            if other is not None:
                parts.append("%s %s" % (label, number(other["median"], 1)))
        if "users" in scenario:
            window = validate.statistics.median(scenario["users"]["all_writing_s"])
            parts.append("all writing %s s" % number(window, 1))
        text = "<li>%d users: %s tok/s" % (users, esc(", ".join(parts[:4])))
        text += "".join("<small>%s</small>" % esc(part) for part in parts[4:])
        if "not-simultaneous" in scenario.get("marks", []):
            text += '<small><span class="tag warn">not at the same time</span></small>'
        lines.append(text + "</li>")
    if not lines:
        return '<td class="muted">not run</td>'
    return '<td><ul class="switches">%s</ul></td>' % "".join(lines)


def marks_text(scenario):
    small = []
    if "token-not-visible" in scenario.get("marks", []):
        small.append('<small><span class="tag">token not visible</span></small>')
    if "short-window" in scenario.get("marks", []):
        small.append('<small><span class="tag warn">under one second</span></small>')
    if validate.mostly_copied(scenario):
        small.append('<small><span class="tag warn">mostly copied</span></small>')
    if "reading" in scenario:
        small.extend("<small>%s</small>" % text for text in reading_text(scenario["reading"]))
    if "sampling_preset" in scenario:
        small.append("<small>sampling %s</small>" % esc(scenario["sampling_preset"]))
    return "".join(small)


def speed_cell(document, name, best=None):
    scenario = series_of(document, name)
    if scenario is None:
        return '<td class="num muted">not run</td>'
    digits = digits_for(scenario["unit"])
    parts = [
        '<td class="num">%s %s' % (esc(number(scenario["median"], digits)), esc(scenario["unit"])),
        "<small>%s</small>" % runs_text(scenario, digits),
    ]
    if scenario["cv_pct"] > validate.NOISY_CV_PCT:
        parts.append('<small><span class="tag warn">noisy</span></small>')
    parts.append(marks_text(scenario))
    if best is not None:
        parts.append("<small>best known %s</small>" % esc(number(best[0], digits)))
    return "".join(parts) + "</td>"


def best_for(best, document, name):
    key = (document["model"]["name"], document["hardware"]["class_id"], document["settings"]["tier"], name)
    return best.get(key)


def bound_cell(document, card, name):
    bound = bandwidth_bound(document, card) if name in BOUND_SCENARIOS else None
    if bound is None:
        return '<td class="num muted">no device profile or model card</td>'
    tokens, bytes_per_token, label = bound
    return '<td class="num">%s tok/s<small>%s GB/s read</small><small>%s GB per token, %s</small></td>' % (
        esc(number(tokens, 1)),
        esc(number(document["device_profile"]["memory_read_gb_s"], 1)),
        esc(number(bytes_per_token / 1e9, 2)),
        esc(label),
    )


def best_cell(best, document, name):
    found = best_for(best, document, name)
    if found is None:
        return '<td class="num muted">none yet</td>'
    median, holder = found
    scenario = scenario_of(holder, name)
    digits = digits_for(scenario["unit"])
    this = "this row" if holder["result_id"] == document["result_id"] else "%s %s" % (
        holder["engine"]["name"], holder["engine"]["version"])
    return '<td class="num">%s %s<small>%s</small><small>%s</small></td>' % (
        esc(number(median, digits)),
        esc(scenario["unit"]),
        esc(this),
        esc(holder["submission"]["state"]),
    )


def entry_cell(document, name):
    """The value of this row with tier and accuracy of the generating path in the same cell."""
    scenario = series_of(document, name)
    tier = document["settings"]["tier"]
    tag = '<span class="tag %s">%s</span>' % ("exact" if tier == "exact" else "fast", esc(tier))
    accuracy = document["accuracy"]
    if accuracy["status"] == "measured":
        quality = "KLD %s generating" % esc(compact(accuracy["decode"]["kld_mean"]))
    else:
        quality = "accuracy not measured"
    if scenario is None:
        return '<td class="num muted">not run<small>%s</small><small>%s</small></td>' % (tag, quality)
    digits = digits_for(scenario["unit"])
    parts = [
        '<td class="num"><strong>%s %s</strong>' % (esc(number(scenario["median"], digits)), esc(scenario["unit"])),
        "<small>%s</small>" % runs_text(scenario, digits),
        "<small>%s %s</small>" % (tag, quality),
    ]
    if scenario["cv_pct"] > validate.NOISY_CV_PCT:
        parts.append('<small><span class="tag warn">noisy</span></small>')
    parts.append(marks_text(scenario))
    return "".join(parts) + "</td>"


def draft_text(draft):
    pieces = []
    if "tokens_per_pass" in draft:
        pieces.append("%s tokens per pass" % esc(number(draft["tokens_per_pass"], 2)))
    if "acceptance_pct" in draft:
        pieces.append("%s %% accepted" % esc(number(draft["acceptance_pct"], 1)))
    if "pass_ms" in draft:
        pieces.append("%s ms per pass" % esc(number(draft["pass_ms"], 1)))
    return pieces


def draft_cell(document):
    scenario = series_of(document, RANK_SCENARIO[0])
    if scenario is None or "draft" not in scenario:
        return '<td class="muted">not reported</td>'
    return '<td class="nw">%s</td>' % "<br>".join(draft_text(scenario["draft"]))


def additional_cell(document):
    """Series in other languages: collapsed, with the difference to the English series."""
    languages = additional_languages(document)
    if not languages:
        return '<td class="muted">none</td>'
    out = ["<td>"]
    for language in languages:
        series = [item for item in document["scenarios"] if language_of(item) == language]
        out.append("<details><summary>%s, %d scenario%s</summary><ul class=\"switches\">" % (
            esc(LANGUAGE_NAMES.get(language, language)), len(series), "" if len(series) == 1 else "s"))
        for item in series:
            digits = digits_for(item["unit"])
            line = "<code>%s</code> %s %s" % (esc(item["id"]), esc(number(item["median"], digits)), esc(item["unit"]))
            english = scenario_of(document, item["id"])
            if english is not None and float(english["median"]) > 0:
                change = (float(item["median"]) / float(english["median"]) - 1.0) * 100.0
                line += " (%s%s %% vs. English)" % ("+" if change >= 0 else "", esc(number(change, 1)))
            if "draft" in item:
                line += "<small>%s</small>" % esc(", ".join(draft_text(item["draft"])))
            out.append("<li>%s</li>" % line)
        out.append("</ul></details>")
    out.append("</td>")
    return "".join(out)


def accuracy_cell(document, path):
    accuracy = document["accuracy"]
    if accuracy["status"] != "measured":
        return '<td class="muted">not measured</td>'
    values = accuracy[path]
    lines = [
        "KLD %s" % esc(compact(values["kld_mean"])),
        "top-1 %s %%" % esc(number(values["top1_agreement_pct"], 2)),
    ]
    small = []
    if "kld_p99" in values:
        small.append("KLD p99 %s" % esc(compact(values["kld_p99"])))
    if "ppl_ratio" in values:
        small.append("PPL ratio %s" % esc(compact(values["ppl_ratio"])))
    small.append("%d positions" % values["positions"])
    return '<td class="num">%s<small>%s</small></td>' % ("<br>".join(lines), "<br>".join(small))


def switches_cell(document):
    switches = document["settings"]["approximations"]
    if not switches:
        return '<td class="muted">none</td>'
    items = "".join(
        "<li><code>%s</code>: %s%s</li>" % (
            esc(item["name"]), esc(item["value"]), " <small>%s</small>" % esc(item["kind"]) if "kind" in item else "")
        for item in switches
    )
    if document["settings"].get("computes_full_model") is False:
        items += '<li><span class="tag warn">parts of the model left out</span></li>'
    return '<td><ul class="switches">%s</ul></td>' % items


def engine_cell(document):
    engine = document["engine"]
    if engine["name"] == "moe":
        build = "official build" if engine["build"]["official"] else "own build"
    else:
        build = "other engine"
        if "adapter" in engine:
            build += ", adapter %s" % engine["adapter"]
    path = ""
    if "compute_path" in engine:
        path = "<small>compute path %s</small>" % esc(engine["compute_path"])
    return '<td class="nw"><strong>%s</strong> %s<small>%s</small><small>commit %s</small>%s</td>' % (
        esc(engine["name"]),
        esc(engine["version"]),
        esc(build),
        esc(engine["commit"][:10]),
        path,
    )


def settings_cell(document):
    settings = document["settings"]
    lines = [
        "backend %s" % esc(settings["backend"]),
        "%d threads" % settings["threads"],
        "tuned" if settings["tuned"] else "default settings",
    ]
    if "context_lookup" in settings:
        limit = document["conditions"]["power_limit_w"]
        lines.append("power limit %s" % ("unknown" if limit == "unknown" else "%d W" % limit))
        lines.append("context lookup %s" % esc(settings["context_lookup"].replace("-", " ")))
        lines.append("rounding %s" % esc(settings["rounding_class"]))
    profile = document.get("device_profile")
    if profile is not None:
        lines.append("<small>read %s GB/s measured</small>" % esc(number(profile["memory_read_gb_s"], 1)))
        if "power_limit_w" in profile and "context_lookup" not in settings:
            lines.append("<small>power limit %s W</small>" % esc(number(profile["power_limit_w"], 0)))
        if "driver" in profile:
            lines.append("<small>%s %s</small>" % (esc(profile["driver"]["name"]), esc(profile["driver"]["version"])))
    return '<td class="nw">%s</td>' % "<br>".join(lines)


def conditions_cell(document):
    conditions = document["conditions"]
    throttled = conditions["throttled"]
    if throttled is True:
        throttle = '<span class="tag warn">throttled</span>'
    elif throttled is False:
        throttle = "not throttled"
    else:
        throttle = '<span class="tag warn">throttling unknown</span>'
    quiet = "quiet system" if conditions["quiet"] else '<span class="tag warn">busy system</span>'
    kind = document["determinism"]["kind"]
    return '<td class="nw">%s<br>%s<small>output hash over %s</small></td>' % (
        quiet,
        throttle,
        "token ids" if kind == "token-ids" else "text",
    )


def source_cell(relative, document):
    link = "%s/blob/main/%s" % (REPOSITORY_URL, relative)
    return '<td>%s<small>%s</small><small><a href="%s">%s</a></small></td>' % (
        esc(document["submission"]["github"]),
        esc(document["created_utc"][:10]),
        esc(link),
        esc(document["result_id"]),
    )


def state_cell(document, single_classes):
    state = document["submission"]["state"]
    extra = ""
    if document["hardware"]["class_id"] in single_classes:
        extra = "<small>single device</small>"
    return "<td>%s%s</td>" % (esc(state), extra)


def table(category, rows, single_classes, best, cards):
    rank_name, rank_label = RANK_SCENARIO
    head = [
        "Engine",
        "%s: device bound" % rank_label,
        "%s: best known" % rank_label,
        "%s: this row (tier, accuracy)" % rank_label,
    ]
    head.extend(label for _, label in SPEED_COLUMNS)
    head.extend(["Origin of the tokens", "Several users", "Drafting", "Other languages", "Approximation switches", "Accuracy, reading",
                 "Accuracy, generating", "Settings", "Conditions", "State", "Submitted by"])
    out = ['<div class="scroll"><table data-category="%s">' % esc(category), "<thead><tr>"]
    out.extend("<th>%s</th>" % esc(label) for label in head)
    out.append("</tr></thead><tbody>")
    for relative, document in rows:
        card = cards.get(document["model"]["name"])
        out.append('<tr id="r-%s">' % esc(document["result_id"]))
        out.append(engine_cell(document))
        out.append(bound_cell(document, card, rank_name))
        out.append(best_cell(best, document, rank_name))
        out.append(entry_cell(document, rank_name))
        out.extend(speed_cell(document, name, best_for(best, document, name)) for name, _ in SPEED_COLUMNS)
        out.append(origin_cell(document))
        out.append(users_cell(document))
        out.append(draft_cell(document))
        out.append(additional_cell(document))
        out.append(switches_cell(document))
        out.append(accuracy_cell(document, "prefill"))
        out.append(accuracy_cell(document, "decode"))
        out.append(settings_cell(document))
        out.append(conditions_cell(document))
        out.append(state_cell(document, single_classes))
        out.append(source_cell(relative, document))
        out.append("</tr>")
    out.append("</tbody></table></div>")
    return "\n".join(out)


LEGEND = """
<h2 id="reading">How to read the tables</h2>
<dl>
<dt>One row is one result file</dt>
<dd>Each file is one benchmark session of one engine with one model on one machine. Speed values are the median of
all counted runs of the session, with the smallest and the largest run below. Nothing here is a best run.</dd>
<dt>English series only</dt>
<dd>Every scenario is measured with English task texts, and only these series are ranked and compared with other
engines, because that is how other engines are measured and published. Many files also carry series with the same
tasks in other languages, for example German. They are shown per row under <em>Other languages</em>, with the
difference to the English series, and never change the order. Engines that draft tokens run faster on text that is
easy to predict, so the language and the texts matter: all engines get the same texts.</dd>
<dt>Device bound, best known, this row</dt>
<dd>Next to the long generation rate stand three numbers. <em>Device bound</em>: the read bandwidth measured on the
machine (from the device profile in the file) divided by the bytes of weights the model reads per generated token
(from its model card, for the files as published or for the named recipe). It is the rate of one conversation with
one token per pass if nothing but reading the weights took time; an engine that stores the weights more compactly,
or that commits several tokens per pass, can go beyond it, which is why the basis is shown. <em>Best known</em>: the
highest English value of the same model, hardware class and tier among the rows that count for a ranking.
<em>This row</em>: the value of the file, with its tier and the accuracy of its generating path in the same cell.</dd>
<dt>Origin of the tokens</dt>
<dd>Tokens the model generated without a draft, tokens accepted from its draft head, and tokens accepted because they
could be copied from the context (lookup), for the long generation. Copied tokens cost almost nothing. If more than
half of the tokens were copied, the value is marked <em>mostly copied</em>, comes last and never counts as best known.
Below: the rates while the model reasoned and while it answered. <em>Not reported</em> means that the engine does not
say; it does not mean zero.</dd>
<dt>Reading</dt>
<dd>The reading rate counts only prompt tokens that were really read. Reused tokens are shown as a share, and the
effective rate counts them too: it says how soon a prompt was ready, not how fast it was read.</dd>
<dt>Several users</dt>
<dd>The sum over all users including the reading of their prompts, the sum while anybody wrote, the median user, the
slowest user, and how long all of them wrote at the same time. No value is a peak.</dd>
<dt>Drafting</dt>
<dd>For engines that draft tokens and verify them in one pass, if the engine reports it: tokens committed per pass,
the share of accepted draft tokens and the time per pass. These numbers explain the speed; they are not ranked.</dd>
<dt>State</dt>
<dd><code>submitted</code>: a valid file that nobody else has reproduced. <code>reproduced-1</code>: one other
account is within the tolerance. <code>confirmed</code>: two other accounts are. No table proves that a run took
place; what makes a number trustworthy is that other people reproduce it.</dd>
<dt>Tier</dt>
<dd><code>exact</code> computes what the reference implementation of the model vendor computes; no approximation
switch is set. <code>fast</code> is anything else. Rows of different tiers are not a ranking against each other.</dd>
<dt>Approximation switches</dt>
<dd>Every switch that was set in the session and can change the output compared with the tier <code>exact</code>:
weight precision, drafts verified with fewer experts, a different precision for reading than for generating, an
approximate output head. The list is empty only for the tier <code>exact</code>.</dd>
<dt>Accuracy, reading and generating</dt>
<dd>Deviation from the published reference: mean Kullback-Leibler divergence (KLD, lower is closer) and how often
the most likely token is the same (top-1). It is measured on both paths, because some engines compute differently
when they generate than when they read a prompt. The generating path is measured the way the speed was measured,
with drafting and every switch of the session.</dd>
<dt>Accuracy not measured</dt>
<dd>A file may say that accuracy was not measured, for example when an engine is measured through its HTTP
interface only. Such results are in a table of their own and can never be confirmed.</dd>
<dt>Conditions</dt>
<dd><em>Throttling unknown</em> means the benchmark tool could not measure whether the machine throttled; it is not
a claim that it did not. <em>Noisy</em> marks a value whose runs spread by more than 5 %. <em>Token not
visible</em> marks a scenario in which the single generated token never appeared as text; it was timed at the end of
the answer.</dd>
</dl>
"""


# --------------------------------------------------------------------------------------
# The comparison of engines
# --------------------------------------------------------------------------------------

COMPARISON_FILE = os.path.join("docs", "comparison.md")
COMPARISON_URL = REPOSITORY_URL + "/blob/main/docs/comparison.md"
# The steps to repeat the measurement hold shell commands; the page links to them instead.
COMPARISON_END = "## Repeat it"
OWN_ENGINE = "MoE "
INLINE = re.compile(r"`([^`]+)`|\*\*(.+?)\*\*|\[([^\]]+)\]\(([^)\s]+)\)|\\([*_`|])")


def comparison_link(target):
    """The address of a link in docs/comparison.md, or None if the page must not carry it."""
    if target.startswith("https://"):
        return target
    if ":" in target or target.startswith(("/", "#")):
        return None
    path = os.path.normpath(os.path.join("docs", target)).replace(os.sep, "/")
    return None if path.startswith("..") else "%s/blob/main/%s" % (REPOSITORY_URL, path)


def inline(text):
    """Code, bold, links and escaped characters of one Markdown text; everything else is escaped."""
    out, position = [], 0
    for match in INLINE.finditer(text):
        out.append(esc(text[position : match.start()]))
        code, bold, label, target, literal = match.groups()
        if code is not None:
            out.append("<code>%s</code>" % esc(code))
        elif bold is not None:
            out.append("<strong>%s</strong>" % inline(bold))
        elif label is not None:
            address = comparison_link(target)
            out.append(inline(label) if address is None else '<a href="%s">%s</a>' % (esc(address), inline(label)))
        else:
            out.append(esc(literal))
        position = match.end()
    out.append(esc(text[position:]))
    return "".join(out)


def comparison_table(lines):
    rows = [[cell.strip() for cell in re.split(r"(?<!\\)\|", line.strip().strip("|"))] for line in lines]
    if len(rows) < 3 or any(len(row) != len(rows[0]) for row in rows):
        raise validate.UsageError("%s: a table has rows of different length" % COMPARISON_FILE)
    head, body = rows[0], rows[2:]
    own = [cell.startswith(OWN_ENGINE) for cell in head]
    out = ['<div class="scroll"><table>', "<thead><tr>"]
    out += ['<th scope="col"%s>%s</th>' % (' class="own"' if mine else "", inline(cell)) for cell, mine in zip(head, own)]
    out.append("</tr></thead><tbody>")
    for row in body:
        out.append('<tr><th scope="row">%s</th>' % inline(row[0]))
        out += ['<td class="num%s">%s</td>' % (" own" if mine else "", inline(cell)) for cell, mine in zip(row[1:], own[1:])]
        out.append("</tr>")
    out.append("</tbody></table></div>")
    return out


def comparison_section(text):
    """docs/comparison.md as one section: headings, paragraphs, lists and tables."""
    text = text.split("\n" + COMPARISON_END + "\n")[0]
    out = ['<section class="comparison" id="comparison">']
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = block.split("\n")
        if lines[0].startswith("#"):
            level = len(lines[0]) - len(lines[0].lstrip("#"))
            out.append("<h%d>%s</h%d>" % (level + 1, inline(lines[0].lstrip("# ")), level + 1))
        elif lines[0].startswith("|"):
            out += comparison_table(lines)
        elif lines[0].startswith("- "):
            entries = []
            for line in lines:
                if line.startswith("- "):
                    entries.append(line[2:])
                else:
                    entries[-1] += " " + line.strip()
            out.append("<ul>%s</ul>" % "".join("<li>%s</li>" % inline(entry) for entry in entries))
        else:
            out.append("<p>%s</p>" % inline(" ".join(line.strip() for line in lines)))
    out.append('<p><a href="%s">Steps to repeat this measurement</a></p>' % esc(COMPARISON_URL))
    out.append("</section>")
    return out


def load_comparison(repo):
    """The text of docs/comparison.md, or None if the repository has no such file."""
    path = os.path.join(repo, COMPARISON_FILE)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.read()
    except (OSError, UnicodeDecodeError) as error:
        raise validate.UsageError("%s can not be read: %s" % (COMPARISON_FILE, type(error).__name__))


def render(documents, cards=None, comparison=None):
    cards = cards or {}
    tree, withdrawn, single_classes, best = arrange(documents)
    shown = sum(len(rows) for by_class in tree.values() for by_cat in by_class.values() for rows in by_cat.values())
    out = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>%s</title>" % ("MoE leaderboard" if comparison is None else "MoE - Master of Engines"),
        "<style>%s</style>" % STYLE,
        "</head>",
        "<body>",
    ]
    if comparison is None:
        out += ["<header>", "<h1>MoE leaderboard</h1>"]
    else:
        out += [
            "<header>",
            "<h1>MoE - Master of Engines</h1>",
            '<p>An inference engine for Mixture-of-Experts models. <a href="%s">Source code</a>, '
            '<a href="%s/releases/latest">latest release</a>.</p>' % (esc(REPOSITORY_URL), esc(REPOSITORY_URL)),
            '<p>Guides: <a href="%s/blob/main/docs/install.md">installation</a>, '
            '<a href="%s/blob/main/docs/user-guide.md">user guide</a>, '
            '<a href="%s/blob/main/docs/help-us-test.md">help us test</a>, '
            '<a href="%s/blob/main/ROADMAP.md">roadmap</a>.</p>' % ((esc(REPOSITORY_URL),) * 4),
            '<nav><p>On this page: <a href="#comparison">seven engines compared</a>, '
            '<a href="#leaderboard">community leaderboard</a></p></nav>',
            "</header>",
        ]
        out += comparison_section(comparison)
        out += ["<header>", '<h2 id="leaderboard">Community leaderboard</h2>']
    out += [
        "<p>Benchmark results for inference engines running Mixture-of-Experts models, measured by the community "
        'under one set of rules. Data and rules are in the <a href="%s">repository</a>.</p>' % esc(REPOSITORY_URL),
        '<p class="note">Rules: <a href="%s/blob/main/docs/methodology.md">how it is measured</a>, '
        '<a href="%s/blob/main/leaderboard/README.md">how results are submitted and confirmed</a>, '
        '<a href="%s/blob/main/docs/bench-privacy.md">what a result file contains</a>.</p>'
        % (esc(REPOSITORY_URL), esc(REPOSITORY_URL), esc(REPOSITORY_URL)),
        "</header>",
    ]
    if shown == 0:
        out.append(
            '<p class="notice" id="empty"><strong>No results yet.</strong> The file format, the validator and the '
            "rules are published first, so that they can be reviewed before any number appears.</p>"
        )
    else:
        out.append(
            '<p class="notice">Every tolerance and threshold behind these tables is a starting value that has not '
            "been calibrated with real runs yet. Treat unconfirmed rows as claims, not as facts.</p>"
        )
        out.append("<nav><p>Models: ")
        out.append(
            ", ".join('<a href="#m-%s">%s</a>' % (esc(model), esc(model)) for model in sorted(tree))
        )
        out.append("</p></nav>")
    for model in sorted(tree):
        out.append('<section id="m-%s">' % esc(model))
        out.append("<h2>%s</h2>" % esc(model))
        for class_id in sorted(tree[model]):
            by_category = tree[model][class_id]
            out.append('<section id="m-%s-c-%s">' % (esc(model), esc(class_id)))
            out.append("<h3>%s</h3>" % esc(class_id))
            if class_id in single_classes:
                out.append('<p class="note">Only one account has submitted for this hardware class.</p>')
            for category, heading, explanation in CATEGORIES:
                rows = by_category.get(category)
                if not rows:
                    continue
                out.append("<h4>%s</h4>" % esc(heading))
                out.append('<p class="note">%s</p>' % esc(explanation))
                out.append(table(category, rows, single_classes, best, cards))
            out.append("</section>")
        out.append("</section>")
    out.append(LEGEND.strip())
    counts = "%d result file%s shown" % (shown, "" if shown == 1 else "s")
    if withdrawn:
        counts += ", %d withdrawn (kept in the repository, not shown)" % withdrawn
    out.append(
        "<footer><p>%s. Result files are dedicated to the public domain (CC0 1.0). This page uses no scripts, "
        "no cookies and no external resources.</p></footer>" % esc(counts)
    )
    out.append("</body>")
    out.append("</html>")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------


def parse_arguments(argv):
    parser = argparse.ArgumentParser(description="Build the static leaderboard page from the result files.")
    parser.add_argument("--out", required=True, metavar="DIR", help="directory for index.html (created if missing)")
    parser.add_argument(
        "--repo",
        default=os.path.normpath(os.path.join(HERE, "..", "..")),
        help="repository that holds the result files (default: the one this script is in)",
    )
    parser.add_argument(
        "--schema-dir",
        default=os.path.join(HERE, "..", "schema"),
        help="directory with the schema files (default: next to this script)",
    )
    parser.add_argument("--max-bytes", type=int, default=validate.MAX_BYTES_DEFAULT, help="size limit per file")
    parser.add_argument("--now", metavar="UTC", help="pretend it is this time, e.g. 2027-01-15T12:00:00Z (for tests)")
    options = parser.parse_args(argv)
    if options.max_bytes < 1 or options.max_bytes > 16 * 1024 * 1024:
        parser.error("--max-bytes is out of range")
    return options


def main(argv=None):
    options = parse_arguments(sys.argv[1:] if argv is None else argv)
    try:
        if options.now is not None:
            now = validate.parse_utc(options.now)
            if now is None:
                raise validate.UsageError("--now must look like 2027-01-15T12:00:00Z")
        else:
            now = datetime.datetime.now(datetime.timezone.utc)
        validator = validate.load_validators(options.schema_dir)
        format_validators = validate_formats.load_format_validators(options.schema_dir)
        report = validate.Report(sys.stdout)
        documents = load_results(options.repo, validator, now, options.max_bytes, report)
        cards = validate_formats.load_model_cards(options.repo, format_validators, now, report)
        if report.finish() != 0:
            sys.stderr.write("error: invalid result files or model cards; the page was not built\n")
            return 1
        page = render(documents, cards, load_comparison(options.repo))
        try:
            os.makedirs(options.out, exist_ok=True)
            target = os.path.join(options.out, "index.html")
            with open(target, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(page)
        except OSError as error:
            raise validate.UsageError("the page can not be written: %s" % type(error).__name__)
        sys.stdout.write(
            "wrote index.html (%d bytes, %d result files, %d model cards)\n"
            % (len(page.encode("utf-8")), len(documents), len(cards))
        )
        return 0
    except validate.UsageError as error:
        sys.stderr.write("error: %s\n" % validate.safe_text(error, 300))
        return 2


if __name__ == "__main__":
    sys.exit(main())
