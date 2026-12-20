#!/usr/bin/env python3
"""Build the static leaderboard page from the result files.

Standard library only, on purpose: the workflow that publishes the page installs nothing.

What it does:

1. Validates every file under leaderboard/results/ with validate.py (schema, consistency,
   plausibility, private data, file location, unique identifiers). If one file has a
   finding, the findings are printed and nothing is written.
2. Sorts the results into tables per model and hardware class:
   confirmed, reproduced once, submitted; separately: single devices, results without
   measured accuracy, disputed results. Withdrawn results are counted, not shown.
3. Writes one page, <out>/index.html: plain HTML and CSS, no JavaScript, no external
   resources, light and dark by the reader's system setting.

Every row shows the tier, the approximation switches and the accuracy on both paths. A
row is one result file; the state is the one stored in the file (see leaderboard/README.md).

A result file is data. Nothing from it is executed, and every value is escaped before it
is written into the page.

Exit status: 0 = page written, 1 = at least one invalid result file, 2 = usage error.
"""

import argparse
import datetime
import html
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import validate  # noqa: E402  (needs the path set up above)

REPOSITORY_URL = "https://github.com/KR3EW/master-of-engines"
SPEED_COLUMNS = (
    ("decode-short", "Generate, short"),
    ("decode-long", "Generate, long"),
    ("prefill-512", "Read 512"),
    ("prefill-8k", "Read 8k"),
    ("ttft-chat", "First token"),
)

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
        "disputed",
        "Disputed",
        "An open dispute refers to these results. They stay visible until it is settled.",
    ),
)
CATEGORY_NAMES = tuple(name for name, _, _ in CATEGORIES)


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
    if document["accuracy"]["status"] != "measured":
        return "not-measured"
    if document["hardware"]["class_id"] in single_classes:
        return "single-device"
    return state


def scenario_of(document, name):
    for scenario in document["scenarios"]:
        if scenario["id"] == name:
            return scenario
    return None


def sort_key(document):
    """Fastest long generation first; ties in a stable, content-defined order."""
    scenario = scenario_of(document, "decode-long")
    median = scenario["median"] if scenario else 0.0
    return (-float(median), document["engine"]["name"], document["result_id"])


def arrange(documents):
    """{model: {class_id: {category: [(relative, document)]}}} plus the withdrawn count."""
    single_classes = single_device_classes(documents)
    tree = {}
    withdrawn = 0
    for relative, document in documents:
        category = category_of(document, single_classes)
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
    return tree, withdrawn, single_classes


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


def speed_cell(document, name):
    scenario = scenario_of(document, name)
    if scenario is None:
        return '<td class="num muted">not run</td>'
    digits = 0 if scenario["unit"] == "ms" else 1
    parts = [
        '<td class="num">%s %s' % (esc(number(scenario["median"], digits)), esc(scenario["unit"])),
        "<small>%s to %s, %d runs</small>"
        % (esc(number(scenario["min"], digits)), esc(number(scenario["max"], digits)), len(scenario["runs"])),
    ]
    if scenario["cv_pct"] > validate.NOISY_CV_PCT:
        parts.append('<small><span class="tag warn">noisy</span></small>')
    return "".join(parts) + "</td>"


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
        "<li><code>%s</code>: %s</li>" % (esc(item["name"]), esc(item["value"])) for item in switches
    )
    return '<td><ul class="switches">%s</ul></td>' % items


def engine_cell(document):
    engine = document["engine"]
    if engine["name"] == "moe":
        build = "official build" if engine["build"]["official"] else "own build"
    else:
        build = "other engine"
        if "adapter" in engine:
            build += ", adapter %s" % engine["adapter"]
    return '<td class="nw"><strong>%s</strong> %s<small>%s</small><small>commit %s</small></td>' % (
        esc(engine["name"]),
        esc(engine["version"]),
        esc(build),
        esc(engine["commit"][:10]),
    )


def tier_cell(document):
    tier = document["settings"]["tier"]
    return '<td><span class="tag %s">%s</span></td>' % ("exact" if tier == "exact" else "fast", esc(tier))


def settings_cell(document):
    settings = document["settings"]
    lines = [
        "backend %s" % esc(settings["backend"]),
        "%d threads" % settings["threads"],
        "tuned" if settings["tuned"] else "default settings",
    ]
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


def table(category, rows, single_classes):
    head = ["Engine", "Tier", "Approximation switches", "Settings"]
    head.extend(label for _, label in SPEED_COLUMNS)
    head.extend(["Accuracy, reading", "Accuracy, generating", "Conditions", "State", "Submitted by"])
    out = ['<div class="scroll"><table data-category="%s">' % esc(category), "<thead><tr>"]
    out.extend("<th>%s</th>" % esc(label) for label in head)
    out.append("</tr></thead><tbody>")
    for relative, document in rows:
        out.append('<tr id="r-%s">' % esc(document["result_id"]))
        out.append(engine_cell(document))
        out.append(tier_cell(document))
        out.append(switches_cell(document))
        out.append(settings_cell(document))
        out.extend(speed_cell(document, name) for name, _ in SPEED_COLUMNS)
        out.append(accuracy_cell(document, "prefill"))
        out.append(accuracy_cell(document, "decode"))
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
a claim that it did not. <em>Noisy</em> marks a value whose runs spread by more than 5 %.</dd>
</dl>
"""


def render(documents):
    tree, withdrawn, single_classes = arrange(documents)
    shown = sum(len(rows) for by_class in tree.values() for by_cat in by_class.values() for rows in by_cat.values())
    out = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>MoE leaderboard</title>",
        "<style>%s</style>" % STYLE,
        "</head>",
        "<body>",
        "<header>",
        "<h1>MoE leaderboard</h1>",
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
                out.append(table(category, rows, single_classes))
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
        "--schema",
        default=os.path.join(HERE, "..", "schema", "result-%s.schema.json" % validate.SCHEMA_VERSION),
        help="schema file (default: next to this script)",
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
        validator = validate.load_validator(options.schema)
        report = validate.Report(sys.stdout)
        documents = load_results(options.repo, validator, now, options.max_bytes, report)
        if report.finish() != 0:
            sys.stderr.write("error: invalid result files; the page was not built\n")
            return 1
        page = render(documents)
        try:
            os.makedirs(options.out, exist_ok=True)
            target = os.path.join(options.out, "index.html")
            with open(target, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(page)
        except OSError as error:
            raise validate.UsageError("the page can not be written: %s" % type(error).__name__)
        sys.stdout.write("wrote index.html (%d bytes, %d result files)\n" % (len(page.encode("utf-8")), len(documents)))
        return 0
    except validate.UsageError as error:
        sys.stderr.write("error: %s\n" % validate.safe_text(error, 300))
        return 2


if __name__ == "__main__":
    sys.exit(main())
