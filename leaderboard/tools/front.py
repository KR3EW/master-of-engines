"""The upper part of the page: what MoE is, how to start it, the charts and the forecast.

Standard library only. The values of the charts are read from docs/comparison.md and
docs/accuracy.md while the page is built, so every number exists once. What the page says in
words of its own is tied to a sentence of those files (see FACTS). If a table, a row, a mark or
such a sentence is not as expected, the build stops with an error: a wrong chart is worse than
an old page. The forecast is docs/expected-speed.md as it is, in a section of its own, and never
part of a chart of measured values. The same holds for the checks without a GPU, a section of README.md.
show.py adds the dial and the race, story.py the reasons, the checks as pictures and the repairs.

Every text from the files is escaped before it is written into the page.
"""

import hashlib
import html
import os
import re

import validate

REPOSITORY_URL = "https://github.com/KR3EW/master-of-engines"
DOCS_URL = REPOSITORY_URL + "/blob/main/"
COMPARISON_FILE = os.path.join("docs", "comparison.md")
ACCURACY_FILE = os.path.join("docs", "accuracy.md")
FORECAST_FILE = os.path.join("docs", "expected-speed.md")
README_FILE = "README.md"
OWN_ENGINE = "MoE "
# The current release. A test compares it with the README and with the title of the forecast.
VERSION = "0.3.2"
# The numbers of this version as a file, and the report on its checks; figures.py compares the tables with them.
FIGURES_FILE = os.path.join("docs", "speed-%s.json" % VERSION)
VERIFICATION_FILE = os.path.join("docs", "verification-%s.md" % VERSION)


def esc(value):
    """Text for HTML content and for double-quoted attributes."""
    return html.escape(str(value), quote=True)


def amount(text):
    return float(text.replace(",", ""))


def fail(source, reason):
    """Stops the build. Only plain characters reach the log (validate.safe_text), so names stand in brackets."""
    raise validate.UsageError("%s: %s" % (source, reason))


# --------------------------------------------------------------------------------------
# The little Markdown the page needs
# --------------------------------------------------------------------------------------

INLINE = re.compile(r"`([^`]+)`|\*\*(.+?)\*\*|\[([^\]]+)\]\(([^)\s]+)\)|\\([*_`|])")


def comparison_link(target):
    """The address of a link in a file under docs/, or None if the page must not carry it."""
    if target.startswith("https://"):
        return target
    if ":" in target or target.startswith(("/", "#")):
        return None
    path = os.path.normpath(os.path.join("docs", target)).replace(os.sep, "/")
    return None if path.startswith("..") else DOCS_URL + path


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


def blocks(text):
    """The blocks of a Markdown text that are separated by empty lines."""
    return [block for block in re.split(r"\n\s*\n", text.strip()) if block]


def joined(block):
    """A block as one line."""
    return " ".join(line.strip() for line in block.split("\n"))


def list_entries(block):
    entries = []
    for line in block.split("\n"):
        if line.startswith("- "):
            entries.append(line[2:])
        else:
            entries[-1] += " " + line.strip()
    return entries


def table_cells(lines, source):
    """(cells of the head, rows of the body) of a Markdown table."""
    rows = [[cell.strip() for cell in re.split(r"(?<!\\)\|", line.strip().strip("|"))] for line in lines]
    if len(rows) < 3 or any(len(row) != len(rows[0]) for row in rows):
        fail(source, "a table has rows of different length")
    return rows[0], rows[2:]


def section(text, heading, source):
    """The text under a heading, up to the next one of the same or a higher level."""
    level = len(heading) - len(heading.lstrip("#"))
    lines = text.split("\n")
    if lines.count(heading) != 1:
        fail(source, "expected the heading [%s] once, found it %d times" % (heading.lstrip("# "), lines.count(heading)))
    body = []
    for line in lines[lines.index(heading) + 1 :]:
        if re.match(r"#{1,%d} " % level, line):
            break
        body.append(line)
    return "\n".join(body)


def only_table(text, heading, source):
    tables = [block.split("\n") for block in blocks(section(text, heading, source)) if block.startswith("|")]
    if len(tables) != 1:
        fail(source, "expected one table under [%s], found %d" % (heading.lstrip("# "), len(tables)))
    return table_cells(tables[0], source)


# --------------------------------------------------------------------------------------
# What the page says in its own words, and the sentences that make it true
# --------------------------------------------------------------------------------------

HEADLINE = "**The short version: MoE 0.1.2 is not the fastest engine.** "
MEASURED = re.compile(r"Measured on ([A-Z][a-z]+ \d{1,2}, \d{4}), one engine after the other, on the same machine")
# (file, sentence, what the page says because of it)
FACTS = (
    (COMPARISON_FILE, "MoE 0.2.2 and later are not in this comparison.** Nothing new in them has run on a device",
     "the status under the head"),
    (COMPARISON_FILE, "No machine for tests is available to us at the moment.", "the status under the head"),
    (COMPARISON_FILE, "‡ Shown, but not ranked.", "the legend of the charts"),
    (COMPARISON_FILE, "Super Roc skips part of the model's work by default", "the legend of the charts"),
    (COMPARISON_FILE, "† Calculated, not measured in this comparison", "the legend of the charts"),
)


def check_facts(texts):
    for source, sentence, purpose in FACTS:
        if sentence not in joined(texts[source]):
            fail(source, "the sentence [%s] is gone; %s relies on it" % (sentence, purpose))


# --------------------------------------------------------------------------------------
# Head: wordmark, one sentence, the experts
# --------------------------------------------------------------------------------------

# The letters of docs/images/banner-dark.svg.
WORDMARK = """<svg class="wordmark" viewBox="66 60 270 112" aria-hidden="true" focusable="false">
<polyline points="76,162 76,70 118.3,127 160.6,70 160.6,162"/><circle cx="215.8" cy="132.6" r="29.4"/>
<polyline points="326.2,70 271,70 271,162 326.2,162"/><polyline points="271,116 317,116"/></svg>"""

# Mistral 5 Nano: params.json, num_experts and num_experts_per_tok. A test compares them with the model card.
EXPERTS, EXPERTS_PER_TOKEN = 512, 10
GRID_COLUMNS, GRID_ROWS = 32, 16
GRID_STEP, GRID_CELL = 10, 7.8
# So many choices are drawn; the animation in site.css is made for this number.
CHOICES = 6


def choices():
    """CHOICES times EXPERTS_PER_TOKEN cells, all different; the same in every build."""
    order = sorted(range(EXPERTS), key=lambda cell: hashlib.sha256(b"expert %d" % cell).digest())
    return [sorted(order[i * EXPERTS_PER_TOKEN : (i + 1) * EXPERTS_PER_TOKEN]) for i in range(CHOICES)]


def cell(column, row):
    return '<rect x="%d" y="%d" width="%s" height="%s" rx="1.7"/>' % (
        column * GRID_STEP, row * GRID_STEP, GRID_CELL, GRID_CELL)


def expert_grid():
    """512 cells, ten of them lit; the ten of the token before stay dim. CSS alone moves it."""
    out = [
        '<figure class="experts">',
        '<details class="hold"><summary><span class="run">Pause</span><span class="held">Continue</span>'
        '<span class="vh"> the animation</span></summary></details>',
        '<svg viewBox="0 0 %s %s" role="img" aria-label="A grid of %d cells, one for each expert. %d are lit.">'
        % (GRID_COLUMNS * GRID_STEP - 2, GRID_ROWS * GRID_STEP - 2, EXPERTS, EXPERTS_PER_TOKEN),
        '<defs><g id="row">%s</g></defs>' % "".join(cell(column, 0) for column in range(GRID_COLUMNS)),
        '<g class="rest">%s</g>' % "".join('<use href="#row" y="%d"/>' % (row * GRID_STEP) for row in range(GRID_ROWS)),
    ]
    for number, cells in enumerate(choices()):
        out.append('<g class="choice c%d">%s</g>' % (
            number, "".join(cell(index % GRID_COLUMNS, index // GRID_COLUMNS) for index in cells)))
    out += [
        "</svg>",
        "<figcaption>Each expert layer of Mistral 5 Nano has %d experts. For every token the model picks %d. "
        "<span>A drawing, not a recording.</span></figcaption>" % (EXPERTS, EXPERTS_PER_TOKEN),
        "</figure>",
    ]
    return out


def head(charts=False):
    """What it is, and right below it what nobody should miss."""
    out = [
        '<a class="skip" href="#start">Skip to the quick start</a>',
        '<header class="top"><div class="inside">',
        '<div class="intro">',
        '<h1>%s<span class="vh">MoE - </span><span class="name">Master of Engines</span></h1>' % WORDMARK,
        '<p class="lead">Runs large Mixture-of-Experts language models on your own machine, straight from the files '
        "the model vendor published.</p>",
        "<p>One program with an OpenAI-compatible server, written in Rust and Vulkan. Today it runs one model, "
        "Mistral 5 Nano with 95 billion parameters, on one kind of machine, AMD Strix Halo with 128 GB, under Linux.</p>",
        '<ul class="actions">',
        '<li><a class="first" href="#start">Quick start</a></li>',
        '<li><a href="%s">Source on GitHub</a></li>' % REPOSITORY_URL,
        '<li><a href="%s/releases/latest">Latest release</a></li>' % REPOSITORY_URL,
        "</ul>",
        "</div>",
    ]
    out += expert_grid()
    out += [
        "</div></header>",
        '<section class="status" aria-labelledby="status">',
        '<h2 id="status">Status</h2>',
        '<p>The current version is <a href="%s/releases/tag/v%s">%s</a>. <strong>Its speed is not measured. '
        "Nothing new in 0.2.2 or later has ever run on a real device,</strong> because we have no working test "
        'machine at the moment. The last version with measured speed is <a href="%s/releases/tag/v0.2.0">0.2.0</a>. '
        '%s<a href="%sdocs/help-us-test.md">You can help us test.</a></p>'
        % (REPOSITORY_URL, VERSION, VERSION, REPOSITORY_URL,
           "Every speed of %s below is calculated and says so. " % VERSION if charts else "", DOCS_URL),
        "</section>",
    ]
    return out


def contents(charts, forecast=False, checks=False):
    """The story first, then the numbers in full."""
    entries = []
    if charts:
        entries += [("race", "Speed"), ("round", "Several people")] + [("feel", "Feel it")] * forecast + [("behind", "Why others are faster")]
        entries += [("proof", "Why believe this"), ("repairs", "Repairs"), ("works", "How it works")] * checks
    entries.append(("start", "Quick start"))
    if charts:
        entries += [("speed", "Measured")] + [("expected", "Expected")] * forecast + [("checks", "Checks")] * checks + [("accuracy", "Accuracy")]
    entries += [("comparison", "Comparison"), ("leaderboard", "Leaderboard")]
    links = "".join('<li><a href="#%s">%s</a></li>' % entry for entry in entries)
    return ['<nav class="contents" aria-label="On this page"><ul>%s</ul></nav>' % links]


# --------------------------------------------------------------------------------------
# Quick start
# --------------------------------------------------------------------------------------

# (what it does, command). A test looks up every script and option in the repository.
STEPS = (
    ("Get the scripts.",
     "git clone https://github.com/KR3EW/master-of-engines && cd master-of-engines"),
    ("Look at your system. This changes nothing.", "scripts/install.sh --dry-run"),
    ("Load the release and check it. No root needed.", "scripts/install.sh"),
    ("Get the model, 63 GB. It asks first.", "scripts/get-model.sh ~/models/mistral5-nano"),
    ("Prepare closer weights, once. Ten minutes to an hour, estimated. You can leave it out.",
     "scripts/serve.sh --prepare ~/models/mistral5-nano"),
    ("Start the server. Loading takes minutes.", "scripts/serve.sh ~/models/mistral5-nano"),
)
SAFE_START = "scripts/serve.sh --switches-off ~/models/mistral5-nano"


def quick_start():
    out = [
        '<section class="start" aria-labelledby="start">',
        '<h2 id="start">Quick start</h2>',
        '<div class="columns">',
        '<div class="aside">',
        "<p>You need an AMD Ryzen AI Max+ with Radeon 8060S and 128 GB, Linux on x86-64, "
        "<strong>Mesa 26.3.2</strong> (exactly this version), and 63 GB of disk space for the model.</p>",
        "<p><code>serve.sh</code> turns on nearly all switches for speed. They have never run on a real GPU, and some "
        "change single words of an answer. If the server does not start, is slow or writes nonsense:</p>",
        '<p class="command"><code>%s</code></p>' % esc(SAFE_START),
        '<p>By hand, in a container, or if something goes wrong: <a href="%sdocs/install.md">installation</a>. '
        'After that: <a href="%sdocs/user-guide.md">user guide</a>.</p>' % (DOCS_URL, DOCS_URL),
        '<p class="note">One click on a command selects all of it.</p>',
        "</div>",
        '<ol class="steps">',
    ]
    out += ['<li><p>%s</p><p class="command"><code>%s</code></p></li>' % (esc(what), esc(line)) for what, line in STEPS]
    out += ["</ol>", "</div>", "</section>"]
    return out


# --------------------------------------------------------------------------------------
# Speed
# --------------------------------------------------------------------------------------

SPEED_HEADING = "## Speed"
# (row of the table, title of the chart, what is measured)
SPEED_CHARTS = (
    ("Writing, one user (mean of five tasks)", "Writing", "One user, mean of five tasks"),
    ("Reasoning before prose, after 18k tokens", "Prose task", "One user, reasoning after 18k tokens"),
    ("Reasoning before code, after 18k tokens", "Code task", "One user, reasoning after 18k tokens"),
    ("Editing a file", "Editing a file", "One user"),
    ("Reading 8k tokens", "Reading 8k tokens", "One user"),
    ("4 users, together", "Four users", "All of them together"),
    ("8 users, together", "Eight users", "All of them together"),
)
SPEED_VALUE = re.compile(r"(?P<about>≈ )?(?P<number>\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?: \([^()]*\))?(?P<unranked> ‡)?")
NOT_MEASURED = "–"


def speed_values(head_cells, row):
    """[{name, mark, own, text, value, best, kind}] of one row; kind: ranked, calculated, unranked, missing."""
    label, out = row[0], []
    for column, content in zip(head_cells[1:], row[1:]):
        name = column.replace("\\*", "*")
        column_mark = name[-1] if name.endswith((" †", " *")) else ""
        name = name[:-2] if column_mark else name
        entry = {"name": name, "own": column.startswith(OWN_ENGINE), "mark": column_mark, "best": False}
        out.append(entry)
        if content == NOT_MEASURED:
            entry.update(kind="missing", value=None, text="not measured")
            continue
        best = content.startswith("**") and content.endswith("**") and len(content) > 4
        match = SPEED_VALUE.fullmatch(content[2:-2] if best else content)
        if match is None:
            fail(COMPARISON_FILE, "row [%s], column [%s]: [%s] is no value the chart knows" % (label, name, content))
        if bool(match.group("about")) != (column_mark == "†"):
            fail(COMPARISON_FILE, "row [%s], column [%s]: only the column of 0.2.0 (dagger) holds calculated values" % (label, name))
        kind = "ranked"
        if column_mark == "†":
            kind = "calculated"
        elif column_mark == "*" or match.group("unranked"):
            kind = "unranked"
        entry.update(
            kind=kind,
            value=float(match.group("number").replace(",", "")),
            text=(match.group("about") or "") + match.group("number"),
            best=best,
            mark=column_mark or (match.group("unranked") or "").strip(),
        )
    best = [entry for entry in out if entry["best"]]
    ranked = [entry for entry in out if entry["kind"] == "ranked"]
    if len(best) != 1 or not ranked:
        fail(COMPARISON_FILE, "row [%s]: expected one bold value, found %d" % (label, len(best)))
    if best[0]["kind"] != "ranked" or best[0]["value"] < max(entry["value"] for entry in ranked):
        fail(COMPARISON_FILE, "row [%s]: the bold value is not the highest ranked one" % label)
    if not any(entry["own"] for entry in ranked):
        fail(COMPARISON_FILE, "row [%s]: no measured value of our own engine" % label)
    return out


def speed_data(text):
    """[(title, what, values)] for SPEED_CHARTS."""
    head_cells, body = only_table(text, SPEED_HEADING, COMPARISON_FILE)
    if head_cells[0] != "":
        fail(COMPARISON_FILE, "the first column of the speed table has a head")
    if len(set(head_cells)) != len(head_cells):
        fail(COMPARISON_FILE, "two columns of the speed table have the same name")
    out = []
    for label, title, what in SPEED_CHARTS:
        rows = [row for row in body if row[0] == label]
        if len(rows) != 1:
            fail(COMPARISON_FILE, "expected the row [%s] once, found it %d times" % (label, len(rows)))
        out.append((title, what, speed_values(head_cells, rows[0])))
    return out


def percent(part, whole):
    return "%.2f%%" % (100.0 * part / whole)


def bar_row(entry, longest):
    classes = [entry["kind"]] + ["own"] * entry["own"] + ["best"] * entry["best"]
    mark = '<span class="mark">%s</span>' % esc(entry["mark"]) if entry["mark"] else ""
    name = '<span class="name">%s</span>' % esc(entry["name"])
    if entry["value"] is None:
        return '<li class="%s">%s<span class="none">%s</span></li>' % (" ".join(classes), name, esc(entry["text"]))
    weight = "strong" if entry["best"] else "span"
    return (
        '<li class="%s">%s<svg class="bar" aria-hidden="true" focusable="false"><rect width="%s" height="100%%" rx="2"/></svg>'
        '<%s class="value">%s%s</%s></li>'
        % (" ".join(classes), name, percent(entry["value"], longest), weight, esc(entry["text"]), mark, weight)
    )


def speed_chart(title, what, values):
    """Ranked values from the best down; below them what is calculated, not ranked or missing."""
    longest = max(entry["value"] for entry in values if entry["value"] is not None)
    ranked = sorted((entry for entry in values if entry["kind"] == "ranked"), key=lambda entry: -entry["value"])
    order = ("calculated", "unranked", "missing")
    others = sorted((entry for entry in values if entry["kind"] != "ranked"), key=lambda entry: order.index(entry["kind"]))
    out = ['<div class="chart">', "<h3>%s</h3>" % esc(title), '<p class="what">%s</p>' % esc(what), '<ol class="bars">']
    out += [bar_row(entry, longest) for entry in ranked]
    out.append("</ol>")
    if others:
        out.append('<ul class="bars others" aria-label="Not in the ranking">')
        out += [bar_row(entry, longest) for entry in others]
        out.append("</ul>")
    out.append("</div>")
    return out


def speed_section(text):
    """Returns (HTML, the text without the paragraph that moved up here)."""
    summary = [block for block in blocks(text) if joined(block).startswith(HEADLINE)]
    measured = MEASURED.search(joined(text))
    if len(summary) != 1 or measured is None:
        fail(COMPARISON_FILE, "the short version or the date of the measurement is not where the page looks for it")
    out = [
        '<section class="speed" aria-labelledby="speed">',
        '<h2 id="speed">What we measured on December 23</h2>',
        '<div class="opening"><p>This is about MoE 0.1.2, not about the current MoE %s. %s</p>'
        % (VERSION, inline(joined(summary[0])[len(HEADLINE) :])),
        "<p>Measured by us on %s, one engine after the other, on the same machine with the same prompts. "
        '<a href="#comparison">All rows, settings and how close the answers are</a></p></div>' % esc(measured.group(1)),
        '<details class="more"><summary>Show the measured charts, with MoE 0.1.2</summary>',
        '<div class="charts">',
    ]
    for title, what, values in speed_data(text):
        out += speed_chart(title, what, values)
    out += [
        '<div class="legend">',
        "<h3>How to read the charts</h3>",
        "<p>Tokens per second. Longer is faster. Every chart has its own scale from zero.</p>",
        "<dl>",
        '<div><dt><svg class="key own" aria-hidden="true"><rect width="100%" height="100%" rx="2"/></svg>Orange</dt><dd>MoE</dd></div>',
        "<div><dt><strong>Bold</strong></dt><dd>the best ranked value. Less than 3 % apart is a tie all the same</dd></div>",
        '<div><dt><svg class="key own calculated" aria-hidden="true"><rect width="100%" height="100%" rx="2"/></svg>† Outline</dt>'
        "<dd>calculated from a gain we measured; 0.2.0 did not run in this comparison</dd></div>",
        "<div><dt>‡ and *</dt><dd>shown, but not ranked: a side effect of our test (‡), or part of the model's work is "
        "skipped (*)</dd></div>",
        "</dl>",
        "</div>",
        "</div>",
        "</details>",
        "</section>",
    ]
    return out, text.replace(summary[0], "", 1)


# --------------------------------------------------------------------------------------
# A file under docs/ as part of the page
# --------------------------------------------------------------------------------------


def scroll_box(label):
    """A wide table scrolls by itself; with the keyboard too, so it can take the focus."""
    return '<div class="scroll" role="region" tabindex="0" aria-label="Table: %s">' % esc(label)


def document_table(lines, label, source):
    head_cells, body = table_cells(lines, source)
    own = [content.startswith(OWN_ENGINE) for content in head_cells]
    out = [scroll_box(label), '<table class="wide">' if len(head_cells) > 5 else "<table>", "<thead><tr>"]
    out += ['<th scope="col"%s>%s</th>' % (' class="own"' if mine else "", inline(content))
            for content, mine in zip(head_cells, own)]
    out.append("</tr></thead><tbody>")
    for row in body:
        out.append('<tr><th scope="row">%s</th>' % inline(row[0]))
        out += ['<td class="num%s">%s</td>' % (" own" if mine else "", inline(content))
                for content, mine in zip(row[1:], own[1:])]
        out.append("</tr>")
    out.append("</tbody></table></div>")
    return out


def document(text, label, source):
    """Headings, paragraphs, lists, tables and quotes of a Markdown text; headings one level lower."""
    out, prose, title = [], [], label

    def flush():
        """Text between headings and tables; in two columns if there is more than one piece of it."""
        if prose:
            pieces = sum(max(1, piece.count("<li>")) for piece in prose)
            out.append('<div class="prose%s">%s</div>' % (" wide" if pieces > 1 else "", "\n".join(prose)))
            del prose[:]

    for block in blocks(text):
        lines = block.split("\n")
        if lines[0].startswith("#"):
            flush()
            level = len(lines[0]) - len(lines[0].lstrip("#"))
            title = lines[0].lstrip("# ")
            name = ' id="newer-versions"' if lines[0].startswith("## Newer versions") else ""
            out.append("<h%d%s>%s</h%d>" % (level + 1, name, inline(title), level + 1))
        elif lines[0].startswith("|"):
            flush()
            out += document_table(lines, title, source)
        elif lines[0].startswith("> "):
            flush()
            out.append('<p class="notice">%s</p>' % inline(joined("\n".join(line.lstrip("> ") for line in lines))))
        elif lines[0].startswith("- "):
            prose.append("<ul>%s</ul>" % "".join("<li>%s</li>" % inline(entry) for entry in list_entries(block)))
        else:
            prose.append("<p>%s</p>" % inline(joined(block)))
    flush()
    return out


def folded(parts, heading, summary):
    """The parts from this heading on, folded; all of them as they are if there is no such heading."""
    at = next((index for index, part in enumerate(parts) if part.startswith("<h3") and heading in part), None)
    if at is None:
        return parts
    return parts[:at] + ['<details class="more"><summary>%s</summary>' % esc(summary)] + parts[at:] + ["</details>"]


# --------------------------------------------------------------------------------------
# Forecast
# --------------------------------------------------------------------------------------

FORECAST_TITLE = re.compile(r"# (Expected speed of (\d+\.\d+\.\d+))")
FORECAST_WARNING = "> **Calculated, not measured.**"


def forecast_version(text):
    """The version the forecast is about, as its title says."""
    match = FORECAST_TITLE.fullmatch(text.split("\n", 1)[0].strip())
    if match is None:
        fail(FORECAST_FILE, "the title does not say of which version the expected speed is")
    return match.group(2)


def forecast_section(text):
    """The whole file, whatever rows and columns it has. It has to begin with the warning and to hold a table."""
    version = forecast_version(text)
    body = text.split("\n", 1)[1] if "\n" in text else ""
    parts = blocks(body)
    if not parts or not parts[0].startswith(FORECAST_WARNING):
        fail(FORECAST_FILE, "the warning [Calculated, not measured.] is not right below the title")
    if not any(part.startswith("|") for part in parts):
        fail(FORECAST_FILE, "there is no table")
    if "```" in body or any(line.startswith("# ") for line in body.split("\n")):
        fail(FORECAST_FILE, "a second title or a block of code has no place on the page")
    title = "Expected speed of %s: calculated, not measured" % version
    out = ['<section class="comparison" aria-labelledby="expected">', '<h2 id="expected">%s</h2>' % esc(title)]
    out += folded(document(body, title, FORECAST_FILE), "", "All expected speeds, how they were calculated, and what was measured before")
    out.append("</section>")
    return out


# --------------------------------------------------------------------------------------
# Checks without a GPU
# --------------------------------------------------------------------------------------

CHECKS_TITLE = "Checked for %s, without a GPU" % VERSION
CHECKS_WARNING = "> **Nothing in this section ran on a GPU.**"
CHECKS_TABLES = ("### Planned memory", "### Simulations")
CHECKS_DETAILS = "%sdocs/verification-%s.md" % (DOCS_URL, VERSION)


def checks_section(readme):
    """The section of the README on the checks of this version; with its warning, both tables and the way to the details."""
    body = section(readme, "## " + CHECKS_TITLE, README_FILE)
    if not body.strip().startswith(CHECKS_WARNING):
        fail(README_FILE, "the warning [Nothing in this section ran on a GPU.] is not right below the heading of the checks")
    for heading in CHECKS_TABLES:
        only_table(body, heading, README_FILE)
    if "](%s)" % CHECKS_DETAILS not in body:
        fail(README_FILE, "the checks do not link to the page with the details")
    out = ['<section class="comparison" aria-labelledby="checks">', '<h2 id="checks">%s</h2>' % esc(CHECKS_TITLE)]
    # In the README the tables stand one level deeper than in a file of their own. Its pictures and folds are HTML: the page has its own.
    body = "\n\n".join(block for block in blocks(re.sub(r"(?m)^### ", "## ", body)) if not block.startswith("<"))
    out += folded(document(body, CHECKS_TITLE, README_FILE), "", "The tables, and what they do not show")
    out.append("</section>")
    return out


# --------------------------------------------------------------------------------------
# Accuracy
# --------------------------------------------------------------------------------------

ACCURACY_HEADING = "## Computed: the texts and the reference of strix.jreb.nl"
ACCURACY_HEAD = ["", "KL divergence (95 %)", "Same best token", "Measured or computed"]
ACCURACY_VALUE = re.compile(r"(0\.\d+) \((0\.\d+) to (0\.\d+)\)")
ACCURACY_KINDS = {"measured on a device": "measured", "computed on a CPU": "computed"}
AXIS_STEP = 0.005


def accuracy_data(text):
    """[{name, own, reference, value, low, high, same, kind}] in the order of the table."""
    head_cells, body = only_table(text, ACCURACY_HEADING, ACCURACY_FILE)
    if head_cells != ACCURACY_HEAD:
        fail(ACCURACY_FILE, "the table under [%s] has other columns" % ACCURACY_HEADING.lstrip("# "))
    out = []
    for row in body:
        # Rows in italics are no engines but the original itself, computed by us.
        reference = all(re.fullmatch(r"\*[^*].*[^*]\*", content) for content in row)
        cells = [content[1:-1] if reference else content.replace("**", "") for content in row]
        value = ACCURACY_VALUE.fullmatch(cells[1])
        if value is None or not re.fullmatch(r"\d+\.\d %", cells[2]) or cells[3] not in ACCURACY_KINDS:
            fail(ACCURACY_FILE, "row [%s] is not what the chart knows" % row[0])
        mean, low, high = (float(number) for number in value.groups())
        if not low <= mean <= high:
            fail(ACCURACY_FILE, "row [%s]: the value is outside its range" % row[0])
        out.append({
            "name": cells[0], "own": cells[0].startswith("MoE,"), "reference": reference, "same": cells[2],
            "kind": ACCURACY_KINDS[cells[3]], "value": mean, "low": low, "high": high, "texts": value.groups(),
        })
    engines = [entry for entry in out if not entry["reference"]]
    if not any(entry["own"] for entry in engines) or all(entry["own"] for entry in engines):
        fail(ACCURACY_FILE, "the table needs rows of MoE and of other engines")
    if [entry["value"] for entry in engines] != sorted(entry["value"] for entry in engines):
        fail(ACCURACY_FILE, "the engines are not in the order of their values")
    return out


def ticks(longest):
    return [index * AXIS_STEP for index in range(int(longest / AXIS_STEP) + 1)]


def dot_row(entry, longest):
    at = lambda value: percent(value, longest)  # noqa: E731
    classes = [entry["kind"]] + ["own"] * entry["own"] + ["reference"] * entry["reference"]
    lines = "".join('<line class="tick" x1="%s" x2="%s" y1="0" y2="100%%"/>' % (at(tick), at(tick)) for tick in ticks(longest))
    return (
        '<li class="%s"><span class="name">%s</span>'
        '<svg class="dots" aria-hidden="true" focusable="false">%s<line class="range" x1="%s" x2="%s" y1="50%%" y2="50%%"/>'
        '<circle cx="%s" cy="50%%" r="5"/></svg>'
        '<span class="value">%s<small>%s to %s</small></span><span class="kind">%s</span></li>'
        % ((" ".join(classes), inline(entry["name"]), lines, at(entry["low"]), at(entry["high"]), at(entry["value"]))
           + tuple(esc(number) for number in entry["texts"]) + (esc(entry["kind"]),))
    )


def accuracy_section(text):
    rows = accuracy_data(text)
    parts = blocks(section(text, ACCURACY_HEADING, ACCURACY_FILE))
    if not (parts[0].startswith("***") and parts[0].endswith("***")) or not parts[-1].startswith("- "):
        fail(ACCURACY_FILE, "the warning above or the remarks below the table are not where the page looks for them")
    middle = [block for block in parts[1:-1] if not block.startswith("|")]
    longest = max(entry["high"] for entry in rows) * 1.03
    axis = "".join(
        '<text x="%s" y="1em"%s>%s</text>' % (percent(tick, longest), "" if tick else ' class="zero"', "%.3f" % tick if tick else "0")
        for tick in ticks(longest)
    )
    axis = '<li class="axis" aria-hidden="true"><svg class="dots" focusable="false">%s</svg></li>' % axis
    out = [
        '<section class="accuracy" aria-labelledby="accuracy">',
        '<h2 id="accuracy">Accuracy: how far from the original</h2>',
        '<div class="opening"><p>%s</p>' % inline(joined(parts[0]).strip("*")),
    ]
    out += ["<p>%s</p>" % inline(joined(block)) for block in middle]
    out += [
        "</div>",
        '<div class="plot">',
        '<p class="what">KL divergence with its 95 % range. Further left is closer to the reference.</p>',
        '<ul class="keys"><li><svg class="key-dot measured" aria-hidden="true"><circle cx="50%" cy="50%" r="5"/></svg>'
        "measured on a device</li>"
        '<li><svg class="key-dot computed" aria-hidden="true"><circle cx="50%" cy="50%" r="5"/></svg>computed on a CPU</li></ul>',
        '<ol class="dotplot">',
    ]
    out += [dot_row(entry, longest) for entry in rows if not entry["reference"]]
    out += [axis, "</ol>"]
    references = [entry for entry in rows if entry["reference"]]
    if references:
        out += ["<h3>For orientation: the original itself, computed by us</h3>", '<ul class="dotplot">']
        out += [dot_row(entry, longest) for entry in references]
        out.append("</ul>")
    out += [
        "</div>",
        "<h3>What the chart says, and what it does not</h3>",
        '<ul class="remarks">%s</ul>' % "".join("<li>%s</li>" % inline(entry) for entry in list_entries(parts[-1])),
        '<p><a href="%sdocs/accuracy.md">All numbers and how they are measured</a>, '
        '<a href="%sdocs/measure-accuracy.md">measure it yourself</a></p>' % (DOCS_URL, DOCS_URL),
        "</section>",
    ]
    return out


# --------------------------------------------------------------------------------------
# Putting it together
# --------------------------------------------------------------------------------------


def load(repo, name):
    """The text of a file the page is made from, or None if the repository has no such file."""
    path = os.path.join(repo, name)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.read()
    except (OSError, UnicodeDecodeError) as error:
        raise validate.UsageError("%s can not be read: %s" % (name, type(error).__name__))


def front(comparison, accuracy, forecast=None, readme=None, numbers=None, verification=None):
    """(HTML of everything above the full comparison, text that is left for it)."""
    import figures  # all three use this module
    import show
    import story

    # Without the charts of what is measured there are no forecast and no checks either.
    forecast = None if accuracy is None else forecast
    readme = None if accuracy is None else readme
    out = head(accuracy is not None)
    out += contents(accuracy is not None, forecast is not None, readme is not None)
    out.append("<main>")
    if accuracy is None:
        return out + quick_start(), comparison
    check_facts({COMPARISON_FILE: comparison, ACCURACY_FILE: accuracy})
    if forecast is not None and story.PART_HEADING in forecast:
        if numbers is None:
            fail(FIGURES_FILE, "it is missing, and the tables of the expected speed can not be checked without it")
        figures.check(numbers, comparison, forecast)
    if readme is not None and verification is not None:
        figures.check_readme(readme, verification)
    out += show.race_section(comparison, forecast) + show.newer_section(comparison, forecast)
    out += story.round_section(comparison, forecast)
    if forecast is not None:
        out += show.feel_section(forecast)
    out += story.behind_section(comparison)
    if readme is not None:
        out += story.proof_section(readme, comparison, forecast) + story.repairs_section(readme) + show.pictures_section(readme)
    out += quick_start()
    speed, rest = speed_section(comparison)
    if forecast is not None:
        speed += forecast_section(forecast)
    if readme is not None:
        speed += checks_section(readme)
    return out + speed + accuracy_section(accuracy), rest
