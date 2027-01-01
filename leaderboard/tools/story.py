"""The parts of the page that answer: may I believe this, what was broken, and why are others faster?

Standard library only. Every number is read from README.md, docs/comparison.md and docs/expected-speed.md, and the build
stops if two places disagree. The pictures are complete without scripts; site.js adds the filter of the faults and the dial.
"""

import math
import re

import front
from front import COMPARISON_FILE, FORECAST_FILE, OWN_ENGINE, README_FILE, esc, fail

# --------------------------------------------------------------------------------------
# The dial: how much of a calculated gain arrives
# --------------------------------------------------------------------------------------

RECORD = re.compile(
    r"We compared (\d+) older ones with what the device showed later: (\d+) gave between two thirds and one and a half times the "
    r"calculated gain, (\d+) gave more, (\d+) only a part, and (\d+) nothing or a loss\. The median was (\d+) %\.")
RECORD_AGAIN = "We compared %d older calculations of ours with what the device showed later: the median gain was %d %% of the calculated one. " \
    "%d of the %d gave between two thirds and one and a half times of it, %d gave more, %d only a part, and %d nothing or a loss."
PART_HEADING = "## If only part of the gain arrives"


def track_record(comparison, forecast=None):
    """{count, near, more, part, none, median} of our older calculations; both files have to say the same."""
    match = RECORD.search(front.joined(comparison))
    if match is None:
        fail(COMPARISON_FILE, "the sentence on our older calculations is not as the dial needs it")
    count, near, more, part, none, median = (int(number) for number in match.groups())
    if near + more + part + none != count or not 0 < median < 100:
        fail(COMPARISON_FILE, "the older calculations do not add up to %d" % count)
    if forecast is not None and RECORD_AGAIN % (count, median, near, count, more, part, none) not in front.joined(forecast):
        fail(FORECAST_FILE, "it says something else about our older calculations than the comparison")
    return {"count": count, "near": near, "more": more, "part": part, "none": none, "median": median}


def rounded(value):
    """As in the tables: whole numbers, from 1,000 on whole tens. site.js rounds the same way."""
    step = 10 if value >= 1000 else 1
    return "{:,d}".format(int(math.floor(value / step + 0.5)) * step)


def arrived(base, low, high, percent):
    """The text of a value if this share of the gain arrives."""
    texts = [rounded(base + (end - base) * percent / 100.0) for end in (low, high)]
    return texts[0] if texts[0] == texts[1] else " to ".join(texts)


NEVER = "never measured"


def steps(forecast, median):
    """{row: (base text or None, text of the full calculation, expected text or None)} from the table for readers without a script.

    Its column for the median share has to be what the dial shows there. Rows that were never measured have no base: the dial does not move them.
    """
    head, body = front.only_table(forecast, PART_HEADING, FORECAST_FILE)
    if head != ["", "Measured, 0.1.2", "%d %% arrives" % median, "All of it arrives", "Expected with `serve.sh`"]:
        fail(FORECAST_FILE, "the table of partly arrived gains has other columns")
    out = {}
    for label, base, part, full, expected in body:
        if base == NEVER:
            if part != full or expected != "no value":
                fail(FORECAST_FILE, "row [%s]: what was never measured has no share and no expected value" % label)
            out[label] = (None, full, None)
            continue
        number = re.compile(r"\d[\d,]*(\.\d+)?")
        if not all(number.fullmatch(text) for text in (base, part, full, expected)):
            fail(FORECAST_FILE, "row [%s] holds something else than numbers" % label)
        if part != arrived(front.amount(base), front.amount(full), front.amount(full), median):
            fail(FORECAST_FILE, "row [%s]: [%s] is not %d %% of the way from [%s] to [%s]" % (label, part, median, base, full))
        if not front.amount(base) <= front.amount(expected) <= front.amount(full):
            fail(FORECAST_FILE, "row [%s]: [%s] is not between the measurement and the full calculation" % (label, expected))
        out[label] = (base, full, expected)
    return out


# --------------------------------------------------------------------------------------
# Several users, over the whole round
# --------------------------------------------------------------------------------------

ROUND_HEADING = "## Several users: the whole round"
ROUND_ROWS = ("2 users, whole round", "4 users, whole round", "8 users, whole round")
# row of the speed table that races -> (row of the table of whole rounds, tokens in such a round)
ROUNDS = {"2 users, together": ("2 users, whole round", 512), "4 users, together": ("4 users, whole round", 1024), "8 users, together": ("8 users, whole round", 2048)}


def whole_rounds(comparison):
    """{row of the speed table: [entries]}, measured."""
    head, body = front.only_table(comparison, ROUND_HEADING, COMPARISON_FILE)
    rows = {row[0]: front.speed_values(head, row) for row in body}
    if tuple(rows) != ROUND_ROWS:
        fail(COMPARISON_FILE, "the table of whole rounds has other rows")
    return {speed: rows[label] for speed, (label, _) in ROUNDS.items()}


FIRST_HEADING = "### The first word"


def first_words(forecast):
    """{users: {first: (before, with serve.sh), last: (before, with serve.sh, expected)}} in milliseconds."""
    head, body = front.only_table(forecast, FIRST_HEADING, FORECAST_FILE)
    if head != ["Milliseconds, lower is better", "Last measurement", "Out of the box", "`serve.sh`", "Expected with `serve.sh`"]:
        fail(FORECAST_FILE, "the table of the first word has other columns")
    rows, out = {row[0]: row[1:] for row in body}, {}
    plain = lambda text: front.amount(text.split(" ")[0])  # noqa: E731
    for users in (4, 8):
        try:
            first, last = rows["%d users, the first user" % users], rows["%d users, 95th percentile" % users]
        except KeyError:
            fail(FORECAST_FILE, "the table of the first word lacks the rows for %d users" % users)
        out[users] = {"first": (plain(first[0]), plain(first[2])), "last": (plain(last[0]), plain(last[2]), plain(last[3]))}
    return out


def round_section(comparison, forecast=None):
    """How long people wait: whole rounds as measured, our calculation beside them but not among them, and who waits longer."""
    head, body = front.only_table(comparison, ROUND_HEADING, COMPARISON_FILE)
    own = steps(forecast, track_record(comparison)["median"]) if forecast is not None and PART_HEADING in forecast else {}
    ranges = own_rounds(forecast) if own else {}
    out = [
        '<section class="round" aria-labelledby="round">',
        '<h2 id="round">When several people write: the whole round</h2>',
        '<div class="opening"><p class="big">From sending the requests to the last word of the last person. This is the time people wait.</p>'
        "<p><strong>The bars are measured on December 23, with the versions of then.</strong> Counted like this, Crucible's lead over MoE 0.1.2 shrinks, because it "
        "holds the first words back. Loom's does not. What we calculate for MoE %s stands below each chart and is no part of the order: the others have "
        "become faster since, too. ‡ and * are shown, but not ranked.</p></div>" % esc(front.VERSION),
        '<div class="charts">',
    ]
    for row in body:
        users = row[0].split(" ")[0]
        chart = front.speed_chart({"2": "Two people", "4": "Four people", "8": "Eight people"}[users], "All together, tokens per second",
                                  front.speed_values(head, row))
        if row[0] in own:
            _, full, expected = own[row[0]]
            chart.insert(-1, '<p class="ours"><strong>MoE %s: %s</strong> calculated, from out of the box to <code>serve.sh</code>. Expected with '
                         "<code>serve.sh</code>: %s. Never run.</p>" % (esc(front.VERSION), esc(ranges[row[0]]), esc(expected)))
        out += chart
    out.append("</div>")
    if own:
        out += waiting(first_words(forecast))
    return out + ["</section>"]


def own_rounds(forecast):
    """{row: text} of our whole rounds from out of the box to serve.sh, from the tables of the expected speed."""
    out = {}
    for line in front.section(forecast, "## Speed (calculated, not measured)", FORECAST_FILE).split("\n"):
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) == 6 and cells[0].endswith(", whole round, from sending"):
            out[cells[0][: -len(", from sending")]] = "%s to %s" % (cells[2].split(" ")[0], cells[4].split(" ")[0])
    if set(out) != set(ROUND_ROWS):
        fail(FORECAST_FILE, "the expected speed has other whole rounds than the comparison")
    return out


def waiting(words):
    """The first word of the first and of the last person, without and with the prompts read together."""
    longest = max(words[users]["last"][0] for users in words) * 1.02
    at = lambda value: front.percent(value, longest)  # noqa: E731
    number = "{:,.0f}".format
    out = ['<div class="waits"><div class="opening"><h3>The price: with serve.sh the first person waits longer</h3>'
           "<p><code>scripts/serve.sh</code> reads all prompts together. Everybody then begins at about the same time. Good for the last one, bad for the "
           "first. Milliseconds to the first word; what MoE 0.1.2 did is measured, the rest calculated.</p></div>"]
    for users, name in ((4, "Four people"), (8, "Eight people")):
        first, last = words[users]["first"], words[users]["last"]
        out.append("<div class=\"wait\"><h4>%s</h4><p class=\"big\">The first one waits <strong>%s ms instead of %s.</strong> The last one %s instead of %s, "
                   "expected %s.</p>" % (name, number(first[1]), number(first[0]), number(last[1]), number(last[0]), number(last[2])))
        for label, kind, begin, end in (("0.1.2, measured", "measured", first[0], last[0]), ("serve.sh, calculated", "calculated", first[1], last[2])):
            out.append('<div class="span %s"><span>%s</span><svg aria-hidden="true" focusable="false"><line class="base" x1="0" x2="100%%" y1="50%%" y2="50%%"/>'
                       '<line class="reach" x1="%s" x2="%s" y1="50%%" y2="50%%"/><circle class="one" cx="%s" cy="50%%" r="7"/><circle class="all" cx="%s" cy="50%%" '
                       'r="7"/></svg></div>' % (kind, label, at(begin), at(end), at(begin), at(end)))
        out.append("</div>")
    out.append('<p class="small">Left dot: the first person. Right dot: 95 of 100 have their first word; for <code>serve.sh</code> it stands at the expected value. '
               '<a href="#expected">All values</a></p></div>')
    return out


# --------------------------------------------------------------------------------------
# Why others are faster
# --------------------------------------------------------------------------------------

LOSS_HEADING = "## Where MoE loses time"
LOSS_HEAD = ["One pass with eight users", "Time, MoE 0.1.2 = 100", ""]


def pass_times(comparison):
    """[(name, time, kind)], the first one is 100."""
    head, body = front.only_table(comparison, LOSS_HEADING, COMPARISON_FILE)
    if head != LOSS_HEAD:
        fail(COMPARISON_FILE, "the table of the pass with eight users has other columns")
    out = []
    for name, time, kind in body:
        if not re.fullmatch(r"\d{2,3}", time) or kind not in ("measured", "calculated"):
            fail(COMPARISON_FILE, "row [%s] is no time of a pass the page knows" % name)
        if name.startswith(OWN_ENGINE + front.VERSION) and kind != "calculated":
            fail(COMPARISON_FILE, "row [%s]: nobody has measured this version" % name)
        out.append((name, int(time), kind))
    if not out or out[0] != ("MoE 0.1.2", 100, "measured"):
        fail(COMPARISON_FILE, "the pass with eight users does not begin with MoE 0.1.2 at 100")
    return out


def behind_section(comparison):
    times = pass_times(comparison)
    longest = max(time for _, time, _ in times)
    body = front.section(comparison, LOSS_HEADING, COMPARISON_FILE)
    parts = front.blocks(body)
    points = [part for part in parts if part.startswith("- ")]
    if len(points) != 1 or not parts[-1].startswith("The pass with eight rows is the first thing we will measure"):
        fail(COMPARISON_FILE, "the reasons under [Where MoE loses time] are not where the page looks for them")
    rows = "".join(
        '<g class="row"><rect class="person" x="0" y="%d" width="34" height="18" rx="4"/><path d="M42 %dh46"/>'
        '<rect class="token" x="232" y="%d" width="34" height="18" rx="4"/><path d="M184 %dh40"/></g>'
        % (y, y + 9, y, y + 9) for y in range(26, 26 + 8 * 24, 24))
    picture = (
        '<svg class="pass" viewBox="0 0 268 236" role="img" aria-label="Eight people, one row each, go through one pass together. Each gets one token.">'
        '<text class="cap" x="0" y="14">eight people</text><text class="cap end" x="268" y="14">a token each</text>%s'
        '<rect class="box" x="94" y="22" width="84" height="194" rx="8"/><text class="in" x="136" y="115">one</text>'
        '<text class="in" x="136" y="136">pass</text></svg>' % rows)
    bars = []
    for name, time, kind in times:
        own = name.startswith(OWN_ENGINE)
        bars.append(
            '<li class="%s%s"><span class="who">%s</span><svg class="track" aria-hidden="true" focusable="false"><rect class="fill" '
            'width="%s" height="100%%"/></svg><span class="rate">%d <small>%s</small></span></li>'
            % (kind, " own" if own else "", esc(name), front.percent(time, longest), time, kind))
    return [
        '<section class="behind" aria-labelledby="behind">',
        '<h2 id="behind">Why others are faster, and what we do about it</h2>',
        '<div class="split"><div><p class="big">MoE is not the fastest engine. When several people write, most of the gap has one cause: '
        "the pass with eight rows.</p>%s</div>" % picture,
        '<div><h3>How long one such pass takes</h3><p class="what">MoE 0.1.2 = 100. Shorter is better.</p>',
        '<ol class="lanes times">%s</ol>' % "".join(bars),
        '<p class="small">Measured on December 23 from the arrival of the tokens. Crucible has become faster since. The switches behind the two '
        "calculated bars are built and have never run on a device.</p></div></div>",
        '<ul class="reasons">%s</ul>' % "".join("<li>%s</li>" % front.inline(entry) for entry in front.list_entries(points[0])),
        '<p class="next">%s</p>' % front.inline(front.joined(parts[-1])),
        "</section>",
    ]


# --------------------------------------------------------------------------------------
# May I believe this?
# --------------------------------------------------------------------------------------

RUNS = re.compile(r"(\d[\d,]*) runs, (\d[\d,]*) requests")
PROGRAMS = re.compile(r"(\d[\d,]*), including (\d+) new")
REQUESTS_PER_SQUARE, STARTS_PER_SQUARE = 1000, 8
USERS = (1, 2, 4, 8)
FIELD = 44  # squares in a row


def simulations(readme):
    """{runs, requests, programs, new, starts} from the table of the README."""
    _, rows = front.only_table(readme, "### Simulations", README_FILE)
    values, out = [row[1] for row in rows], {}
    for pattern, names in ((RUNS, ("runs", "requests")), (PROGRAMS, ("programs", "new"))):
        found = [match for match in map(pattern.fullmatch, values) if match]
        if len(found) != 1:
            fail(README_FILE, "the picture of the checks does not find [%s] in the table of simulations" % " and ".join(names))
        out.update(zip(names, (int(number.replace(",", "")) for number in found[0].groups())))
    starts = [row for row in rows if row[0].startswith("Starts with pairs of switches")]
    if len(starts) != 1 or not re.fullmatch(r"\d[\d,]*", starts[0][1]):
        fail(README_FILE, "the picture of the checks does not find the starts in the table of simulations")
    out["starts"] = int(starts[0][1].replace(",", ""))
    if out["starts"] % len(USERS):
        fail(README_FILE, "the starts are not the same number for 1, 2, 4 and 8 users")
    return out


def field(squares, lit, label, name):
    """A field of small squares, the last ones lit."""
    step, size = 10, 7.6
    rows = (squares + FIELD - 1) // FIELD
    square = lambda index: '<rect x="%d" y="%d" width="%s" height="%s" rx="1.6"/>' % (  # noqa: E731
        index % FIELD * step, index // FIELD * step, size, size)
    plain = squares - lit
    full = plain // FIELD
    return (
        '<svg class="field" viewBox="0 0 %d %d" role="img" aria-label="%s"><defs><g id="%s">%s</g></defs>%s%s<g class="lit">%s</g></svg>'
        % (FIELD * step - 2, rows * step - 2, esc(label), name, "".join(square(index) for index in range(FIELD)),
           "".join('<use href="#%s" y="%d"/>' % (name, row * step) for row in range(full)),
           "".join(square(index) for index in range(full * FIELD, plain)), "".join(square(index) for index in range(plain, squares))))


def proof_section(readme, comparison, forecast):
    found, record = simulations(readme), track_record(comparison, forecast)
    if found["programs"] != 1789:
        fail("README.md", "the page says 1,705 programs were searched and 84 compared; that is of 1,789")
    if forecast is not None and "without a test of the kernel on the device, gave about a quarter." not in front.joined(forecast):
        fail(FORECAST_FILE, "the sentence on kernels that were only calculated is gone; the record of our calculations relies on it")
    groups = (("above", "gave more"), ("near", "came true"), ("part", "only a part"), ("none", "nothing or a loss"))
    record = dict(record, above=record["more"])
    dots, x = [], 0
    for key, label in groups:
        columns = (record[key] + 3) // 4
        cells = "".join('<circle cx="%d" cy="%d" r="7"/>' % (x + 8 + index // 4 * 20, 10 + index % 4 * 20) for index in range(record[key]))
        dots.append('<g class="%s">%s</g>' % (key, cells))
        x += columns * 20 + 22
    legend = "".join('<li class="%s"><svg aria-hidden="true" viewBox="0 0 14 14"><circle cx="7" cy="7" r="6"/></svg><strong>%d</strong> %s</li>'
                     % (key, record[key], label) for key, label in groups)
    number = "{:,d}".format
    requests = -(-found["requests"] // REQUESTS_PER_SQUARE)
    return [
        '<section class="proof" aria-labelledby="proof">',
        '<h2 id="proof">Why you may believe this page</h2>',
        '<div class="split record"><div><h3>We kept score of our own calculations</h3><p>%d times we calculated a gain first and measured it later. '
        "More than half brought less than we had calculated: in the median %d %% of the gain arrived. That is the mark on the dial above. Kernels that nobody had tried on the device "
        "before gave about a quarter, and most switches behind the numbers of %s are of that kind.</p></div>"
        % (record["count"], record["median"], esc(front.VERSION)),
        '<div><svg class="score" viewBox="0 0 %d 82" role="img" aria-label="%d dots, one for each calculation: %s.">%s</svg><ul class="keys">%s</ul>'
        '<p class="small">Came true: between two thirds and one and a half times the calculated gain.</p></div></div>'
        % (x - 24, record["count"], ", ".join("%d %s" % (record[key], label) for key, label in groups), "".join(dots), legend),
        '<h3 class="wide">What we could check without a GPU</h3>',
        "<p><strong>None of this says how fast MoE is.</strong> It was run on processors, to find what would crash or answer wrongly.</p>",
        '<div class="fields">',
        "<div>%s<h4>%s GPU programs</h4><p>One square each, the %d new ones in orange. We searched 1,705 of them for memory accesses that get in each other's way; the other 84 differ from those only in a cache hint. "
        "None was found with modeled inputs; not every access was reached.</p></div>"
        % (field(found["programs"], found["new"], "%s squares, %d of them orange." % (number(found["programs"]), found["new"]), "f1"),
           number(found["programs"]), found["new"]),
        "<div>%s<h4>%s requests</h4><p>A square is a thousand. In %s random runs of the server with a toy model, users came, left and ran out of memory. "
        "No answer was wrong.</p></div>"
        % (field(requests, 0, "%d squares." % requests, "f2"), number(found["requests"]), number(found["runs"])),
        "<div>%s<h4>%s starts</h4><p>A square is %d. Every pair of switches, for 1, 2, 4 and 8 users, on a driver that records the work and computes "
        "nothing. None failed.</p></div>"
        % (field(-(-found["starts"] // STARTS_PER_SQUARE), 0, "%d squares." % -(-found["starts"] // STARTS_PER_SQUARE), "f3"),
           number(found["starts"]), STARTS_PER_SQUARE),
        "</div>",
        '<p><a href="#checks">The tables, and what they do not show</a></p>',
        "</section>",
    ]


# --------------------------------------------------------------------------------------
# What this version repairs
# --------------------------------------------------------------------------------------

REPAIRS_HEADING = "## What %s repairs" % front.VERSION
REPAIRS_HEAD = ["Fault", "Who it concerned", "Since"]
NUMBER_WORDS = {4: "Four", 5: "Five", 6: "Six", 7: "Seven", 8: "Eight", 9: "Nine", 10: "Ten", 11: "Eleven", 12: "Twelve"}
FIRST = "the first version"
# The releases of CHANGELOG.md, oldest first; a test compares them.
RELEASES = ("0.1.0", "0.1.1", "0.1.2", "0.2.0", "0.2.1-rc.1", "0.2.2", "0.2.3", "0.2.4", "0.2.5", "0.2.6", "0.3.0", "0.3.1", "0.3.2", "0.3.3")
# (what a visitor does, what the column [Who it concerned] says then)
CONCERNS = (
    ("I keep conversations on disk", ("`--disk-",)),
    ("I ran moe tune", ("`moe tune`",)),
    ("Agents work in the background", ("`--background auto`",)),
    ("My client shows line numbers", ("`--copy-numbered`",)),
    ("I send pictures", ("`--vision`",)),
)
EVERYBODY = "everybody"


def faults(readme):
    """[{fault, who, since, index, concerns}]; concerns holds places in CONCERNS, or -1 for everybody."""
    head, body = front.only_table(readme, REPAIRS_HEADING, README_FILE)
    if head != REPAIRS_HEAD:
        fail(README_FILE, "the table of the repairs has other columns")
    if len(body) not in NUMBER_WORDS or "%s faults stand out" % NUMBER_WORDS[len(body)] not in front.section(readme, REPAIRS_HEADING, README_FILE):
        fail(README_FILE, "the text names another number of faults than the table, which has %d" % len(body))
    out = []
    for fault, who, since in body:
        version = RELEASES[0] if since == FIRST else since
        if version not in RELEASES[:-1]:
            fail(README_FILE, "a fault is there since [%s], which is no release before this one" % since)
        concerns = [-1] if who.startswith(EVERYBODY) else [at for at, (_, words) in enumerate(CONCERNS) if any(word in who for word in words)]
        if not concerns:
            fail(README_FILE, "nobody on the page is concerned by [%s]" % who)
        out.append({"fault": fault, "who": who, "since": since, "index": RELEASES.index(version), "concerns": concerns})
    return out


def repairs_section(readme):
    rows = faults(readme)
    last = len(RELEASES) - 1
    at = lambda index: front.percent(index, last)  # noqa: E731
    out = [
        '<section class="repairs" aria-labelledby="repairs">',
        '<h2 id="repairs">What %s repairs</h2>' % esc(front.VERSION),
        '<div class="opening"><p class="big">%s faults are gone. The oldest had been there since %s.</p>'
        % (NUMBER_WORDS[len(rows)], esc(min(rows, key=lambda row: row["index"])["since"])),
        "<p>Each line begins with the release that brought the fault and ends with the one that repairs it. That is read from the code of each "
        'version, not tried with it. <a href="%sCHANGELOG.md">Everything that changed</a></p></div>' % front.DOCS_URL,
        '<div id="repairs-app"></div>',
        '<ol class="faults">',
    ]
    for row in rows:
        dots = "".join('<circle class="%s" cx="%s" cy="50%%" r="%s"/>' % (
            "gone" if index == last else "had" if index >= row["index"] else "free", at(index), 6 if index in (row["index"], last) else 2.5)
            for index in range(len(RELEASES)))
        out.append(
            '<li data-who="%s"><p class="fault">%s</p><p class="who">%s</p><div class="life"><svg aria-hidden="true" focusable="false">'
            '<line class="had" x1="%s" x2="100%%" y1="50%%" y2="50%%"/>%s</svg><svg class="since" focusable="false"><text x="%s" y="1em"%s>since %s</text></svg></div></li>'
            % (" ".join(map(str, row["concerns"])), front.inline(row["fault"]), front.inline(row["who"]), at(row["index"]), dots,
               at(row["index"]), ' text-anchor="end"' if row["index"] * 4 > last * 3 else "", esc(row["since"])))
    return out + ["</ol>", "</section>"]
