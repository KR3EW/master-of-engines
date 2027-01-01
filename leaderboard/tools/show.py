"""The parts of the page a visitor can play with: the race, the newer versions, the feel of a speed, the pictures.

Standard library only. Every number is read from the tables of docs/comparison.md, docs/expected-speed.md and README.md.
The page is complete without scripts: each part is a chart or a picture first, and site.js makes it move. Measured and
calculated values never share a chart: the race has a switch, and what is calculated is hatched and says so.
"""

import json
import re

import front
from front import COMPARISON_FILE, FORECAST_FILE, OWN_ENGINE, README_FILE, esc, fail

NEWER_HEADING = "## Newer versions: calculated, not measured"
RANGE = re.compile(r"(?:(up to) )?(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?: to (\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?))?(?: \([^()]*\))?")
# (row of the speed table, short name, amount of work in one race, what is counted)
RACE = (
    ("Reasoning before prose, after 18k tokens", "Prose task", 500, "tokens written"),
    ("Reasoning before code, after 18k tokens", "Code task", 500, "tokens written"),
    ("Editing a file", "Edit a file", 500, "tokens written"),
    ("Reading 8k tokens", "Read a long prompt", 8192, "tokens read"),
    ("4 users, together", "Four people", 2000, "tokens written, all four together"),
    ("8 users, together", "Eight people", 4000, "tokens written, all eight together"),
)
# (row of the first table of the forecast, name, language of the sample, characters in a token)
FEEL = (
    ("Writing free English prose, one user", "English prose", "prose-en", 4.6),
    ("Writing free German prose, one user", "German prose", "prose-de", 3.2),
    ("Writing code, one user", "Code", "code", 3.6),
    ("Editing a file, one user", "Editing a file", "edit", 3.6),
)
SAMPLES = {
    "prose-en": "The harbour wakes before the town does. A single lamp swings above the ice house, and under it the first crates "
                "are counted twice, once aloud and once by hand. Nobody hurries. The boats that came in at night are already "
                "asleep again, their ropes creaking in a rhythm the gulls seem to know. When the sun finally clears the "
                "breakwater, the water turns from slate to copper, and someone puts the kettle on.",
    "prose-de": "Der Hafen wacht vor der Stadt auf. Über dem Eishaus schaukelt eine einzelne Lampe, und darunter werden die ersten "
                "Kisten zweimal gezählt, einmal laut und einmal von Hand. Niemand hat es eilig. Die Boote der Nacht schlafen "
                "schon wieder, ihre Taue knarren in einem Takt, den die Möwen zu kennen scheinen. Als die Sonne endlich über die "
                "Mole steigt, wird das Wasser von Schiefer zu Kupfer, und irgendwo setzt jemand Kaffee auf.",
    "code": "def merge(ranges):\n    \"\"\"Join ranges that touch or overlap.\"\"\"\n    out = []\n    for start, end in sorted(ranges):\n"
            "        if out and start <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], end)\n        else:\n"
            "            out.append([start, end])\n    return [tuple(r) for r in out]\n\n\ndef gaps(ranges, low, high):\n"
            "    \"\"\"What the ranges leave free between low and high.\"\"\"\n    free, at = [], low\n"
            "    for start, end in merge(ranges):\n        if start > at:\n            free.append((at, start))\n"
            "        at = max(at, end)\n    if at < high:\n        free.append((at, high))\n    return free\n",
}
SAMPLES["edit"] = SAMPLES["code"].replace("ranges", "spans").replace("out", "joined")


def amount(text):
    return float(text.replace(",", ""))


def span(content, source, label):
    """(low, high, text) of a calculated cell, None for no value."""
    if content in ("–", "no value", "not calculated"):
        return None
    match = RANGE.fullmatch(content)
    if match is None:
        fail(source, "row [%s]: [%s] is no value the page knows" % (label, content))
    low = amount(match.group(2))
    high = amount(match.group(3)) if match.group(3) else low
    if high < low:
        fail(source, "row [%s]: the range [%s] runs backwards" % (label, content))
    return low, high, content


OLDER = " §"


def newer(text):
    """(engines with their versions, {row: [span or None]}) of the table of newer versions."""
    head, body = front.only_table(text, NEWER_HEADING, COMPARISON_FILE)
    if not head[1].startswith(OWN_ENGINE) or len(set(head)) != len(head):
        fail(COMPARISON_FILE, "the table of newer versions does not begin with our own engine")
    return head[1:], {row[0]: [span(cell.replace(OLDER, ""), COMPARISON_FILE, row[0]) for cell in row[1:]] for row in body}


def older(text):
    """{(row, engine with its version)} of the values that are those of an older version."""
    head, body = front.only_table(text, NEWER_HEADING, COMPARISON_FILE)
    return {(row[0], name) for row in body for name, cell in zip(head[1:], row[1:]) if cell.endswith(OLDER)}


def measured(text):
    head, body = front.only_table(text, front.SPEED_HEADING, COMPARISON_FILE)
    wanted = {row[0] for row in RACE} | {row[0] for row in NEWER_CHARTS}
    return {row[0]: front.speed_values(head, row) for row in body if row[0] in wanted}


def feel(forecast):
    """[(name, sample, characters in a token, [(label, low, high, text)])] from the first table of the forecast."""
    table = next((part.split("\n") for part in front.blocks(forecast) if part.startswith("|")), None)
    if table is None:
        fail(FORECAST_FILE, "there is no table")
    head, body = front.table_cells(table, FORECAST_FILE)
    out = []
    for label, name, sample, size in FEEL:
        rows = [row for row in body if row[0] == label]
        if len(rows) != 1:
            return []
        cells = [(title, span(cell, FORECAST_FILE, label)) for title, cell in zip(head[1:], rows[0][1:])]
        out.append((name, sample, size, [(title,) + value for title, value in cells if value]))
    return out


def data(comparison, forecast):
    """What site.js needs, as one JSON text that cannot close its element."""
    rows, (names, now), old_ones = measured(comparison), newer(comparison), older(comparison)
    races = []
    for label, short, work, unit in RACE:
        if label not in rows:
            fail(COMPARISON_FILE, "the race needs the row [%s]" % label)
        lanes = [{"name": entry["name"], "own": entry["own"], "low": entry["value"], "high": entry["value"], "text": entry["text"],
                  "mark": entry["mark"]} for entry in rows[label] if entry["value"] is not None and entry["kind"] != "calculated"]
        later = [{"name": name, "own": name.startswith(OWN_ENGINE), "low": value[0], "high": value[1], "text": value[2],
                  "mark": OLDER.strip() if (label, name) in old_ones else "",
                  "about": not any(old["name"] == name.rsplit(" ", 1)[0] and old["low"] == value[0] == value[1] for old in lanes)}
                 for name, value in zip(names, now.get(label, [])) if value]
        races.append({"task": short, "row": label, "work": work, "unit": unit, "measured": lanes, "newer": later})
    speeds = [{"name": name, "sample": SAMPLES[sample], "code": sample in ("code", "edit"), "size": size,
               "rates": [{"label": title, "low": low, "high": high, "text": text} for title, low, high, text in rates]}
              for name, sample, size, rates in feel(forecast or "")] if forecast else []
    text = json.dumps({"races": races, "feel": speeds, "version": front.VERSION}, ensure_ascii=False, separators=(",", ":"))
    return text.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")


def race_section(comparison):
    """Without a script this shows the first race as a finished chart: the newest versions, calculated."""
    label, _, _, _ = RACE[0]
    (names, now), old_ones = newer(comparison), older(comparison)
    lanes = sorted(((name, value, (label, name) in old_ones) for name, value in zip(names, now[label]) if value),
                   key=lambda lane: -(lane[1][0] + lane[1][1]))
    longest = max(value[0] + value[1] for _, value, _ in lanes)
    out = [
        '<section class="race" aria-labelledby="race"><div class="inside">',
        '<div class="say"><h2 id="race">Watch them write</h2>',
        "<p>Every lane runs in real time, with the newest version of each engine on the same mini PC. <strong>Calculated, not "
        "measured.</strong> Pick a task and start it.</p></div>",
        '<div id="race-app">',
        '<p class="race-note">%s: newest versions, calculated and not measured, tokens per second.</p>' % esc(label),
        '<ol class="lanes calculated">',
    ]
    for name, value, old in lanes:
        out.append(
            '<li%s><span class="who">%s%s</span><svg class="track" aria-hidden="true" focusable="false"><rect class="fill" width="%s" '
            'height="100%%"/></svg><span class="rate">%s</span></li>'
            % (' class="own"' if name.startswith(OWN_ENGINE) else "", esc(name), " <i>§</i>" if old else "",
               front.percent(value[0] + value[1], longest), esc(value[2])))
    out += [
        "</ol></div>",
        '<p class="small">A range runs at its middle. § is an older version, measured on December 23, and not ranked: nobody reported a gain '
        'for that task. ‡ and * are not ranked either. <a href="#newer-versions">Where the numbers come from</a></p>',
        "</div></section>",
    ]
    return out


NEWER_CHARTS = (
    ("Reasoning before prose, after 18k tokens", "Prose task"), ("Reasoning before code, after 18k tokens", "Code task"), ("Editing a file", "Editing a file"),
    ("Reading 18k tokens", "Reading 18k tokens"), ("4 users, together", "Four people"), ("8 users, together", "Eight people"),
)


def newer_section(comparison):
    """From the measurement of December to the calculation of today, one line for each engine."""
    (names, now), old_ones = newer(comparison), older(comparison)
    then = measured(comparison)
    out = [
        '<section class="newer" aria-labelledby="newer">',
        '<h2 id="newer">Where every engine stands today</h2>',
        '<div class="opening"><p><strong>Calculated, not measured.</strong> A full dot is what we measured on December 23. The ring is what the '
        "newest version may reach. MoE should edit files 16 to 51 % faster than the version we measured and serve eight people 38 to 46 % "
        "faster. Of 54 such calculations, the device later gave 77 % of the gain in the median.</p><p>MoE is not the fastest engine: with one user most of the others write faster. We have no machine to check it at the "
        'moment. <a href="#newer-versions">Where each gain comes from</a></p></div>',
        '<div class="moves">',
    ]
    for label, title in NEWER_CHARTS:
        if label not in now or label not in then:
            fail(COMPARISON_FILE, "the chart of newer versions needs the row [%s]" % label)
        before = {entry["name"]: entry for entry in then[label] if entry["kind"] != "calculated"}
        lines = []
        for name, value in zip(names, now[label]):
            engine = name.rsplit(" ", 1)[0]
            old = before.get(engine) or next((entry for entry in before.values() if engine == "MoE" and entry["own"] and entry["value"]), None)
            if value is None:
                continue
            if old is None or not old["value"]:
                fail(COMPARISON_FILE, "row [%s]: [%s] has a calculated value, but no measured one to start from" % (label, name))
            if (label, name) in old_ones and (value[0], value[1]) != (old["value"], old["value"]):
                fail(COMPARISON_FILE, "row [%s]: [%s] is marked as an older version, but is not what we measured" % (label, name))
            lines.append((name, engine == "MoE", old["value"], old["text"], value))
        if not any(line[1] for line in lines):
            fail(COMPARISON_FILE, "row [%s]: our own engine is missing" % label)
        longest = max(value[1] for _, _, _, _, value in lines) * 1.04
        lines.sort(key=lambda line: -(line[4][0] + line[4][1]))
        out += ['<div class="move"><h3>%s</h3><p class="what">Tokens per second, from zero</p><ol>' % esc(title)]
        for name, own, old, old_text, (low, high, text) in lines:
            at = lambda value: front.percent(value, longest)  # noqa: E731
            same = low == high == old
            ring = "" if same else '<line class="way" x1="%s" x2="%s" y1="50%%" y2="50%%"/>' % (at(old), at((low + high) / 2)) + (
                '<line class="reach" x1="%s" x2="%s" y1="50%%" y2="50%%"/>' % (at(low), at(high)) if high > low else "") + (
                '<circle class="ring" cx="%s" cy="50%%" r="6"/>' % at((low + high) / 2))
            out.append(
                '<li%s><span class="who">%s</span><svg class="slide" aria-hidden="true" focusable="false"><line class="base" x1="0" x2="100%%" '
                'y1="50%%" y2="50%%"/>%s<circle class="dot" cx="%s" cy="50%%" r="5"/></svg><span class="rate">%s</span></li>'
                % (' class="own"' if own else "", esc(name), ring, at(old),
                   "%s, %s" % (esc(old_text), "older version" if (label, name) in old_ones else "measured, same version") if same else "%s → %s" % (esc(old_text), esc(text))))
        out.append("</ol></div>")
    return out + ["</div>", "</section>"]


def feel_section(forecast):
    rows = feel(forecast)
    if not rows:
        return []
    out = [
        '<section class="feel" aria-labelledby="feel"><div class="inside">',
        '<div class="say"><h2 id="feel">What does that feel like?</h2>',
        "<p>Expected speed of MoE %s when it writes. <strong>Calculated, not measured,</strong> and it can turn out lower. The text appears as "
        "fast as the numbers say.</p></div>" % esc(front.VERSION),
        '<div id="feel-app"><dl class="rates">',
    ]
    for name, _, _, rates in rows:
        out.append("<div><dt>%s</dt><dd>%s</dd></div>" % (esc(name), ", ".join(
            "%s <small>%s</small>" % (esc(text), esc(title)) for title, _, _, text in rates)))
    return out + ["</dl></div>", '<p class="small"><a href="#expected">All rows, and how they were calculated</a></p>', "</div></section>"]


# --------------------------------------------------------------------------------------
# Pictures
# --------------------------------------------------------------------------------------

PLAN_ROW = "Built-in profile, normal start"
MACHINE_GB = 128


def planned_memory(readme):
    _, rows = front.only_table(readme, "### Planned memory", README_FILE)
    found = [row for row in rows if row[0] == PLAN_ROW]
    if len(found) != 1:
        fail(README_FILE, "the picture of the memory needs the row [%s]" % PLAN_ROW)
    return float(found[0][1])


def token_boxes():
    """A guess of three tokens, two of them right."""
    words = (("The", "done"), ("model", "done"), ("checks", "yes"), ("every", "yes"), ("cat", "no"), ("guess", "new"))
    out, x = [], 0
    for word, kind in words:
        width = 26 + 10.5 * len(word)
        out.append('<g class="tok %s"><rect x="%.1f" y="42" width="%.1f" height="44" rx="6"/><text x="%.1f" y="70">%s</text></g>'
                   % (kind, x, width, x + width / 2, word))
        x += width + 8
    return "".join(out), x - 8


def pictures_section(readme):
    planned = planned_memory(readme)
    boxes, width = token_boxes()
    def ten(y, computed):
        return "".join('<rect x="%d" y="%d" width="24" height="24" rx="5"%s/>' % (n * 32, y, ' class="on"' if n < computed else ' class="off"')
                       for n in range(front.EXPERTS_PER_TOKEN))

    cells = ('<text class="cap hot" x="0" y="14">MoE</text>%s<text class="cap" x="0" y="82">an engine that skips up to half of them</text>%s'
             % (ten(24, front.EXPERTS_PER_TOKEN), ten(92, front.EXPERTS_PER_TOKEN // 2)))
    layers = "".join('<rect class="paper" x="%d" y="%d" width="84" height="92" rx="6"/>' % (2 + 13 * n, 2 + 11 * n) for n in range(3))
    share = planned / MACHINE_GB
    return [
        '<section class="works" aria-labelledby="works">',
        '<h2 id="works">What happens inside, in four pictures</h2>',
        '<div class="work wide"><svg viewBox="0 0 %d 124" role="img" aria-label="Six tokens. Two are written, two guesses are accepted, one guess is '
        'struck out and replaced.">%s<text class="cap" x="0" y="24">written</text><text class="cap hot" x="158" y="24">guessed ahead, then checked</text>'
        '<path class="arrow" d="M%.1f 98v12h72v-10"/></svg>'
        "<div><h3>It guesses ahead, and the model checks every token</h3><p>A small draft head that ships with the model proposes the next tokens. "
        "The full model then reads them in one go. What is right stays, what is wrong is replaced before you see it.</p></div></div>"
        % (width + 2, boxes, width - 130),
        '<div class="work"><svg viewBox="0 0 314 120" role="img" aria-label="Ten squares, all filled, above ten squares of which five are filled.">%s</svg>'
        "<div><h3>All ten experts, every time</h3><p>For every token the model picks ten of %d experts. MoE computes all ten. Leaving some out is "
        "faster, and we do not do it.</p></div></div>" % (cells, front.EXPERTS),
        '<div class="work"><svg viewBox="0 0 314 120" role="img" aria-label="Published files, an arrow, and one packed block.">%s'
        '<path class="arrow" d="M136 62h42m-11-11 11 11-11 11"/><rect class="on" x="204" y="12" width="104" height="98" rx="8"/>'
        '<text class="in" x="256" y="67">packed</text></svg>'
        "<div><h3>The vendor's files, packed at home</h3><p>63 GB come straight from the model vendor. Your machine packs them itself, so there is no "
        "converted download you have to trust.</p></div></div>" % layers,
        '<div class="work wide memory"><svg viewBox="0 0 640 96" role="img" aria-label="Of %d GB of memory, the plan of a normal start takes %.1f GB.">'
        '<rect class="all" x="1" y="18" width="638" height="46" rx="8"/><rect class="used" x="1" y="18" width="%.1f" height="46" rx="8"/>'
        '<text x="16" y="47" class="in">%.1f GB for MoE</text><text x="%.1f" y="47">%.1f GB left</text>'
        '<text class="cap" x="0" y="88">0</text><text class="cap end" x="640" y="88">%d GB</text></svg>'
        "<div><h3>It asks before it takes</h3><p>Memory is planned before the model is loaded, and a start that does not fit is refused. This is the "
        "plan of a normal start with the built-in profile, not a measurement.</p></div></div>"
        % (MACHINE_GB, planned, 638 * share, planned, 638 * share + 18, MACHINE_GB - planned, MACHINE_GB),
        "</section>",
    ]
