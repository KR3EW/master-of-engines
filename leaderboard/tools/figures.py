"""Checks the numbers of the page before it is built: the tables in docs/ against docs/speed-0.3.3.json, and the README against docs/.

Standard library only. The page shows nothing of its own: show.py and story.py read the tables, and this module makes sure that the tables are
what was calculated. A number that differs stops the build.
"""

import json
import re

import front
import story
from front import COMPARISON_FILE, FORECAST_FILE, README_FILE, amount, fail

SPEED_HEADING = "## Speed (calculated, not measured)"
SCENARIO_HEADING = "### Reading 8k tokens: three uncertain scenarios"
NEWER_HEADING = "## Newer versions: calculated, not measured"
# column of a table in the forecast -> (field of the file, value in it); None: the last measurement
COLUMNS = {
    "Last measurement": None,
    "Out of the box": ("out_of_the_box", "calculated"),
    "`serve.sh`, same tokens only": ("serve_sh_same_tokens", "calculated"),
    "`serve.sh` as it is": ("serve_sh", "calculated"),
    "`serve.sh`": ("serve_sh_same_tokens", "calculated"),
    "Expected with `serve.sh`": ("serve_sh", "expected"),
}
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def numbers(text):
    return [amount(found) for found in NUMBER.findall(text)]


def near(shown, value, unit="tokens per second", steps=0.5):
    """Whether a rounded number stands for this value: whole numbers, from 1,000 on and for times whole tens."""
    step = 10 if shown >= 1000 or unit == "ms" else 1
    return value is not None and abs(shown - value) <= step * steps + 0.051


def parse(text):
    """The published file; it must not hold more than what may be public."""
    name = front.FIGURES_FILE
    try:
        found = json.loads(text)
    except ValueError:
        fail(name, "this is no JSON")
    if found.get("version") != front.VERSION:
        fail(name, "it is about another version than the page")

    def walk(value):
        if isinstance(value, dict):
            if not str(value.get("source", "https://")).startswith("https://"):
                fail(name, "a source is no public address")
            value = list(value.values())
        if isinstance(value, list):
            for item in value:
                walk(item)

    walk(found)
    return found


def check_speed_tables(rows, forecast):
    """Every cell of the tables on the expected speed and on the first word. rows: {label: entry of the file}."""
    seen = set()
    text = front.section(forecast, SPEED_HEADING, FORECAST_FILE)
    for block in front.blocks(text):
        if not block.startswith("|"):
            continue
        head, body = front.table_cells(block.split("\n"), FORECAST_FILE)
        if "Out of the box" not in head:
            continue
        for row in body:
            label = re.sub(r", from (the first word|sending)$", "", row[0])
            if label not in rows:
                fail(FORECAST_FILE, "row [%s] is not in the file with the numbers" % row[0])
            entry = rows[label]
            seen.add(label)
            for title, cell in zip(head[1:], row[1:]):
                if title not in COLUMNS:
                    fail(FORECAST_FILE, "the column [%s] is not known" % title)
                if not right(entry, COLUMNS[title], cell):
                    fail(FORECAST_FILE, "row [%s], column [%s]: [%s] is not what was calculated" % (row[0], title, cell))
    missing = {label for label, entry in rows.items() if label not in seen and not label.startswith("Reasoning before")}
    if missing:
        fail(FORECAST_FILE, "a row of the file with the numbers is missing: [%s]" % sorted(missing)[0])


def right(entry, field, cell):
    found = numbers(cell)
    if field is None:
        if cell == "never measured":
            return entry["measured"] is None
        return (entry["measured"] is not None and bool(found) and found[0] == entry["measured"]
                and (len(found) == 1 or near(found[1], entry["base"], entry["unit"])))
    values = entry.get(field[0])
    if field == ("serve_sh", "expected") and values is None:
        values = entry.get("serve_sh_same_tokens")
    if cell == "no value":
        return values is None or values[field[1]] is None
    if values is None or not found or len(found) not in (1, 3):
        return False
    wanted = [values[field[1]]] + [values["low"], values["high"]] * (len(found) == 3)
    return all(near(shown, value, entry["unit"]) for shown, value in zip(found, wanted))


def check_scenarios(rows, forecast):
    _, body = front.only_table(forecast, SCENARIO_HEADING, FORECAST_FILE)
    reading = rows["Reading 8k tokens"]
    for row, field in zip(body, ("low", "calculated", "high")):
        for cell, start in zip(row[1:], ("serve_sh_same_tokens", "serve_sh")):
            if not near(amount(cell), reading[start][field]):
                fail(FORECAST_FILE, "row [%s]: [%s] is not what was calculated" % (row[0], cell))


def check_part_table(rows, forecast):
    _, body = front.only_table(forecast, story.PART_HEADING, FORECAST_FILE)
    for label, base, _, full, expected in body:
        entry = rows.get(label)
        if entry is None:
            fail(FORECAST_FILE, "row [%s] is not in the file with the numbers" % label)
        top = entry.get("serve_sh") or entry["out_of_the_box"]
        if entry["measured"] is None:
            fine = base == story.NEVER and [near(a, b) for a, b in zip(numbers(full), (top["low"], top["high"]))] == [True, True] and expected == "no value"
        else:
            fine = amount(base) == entry["measured"] and near(amount(full), top["calculated"]) and near(amount(expected), top["expected"])
        if not fine:
            fail(FORECAST_FILE, "row [%s] of the partly arrived gains is not what was calculated" % label)


def check_comparison(found, rows, comparison):
    head, body = front.only_table(comparison, NEWER_HEADING, COMPARISON_FILE)
    cells = {(cell["engine"], cell["row"]): cell for cell in found["other_engines"]["cells"]}
    for row in body:
        entry = rows[row[0]]
        low, high = entry["out_of_the_box"]["calculated"], (entry.get("serve_sh") or entry["out_of_the_box"])["calculated"]
        shown = numbers(row[1])
        if not shown or not near(shown[0], low) or not near(shown[-1], high):
            fail(COMPARISON_FILE, "row [%s]: [%s] is not what was calculated for our own engine" % (row[0], row[1]))
        for name, cell in zip(head[2:], row[2:]):
            source = cells.pop((name, row[0]), None)
            if source is None or source["cell"] != cell:
                fail(COMPARISON_FILE, "row [%s], column [%s]: [%s] is not in the file with the numbers" % (row[0], name, cell))
            values = [way["value"] for way in source["from"]]
            # One unit of the last digit is left: the table rounds downwards for some of them.
            shown = numbers(cell)
            if values and not (near(shown[0], min(values), steps=1) and (len(shown) == 1 or near(shown[-1], max(values), steps=1))):
                fail(COMPARISON_FILE, "row [%s], column [%s]: [%s] does not follow from its gains" % (row[0], name, cell))
    if cells:
        fail(COMPARISON_FILE, "the table of newer versions lacks cells the file with the numbers has")
    head, body = front.only_table(comparison, story.ROUND_HEADING, COMPARISON_FILE)
    measured = {row["row"]: row["values"] for row in found["whole_round_measured"]["rows"]}
    for row in body:
        shown = {name.replace(" \\*", ""): numbers(cell)[0] for name, cell in zip(head[1:], row[1:]) if cell != front.NOT_MEASURED}
        if shown != measured.get(row[0]):
            fail(COMPARISON_FILE, "row [%s] is not what was measured" % row[0])
    if [list(entry) for entry in story.pass_times(comparison)] != found["pass_with_eight_users"]:
        fail(COMPARISON_FILE, "the times of a pass are not those of the file with the numbers")


def check(text, comparison, forecast):
    """The tables of both documents against the file."""
    found = parse(text)
    rows = {entry["row"]: entry for entry in found["moe"]}
    if story.track_record(comparison, forecast) != found["record"] or found["dial"]["median_share"] * 100 != found["record"]["median"]:
        fail(front.FIGURES_FILE, "the record of our calculations is not that of the documents")
    check_speed_tables(rows, forecast)
    check_scenarios(rows, forecast)
    check_part_table(rows, forecast)
    check_comparison(found, rows, comparison)


def check_readme(readme, verification):
    """The checks in the README are those of the report."""
    report = front.joined(verification)
    found = story.simulations(readme)
    runs = re.findall(r"\| (\d[\d,]*), from seed [\d,]+ \| (\d[\d,]*) \|", report)
    sums = [sum(int(pair[at].replace(",", "")) for pair in runs) for at in (0, 1)]
    plain = "{:,d}".format
    for name, fine in (
        ("runs", sums[0] == found["runs"]), ("requests", sums[1] == found["requests"]),
        ("programs", "The device profile lists %s modules" % plain(found["programs"]) in report), ("new", ", %d new, and" % found["new"] in report),
        ("starts", "| Total | %s |" % plain(found["starts"]) in report),
    ):
        if not fine:
            fail(README_FILE, "the number of %s is not that of the verification report" % name)
    plans = [[float(cell.replace(",", "")) / 1e9 for cell in pair] for pair in re.findall(r"\| (\d{2},\d{3},\d{3},\d{3}) \| (\d{2},\d{3},\d{3},\d{3}) \|", report)]
    _, body = front.only_table(readme, "### Planned memory", README_FILE)
    if [row[1:3] for row in body] != [["%.2f" % value for value in plan] for plan in plans]:
        fail(README_FILE, "the planned memory is not that of the verification report")
