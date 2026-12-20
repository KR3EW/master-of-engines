#!/usr/bin/env python3
"""Generates the two long structured corpus texts (long/02 and long/03).

Both texts are built from invented names and numbers with a fixed pseudo-random sequence, so
running this script again reproduces the files byte for byte. They exist to exercise long
contexts: later parts (weekly totals, the vessel index, the room lists) can only be predicted
from facts that appear thousands of tokens earlier.

Usage: python3 make_long_texts.py <corpus-directory>
"""

import sys
from pathlib import Path


class Lcg:
    """A fixed linear congruential generator (independent of the Python version)."""

    def __init__(self, seed: int) -> None:
        self.state = seed & 0xFFFFFFFFFFFFFFFF

    def next(self) -> int:
        self.state = (self.state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        return self.state >> 33

    def below(self, n: int) -> int:
        return self.next() % n

    def pick(self, items):
        return items[self.below(len(items))]


VESSELS = [
    "Silberreiher", "Anselma", "Kelby Trader", "Morgenwind", "Grey Heron", "Tannery Rose",
    "Velmar Star", "Nordlicht", "Carrow Light", "Elmstead Pride", "Oltmann", "Seven Bells",
]
CARGO = [
    ("gravel", 180, 420), ("timber", 90, 260), ("grain", 150, 380), ("road salt", 120, 300),
    ("scrap metal", 100, 340), ("fertiliser", 80, 240), ("cement", 140, 360), ("containers", 60, 200),
]
NOTES = [
    "Unloading finished without delay.",
    "Crane 2 out of service for forty minutes; work continued with crane 1.",
    "Pilot requested because of fog in the outer channel.",
    "Paperwork incomplete on arrival, corrected by the agent within the hour.",
    "Berth had to be cleared of ice before mooring.",
    "Draught checked twice; under-keel clearance was 0.6 m at low water.",
    "Night shift called in to finish before the tide.",
    "Minor damage to a fender reported and photographed.",
    "Customs inspection, no findings.",
    "Waited at anchor for a free berth.",
    "Crew change during the stay.",
    "Departure postponed by the harbour master because of wind above force 7.",
]
MONTHS = ["January", "February", "March"]
MONTH_DAYS = [31, 28, 31]


def logbook() -> str:
    rng = Lcg(20261220)
    lines = [
        "Harbour office logbook, first quarter",
        "",
        "Every arrival is entered with a running number. Weights are in tonnes. A summary follows",
        "after every tenth entry, and an index of all vessels closes the book.",
        "",
    ]
    per_vessel: dict[str, list[tuple[int, int]]] = {name: [] for name in VESSELS}
    per_cargo: dict[str, int] = {name: 0 for name, _, _ in CARGO}
    block: list[tuple[int, str, str, int]] = []
    day_of_year = 1
    total = 0
    entries = 120
    for number in range(1, entries + 1):
        day_of_year += rng.below(2)
        day_of_year = min(day_of_year, 90)
        month = 0
        day = day_of_year
        while day > MONTH_DAYS[month]:
            day -= MONTH_DAYS[month]
            month += 1
        vessel = rng.pick(VESSELS)
        cargo, low, high = rng.pick(CARGO)
        tonnes = low + rng.below((high - low) // 5 + 1) * 5
        berth = 1 + rng.below(6)
        hour = 5 + rng.below(16)
        minute = rng.below(12) * 5
        note = rng.pick(NOTES)
        previous = per_vessel[vessel]
        if previous:
            last_number, last_tonnes = previous[-1]
            back = f" Previous call: entry {last_number:03d} with {last_tonnes} t."
        else:
            back = " First call this quarter."
        lines.append(
            f"Entry {number:03d}. {day} {MONTHS[month]}, {hour:02d}:{minute:02d}. {vessel}, berth {berth}, "
            f"{tonnes} t of {cargo}. {note}{back}"
        )
        per_vessel[vessel].append((number, tonnes))
        per_cargo[cargo] += tonnes
        block.append((number, vessel, cargo, tonnes))
        total += tonnes
        if number % 10 == 0:
            block_total = sum(t for _, _, _, t in block)
            largest = max(block, key=lambda e: (e[3], -e[0]))
            names = sorted({v for _, v, _, _ in block})
            lines.append("")
            lines.append(f"Summary of entries {number - 9:03d} to {number:03d}")
            lines.append("Tonnage: " + " + ".join(str(t) for _, _, _, t in block) + f" = {block_total} t.")
            lines.append(
                f"Largest single cargo: {largest[3]} t of {largest[2]} ({largest[1]}, entry {largest[0]:03d})."
            )
            lines.append(f"Vessels in this period ({len(names)}): " + ", ".join(names) + ".")
            lines.append(f"Running total for the quarter: {total} t.")
            lines.append("")
            block = []

    lines.append("Index of vessels")
    lines.append("")
    for vessel in VESSELS:
        calls = per_vessel[vessel]
        if not calls:
            lines.append(f"{vessel}: no calls.")
            continue
        numbers = ", ".join(f"{n:03d}" for n, _ in calls)
        tonnes = sum(t for _, t in calls)
        lines.append(f"{vessel}: {len(calls)} calls (entries {numbers}), {tonnes} t in total.")
    lines.append("")
    lines.append("Tonnage by cargo")
    lines.append("")
    for cargo, _, _ in CARGO:
        lines.append(f"{cargo}: {per_cargo[cargo]} t")
    lines.append(f"all cargo: {total} t in {entries} entries")
    lines.append("")
    busiest = max(VESSELS, key=lambda v: (len(per_vessel[v]), -VESSELS.index(v)))
    heaviest = max(VESSELS, key=lambda v: (sum(t for _, t in per_vessel[v]), -VESSELS.index(v)))
    lines.append(
        f"The vessel with the most calls was {busiest} ({len(per_vessel[busiest])}); the largest total was "
        f"carried by {heaviest} ({sum(t for _, t in per_vessel[heaviest])} t)."
    )
    return "\n".join(lines) + "\n"


ROOMS = ["Werkstatt", "Lager Nord", "Lager Süd", "Büro", "Besprechungsraum", "Keller", "Empfang"]
THINGS = [
    "Akkuschrauber", "Stehleiter", "Schreibtisch", "Bürostuhl", "Regal", "Werkbank", "Monitor",
    "Drucker", "Feuerlöscher", "Handwagen", "Schraubstock", "Aktenschrank", "Tischlampe",
    "Verlängerungskabel", "Erste-Hilfe-Kasten", "Messschieber", "Kompressor", "Stapelkiste",
]
STATES = ["neu", "gut", "gebraucht", "reparaturbedürftig"]
REASONS = [
    "weil dort mehr Platz ist",
    "auf Wunsch der Werkstattleitung",
    "wegen der Renovierung",
    "damit der Fluchtweg frei bleibt",
    "weil das Gerät dort häufiger gebraucht wird",
    "bis die Reparatur abgeschlossen ist",
    "als Ersatz für ein ausgefallenes Stück",
]


def inventory() -> str:
    rng = Lcg(1871)
    lines = [
        "# Inventarverzeichnis und Umzugsprotokoll",
        "",
        "Stand vor dem Umzug. Jeder Gegenstand hat eine Nummer, die sich nicht ändert. Das Protokoll im zweiten",
        "Teil hält jede Bewegung fest; der dritte Teil zeigt den Stand danach.",
        "",
        "## Teil 1: Bestand vor dem Umzug",
        "",
        "| Nr. | Gegenstand | Raum | Zustand | Anschaffung |",
        "|---|---|---|---|---:|",
    ]
    items = []
    for index in range(1, 111):
        thing = rng.pick(THINGS)
        room = rng.pick(ROOMS)
        state = rng.pick(STATES)
        year = 2009 + rng.below(16)
        ident = f"INV-{index:04d}"
        items.append({"id": ident, "thing": thing, "room": room, "state": state, "year": year, "moves": 0})
        lines.append(f"| {ident} | {thing} | {room} | {state} | {year} |")
    lines += ["", "Bestand je Raum vor dem Umzug:", ""]
    for room in ROOMS:
        count = sum(1 for item in items if item["room"] == room)
        lines.append(f"- {room}: {count} Gegenstände")
    lines += ["", "## Teil 2: Umzugsprotokoll", ""]

    for step in range(1, 91):
        item = rng.pick(items)
        targets = [room for room in ROOMS if room != item["room"]]
        target = rng.pick(targets)
        reason = rng.pick(REASONS)
        again = ""
        if item["moves"] > 0:
            again = f" Das ist bereits die {item['moves'] + 1}. Bewegung dieses Gegenstands."
        lines.append(
            f"{step}. {item['thing']} {item['id']} (Zustand: {item['state']}, Anschaffung {item['year']}) "
            f"kommt von {item['room']} nach {target}, {reason}.{again}"
        )
        item["room"] = target
        item["moves"] += 1
        if step % 15 == 0:
            lines.append("")
            lines.append(f"Zwischenstand nach {step} Bewegungen:")
            for room in ROOMS:
                count = sum(1 for entry in items if entry["room"] == room)
                lines.append(f"- {room}: {count}")
            lines.append("")

    lines += ["", "## Teil 3: Bestand nach dem Umzug", ""]
    for room in ROOMS:
        here = [item for item in items if item["room"] == room]
        lines.append(f"### {room} ({len(here)} Gegenstände)")
        lines.append("")
        for item in here:
            moved = "nicht bewegt" if item["moves"] == 0 else f"{item['moves']}-mal bewegt"
            lines.append(f"- {item['id']} {item['thing']}, {item['state']}, {moved}")
        lines.append("")
    unmoved = sum(1 for item in items if item["moves"] == 0)
    most = max(items, key=lambda item: (item["moves"], item["id"]))
    repairs = [item for item in items if item["state"] == "reparaturbedürftig"]
    lines.append("## Auswertung")
    lines.append("")
    lines.append(f"- Gegenstände insgesamt: {len(items)}")
    lines.append(f"- davon nicht bewegt: {unmoved}")
    lines.append(f"- am häufigsten bewegt: {most['id']} ({most['thing']}), {most['moves']}-mal")
    lines.append(f"- reparaturbedürftig: {len(repairs)}, und zwar " + ", ".join(str(item["id"]) for item in repairs))
    oldest = min(items, key=lambda item: (item["year"], item["id"]))
    lines.append(f"- ältester Gegenstand: {oldest['id']} ({oldest['thing']}, {oldest['year']}), jetzt in {oldest['room']}")
    return "\n".join(lines) + "\n"


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        return 2
    corpus = Path(sys.argv[1])
    (corpus / "long").mkdir(parents=True, exist_ok=True)
    (corpus / "long" / "02-logbook.txt").write_text(logbook(), encoding="utf-8")
    (corpus / "long" / "03-inventar.md").write_text(inventory(), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
