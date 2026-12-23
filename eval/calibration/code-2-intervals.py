"""Merge overlapping bookings and report the free time between them."""
from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta


@dataclass(frozen=True, order=True)
class Booking:
    start: datetime
    end: datetime
    room: str = ""

    def __post_init__(self) -> None:
        if self.end <= self.start:
            raise ValueError(f"booking ends before it starts: {self.start:%H:%M}")


def merge(bookings: list[Booking], gap: timedelta = timedelta(0)) -> list[Booking]:
    """Joins bookings that overlap or lie at most `gap` apart."""
    merged: list[Booking] = []
    for b in sorted(bookings):
        if merged and b.start - merged[-1].end <= gap:
            last = merged[-1]
            merged[-1] = Booking(last.start, max(last.end, b.end), last.room)
        else:
            merged.append(b)
    return merged


def free(bookings: list[Booking], day_start: datetime, day_end: datetime):
    cursor = day_start
    for b in merge(bookings):
        if b.start > cursor:
            yield cursor, min(b.start, day_end)
        cursor = max(cursor, b.end)
        if cursor >= day_end:
            return
    if cursor < day_end:
        yield cursor, day_end


def load(path: str) -> list[Booking]:
    with open(path, newline="", encoding="utf-8") as f:
        return [
            Booking(datetime.fromisoformat(r["start"]), datetime.fromisoformat(r["end"]), r["room"])
            for r in csv.DictReader(f)
        ]


if __name__ == "__main__":
    items = load(sys.argv[1])
    day = min(items).start.replace(hour=8, minute=0)
    for a, b in free(items, day, day + timedelta(hours=10)):
        print(f"{a:%H:%M} - {b:%H:%M}  ({(b - a).seconds // 60} min)")
