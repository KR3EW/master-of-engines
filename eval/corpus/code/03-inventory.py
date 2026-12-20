"""A small inventory model with stock movements and a reorder report.

The module keeps everything in memory. It is meant as the core of a command line tool; reading
and writing files is left to the caller.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Iterable


class InventoryError(Exception):
    """Raised when a movement cannot be applied."""


@dataclass(frozen=True)
class Movement:
    day: date
    sku: str
    quantity: int  # positive: goods received, negative: goods issued
    note: str = ""


@dataclass
class Item:
    sku: str
    name: str
    reorder_level: int
    reorder_quantity: int
    on_hand: int = 0
    history: list[Movement] = field(default_factory=list)

    def apply(self, movement: Movement) -> None:
        if movement.sku != self.sku:
            raise InventoryError(f"movement for {movement.sku} applied to {self.sku}")
        if self.on_hand + movement.quantity < 0:
            raise InventoryError(
                f"{self.sku}: cannot issue {-movement.quantity}, only {self.on_hand} on hand"
            )
        self.on_hand += movement.quantity
        self.history.append(movement)

    @property
    def needs_reorder(self) -> bool:
        return self.on_hand <= self.reorder_level


class Inventory:
    def __init__(self) -> None:
        self._items: dict[str, Item] = {}

    def add_item(self, item: Item) -> None:
        if item.sku in self._items:
            raise InventoryError(f"duplicate SKU {item.sku}")
        self._items[item.sku] = item

    def get(self, sku: str) -> Item:
        try:
            return self._items[sku]
        except KeyError:
            raise InventoryError(f"unknown SKU {sku}") from None

    def apply_all(self, movements: Iterable[Movement]) -> list[tuple[Movement, str]]:
        """Applies movements in date order and returns those that failed, with the reason."""
        rejected: list[tuple[Movement, str]] = []
        for movement in sorted(movements, key=lambda m: (m.day, m.sku)):
            try:
                self.get(movement.sku).apply(movement)
            except InventoryError as error:
                rejected.append((movement, str(error)))
        return rejected

    def reorder_report(self) -> list[dict[str, object]]:
        """Items at or below their reorder level, most urgent first."""
        rows = [
            {
                "sku": item.sku,
                "name": item.name,
                "on_hand": item.on_hand,
                "shortfall": item.reorder_level - item.on_hand,
                "order": item.reorder_quantity,
            }
            for item in self._items.values()
            if item.needs_reorder
        ]
        rows.sort(key=lambda row: (-row["shortfall"], row["sku"]))
        return rows

    def turnover(self, sku: str, start: date, end: date) -> int:
        """Total quantity issued between two dates, both inclusive."""
        item = self.get(sku)
        return -sum(
            m.quantity for m in item.history if m.quantity < 0 and start <= m.day <= end
        )


if __name__ == "__main__":
    stock = Inventory()
    stock.add_item(Item("BOLT-M6", "Bolt M6 x 20", reorder_level=200, reorder_quantity=1000))
    stock.add_item(Item("NUT-M6", "Nut M6", reorder_level=300, reorder_quantity=1000))
    failed = stock.apply_all(
        [
            Movement(date(2025, 3, 1), "BOLT-M6", 500, "opening stock"),
            Movement(date(2025, 3, 1), "NUT-M6", 250, "opening stock"),
            Movement(date(2025, 3, 4), "BOLT-M6", -320, "job 1182"),
            Movement(date(2025, 3, 5), "NUT-M6", -400, "job 1183"),
        ]
    )
    for movement, reason in failed:
        print(f"rejected {movement.day} {movement.sku}: {reason}")
    for row in stock.reorder_report():
        print(f"{row['sku']:10} on hand {row['on_hand']:5}  order {row['order']}")
