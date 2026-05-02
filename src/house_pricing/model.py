"""Domain model representing a single house data point."""

from dataclasses import dataclass


@dataclass
class HousePrice:
    sqm: float
    price: float | None = None
