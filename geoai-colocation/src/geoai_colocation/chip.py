"""Pixel <-> metric-CRS mapping for a square raster chip (no heavy deps)."""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class ChipGeometry:
    minx: float
    miny: float
    maxx: float
    maxy: float
    res: float  # metres per pixel

    @classmethod
    def centered(cls, cx: float, cy: float, size_m: float, res: float) -> "ChipGeometry":
        h = size_m / 2.0
        return cls(cx - h, cy - h, cx + h, cy + h, res)

    @property
    def width(self) -> int:
        return int(round((self.maxx - self.minx) / self.res))

    @property
    def height(self) -> int:
        return int(round((self.maxy - self.miny) / self.res))

    def to_pixel(self, x: float, y: float) -> tuple[float, float]:
        """Metric (x, y) -> raster (col, row); row 0 is the north edge."""
        return (x - self.minx) / self.res, (self.maxy - y) / self.res

    def to_world(self, col: float, row: float) -> tuple[float, float]:
        return self.minx + col * self.res, self.maxy - row * self.res

    def contains(self, x: float, y: float) -> bool:
        return self.minx <= x <= self.maxx and self.miny <= y <= self.maxy
