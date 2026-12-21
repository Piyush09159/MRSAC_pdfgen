"""Campus delineation as a cost-surface problem, not an image-segmentation one.

WHY THIS EXISTS
---------------
SAM 2 is class-agnostic: prompted at a school point it returns the visually coherent
region around the prompt, which on a 0.56 m/px rural chip is either one roof or the
whole hamlet. Measured at full scale, 111 of 334 masks were flagged as campus bleed and
an unconstrained SAM was no better than the flood fill it replaced (median 7 roofs
inside the campus versus 6). The model has no notion of "school", so no prompt makes it
produce one.

A rural Z.P. campus is not a texture, it is a *reachable region*: one or two school-scale
blocks plus the open assembly yard beside them, bounded by the things that actually bound
a compound - a road, a canal, a field edge, or somebody else's house. That is a geodesic
problem. So: paint the evidence into a cost raster, then grow outward from the school
block until the cost budget runs out. Barriers are expensive, open ground is cheap, and
the region physically cannot leak across a highway or through a row of dwellings.

What this buys over the straight-line relational scorer (`relational.py`, AUC 0.994):
`geodesic_m` is the length of the cheapest *route* between two points rather than the
distance between them. Two points 30 m apart around the corner of one compound score
30 m; two points 20 m apart with a canal between them score far more. Both are cases the
straight line gets wrong.

Everything here runs on open data already on disk - Overture footprints, OSM roads,
OSM landuse - and needs no imagery, no network and no GPU, so it runs in the default
`--no-vision` path. Imagery channels (bare-yard detection from ExG and texture) are a
later refinement; see HANDOFF §6h.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

SQRT2 = math.sqrt(2.0)
# (dr, dc, step) - the 8 moves and their length in cells
_MOVES = ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
          (-1, -1, SQRT2), (-1, 1, SQRT2), (1, -1, SQRT2), (1, 1, SQRT2))

# OSM ways that genuinely bound a compound. A track or footway often runs *inside* one,
# so it is a soft cost, not a barrier - the same distinction relational.py draws.
MAJOR_WAYS = frozenset({
    "motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential",
    "motorway_link", "trunk_link", "primary_link", "secondary_link", "river", "canal",
})
# landuse/leisure values from data/landuse.gpkg, by what they do to reachability
BLOCKING_LANDUSE = frozenset({"farmland", "farmyard", "meadow", "orchard", "vineyard"})
SOFT_LANDUSE = frozenset({"residential"})
OPEN_LANDUSE = frozenset({"pitch", "playground", "park", "recreation_ground",
                          "sports_centre", "grass"})


@dataclass(frozen=True)
class GrowCfg:
    """Cost per metre travelled through each kind of ground, and the growth budgets.

    Costs are multipliers on distance, so an unobstructed metre of open ground costs
    1.0 and a cost-distance of 25 means "25 m of easy walking, or less of hard".
    """
    res_m: float = 2.0            # 2 m resolves a 5 m road and an 8 m roof; 150x150 cells
    window_m: float = 300.0       # matches Config.chip_size_m / the 200 m pair radius
    # Nothing may cost LESS than 1.0. A sub-unit cost lets the solver find a route
    # SHORTER than the straight line, which is geometrically impossible and destroys the
    # reading of the output: measured, it pulled one NO pair from 48.8 m apart down to a
    # 25.5 m geodesic by routing it through school roofs. With a floor of 1.0 the
    # geodesic is always >= the separation, so geodesic/separation is a clean detour
    # factor: 1.0 means "walk straight there", 3.0 means "go the long way round".
    cost_open: float = 1.0        # unmapped ground: assume walkable
    cost_school_block: float = 1.0    # inside the school's own building: free to cross
    cost_ancillary: float = 1.0
    cost_dwelling: float = 20.0       # someone else's house: a wall for our purposes
    cost_major_road: float = 50.0     # the thing that really separates two premises
    cost_minor_road: float = 3.0      # a track through a compound: crossable
    cost_farmland: float = 10.0
    cost_residential: float = 2.5
    cost_open_landuse: float = 1.0    # a mapped pitch/playground IS the yard
    major_half_w_m: float = 3.5       # carriageway half-width to paint
    minor_half_w_m: float = 2.0
    # Picked by sweeping 20/25/30/35/40/50 m over all 333 anchored schools and reading
    # off the knee (HANDOFF §6h). 30 m is where the drawn campus agrees with the scorer on
    # 82.2% of CONFIRMED pairs while still containing only 3.4% of OUTSIDE pairs and a
    # median of 1 stray dwelling. 35 m buys 1.4 pp more agreement for 1.8 pp more false
    # containment and 36 more dwelling-polluted campuses, so the curve turns here.
    core_budget_m: float = 30.0
    extent_budget_m: float = 45.0   # the uncertainty halo, not a boundary claim
    geodesic_cap_m: float = 250.0   # stop the field past any plausible pair


class CostGrid:
    """A metric-CRS cost raster around one school, plus geodesics over it."""

    def __init__(self, cx: float, cy: float, cfg: GrowCfg = GrowCfg()):
        self.cfg = cfg
        n = max(8, int(round(cfg.window_m / cfg.res_m)))
        self.n, self.res = n, cfg.res_m
        half = n * cfg.res_m / 2.0
        self.minx, self.maxy = cx - half, cy + half
        self.maxx, self.miny = cx + half, cy - half
        self.cost = np.full((n, n), np.float32(cfg.cost_open), dtype="float32")
        self._painted = False

    # ---- geometry <-> grid
    def transform(self):
        from affine import Affine
        return Affine(self.res, 0.0, self.minx, 0.0, -self.res, self.maxy)

    def cell(self, x: float, y: float) -> tuple[int, int]:
        """(row, col) of a metric coordinate, clamped into the window."""
        c = int((x - self.minx) // self.res)
        r = int((self.maxy - y) // self.res)
        return (min(self.n - 1, max(0, r)), min(self.n - 1, max(0, c)))

    def inside(self, x: float, y: float) -> bool:
        return self.minx <= x <= self.maxx and self.miny <= y <= self.maxy

    def _burn(self, geoms, value: float):
        """Paint geometries into the cost raster at `value` (later calls override)."""
        geoms = [g for g in geoms if g is not None and not g.is_empty]
        if not geoms:
            return
        from rasterio.features import rasterize
        m = rasterize([(g, 1) for g in geoms], out_shape=(self.n, self.n),
                      transform=self.transform(), fill=0, all_touched=True,
                      dtype="uint8")
        self.cost[m.astype(bool)] = np.float32(value)

    def paint(self, blocks=(), ancillary=(), dwellings=(), major_roads=(),
              minor_roads=(), farmland=(), residential=(), open_land=(), free=()):
        """Burn the evidence in. Order matters: later layers override earlier ones.

        Roads go in after buildings because a road that runs between a school block and
        its yard really does separate them, and `free` goes in last because the two
        points being compared must never be walled in by their own roof.
        """
        cfg = self.cfg
        self._burn(residential, cfg.cost_residential)
        self._burn(farmland, cfg.cost_farmland)
        self._burn(open_land, cfg.cost_open_landuse)
        self._burn(ancillary, cfg.cost_ancillary)
        self._burn(blocks, cfg.cost_school_block)
        self._burn(dwellings, cfg.cost_dwelling)
        self._burn([g.buffer(cfg.minor_half_w_m) for g in minor_roads], cfg.cost_minor_road)
        self._burn([g.buffer(cfg.major_half_w_m) for g in major_roads], cfg.cost_major_road)
        self._burn(free, cfg.cost_school_block)
        self._painted = True
        return self

    # ---- the solver
    def field(self, seed_mask: np.ndarray, cap_m: float | None = None,
              max_iter: int = 800) -> np.ndarray:
        """Cost-distance from every seed cell, in metres of easy walking.

        Vectorised Gauss-Seidel relaxation rather than a heap: the grid is small and
        numpy does 8 shifted minima per sweep, so a 150x150 field converges in well
        under a second where a pure-Python Dijkstra took seconds per school.
        """
        INF = np.float32(np.inf)
        d = np.where(seed_mask, np.float32(0.0), INF).astype("float32")
        if not np.isfinite(d).any():
            return d
        edges = {(dr, dc): np.float32(step * self.res * 0.5)
                 * (self.cost + _shift(self.cost, dr, dc, INF))
                 for dr, dc, step in _MOVES}
        for _ in range(max_iter):
            prev = d
            nd = d
            for dr, dc, _step in _MOVES:
                nd = np.minimum(nd, _shift(d, dr, dc, INF) + edges[(dr, dc)])
            if cap_m is not None:
                nd = np.where(nd > np.float32(cap_m), INF, nd)
            d = nd
            if np.array_equal(d, prev):
                break
        return d

    def geodesic_field(self, seed_geoms, seed_xy=None, cap_m=None) -> np.ndarray:
        seed = np.zeros((self.n, self.n), dtype=bool)
        if seed_geoms:
            from rasterio.features import rasterize
            m = rasterize([(g, 1) for g in seed_geoms if g is not None and not g.is_empty],
                          out_shape=(self.n, self.n), transform=self.transform(),
                          fill=0, all_touched=True, dtype="uint8")
            seed |= m.astype(bool)
        if seed_xy is not None:
            r, c = self.cell(*seed_xy)
            seed[r, c] = True
        if not seed.any():
            return np.full((self.n, self.n), np.float32(np.inf), dtype="float32")
        return self.field(seed, cap_m=cap_m if cap_m is not None else self.cfg.geodesic_cap_m)

    def polygon(self, field: np.ndarray, budget_m: float, hold_xy=None):
        """The reachable region within `budget_m`, as one shapely Polygon."""
        from rasterio.features import shapes as rio_shapes
        from shapely.geometry import Point, shape
        from shapely.ops import unary_union
        mask = np.isfinite(field) & (field <= np.float32(budget_m))
        if not mask.any():
            return None
        parts = [shape(g) for g, v in rio_shapes(mask.astype("uint8"), mask=mask,
                                                 transform=self.transform()) if v == 1]
        if not parts:
            return None
        merged = unary_union(parts).buffer(0)
        from .postprocess import _pick_part
        pt = Point(*hold_xy) if hold_xy else None
        part = _pick_part(merged, pt) if pt is not None else None
        if part is None:
            part = max(getattr(merged, "geoms", [merged]), key=lambda g: g.area)
        # a 2 m raster leaves stair-steps; round them off without moving the boundary far
        return part.buffer(self.res).buffer(-self.res).simplify(self.res / 2.0) or part


def _shift(a: np.ndarray, dr: int, dc: int, fill) -> np.ndarray:
    """out[r, c] == a[r + dr, c + dc], `fill` outside."""
    h, w = a.shape
    out = np.full_like(a, fill)
    out[max(0, -dr):h - max(0, dr), max(0, -dc):w - max(0, dc)] = \
        a[max(0, dr):h + min(0, dr), max(0, dc):w + min(0, dc)]
    return out


def split_roads(roads, class_col: str = "highway"):
    """(major, minor) geometry lists from a roads GeoDataFrame or (geom, class) pairs."""
    major, minor = [], []
    if roads is None:
        return major, minor
    if hasattr(roads, "geometry") and hasattr(roads, "columns"):
        cls = (roads[class_col].astype(str).str.lower()
               if class_col in roads.columns
               else ["" for _ in range(len(roads))])
        for g, k in zip(roads.geometry, cls):
            (major if k in MAJOR_WAYS else minor).append(g)
        return major, minor
    for item in roads:
        g, k = (item if isinstance(item, tuple) else (item, ""))
        (major if str(k).lower() in MAJOR_WAYS else minor).append(g)
    return major, minor


def split_landuse(landuse, cols=("landuse", "leisure")):
    """(blocking, soft, open) geometry lists from a landuse GeoDataFrame."""
    blocking, soft, open_ = [], [], []
    if landuse is None or not len(landuse):
        return blocking, soft, open_
    have = [c for c in cols if c in getattr(landuse, "columns", [])]
    for row in landuse.itertuples():
        vals = {str(getattr(row, c, "") or "").lower() for c in have}
        g = row.geometry
        if vals & BLOCKING_LANDUSE:
            blocking.append(g)
        elif vals & OPEN_LANDUSE:
            open_.append(g)
        elif vals & SOFT_LANDUSE:
            soft.append(g)
    return blocking, soft, open_


class GrowResult(NamedTuple):
    """Two polygons, not one, because a single line pretending to be the compound
    boundary is the thing that made every earlier metric circular:
      core   - reachable within GrowCfg.core_budget_m. High precision; this is campus.
      extent - reachable within GrowCfg.extent_budget_m. High recall; plausibly campus.
    Between them is exactly the review band the pipeline already reports.
    """
    extent: object
    core: object
    method: str
    core_geoms: list
    flags: list
    n_dwellings: int
    dwelling_cover: float      # stray-dwelling AREA as a fraction of the campus
    grid: object
    field: object


def campus_grow_polygon(school_pt, buildings, roads, cfg, landuse=None,
                        grow: GrowCfg | None = None) -> GrowResult:
    """Cost-surface campus for one school. Drop-in alternative to `campus_core`."""
    from shapely.geometry import Point
    from shapely.ops import unary_union
    from .postprocess import classify_footprints, select_anchor

    g = grow or GrowCfg()
    pt = school_pt if isinstance(school_pt, Point) else Point(*school_pt)
    flags: list[str] = []
    if not buildings:
        disc = pt.buffer(cfg.fallback_buffer_m)
        return GrowResult(disc, disc, "point_core", [], ["no_building_match"],
                          0, 0.0, None, None)

    classes = classify_footprints(buildings, cfg)
    anchor, method, a_flags = select_anchor(pt, buildings, classes, cfg)
    flags += list(a_flags)
    if anchor is None:
        disc = pt.buffer(cfg.fallback_buffer_m)
        return GrowResult(disc, disc, "point_core", [], flags, 0, 0.0, None, None)

    # The school's own footprint is free to cross; every other dwelling is a wall.
    own_ids = {id(anchor)}
    blocks, anc, dwell = [], [], []
    for b in buildings:
        if id(b) in own_ids:
            continue
        k = classes.get(id(b))
        (blocks if k == "block" else anc if k == "ancillary" else dwell).append(b)
    major, minor = split_roads(roads, cfg.road_class_col)
    blocking_lu, soft_lu, open_lu = split_landuse(landuse)

    grid = CostGrid(pt.x, pt.y, g).paint(
        blocks=blocks, ancillary=anc, dwellings=dwell,
        major_roads=major, minor_roads=minor,
        farmland=blocking_lu, residential=soft_lu, open_land=open_lu, free=[anchor])
    field = grid.geodesic_field([anchor], seed_xy=(pt.x, pt.y),
                                cap_m=g.extent_budget_m * 1.5)
    core = grid.polygon(field, g.core_budget_m, hold_xy=(pt.x, pt.y))
    extent = grid.polygon(field, g.extent_budget_m, hold_xy=(pt.x, pt.y))
    if core is None or extent is None:
        flags.append("grow_empty")
        disc = pt.buffer(cfg.fallback_buffer_m)
        core = core or disc
        extent = extent or unary_union([core, disc]).buffer(0)
    # the campus always holds its own registry point and its own anchor
    disc = pt.buffer(cfg.point_core_m)
    core = unary_union([core, anchor, disc]).buffer(0)
    extent = unary_union([extent, core]).buffer(0)
    from .postprocess import _pick_part
    core = _pick_part(core, pt) or core
    extent = _pick_part(extent, pt) or extent

    core_geoms = [anchor] + [b for b in blocks + anc if core.intersects(b)]
    n_dwell = sum(1 for b in dwell if core.contains(b.centroid))
    # A raw count is the wrong unit here. A cost-surface campus fills the open ground
    # between buildings, so it legitimately clips a couple of neighbouring roofs at its
    # edge: measured over 545 schools the count jumped 0 -> 2 (median) and sent 224
    # perfectly good campuses to WEAK. What actually distinguishes a campus from a hamlet
    # grab is how much of the ground is somebody else's house - median 3.9%, p90 12.2%,
    # max 38.4% - so the test is area coverage, which does not scale with campus size.
    cover = 0.0
    if core.area > 0:
        cover = sum(b.intersection(core).area for b in dwell if b.intersects(core)) / core.area
    if cover > cfg.max_dwelling_cover:
        flags.append("dwellings_in_campus")
    return GrowResult(extent, core, f"grow_{method}", core_geoms, flags,
                      n_dwell, float(cover), grid, field)
