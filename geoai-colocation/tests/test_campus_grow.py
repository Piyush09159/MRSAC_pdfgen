"""Cost-surface campus (campus_grow.py).

The invariant that matters most here is the cost floor: nothing may cost less than
1.0 per metre, so a geodesic can never come out shorter than the straight line. The
first version broke that and quietly pulled a 48.8 m NO pair down to a 25.5 m
"geodesic" by routing through school roofs.
"""
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import LineString, Point, box

from geoai_colocation.campus_grow import (CostGrid, GrowCfg, campus_grow_polygon,
                                          split_landuse, split_roads, _shift)
from geoai_colocation.config import Config

EVAL = Path(__file__).resolve().parents[1] / "eval"


def _grid(**kw):
    return CostGrid(0.0, 0.0, GrowCfg(res_m=1.0, window_m=120.0, **kw))


def test_shift_moves_the_right_way():
    a = np.arange(9, dtype="float32").reshape(3, 3)
    # out[r, c] == a[r - 1, c]
    assert _shift(a, -1, 0, np.float32(-1))[1, 1] == a[0, 1]
    assert _shift(a, 1, 0, np.float32(-1))[1, 1] == a[2, 1]
    assert _shift(a, 0, 1, np.float32(-1))[1, 1] == a[1, 2]
    assert _shift(a, -1, 0, np.float32(-1))[0, 0] == -1      # off the edge


def test_cell_round_trip_and_bounds():
    g = _grid()
    assert g.cell(0.0, 0.0) == (g.n // 2, g.n // 2)
    assert g.inside(10.0, -10.0) and not g.inside(500.0, 0.0)
    assert g.cell(1e6, 1e6) == (0, g.n - 1)                  # clamped, never out of range


def test_open_ground_geodesic_matches_the_straight_line():
    g = _grid().paint()
    f = g.geodesic_field([], seed_xy=(-20.0, 0.0))
    r, c = g.cell(20.0, 0.0)
    assert f[r, c] == pytest.approx(40.0, abs=2.0)


def test_geodesic_is_never_shorter_than_the_separation():
    """The cost floor. Every surface type must be >= 1.0 per metre."""
    cfg = GrowCfg()
    costs = [cfg.cost_open, cfg.cost_school_block, cfg.cost_ancillary,
             cfg.cost_dwelling, cfg.cost_major_road, cfg.cost_minor_road,
             cfg.cost_farmland, cfg.cost_residential, cfg.cost_open_landuse]
    assert min(costs) >= 1.0
    g = _grid().paint(blocks=[box(-30, -10, 30, 10)], open_land=[box(-40, -20, 40, 20)])
    f = g.geodesic_field([], seed_xy=(-25.0, 0.0))
    r, c = g.cell(25.0, 0.0)
    assert f[r, c] >= 50.0 - 1.5          # one cell of rasterisation slack


def test_a_major_road_between_blocks_the_route():
    road = LineString([(0, -60), (0, 60)])
    g = _grid().paint(major_roads=[road])
    f = g.geodesic_field([], seed_xy=(-15.0, 0.0), cap_m=250.0)
    r, c = g.cell(15.0, 0.0)
    assert not np.isfinite(f[r, c]) or f[r, c] > 200.0


def test_a_track_between_does_not_block_the_route():
    """A footpath or track often runs INSIDE a compound - the same distinction
    relational.py draws between barrier_crossings and major_crossings."""
    track = LineString([(0, -60), (0, 60)])
    g = _grid().paint(minor_roads=[track])
    f = g.geodesic_field([], seed_xy=(-15.0, 0.0))
    r, c = g.cell(15.0, 0.0)
    assert np.isfinite(f[r, c]) and f[r, c] < 60.0


def test_dwellings_force_a_detour_but_are_not_infinite():
    wall = box(-2.0, -25.0, 2.0, 25.0)
    g = _grid().paint(dwellings=[wall])
    f = g.geodesic_field([], seed_xy=(-15.0, 0.0), cap_m=400.0)
    r, c = g.cell(15.0, 0.0)
    assert np.isfinite(f[r, c]) and f[r, c] > 30.0


def test_polygon_of_a_budget_holds_the_seed_and_grows_with_the_budget():
    g = _grid().paint()
    f = g.geodesic_field([], seed_xy=(0.0, 0.0))
    small = g.polygon(f, 10.0, hold_xy=(0.0, 0.0))
    big = g.polygon(f, 30.0, hold_xy=(0.0, 0.0))
    assert small.contains(Point(0, 0)) and big.contains(Point(0, 0))
    assert big.area > small.area
    assert small.area == pytest.approx(np.pi * 10 ** 2, rel=0.35)


def test_split_roads_separates_major_from_track():
    rows = [(LineString([(0, 0), (1, 1)]), "primary"),
            (LineString([(0, 0), (1, 1)]), "track"),
            (LineString([(0, 0), (1, 1)]), "canal"),
            (LineString([(0, 0), (1, 1)]), "footway")]
    major, minor = split_roads(rows)
    assert len(major) == 2 and len(minor) == 2


def test_split_landuse_buckets_by_what_it_does_to_reachability():
    gpd = pytest.importorskip("geopandas")
    lu = gpd.GeoDataFrame(
        {"landuse": ["farmland", "residential", None, "orchard"],
         "leisure": [None, None, "playground", None]},
        geometry=[box(0, 0, 1, 1)] * 4, crs=32643)
    blocking, soft, open_ = split_landuse(lu)
    assert len(blocking) == 2 and len(soft) == 1 and len(open_) == 1


def test_campus_grow_returns_a_nested_core_and_extent():
    pt = Point(0.0, 0.0)
    school = box(-12.0, -5.0, 12.0, 5.0)              # 240 m2 -> school-scale block
    houses = [box(x, 40.0, x + 6.0, 46.0) for x in range(-20, 20, 10)]
    g = campus_grow_polygon(pt, [school, *houses], [], Config())
    assert g.core.contains(pt) and g.extent.contains(pt)
    assert g.extent.area >= g.core.area
    assert g.extent.buffer(0.5).contains(g.core)
    assert g.method.startswith("grow_")
    assert 0.0 <= g.dwelling_cover <= 1.0


def test_campus_grow_stops_at_a_major_road():
    pt = Point(0.0, 0.0)
    school = box(-12.0, -5.0, 12.0, 5.0)
    road = LineString([(-80, 18), (80, 18)])
    g = campus_grow_polygon(pt, [school], [(road, "primary")], Config())
    assert not g.core.contains(Point(0.0, 40.0))      # the far side is a different premises


def test_campus_grow_falls_back_without_buildings():
    g = campus_grow_polygon(Point(0.0, 0.0), [], [], Config())
    assert g.method == "point_core" and "no_building_match" in g.flags
    assert g.core.contains(Point(0.0, 0.0))


def test_the_default_campus_is_core_not_the_experimental_grow():
    """`grow` must not become the default again without evidence that does not exist yet.

    Two metrics were tried on 2026-12-02 and BOTH were invalid; see HANDOFF §6h.
      1. "how many CONFIRMED pairs does the campus contain" - circular. The scorer
         confirms pairs under ~25 m and `grow` draws a 30 m disc, so containment was
         guaranteed. `eval/campus_coherence.csv` is a record of that mistake, not evidence.
      2. IoU against the OSM `amenity=school` polygons - 5 of the 12 are 100% covered by
         building footprints, i.e. traced BUILDING outlines, not campus boundaries. IoU
         against those rewards hugging the roof and punishes drawing the yard, which is
         backwards. `eval/osm_iou_blind.csv` is contaminated by them.

    Only 4 polygons are both genuine grounds and matched to a school we segment
    (`eval/osm_iou_grounds.csv`), and at n=4 the three methods' mean IoU sits within 0.03.
    So: there is NO usable ground truth for campus segmentation. `core` stays the default
    because it is the long-standing conservative behaviour, not because it won anything.
    """
    assert Config().campus_mode == "core"


@pytest.mark.skipif(not (EVAL / "osm_iou_grounds.csv").exists(), reason="no eval artifact")
def test_the_segmentation_ground_truth_is_still_too_small_to_rank_methods():
    """Fails the day someone adds enough labels - which is the point. Delete it then."""
    import csv
    rows = list(csv.DictReader((EVAL / "osm_iou_grounds.csv").open(encoding="utf-8")))
    assert len(rows) < 20, ("the campus ground truth has grown - re-run the comparison "
                            "and pick a default on evidence (HANDOFF §6h)")
