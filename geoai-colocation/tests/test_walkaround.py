"""The detour test: a building you can walk round is furniture, a road is a boundary."""
import geopandas as gpd
import pytest
from shapely.geometry import LineString, Polygon

from geoai_colocation.config import DETOUR_MAX
from geoai_colocation.scoring import _can_walk_round, relational_probability
from geoai_colocation.walkaround import walk_around

A, B = (0.0, 0.0), (0.0, 40.0)          # two points 40 m apart


def _b(*polys):
    g = gpd.GeoDataFrame(geometry=list(polys), crs=32643)
    return {"buildings": g, "buildings_index": g.sindex}


def _r(*pairs):
    g = gpd.GeoDataFrame({"highway": [h for h, _ in pairs]},
                         geometry=[l for _, l in pairs], crs=32643)
    return {"roads": g, "roads_index": g.sindex}


BLOCK = Polygon([(-10, 10), (10, 10), (10, 30), (-10, 30)])     # 20x20 m, on the line
ACROSS = LineString([(-500, 20), (500, 20)])                    # spans the whole window


def test_open_ground_is_a_straight_walk():
    r = walk_around(A, B)
    assert r["walk_ok"] and r["detour_ratio"] == pytest.approx(1.0, abs=0.05)


def test_building_on_the_line_can_be_walked_round():
    r = walk_around(A, B, **_b(BLOCK))
    assert r["walk_ok"]
    assert 1.0 < r["detour_ratio"] < DETOUR_MAX      # a short way round, so forgivable


def test_road_across_the_window_has_no_way_round():
    assert walk_around(A, B, **_r(("residential", ACROSS)))["walk_ok"] is False


def test_road_wins_over_a_walkable_building():
    r = walk_around(A, B, **_b(BLOCK), **_r(("residential", ACROSS)))
    assert r["walk_ok"] is False


def test_a_footway_is_not_a_barrier():
    # tracks and footpaths run *inside* compounds - relational.MAJOR_WAYS excludes them
    assert walk_around(A, B, **_r(("footway", ACROSS)))["walk_ok"] is True


def test_a_long_wall_of_buildings_is_a_boundary():
    wall = Polygon([(-80, 15), (80, 15), (80, 25), (-80, 25)])
    assert walk_around(A, B, **_b(wall))["walk_ok"] is False


def test_the_pairs_own_roofs_are_not_obstacles():
    # a registry point sits a median 4 m from the nearest roof; if its own building blocked
    # its start cell, every correct pair would be unreachable from itself
    own = Polygon([(-5, -5), (5, -5), (5, 5), (-5, 5)])
    assert walk_around(A, B, **_b(own))["walk_ok"] is True


def test_far_apart_pairs_are_skipped():
    # beyond 150 m the distance term has already decided; the grid would only cost time
    r = walk_around(A, (0.0, 400.0), **_b(BLOCK))
    assert r == {"walk_ok": None, "walk_len_m": None, "detour_ratio": None}


def test_walking_round_drops_the_building_penalty():
    base = {"separation_m": 25.0, "major_crossings": 0, "buildings_on_path": 3}
    walled = relational_probability({**base, "walk_ok": False, "detour_ratio": None})
    walked = relational_probability({**base, "walk_ok": True, "detour_ratio": 1.1})
    clear = relational_probability({**base, "buildings_on_path": 0,
                                   "walk_ok": True, "detour_ratio": 1.0})
    assert walked > walled
    assert walked == pytest.approx(clear)            # forgiven == never there


def test_a_long_way_round_keeps_the_penalty():
    row = {"separation_m": 25.0, "major_crossings": 0, "buildings_on_path": 3,
           "walk_ok": True, "detour_ratio": 6.0}
    assert not _can_walk_round(row)
    assert relational_probability(row) < relational_probability({**row, "detour_ratio": 1.1})


def test_a_road_is_never_forgiven_by_a_detour():
    # all four labelled pairs with a bypassable road are true negatives (ratios 3.1-6.7),
    # so the road penalty must survive a successful walk
    row = {"separation_m": 25.0, "major_crossings": 1, "buildings_on_path": 0,
           "walk_ok": True, "detour_ratio": 1.0}
    assert relational_probability(row) < relational_probability({**row, "major_crossings": 0})


def test_missing_detour_columns_do_not_crash_the_scorer():
    # pair_features.csv written before this change has no walk_ok/detour_ratio
    p = relational_probability({"separation_m": 20.0, "major_crossings": 0,
                                "buildings_on_path": 2})
    assert 0.0 < p < 1.0
