"""Invariants for the anchored campus. These encode the failure that made the old
flood-fill unusable: a campus is not a hamlet.

Measured on the real district before this change: median 6 roofs per campus, p90 25,
max 61; 149 of 334 campuses held >=8 roofs; 18 did not contain their own school point.
"""
import pytest

pytest.importorskip("shapely")
from shapely.geometry import LineString, Point, box   # noqa: E402

from geoai_colocation.config import Config            # noqa: E402
from geoai_colocation.postprocess import (_aspect_ratio, campus_core,  # noqa: E402
                                           classify_footprints, select_anchor)


def _hamlet():
    """One elongated school block, plus a gavthan of 5x5 m huts on a 6 m pitch - gaps
    well inside the old 8 m growth rule, which is why the old cluster took the village."""
    school = Point(0, 0)
    block = box(-15, -8, 15, 8)                 # 480 m2, AR ~1.9
    huts = [box(x, y, x + 5, y + 5)
            for x in range(25, 115, 11) for y in range(-20, 25, 11)]
    return school, block, huts


def test_classification_separates_blocks_from_dwellings():
    cfg = Config()
    _s, block, huts = _hamlet()
    cls = classify_footprints([block, *huts], cfg)
    assert cls[id(block)] == "block"
    assert {cls[id(h)] for h in huts} == {"dwelling"}


def test_an_ordinary_long_hut_is_not_a_school_block():
    """The elongated branch needs an area floor, or a 60 m2 hut qualifies as a school
    block - which kept ISALAK (46 dwellings, no real block) CONFIRMED at 5038 m2."""
    cfg = Config()
    hut = box(0, 0, 20, 3.2)                    # 64 m2 but AR 6.2
    assert _aspect_ratio(hut) > cfg.school_block_min_ar
    assert classify_footprints([hut], cfg)[id(hut)] != "block"


def test_campus_does_not_swallow_the_hamlet():
    cfg = Config()
    school, block, huts = _hamlet()
    poly, method, core, flags, n_dwell = campus_core(school, [block, *huts], [], cfg)
    assert method == "school_block"
    swallowed = sum(1 for h in huts if poly.contains(h.centroid))
    assert swallowed <= cfg.max_dwellings_in_campus, f"took {swallowed} dwellings"
    assert poly.area < 4000


def test_campus_always_contains_its_own_school_point():
    """Hard invariant. 18 of 334 failed this before; dwelling subtraction can sever the
    registry point from the anchor unless a corridor joins them (JAMB collapsed to 196 m2)."""
    cfg = Config()
    _s, block, huts = _hamlet()
    for offset in (0, 10, 20, 30):              # registry point drifting off the block
        school = Point(offset, 0)
        poly, _m, _c, _f, _n = campus_core(school, [block, *huts], [], cfg)
        assert poly.contains(school), f"campus lost its school point at offset {offset} m"


def test_anchor_prefers_a_school_block_over_a_closer_hut():
    """The old code snapped to the nearest roof of any size, so 98 of 334 campuses were
    seeded on a hut and then grown through the village."""
    cfg = Config()
    school = Point(0, 0)
    hut = box(2, -2, 7, 3)                      # 25 m2, very close
    block = box(20, -10, 50, 8)                 # 540 m2, further away
    cls = classify_footprints([hut, block], cfg)
    anchor, method, flags = select_anchor(school, [hut, block], cls, cfg)
    assert anchor is block and method == "school_block" and flags == []


def test_no_school_block_is_reported_not_invented():
    """A hamlet with no school-scale building must say so rather than return a village."""
    cfg = Config()
    school = Point(0, 0)
    huts = [box(x, y, x + 5, y + 5) for x in range(0, 60, 11) for y in range(-20, 25, 11)]
    _poly, method, _core, flags, _n = campus_core(school, huts, [], cfg)
    assert method in ("nearest_roof", "point_core")
    assert "no_school_block" in flags or "no_building_match" in flags


def test_road_between_buildings_blocks_growth():
    """The old test built `centroid.union(centroid).convex_hull` - a zero-area LineString -
    so the road check almost never fired and clusters hopped lanes."""
    cfg = Config()
    school = Point(0, 0)
    near = box(-15, -8, 15, 8)
    across = box(-15, 30, 15, 46)               # another block beyond the road
    road = LineString([(-200, 20), (200, 20)])
    _poly, _m, core, _f, _n = campus_core(school, [near, across], [road], cfg)
    assert across not in core, "growth crossed a barrier road"
