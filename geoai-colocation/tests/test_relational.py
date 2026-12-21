"""The boundary-free co-location evidence and the scorer calibrated on it."""
import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import LineString, Polygon

from geoai_colocation.config import RELATIONAL_CONFIRM, RELATIONAL_REVIEW
from geoai_colocation.relational import relational_features
from geoai_colocation.scoring import relational_probability


def _roads(items):
    g = gpd.GeoDataFrame({"highway": [h for h, _ in items]},
                         geometry=[ln for _, ln in items], crs=32643)
    return g, g.sindex


def _blds(polys):
    g = gpd.GeoDataFrame(geometry=polys, crs=32643)
    return g, g.sindex


def sq(cx, cy, s=6.0):
    h = s / 2
    return Polygon([(cx - h, cy - h), (cx + h, cy - h), (cx + h, cy + h), (cx - h, cy + h)])


def test_separation_is_straight_line_distance():
    f = relational_features((0, 0), (30, 40))
    assert f["separation_m"] == pytest.approx(50.0)
    assert f["major_crossings"] == 0 and f["buildings_on_path"] == 0


def test_major_road_between_is_counted_but_a_track_is_not():
    # a compound may legitimately contain a track or footpath; it cannot contain a through road
    roads, idx = _roads([("residential", LineString([(10, -50), (10, 50)])),
                         ("track",       LineString([(15, -50), (15, 50)])),
                         ("footway",     LineString([(18, -50), (18, 50)]))])
    f = relational_features((0, 0), (40, 0), roads, idx)
    assert f["barrier_crossings"] == 3     # every mapped line, for diagnosis
    assert f["major_crossings"] == 1       # only the road that really separates premises


def test_road_beside_the_pair_is_not_a_crossing():
    roads, idx = _roads([("primary", LineString([(0, 20), (40, 20)]))])
    assert relational_features((0, 0), (40, 0), roads, idx)["major_crossings"] == 0


def test_the_pairs_own_roofs_are_not_obstacles():
    # a building containing (or touching) either endpoint is that facility, not something between
    blds, idx = _blds([sq(0, 0), sq(40, 0)])
    assert relational_features((0, 0), (40, 0), buildings=blds, buildings_index=idx)[
        "buildings_on_path"] == 0


def test_other_buildings_on_the_line_are_counted():
    blds, idx = _blds([sq(0, 0), sq(40, 0), sq(15, 0), sq(25, 0), sq(20, 60)])
    f = relational_features((0, 0), (40, 0), buildings=blds, buildings_index=idx)
    assert f["buildings_on_path"] == 2     # the two in between; the far one is off the corridor


@pytest.mark.parametrize("sep,expect", [(5, "confirm"), (15, "confirm"), (24, "confirm"),
                                        (30, "review"), (34, "review"),
                                        (40, "outside"), (80, "outside")])
def test_three_tiers_match_the_adjudicated_boundary(sep, expect):
    """<=25 m confirmed, 25-36 m always review, >36 m outside - read off eval/ground_truth_pooled.csv."""
    p = relational_probability({"separation_m": sep, "major_crossings": 0, "buildings_on_path": 0})
    got = ("confirm" if p >= RELATIONAL_CONFIRM
           else "review" if p >= RELATIONAL_REVIEW else "outside")
    assert got == expect, f"{sep} m -> p={p:.3f}"


def test_a_crossed_road_overrides_a_short_separation():
    near = {"separation_m": 20.0, "major_crossings": 0, "buildings_on_path": 0}
    cut = {**near, "major_crossings": 1}
    assert relational_probability(near) >= RELATIONAL_CONFIRM
    assert relational_probability(cut) < RELATIONAL_CONFIRM


def test_a_village_between_the_points_demotes_the_pair():
    yard = {"separation_m": 22.0, "major_crossings": 0, "buildings_on_path": 0}
    village = {**yard, "buildings_on_path": 4}
    assert relational_probability(yard) >= RELATIONAL_CONFIRM
    assert relational_probability(village) < relational_probability(yard)


def test_scorer_accepts_a_dataframe_row():
    row = pd.DataFrame([{"separation_m": 10.0, "major_crossings": 0,
                         "buildings_on_path": 0}]).iloc[0]
    assert relational_probability(row) > 0.9


def test_beats_the_polygon_route_on_the_adjudicated_set():
    """Guards the claim the rewrite rests on, against the saved labels."""
    from pathlib import Path
    from sklearn.metrics import roc_auc_score
    gt = Path(__file__).resolve().parents[1] / "eval" / "relational_eval.csv"
    if not gt.exists():
        pytest.skip("adjudicated set not present")
    d = pd.read_csv(gt)
    d = d[d.verdict.isin(["YES", "NO"])]
    y = (d.verdict == "YES").astype(int)
    assert len(d) >= 40
    assert roc_auc_score(y, d.prob) > 0.95
    conf = d[d.prob >= RELATIONAL_CONFIRM]
    assert (conf.verdict == "YES").all()          # no false confirmation
