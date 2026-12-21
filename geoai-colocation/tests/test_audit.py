"""The audit is the project's measuring stick, so it has to be right about what is wrong."""
import pytest

gpd = pytest.importorskip("geopandas")
from shapely.geometry import Point, box          # noqa: E402

from geoai_colocation.audit import audit_premises, format_summary   # noqa: E402
from geoai_colocation.config import Config                           # noqa: E402

EPSG = 32643


def _gdf(geoms, **cols):
    n = len(geoms)
    data = {"school_id": [f"S{i}" for i in range(n)]}
    data.update({k: (v if isinstance(v, list) else [v] * n) for k, v in cols.items()})
    return gpd.GeoDataFrame(data, geometry=geoms, crs=EPSG)


def _buildings(geoms):
    return gpd.GeoDataFrame({"i": range(len(geoms))}, geometry=geoms, crs=EPSG)


def test_a_clean_campus_passes_the_invariants():
    cfg = Config()
    block = box(0, 0, 30, 16)                    # 480 m2 school block
    prem = _gdf([box(-10, -10, 40, 26)], method="school_block",
                campus_status="CONFIRMED", campus_confidence=0.9)
    df, summary = audit_premises(prem, {"S0": Point(15, 8)}, _buildings([block]), cfg)
    assert summary["n"] == 1
    assert df.n_buildings.iloc[0] == 1 and df.n_dwellings.iloc[0] == 0
    assert df.contains_school_point.iloc[0]
    checks = summary["checks"]
    assert checks["contains_own_school_point"][0] == 1
    assert checks["no_dwelling_dominated_campus"][0] == 0


def test_a_hamlet_grab_fails_the_dwelling_invariant():
    """The exact failure the rewrite targets: many small roofs, no school block."""
    cfg = Config()
    huts = [box(x, y, x + 5, y + 5) for x in range(0, 60, 8) for y in range(0, 40, 8)]
    prem = _gdf([box(-5, -5, 65, 45)], method="building_cluster",
                campus_status="CONFIRMED", campus_confidence=0.9)
    df, summary = audit_premises(prem, {"S0": Point(30, 20)}, _buildings(huts), cfg)
    assert df.n_buildings.iloc[0] == len(huts)
    assert df.n_dwellings.iloc[0] == len(huts)
    assert summary["checks"]["no_dwelling_dominated_campus"][0] == 1
    assert summary["checks"]["has_school_block_80pct"][0] == 0.0
    assert "FAIL" in format_summary(summary)


def test_conflicts_separate_shared_compounds_from_hamlet_grabs():
    """Two UDISE codes on one compound is legitimate; two schools 100 m apart claiming the
    same ground is not. The audit must not report them as the same thing."""
    cfg = Config()
    shared = box(0, 0, 40, 30)
    prem = gpd.GeoDataFrame(
        {"school_id": ["A", "B", "C", "D"],
         "campus_id": ["A", "A", "C", "D"]},          # A and B are one merged compound
        geometry=[shared, shared, box(100, 0, 150, 40), box(120, 10, 170, 50)], crs=EPSG)
    pts = {"A": Point(10, 10), "B": Point(15, 12),    # 5 m apart - genuinely shared
           "C": Point(110, 20), "D": Point(160, 30)}  # 51 m apart - a real conflict
    _df, summary = audit_premises(prem, pts, _buildings([box(5, 5, 20, 20)]), cfg)
    assert summary["overlaps_within_shared_campus"] == 1      # A/B, not counted as conflict
    assert summary["conflicts_between_campuses"] == 1         # C/D
    assert summary["conflicts_points_over_50m"] == 1


def test_premises_missing_its_school_point_is_reported():
    cfg = Config()
    prem = _gdf([box(0, 0, 20, 20)], method="school_block",
                campus_status="CONFIRMED", campus_confidence=0.5)
    df, summary = audit_premises(prem, {"S0": Point(100, 100)}, _buildings([box(2, 2, 18, 18)]), cfg)
    assert not df.contains_school_point.iloc[0]
    assert df.dist_point_to_premises_m.iloc[0] > 0
    assert summary["checks"]["contains_own_school_point"][0] == 0


def test_a_dense_urban_campus_is_not_a_failure():
    """Regression on a mis-calibrated invariant: the campuses with the most buildings in
    this district are urban multi-block schools (15-17 footprints, built ratio ~0.45,
    0-2 dwellings). Counting buildings alone marked them as hamlet grabs."""
    cfg = Config()
    blocks = [box(x, y, x + 18, y + 10) for x in (0, 25, 50) for y in (0, 20, 40)]
    prem = _gdf([box(-6, -6, 74, 56)], method="school_block",
                campus_status="CONFIRMED", campus_confidence=0.95)
    df, summary = audit_premises(prem, {"S0": Point(30, 25)}, _buildings(blocks), cfg)
    assert df.n_buildings.iloc[0] == 9 and df.n_dwellings.iloc[0] == 0
    assert summary["checks"]["no_dwelling_dominated_campus"][0] == 0
    assert df.built_ratio.iloc[0] > 0.08
