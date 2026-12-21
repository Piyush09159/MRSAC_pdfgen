import math
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from geoai_colocation.chip import ChipGeometry
from geoai_colocation.config import Config
from geoai_colocation.names import name_token_similarity, normalize
from geoai_colocation.scoring import (CONFIRMED, OUTSIDE, REVIEW, classify,
                                      heuristic_probability, precision_threshold, train)
from geoai_colocation.config import FEATURE_NAMES


def test_chip_roundtrip():
    c = ChipGeometry.centered(500000, 2000000, 300, 0.5)
    assert (c.width, c.height) == (600, 600)
    assert c.to_pixel(500000, 2000000) == (300.0, 300.0)
    assert c.to_pixel(c.minx, c.maxy) == (0.0, 0.0)
    x, y = c.to_world(*c.to_pixel(500010, 2000020))
    assert (round(x, 6), round(y, 6)) == (500010, 2000020)


def test_names():
    assert normalize("Govt. Primary School, Rampur") == ["rampur"]
    assert name_token_similarity("ZP Primary School Rampur", "Anganwadi Rampur") >= 90
    assert name_token_similarity("ZP School Rampur", "AWC Shivaji Nagar") < 50
    assert name_token_similarity("", "Anganwadi") == 0.0


def test_id_strings_match_the_lite_path():
    """Numeric UDISE/AWC codes must not become '27260500405.0' - the lite path reads the
    DBF as text, and labels.csv from one path has to join features from the other."""
    from geoai_colocation.geo import id_strings
    assert list(id_strings(pd.Series([27260500405.0, 27522120711.0]))) == \
        ["27260500405", "27522120711"]
    assert list(id_strings(pd.Series([27260500405, 27522120711]))) == \
        ["27260500405", "27522120711"]
    assert list(id_strings(pd.Series(["27260500405", "a1"]))) == ["27260500405", "a1"]
    # non-integral or missing values keep the plain string form rather than losing data
    assert list(id_strings(pd.Series([1.5, 2.5]))) == ["1.5", "2.5"]
    assert id_strings(pd.Series([1.0, float("nan")])).iloc[0] == "1.0"


def test_classify_thresholds():
    cfg = Config()
    assert classify(0.78, cfg) == CONFIRMED
    assert classify(0.77, cfg) == REVIEW
    assert classify(0.45, cfg) == REVIEW
    assert classify(0.449, cfg) == OUTSIDE


def _row(inside, d, db, name, area=3000.0):
    return pd.Series(dict(is_strictly_inside=inside, dist_to_premises_m=d,
                          dist_to_building_m=db, premises_area_sqm=area, name_token_similarity=name))


def test_heuristic_ordering():
    cfg = Config()
    assert classify(heuristic_probability(_row(1, 0, 10, 80)), cfg) == CONFIRMED
    assert classify(heuristic_probability(_row(0, 60, 90, 0)), cfg) == OUTSIDE
    drift = heuristic_probability(_row(0, 8, 12, 100))        # GPS drift + same name
    assert classify(drift, cfg) == REVIEW
    assert not math.isnan(heuristic_probability(_row(1, 0, float("nan"), 0)))


def test_train_calibrated_on_synthetic():
    rng = np.random.default_rng(0)
    n = 350
    y = rng.integers(0, 2, n)
    df = pd.DataFrame({
        "is_strictly_inside": (rng.random(n) < np.where(y, 0.8, 0.1)).astype(int),
        "dist_to_premises_m": np.where(y, rng.exponential(2, n), rng.exponential(40, n)),
        "dist_to_building_m": np.where(y, rng.exponential(15, n), rng.exponential(70, n)),
        "skyclip_campus_score": rng.normal(0.2, 0.03, n),
        "skyclip_pair_score": np.where(y, rng.normal(0.22, 0.03, n), rng.normal(0.17, 0.03, n)),
        "premises_area_sqm": rng.uniform(800, 9000, n),
        "name_token_similarity": np.where(y, rng.uniform(40, 100, n), rng.uniform(0, 60, n)),
    })
    df.loc[::17, "skyclip_pair_score"] = np.nan                # NaNs must be tolerated
    assert list(df.columns) == FEATURE_NAMES
    model, rep = train(df, pd.Series(y))
    assert rep["roc_auc"] > 0.9
    p = model.predict_proba(df)[:, 1]
    assert p.min() >= 0 and p.max() <= 1
    assert precision_threshold(y, p, 0.95) is not None




def test_heuristic_drift_band_with_buildings():
    """With real footprints the premises edge is an inferred buffer, not a wall: an
    anganwadi just outside it must land in review, not straight in OUTSIDE."""
    cfg = Config()
    assert classify(heuristic_probability(_row(1, 0, 5, 0)), cfg) == CONFIRMED   # inside
    # just outside -> review, not a cliff edge into OUTSIDE
    assert classify(heuristic_probability(_row(0, 0.1, 5, 0)), cfg) == REVIEW
    assert classify(heuristic_probability(_row(0, 10, 20, 0)), cfg) == REVIEW
    assert classify(heuristic_probability(_row(0, 20, 20, 0)), cfg) == OUTSIDE
    # a matching name widens the review band but never confirms on its own
    assert classify(heuristic_probability(_row(0, 30, 20, 100)), cfg) == REVIEW
    assert classify(heuristic_probability(_row(0, 0, 0, 100)), cfg) == REVIEW
    # distance must keep biting past 40 m (it used to be capped there)
    assert heuristic_probability(_row(0, 200, 100, 0)) < heuristic_probability(_row(0, 60, 100, 0))


def test_road_cut_keeps_school_buildings():
    """An OSM road centreline drawn over a building must not erase it from the premises."""
    shapely = pytest.importorskip("shapely")
    from shapely.geometry import LineString, box
    from geoai_colocation.postprocess import assemble_premises, building_cluster_polygon
    from shapely.geometry import Point

    cfg = Config()
    school = Point(0, 0)
    roof = box(-6, -6, 6, 6)              # 144 m2 building holding the school point
    road = LineString([(-50, 0), (50, 0)])  # centreline straight through the roof
    prem = assemble_premises(roof.buffer(10), [roof], [road], school, cfg)
    assert prem.contains(school)
    assert prem.area > roof.area, "road buffer erased the school's own footprint"

    poly, method, geoms = building_cluster_polygon(school, [roof], [road], cfg)
    assert method == "building_cluster" and poly.area > roof.area


def test_cluster_campus_contains_its_school():
    """A school point is accepted up to 25 m from its nearest building but the cluster is
    only buffered 10 m, so the campus must bridge the gap or it excludes its own school."""
    pytest.importorskip("shapely")
    from shapely.geometry import Point, box
    from geoai_colocation.postprocess import building_cluster_polygon

    cfg = Config()
    roof = box(0, 0, 12, 12)
    school = Point(-16, 6)          # 16 m from the roof: inside snap (25) but past buffer (10)
    poly, method, _ = building_cluster_polygon(school, [roof], [], cfg)
    assert method == "building_cluster"
    assert poly.contains(school), "campus excludes the school it describes"
    assert poly.intersects(roof)


def test_cluster_does_not_sprawl_across_a_village():
    """An 8 m gap chains house-to-house through a dense settlement, so growth must be
    bounded by distance from the school or the campus becomes the whole village."""
    pytest.importorskip("shapely")
    from shapely.geometry import Point, box
    from geoai_colocation.postprocess import building_cluster_polygon

    cfg = Config()
    school = Point(0, 0)
    # a terrace of 6x6 m houses every 12 m (6 m gaps < the 8 m cluster gap) out to 240 m
    row = [box(x, -3, x + 6, 3) for x in range(0, 240, 12)]
    poly, method, geoms = building_cluster_polygon(school, row, [], cfg)
    assert method == "building_cluster"
    furthest = max(b.distance(school) for b in geoms)
    assert furthest <= cfg.building_cluster_radius_m + 1e-6, (
        f"cluster reached {furthest:.0f} m, past the {cfg.building_cluster_radius_m:.0f} m cap")
    assert poly.area < cfg.cluster_area_guardrail_sqm
    # a named campus is allowed to reach further
    wide = building_cluster_polygon(school, row, [], cfg,
                                    max_radius=cfg.campus_cluster_radius_m)[2]
    assert max(b.distance(school) for b in wide) > cfg.building_cluster_radius_m


def test_heuristic_no_buildings():
    cfg = Config()
    area = math.pi * 15 ** 2
    row = lambda inside, d, name: pd.Series(dict(is_strictly_inside=inside, dist_to_premises_m=d,
        dist_to_building_m=float("nan"), premises_area_sqm=area, name_token_similarity=name))
    assert classify(heuristic_probability(row(1, 0, 0)), cfg) == CONFIRMED
    assert classify(heuristic_probability(row(0, 15, 0)), cfg) == REVIEW      # 30 m: GPS drift band
    assert classify(heuristic_probability(row(0, 85, 0)), cfg) == OUTSIDE     # 100 m


def test_names_maharashtra():
    from geoai_colocation.names import build_idf
    assert name_token_similarity("Z.P.P.SCHOOL KALEWADI", "Kalewadi") == 100
    assert name_token_similarity("Z.P.P.SCHOOL NEPTI", "Waghule Wasti") < 50
    assert normalize("Jeur Gaothan") == normalize("Jeur Gavthan")
    assert normalize("Waghule Vasti") == normalize("Waghule Wasti")
    idf = build_idf(["Ralegan Gavthan", "Ralegan Thadi", "Ralegan Gavthan", "Kalewadi"])
    assert idf["gavthan"] < idf["thadi"]
    assert name_token_similarity("Z.P.P.SCHOOL RALEGAN", "Ralegan Thadi", idf=idf) < 60
    assert name_token_similarity("Z.P.P.SCHOOL KALEWADI", "Kalewadi", idf=idf) == 100


def test_resolve_skyclip_checkpoint_picks_the_right_file(tmp_path):
    """SkyScript ships the weights as a zip of a training run, so --skyclip-ckpt has to
    accept a zip/dir and find the newest epoch inside it."""
    from geoai_colocation.vision import resolve_skyclip_checkpoint

    assert resolve_skyclip_checkpoint(None) is None
    direct = tmp_path / "skyclip.pt"
    direct.write_bytes(b"x")
    assert resolve_skyclip_checkpoint(str(direct)) == str(direct)

    run = tmp_path / "run" / "checkpoints"
    run.mkdir(parents=True)
    for n in (1, 9, 10):
        (run / f"epoch_{n}.pt").write_bytes(b"x" * n)
    got = resolve_skyclip_checkpoint(str(tmp_path / "run"))
    assert got.endswith("epoch_10.pt"), got        # 10 > 9, not string order

    (run / "epoch_latest.pt").write_bytes(b"x")
    assert resolve_skyclip_checkpoint(str(tmp_path / "run")).endswith("epoch_latest.pt")

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        resolve_skyclip_checkpoint(str(empty))


def test_resolve_skyclip_checkpoint_unpacks_a_zip(tmp_path):
    import zipfile
    from geoai_colocation.vision import resolve_skyclip_checkpoint

    z = tmp_path / "SkyCLIP_ViT_B32_top50pct.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("checkpoints/epoch_3.pt", "w" * 10)
        f.writestr("checkpoints/epoch_12.pt", "w" * 10)
        f.writestr("params.txt", "arch=ViT-B-32")
    got = resolve_skyclip_checkpoint(str(z))
    assert got.endswith("epoch_12.pt") and Path(got).exists()
    # second call reuses the unpacked directory rather than extracting again
    assert resolve_skyclip_checkpoint(str(z)) == got
