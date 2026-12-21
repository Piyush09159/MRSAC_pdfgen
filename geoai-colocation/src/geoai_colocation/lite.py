"""Lite run: no GDAL/shapely/geopandas needed. Reads point shapefiles (or CSV) directly,
pairs within 200 m (haversine), premises = 15 m circle around the school point,
geometry + name scoring, and writes the map UI + CSVs.

Use it for a first look at the data; the full `run` (with roads, buildings, imagery)
gives proper campus polygons.
"""
from __future__ import annotations
import csv
import math
from collections import defaultdict
from pathlib import Path

import pandas as pd

from .config import FEATURE_NAMES, Config
from .names import build_idf, name_token_similarity
from .report import build_view_model, write_map
from .scoring import classify, predict

R_EARTH = 6371008.8


def haversine(lon1, lat1, lon2, lat2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    return 2 * R_EARTH * math.asin(math.sqrt(math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2))


def _guess(cols, kinds):
    for k in kinds:
        for c in cols:
            if k in c.lower():
                return c
    return None


def load_points_lite(path, id_col=None, name_col=None):
    path = str(path)
    if path.lower().endswith(".csv"):
        with open(path, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        cols = list(rows[0]) if rows else []
        lat_c, lon_c = _guess(cols, ["lat"]), _guess(cols, ["lon", "lng"])
        for r in rows:
            r["_x"], r["_y"] = float(r[lon_c]), float(r[lat_c])
    else:
        from .shpread import read
        base = path[:-4] if path.lower().endswith(".shp") else path
        prj = Path(base + ".prj")
        if prj.exists() and "GEOGCS" not in prj.read_text()[:10]:
            raise ValueError(f"{path} is projected ({prj.read_text()[:60]}...); use the full `run` command")
        fields, rows = read(base)
        rows = [r for r in rows if r]
        cols = [f[0] for f in fields]
    id_col = id_col or _guess(cols, ["udise", "awc_code", "code", "id"])
    name_col = name_col or _guess(cols, ["nam"])
    if id_col not in cols or (name_col and name_col not in cols):
        raise ValueError(f"{path}: pick --id/--name columns from {cols}")
    out = []
    for r in rows:
        x, y = r["_x"], r["_y"]
        if x is None or y is None or not (-180 <= x <= 180 and -90 <= y <= 90) or (x == 0 and y == 0):
            continue
        out.append({"id": str(r[id_col]), "name": str(r.get(name_col) or "").strip(), "lon": x, "lat": y})
    return out, id_col, name_col


def _circle(lon, lat, r_m, n=32):
    dlat = r_m / 111_320.0
    dlon = r_m / (111_320.0 * math.cos(math.radians(lat)))
    ring = [[lon + dlon * math.cos(2 * math.pi * k / n), lat + dlat * math.sin(2 * math.pi * k / n)] for k in range(n)]
    return {"type": "Polygon", "coordinates": [ring + [ring[0]]]}


def run_lite_points(cfg: Config, schools, aws, model_path=None, title=None, log=print):
    """Score already-loaded points and build the view model, writing nothing.

    This is the form the server uses: points may have come from a shapefile or from an
    HTTP registry API. `run_lite` wraps it with file loading and file output.
    """
    variants = not cfg.off("names")
    idf = None if cfg.off("names") else build_idf([a["name"] for a in aws])

    # grid bucket (~0.0025 deg) to avoid an all-pairs scan
    cell = 0.0025
    grid = defaultdict(list)
    for s in schools:
        grid[(int(s["lon"] // cell), int(s["lat"] // cell))].append(s)
    span = int(math.ceil(cfg.candidate_radius_m / (111_320 * cell * 0.9))) + 1

    rad = cfg.fallback_buffer_m
    area = math.pi * rad * rad
    rows = []
    for a in aws:
        gx, gy = int(a["lon"] // cell), int(a["lat"] // cell)
        for dx in range(-span, span + 1):
            for dy in range(-span, span + 1):
                for s in grid.get((gx + dx, gy + dy), ()):
                    r = haversine(s["lon"], s["lat"], a["lon"], a["lat"])
                    if r > cfg.candidate_radius_m:
                        continue
                    rows.append({"school_id": s["id"], "nursery_id": a["id"], "straight_dist_m": round(r, 1),
                                 "is_strictly_inside": int(r <= rad),
                                 "dist_to_premises_m": max(0.0, r - rad),
                                 "dist_to_building_m": float("nan"),
                                 "skyclip_campus_score": float("nan"), "skyclip_pair_score": float("nan"),
                                 "premises_area_sqm": area,
                                 "name_token_similarity": name_token_similarity(
                                     s["name"], a["name"], idf=idf, variants=variants)})
    feats = pd.DataFrame(rows, columns=["school_id", "nursery_id", "straight_dist_m", *FEATURE_NAMES])
    import joblib
    model = joblib.load(model_path) if model_path else None
    feats["containment_prob"] = predict(model, feats) if len(feats) else pd.Series(dtype=float)
    feats["status"] = feats.containment_prob.map(lambda p: classify(p, cfg)).astype(object)
    log(f"candidate pairs within {cfg.candidate_radius_m:.0f} m: {len(feats)}")

    S = {s["id"]: s for s in schools}; A = {a["id"]: a for a in aws}
    feats.insert(1, "school_name", feats.school_id.map(lambda i: S[i]["name"]))
    feats.insert(3, "anganwadi_name", feats.nursery_id.map(lambda i: A[i]["name"]))
    feats = feats.sort_values(["status", "containment_prob"], ascending=[True, False])

    paired = set(feats.school_id)
    vm = build_view_model(
        schools, aws,
        [{"school_id": r.school_id, "nursery_id": r.nursery_id, "prob": r.containment_prob,
          "status": r.status, "dist_m": r.straight_dist_m,
          "sep_m": r.straight_dist_m} for r in feats.itertuples()],
        [{"type": "Feature", "geometry": _circle(s["lon"], s["lat"], rad),
          "properties": {"school_id": s["id"], "method": "point_buffer"}} for s in schools if s["id"] in paired],
        title=title or "School & Anganwadi Co-location")
    log("anganwadi status: " + ", ".join(f"{k}={v}" for k, v in vm["counts"].items()))
    return feats, vm


def run_lite(cfg: Config, schools_path, anganwadis_path, out_dir, school_cols=(None, None),
             aw_cols=(None, None), model_path=None, title=None, log=print):
    """File in, file out: the `geoai-coloc lite` command."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    schools, sid_c, sname_c = load_points_lite(schools_path, *school_cols)
    aws, aid_c, aname_c = load_points_lite(anganwadis_path, *aw_cols)
    log(f"schools: {len(schools)} (id={sid_c}, name={sname_c}) | "
        f"anganwadis: {len(aws)} (id={aid_c}, name={aname_c})")

    feats, vm = run_lite_points(cfg, schools, aws, model_path=model_path, title=title, log=log)
    S = {s["id"]: s for s in schools}
    feats.to_csv(out_dir / "pair_features.csv", index=False)
    write_map(out_dir / "map.html", vm)

    with open(out_dir / "anganwadi_status.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["anganwadi_id", "anganwadi_name", "lat", "lon", "status", "score", "school_id", "school_name", "distance_m"])
        for a in vm["anganwadis"]:
            s = S.get(a["school_id"]) if a["school_id"] else None
            w.writerow([a["id"], a["name"], a["lat"], a["lon"], a["status"], a["prob"], a["school_id"] or "",
                        s["name"] if s else "", a["dist_m"] if a["dist_m"] is not None else ""])
    log(f"Map UI: {out_dir / 'map.html'}")
    return feats, vm
