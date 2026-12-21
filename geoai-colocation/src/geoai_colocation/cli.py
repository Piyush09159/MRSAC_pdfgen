from __future__ import annotations
import argparse
from pathlib import Path

import joblib
import pandas as pd

from .config import ABLATIONS, Config


def main(argv=None):
    ap = argparse.ArgumentParser(prog="geoai-coloc")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the full pipeline")
    r.add_argument("--schools", required=True)      # .shp/.gpkg/.geojson, or CSV with lat,lon
    r.add_argument("--nurseries", required=True)
    r.add_argument("--school-id-col"); r.add_argument("--school-name-col")
    r.add_argument("--nursery-id-col"); r.add_argument("--nursery-name-col")
    r.add_argument("--roads")                       # optional; vector file with a `highway` column
    r.add_argument("--buildings")                   # optional; Overture / Google Open Buildings
    r.add_argument("--osm-schools")                 # optional; OSM amenity=school/landuse=education polygons
    r.add_argument("--landuse", help="optional; OSM landuse/leisure polygons (data/landuse.gpkg "
                                     "from `fetch`). Farmland and farmyard bound a campus like a "
                                     "road does; a mapped pitch or playground is the yard. Only "
                                     "the cost-surface campus (--campus grow) uses them.")
    r.add_argument("--campus", choices=("grow", "core"), default=Config.campus_mode,
                   help="core (default): the anchored building-cluster campus. grow: "
                        "cost-surface geodesic campus - region-grow from the school block over "
                        "a raster where dwellings, major roads and farmland are expensive. "
                        "grow is EXPERIMENTAL and currently worse: scored blind against the "
                        "surveyed OSM boundaries it gets IoU 0.205 vs 0.291, and only 20%% of "
                        "its polygon is really campus against 44%% for core (HANDOFF §6h).")
    r.add_argument("--imagery", help="stage-2 imagery: a tile provider name (esri, "
                   "esri-clarity, osm), an XYZ url template, or a COG/VRT path")
    r.add_argument("--imagery-zoom", type=int, help="force a tile zoom (default: the "
                   "deepest whose resolution is finer than --chip-res)")
    r.add_argument("--max-schools", type=int, help="only segment N schools, stratified by "
                   "building density (for trying the vision stage without a full run)")
    r.add_argument("--segment-all", action="store_true",
                   help="compute a campus for every school, not only those with an "
                        "anganwadi within the candidate radius (211 of 545 otherwise have none)")
    r.add_argument("--model")                       # joblib from `train` (else heuristic scorer)
    r.add_argument("--scorer", choices=("relational", "legacy"), default="relational",
                   help="relational (default): decide each pair from separation + road "
                        "crossings + buildings on the path, no campus boundary involved "
                        "(AUC 0.994 vs 0.924 on eval/ground_truth_pooled.csv). legacy: the "
                        "polygon containment route. Ignored when --model is given.")
    r.add_argument("--city", help="place name shown at the top of the map, e.g. "
                   "'Ahilyanagar'. Set it per district: the map is built to be one of "
                   "several and the reader must see which one they have open.")
    r.add_argument("--out", default="out")
    r.add_argument("--no-vision", action="store_true",
                   help="skip SAM2/SkyCLIP: building+15m buffer premises, geometry-only scoring")
    r.add_argument("--sam2-model", default=Config.sam2_model_id)
    r.add_argument("--skyclip-ckpt", help="SkyCLIP checkpoint (.pt, or the SkyScript .zip "
                   "- it is unpacked next to itself). Without it the auditor falls back "
                   "to generic CLIP and may not veto a mask.")
    r.add_argument("--skyclip-arch", default=Config.skyclip_arch,
                   help="must match the checkpoint: ViT-L-14 or ViT-B-32")
    r.add_argument("--utm-epsg", type=int)
    r.add_argument("--ablate", action="append", choices=sorted(ABLATIONS), default=[], metavar="ITEM",
                   help="turn an accuracy improvement OFF (repeatable), to measure its effect: "
                        + "; ".join(f"{k} = {v}" for k, v in ABLATIONS.items()))

    li = sub.add_parser("lite", help="quick run, no GDAL needed: point shapefiles/CSV -> map.html")
    li.add_argument("--schools", required=True); li.add_argument("--anganwadis", "--nurseries", required=True, dest="anganwadis")
    li.add_argument("--school-id-col"); li.add_argument("--school-name-col")
    li.add_argument("--aw-id-col"); li.add_argument("--aw-name-col")
    li.add_argument("--model"); li.add_argument("--title"); li.add_argument("--out", default="out_lite")

    fe = sub.add_parser("fetch", help="download OSM roads + Overture buildings for the data's area")
    fe.add_argument("--schools", required=True)
    fe.add_argument("--nurseries", required=True)
    fe.add_argument("--out", default="data")

    sv = sub.add_parser("serve", help="run the web GUI + JSON API (needs .[serve])")
    sv.add_argument("--schools"); sv.add_argument("--anganwadis", "--nurseries", dest="anganwadis")
    sv.add_argument("--source-config", help="JSON file describing the data source "
                    "(kind=file|api); overrides --schools/--anganwadis")
    sv.add_argument("--roads"); sv.add_argument("--buildings"); sv.add_argument("--osm-schools")
    sv.add_argument("--landuse")
    sv.add_argument("--model")
    sv.add_argument("--labels", default="labels.csv", help="where QA labels are persisted")
    sv.add_argument("--host", default="127.0.0.1"); sv.add_argument("--port", type=int, default=8000)
    sv.add_argument("--no-autorun", action="store_true", help="start idle; press Run in the UI")
    sv.add_argument("--utm-epsg", type=int)

    au = sub.add_parser("audit", help="check campus-quality invariants on a run's output")
    au.add_argument("--out", required=True, help="a run output dir (holds the .gpkg)")
    au.add_argument("--schools", required=True)
    au.add_argument("--school-id-col"); au.add_argument("--school-name-col")
    au.add_argument("--buildings", required=True)
    au.add_argument("--csv", help="write the per-school table here")

    i = sub.add_parser("inspect", help="show columns / CRS / sample rows of an input file")
    i.add_argument("path")

    t = sub.add_parser("train", help="train the XGBoost scorer on labelled pairs")
    t.add_argument("--features", required=True)    # pair_features.csv from `run`
    t.add_argument("--labels", required=True)      # CSV: school_id,nursery_id,label (1=inside, 0=outside)
    t.add_argument("--out", default="model.joblib")

    a = ap.parse_args(argv)
    if a.cmd == "run":
        from .pipeline import run
        from .vision import resolve_skyclip_checkpoint
        cfg = Config(sam2_model_id=a.sam2_model,
                     skyclip_checkpoint=resolve_skyclip_checkpoint(a.skyclip_ckpt),
                     skyclip_arch=a.skyclip_arch,
                     utm_epsg=a.utm_epsg, ablate=tuple(a.ablate),
                     imagery_zoom=a.imagery_zoom, campus_mode=a.campus)
        run(cfg, a.schools, a.nurseries, a.roads, a.buildings, a.out,
            imagery_path=a.imagery, model_path=a.model, vision=not a.no_vision,
            school_cols=(a.school_id_col, a.school_name_col),
            nursery_cols=(a.nursery_id_col, a.nursery_name_col),
            osm_schools_path=a.osm_schools, max_schools=a.max_schools,
            segment_all=a.segment_all, scorer=a.scorer, landuse_path=a.landuse,
            city=a.city)
    elif a.cmd == "lite":
        from .lite import run_lite
        run_lite(Config(), a.schools, a.anganwadis, a.out, (a.school_id_col, a.school_name_col),
                 (a.aw_id_col, a.aw_name_col), model_path=a.model, title=a.title)
    elif a.cmd == "audit":
        import geopandas as gpd
        from .audit import audit_premises, format_summary
        from .geo import load_points, utm_epsg_for
        schools = load_points(a.schools, a.school_id_col, a.school_name_col,
                              "school_id", "school_name")
        epsg = utm_epsg_for(*schools.geometry.union_all().centroid.coords[0])
        sm = schools.to_crs(epsg)
        prem = gpd.read_file(Path(a.out) / "school_nursery_colocation.gpkg",
                             layer="validated_school_premises").to_crs(epsg)
        bld = gpd.read_file(a.buildings).to_crs(epsg)
        pts = {str(r.school_id): r.geometry for r in sm.itertuples()}
        df, summary = audit_premises(prem, pts, bld, Config())
        print(format_summary(summary))
        if a.csv:
            df.to_csv(a.csv, index=False)
            print(f"\nper-school table -> {a.csv}")
    elif a.cmd == "serve":
        import json as _json
        from .server import serve
        if a.source_config:
            src = _json.loads(Path(a.source_config).read_text(encoding="utf-8"))
        elif a.schools and a.anganwadis:
            src = {"kind": "file", "schools": a.schools, "anganwadis": a.anganwadis}
        else:
            ap.error("serve needs --schools and --anganwadis, or --source-config")
        serve(src, Config(utm_epsg=a.utm_epsg), host=a.host, port=a.port, roads=a.roads,
              buildings=a.buildings, osm_schools=a.osm_schools, model=a.model,
              labels=a.labels, autorun=not a.no_autorun, landuse=a.landuse)
    elif a.cmd == "fetch":
        from .fetch import fetch_context
        fetch_context(a.schools, a.nurseries, a.out)
    elif a.cmd == "inspect":
        import geopandas as gpd
        g = gpd.read_file(a.path)
        print(f"{a.path}: {len(g)} features, CRS={g.crs}, geometry={sorted(g.geom_type.unique())}")
        print(g.drop(columns="geometry").head(5).to_string())
    else:
        from .scoring import train
        f = pd.read_csv(a.features, dtype={"school_id": str, "nursery_id": str})
        l = pd.read_csv(a.labels, dtype={"school_id": str, "nursery_id": str}, encoding="utf-8-sig")
        df = f.merge(l, on=["school_id", "nursery_id"], how="inner")
        model, report = train(df, df["label"])
        joblib.dump(model, a.out)
        print(report)


if __name__ == "__main__":
    main()
