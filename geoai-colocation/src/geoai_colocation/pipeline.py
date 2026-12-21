"""End-to-end run: raw CSV/vector inputs -> school_nursery_colocation.gpkg + feature table."""
from __future__ import annotations
from pathlib import Path
import geopandas as gpd
import joblib
import pandas as pd

from .config import RELATIONAL_CONFIRM, RELATIONAL_REVIEW, Config
from .export import write_geopackage
from .features import FEATURE_NAMES, compute_features
from .relational import relational_features
from .walkaround import walk_around
from .geo import load_points, utm_epsg_for
from .names import build_idf
from .postprocess import merge_shared_campuses
from .premises import PremisesBuilder
from .scoring import (CONFIRMED, OUTSIDE, REVIEW, classify, predict,
                      relational_probability)
from .report import build_view_model, write_map
from .stage1 import candidate_pairs_memory

# OSM ways that cross a campus without being a boundary (kept out of negatives / road cut)
NON_BARRIER_WAYS = {"footway", "path", "pedestrian", "service", "track", "steps", "cycleway",
                    "bridleway", "corridor", "proposed", "construction"}


def run_from_frames(cfg: Config, schools, nurseries, roads_path, buildings_path,
                    osm_schools_path=None, imagery_path=None, model_path=None,
                    vision: bool = False, log=print, max_schools=None,
                    segment_all: bool = False, scorer: str = "relational",
                    landuse_path=None, city=None):
    """Score EPSG:4326 point GeoDataFrames and build the view model, writing nothing.

    `schools` needs school_id/school_name, `nurseries` nursery_id/nursery_name. This is
    the form the server uses, where the points may have come from an HTTP registry API
    rather than a shapefile. roads/buildings/osm_schools paths are optional.
    Returns (features, view_model, premises_gdf, epsg, nurseries_in_metric_crs).
    """
    c = schools.geometry.union_all().centroid
    epsg = cfg.utm_epsg or utm_epsg_for(c.x, c.y)
    schools_m, nurseries_m = schools.to_crs(epsg), nurseries.to_crs(epsg)
    empty = lambda: gpd.GeoDataFrame(geometry=[], crs=epsg)
    roads = gpd.read_file(roads_path).to_crs(epsg) if roads_path else empty()
    bldgs = gpd.read_file(buildings_path).to_crs(epsg) if buildings_path else empty()
    osm_sch = gpd.read_file(osm_schools_path).to_crs(epsg) if osm_schools_path else empty()
    # OSM landuse/leisure: farmland and farmyard bound a compound as firmly as a road,
    # and a mapped pitch or playground IS the yard. Only a cost-surface campus can use
    # them, so this is optional and absent-by-default.
    landuse = gpd.read_file(landuse_path).to_crs(epsg) if landuse_path else empty()
    if not roads_path:
        log("WARNING: no roads given - no barrier pruning, no road negatives")
    if not buildings_path:
        log("WARNING: no buildings given - premises fall back to a point buffer around the school")
    log(f"CRS EPSG:{epsg} | schools={len(schools_m)} nurseries={len(nurseries_m)}")

    if cfg.ablate:
        log("ABLATED (turned off for this run): " + ", ".join(cfg.ablate))

    # Build IDF from nursery names (down-weight common village tokens)
    idf = None if cfg.off("names") else build_idf(nurseries["nursery_name"].tolist())

    # ---- Stage 1. Roads stay available for the premises road-cut even when barrier
    # pruning is ablated, so the §6.1 comparison changes only the pair filter.
    barriers = None if cfg.off("road_barrier") else roads
    pairs = candidate_pairs_memory(schools_m, nurseries_m, barriers, cfg)
    log(f"Stage 1: {len(pairs)} candidate pairs, {pairs.school_id.nunique()} schools need segmentation")

    if len(roads) and cfg.road_class_col in roads:
        roads = roads[~roads[cfg.road_class_col].astype(str).isin(NON_BARRIER_WAYS)]

    # ---- Stage 2/3 models (optional)
    imagery = segmenter = auditor = None
    if vision:
        spec = imagery_path or cfg.imagery_source
        if not spec:
            raise ValueError("--imagery is required unless --no-vision is set "
                             "(try --imagery esri, an XYZ url, or a COG path)")
        from .tiles import build_imagery
        from .vision import Sam2Segmenter, SkyClipAuditor
        imagery = build_imagery(spec, epsg, cache_dir=cfg.tile_cache_dir,
                                zoom=cfg.imagery_zoom, log=log)
        log(f"imagery: {spec}")
        segmenter = Sam2Segmenter(cfg.sam2_model_id)
        log(f"SAM 2: {cfg.sam2_model_id} on {segmenter.device}")
        try:
            auditor = SkyClipAuditor(cfg, log=log)
            log(f"auditor weights: {auditor.weights}")
        except Exception as exc:
            # segmentation is still worth running without the contrastive audit
            log(f"auditor unavailable ({type(exc).__name__}: {exc}); continuing without it")
            auditor = None
    builder = PremisesBuilder(cfg, imagery, segmenter, auditor)

    s_idx = schools_m.set_index("school_id")
    n_idx = nurseries_m.set_index("nursery_id")
    r_sindex, b_sindex, o_sindex = roads.sindex, bldgs.sindex, osm_sch.sindex
    l_sindex = landuse.sindex
    from shapely.geometry import box
    rows, premises = [], []

    groups = list(pairs.groupby("school_id"))
    if segment_all:
        # Only schools with an anganwadi within the candidate radius get paired, so by
        # default 211 of 545 schools never get a campus and cannot be inspected on the map.
        # The campus is useful on its own, so allow segmenting every school.
        paired = {sid for sid, _ in groups}
        empty = pairs.iloc[0:0]
        groups = groups + [(sid, empty) for sid in s_idx.index if sid not in paired]
        log(f"segmenting all {len(groups)} schools (not just the {len(paired)} paired)")
    if max_schools and max_schools < len(groups):
        # Stratify by how built-up the school's surroundings are. `groups[:N]` took the
        # first N ids - one administrative block - which excluded every hamlet-grab case
        # and made the earlier vision conclusions unsafe.
        import numpy as _np
        half = cfg.chip_size_m / 2
        density = []
        for sid, _g in groups:
            s_ = s_idx.loc[sid]
            bb = box(s_.geometry.x - half, s_.geometry.y - half,
                     s_.geometry.x + half, s_.geometry.y + half)
            density.append(len(b_sindex.query(bb, predicate="intersects")))
        order = _np.argsort(density)
        picks = _np.linspace(0, len(order) - 1, max_schools).astype(int)
        chosen = {order[i] for i in picks}
        groups = [g for i, g in enumerate(groups) if i in chosen]
        log(f"limiting segmentation to {len(groups)} schools, stratified by building "
            f"density ({min(density)}-{max(density)} footprints in chip)")
    for i, (sid, grp) in enumerate(groups, 1):
        if vision and i % 10 == 0:
            log(f"segmenting {i}/{len(groups)} schools")
        s = s_idx.loc[sid]
        xy = (s.geometry.x, s.geometry.y)
        half = cfg.chip_size_m / 2
        bb = box(xy[0] - half, xy[1] - half, xy[0] + half, xy[1] + half)
        near_b = list(bldgs.geometry.iloc[b_sindex.query(bb, predicate="intersects")])
        near_r = list(roads.geometry.iloc[r_sindex.query(bb, predicate="intersects")])
        near_o = list(osm_sch.geometry.iloc[o_sindex.query(bb, predicate="intersects")]) if len(osm_sch) else []
        near_l = landuse.iloc[l_sindex.query(bb, predicate="intersects")] if len(landuse) else None
        prem = builder.build(str(sid), s.school_name, xy, near_b, near_r,
                             osm_schools=near_o, landuse=near_l)
        premises.append(prem)
        for nid in grp.nursery_id:
            n = n_idx.loc[nid]
            nxy = (n.geometry.x, n.geometry.y)
            f = compute_features(prem, xy, nxy, s.school_name,
                                 n.nursery_name, auditor, cfg, idf=idf)
            # Boundary-free evidence for every pair. DIAGNOSTIC columns beside
            # FEATURE_NAMES, never inside it (HANDOFF rule: the 7 names are fixed).
            rel = relational_features(xy, nxy, roads, r_sindex, bldgs, b_sindex)
            # When something IS on the straight line, ask whether you can simply walk
            # round it without crossing a road (walkaround.py). Only then - for a clear
            # line there is nothing to route around, and the grid is the slow part.
            if rel["buildings_on_path"] or rel["major_crossings"]:
                rel.update(walk_around(xy, nxy, roads, r_sindex, bldgs, b_sindex))
            else:
                rel.update({"walk_ok": True, "walk_len_m": round(rel["separation_m"], 1),
                            "detour_ratio": 1.0})
            rows.append({"school_id": sid, "nursery_id": nid, **f, **rel})
        prem.image = None   # free the chip

    REL_COLS = ["separation_m", "barrier_crossings", "major_crossings", "buildings_on_path",
                "walk_ok", "walk_len_m", "detour_ratio"]
    feats = pd.DataFrame(rows, columns=["school_id", "nursery_id", *FEATURE_NAMES, *REL_COLS])
    model = joblib.load(model_path) if model_path else None

    if model is None and scorer == "relational":
        # Default since the 53-pair adjudication in eval/ground_truth_pooled.csv: the
        # boundary-free scorer ranks at AUC 0.994 against those labels where the
        # polygon-based route managed 0.924, and doubles CONFIRMED recall (78% vs 35%) at
        # the same 100% precision. The campus polygon stays in the output for display and
        # audit; it no longer decides anything.
        feats["containment_prob"] = (
            feats.apply(relational_probability, axis=1)
            if len(feats) else pd.Series(dtype=float))
        feats["status"] = feats.containment_prob.map(
            lambda p: (CONFIRMED if p >= RELATIONAL_CONFIRM
                       else REVIEW if p >= RELATIONAL_REVIEW else OUTSIDE)).astype(object)
    else:
        feats["containment_prob"] = predict(model, feats) if len(feats) else pd.Series(dtype=float)
        feats["status"] = feats.containment_prob.map(lambda p: classify(p, cfg)).astype(object)

    prem_gdf = gpd.GeoDataFrame(
        [{"school_id": p.school_id, "method": p.method, "area_sqm": p.area_sqm,
          "campus_confidence": round(p.confidence, 3), "campus_status": p.campus_status,
          "anchor_area_sqm": round(p.anchor_area_sqm, 1),
          "n_dwellings_inside": p.n_dwellings_inside,
          "dwelling_cover": (round(p.dwelling_cover, 4)
                             if p.dwelling_cover is not None else None),
          "flags": ",".join(p.flags), "geometry": p.polygon} for p in premises],
        geometry="geometry", crs=epsg)
    # The uncertainty halo travels as its own layer: same ids, looser boundary. It is not
    # a second campus claim, it is how far this one could reach.
    ext_gdf = gpd.GeoDataFrame(
        [{"school_id": p.school_id, "area_sqm": round(float(p.extent.area), 1),
          "geometry": p.extent} for p in premises if p.extent is not None],
        geometry="geometry", crs=epsg)

    # Campus quality travels with every pair, as DIAGNOSTIC columns. FEATURE_NAMES stays
    # exactly the 7 the models were trained on (HANDOFF §8 rule 1) - these sit beside them so
    # a reviewer can see which confirmations rest on a campus we could not locate, and a
    # future `train` can opt in once labels exist.
    camp = {p.school_id: p for p in premises}
    feats["campus_status"] = feats.school_id.map(
        lambda i: camp[i].campus_status if i in camp else None)
    feats["campus_confidence"] = feats.school_id.map(
        lambda i: round(camp[i].confidence, 3) if i in camp else None)
    feats["campus_method"] = feats.school_id.map(
        lambda i: camp[i].method if i in camp else None)
    feats["n_dwellings_in_premises"] = feats.school_id.map(
        lambda i: camp[i].n_dwellings_inside if i in camp else None)

    prem_gdf = merge_shared_campuses(
        prem_gdf, {str(r.school_id): r.geometry for r in schools_m.itertuples()}, cfg, log,
        school_names={str(r.school_id): r.school_name for r in schools_m.itertuples()})

    # A campus we could not locate must never produce a confident answer: cap every pair
    # belonging to it at review. Better to tell the state "we could not find this campus"
    # than to assert an anganwadi sits inside a polygon that is actually someone's house.
    #
    # ONLY when the polygon is what decided the pair. The relational scorer never claims
    # anything about a polygon - it claims the two points are close with no barrier
    # between them - so an undetected campus is no reason to doubt it. Measured against
    # eval/ground_truth_pooled.csv the cap demoted 4 true pairs (at 5.9, 10.5, 14.6 and
    # 24.1 m separation, scored 0.98/0.98/0.96/0.77) and zero false ones, dropping recall
    # from 78.3% to 60.9% at an unchanged 100% precision.
    polygon_decided = model is not None or scorer != "relational"
    weak = {p.school_id for p in premises if p.campus_status == "NOT_DETECTED"}
    if weak and polygon_decided:
        capped = feats.school_id.isin(weak) & (feats.status == CONFIRMED)
        feats.loc[capped, "status"] = REVIEW
        log(f"campus NOT_DETECTED for {len(weak)} schools -> {int(capped.sum())} "
            f"confirmations capped at review")
    elif weak:
        log(f"campus NOT_DETECTED for {len(weak)} schools; the relational scorer does not "
            f"rest on the polygon, so no confirmation is capped (see §6i)")
    by_status = pd.Series([p.campus_status for p in premises]).value_counts()
    log("Campus confidence:\n" + by_status.to_string())

    # ---- view model for the UI
    prem_ll = prem_gdf.to_crs(4326)
    ext_ll = ext_gdf.to_crs(4326) if len(ext_gdf) else ext_gdf
    vm = build_view_model(
        city=city,
        schools=[{"id": r.school_id, "name": r.school_name, "lat": r.geometry.y, "lon": r.geometry.x}
                 for r in schools.itertuples()],
        anganwadis=[{"id": r.nursery_id, "name": r.nursery_name, "lat": r.geometry.y, "lon": r.geometry.x}
                    for r in nurseries.itertuples()],
        pairs=[{"school_id": r.school_id, "nursery_id": r.nursery_id, "prob": r.containment_prob,
                "status": r.status, "dist_m": r.dist_to_premises_m,
                "sep_m": getattr(r, "separation_m", None),
                "major_crossings": getattr(r, "major_crossings", None),
                "buildings_on_path": getattr(r, "buildings_on_path", None),
                "walk_ok": getattr(r, "walk_ok", None),
                "detour_ratio": getattr(r, "detour_ratio", None)}
               for r in feats.itertuples()],
        premises_features=[{"type": "Feature", "geometry": r.geometry.__geo_interface__,
                            "properties": {"school_id": r.school_id, "method": r.method,
                                           "campus_status": r.campus_status,
                                           "campus_confidence": r.campus_confidence,
                                           "area_sqm": round(r.area_sqm)}}
                           for r in prem_ll.itertuples()],
        extent_features=[{"type": "Feature", "geometry": r.geometry.__geo_interface__,
                          "properties": {"school_id": r.school_id,
                                         "area_sqm": round(r.area_sqm)}}
                         for r in ext_ll.itertuples()] if len(ext_ll) else [],
    )
    log("Status counts:\n" + feats.status.value_counts().to_string())
    return feats, vm, prem_gdf, epsg, nurseries_m, ext_gdf


def run(cfg: Config, schools_path, nurseries_path, roads_path, buildings_path, out_dir,
        imagery_path: str | None = None, model_path: str | None = None, vision: bool = True,
        school_cols=(None, None), nursery_cols=(None, None),
        osm_schools_path: str | None = None, log=print, max_schools=None,
        segment_all: bool = False, scorer: str = "relational",
        landuse_path: str | None = None, city: str | None = None):
    """File in, file out: the `geoai-coloc run` command."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    schools = load_points(schools_path, *school_cols, "school_id", "school_name")
    nurseries = load_points(nurseries_path, *nursery_cols, "nursery_id", "nursery_name")

    feats, vm, prem_gdf, epsg, nurseries_m, ext_gdf = run_from_frames(
        cfg, schools, nurseries, roads_path, buildings_path, osm_schools_path,
        imagery_path=imagery_path, model_path=model_path, vision=vision, log=log,
        max_schools=max_schools, segment_all=segment_all, scorer=scorer,
        landuse_path=landuse_path, city=city)

    feats.to_csv(out_dir / "pair_features.csv", index=False)
    matched = feats.merge(nurseries_m[["nursery_id", "nursery_name", "geometry"]],
                          on="nursery_id")
    matched_gdf = gpd.GeoDataFrame(matched, geometry="geometry", crs=epsg)
    write_geopackage(out_dir / "school_nursery_colocation.gpkg", prem_gdf, matched_gdf,
                     matched_gdf[matched_gdf.status == REVIEW], extent_gdf=ext_gdf)
    write_map(out_dir / "map.html", vm)
    log(f"Map UI: {out_dir / 'map.html'}")
    return feats
