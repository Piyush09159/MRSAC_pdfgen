"""Campus-quality invariants, checkable without ground truth.

The project repeatedly measured *movement* (counts changing between runs) and mistook it
for *correctness*. These are properties a true campus must have regardless of labels, so a
regression shows up as a failed invariant rather than as a number that merely moved.

    geoai-coloc audit --out out_all --buildings data/buildings.gpkg \
        --schools Location_Data/School_Location.shp --school-id-col udise_code
"""
from __future__ import annotations

import pandas as pd


def audit_premises(prem_gdf, school_pts: dict, buildings_gdf, cfg) -> tuple:
    """Returns (per-school DataFrame, summary dict). Everything in a metric CRS."""
    from .postprocess import classify_footprints

    bidx = buildings_gdf.sindex
    bgeom = buildings_gdf.geometry
    rows = []
    for r in prem_gdf.itertuples():
        g = r.geometry
        sid = str(r.school_id)
        hits = [bgeom.iloc[i] for i in bidx.query(g, predicate="intersects")]
        inside = [b for b in hits if b.intersection(g).area > 0.5 * b.area]
        classes = classify_footprints(inside, cfg) if inside else {}
        dwell = [b for b in inside if classes.get(id(b)) == "dwelling"]
        pt = school_pts.get(sid)
        rows.append({
            "school_id": sid,
            "method": getattr(r, "method", None),
            "campus_status": getattr(r, "campus_status", None),
            "campus_confidence": getattr(r, "campus_confidence", None),
            "campus_id": getattr(r, "campus_id", sid),
            "area_sqm": g.area,
            "n_buildings": len(inside),
            "n_dwellings": len(dwell),
            "largest_building_sqm": max((b.area for b in inside), default=0.0),
            "built_ratio": sum(b.intersection(g).area for b in inside) / g.area if g.area else 0,
            "contains_school_point": bool(pt is not None and g.contains(pt)),
            "dist_point_to_premises_m": 0.0 if (pt is not None and g.contains(pt))
            else (g.distance(pt) if pt is not None else float("nan")),
        })
    df = pd.DataFrame(rows)

    # --- pairwise conflicts: two DIFFERENT campuses claiming the same ground
    pidx = prem_gdf.sindex
    cid = list(prem_gdf.get("campus_id", prem_gdf.school_id).astype(str))
    sids = list(prem_gdf.school_id.astype(str))
    geoms = list(prem_gdf.geometry)
    conflicts, shared_ok, far_conflicts = 0, 0, 0
    for i in range(len(geoms)):
        for j in pidx.query(geoms[i], predicate="intersects"):
            if j <= i or geoms[i].intersection(geoms[j]).area <= 1.0:
                continue
            if cid[i] == cid[j]:
                shared_ok += 1
                continue
            conflicts += 1
            pa, pb = school_pts.get(sids[i]), school_pts.get(sids[j])
            if pa is not None and pb is not None and pa.distance(pb) > 50:
                far_conflicts += 1

    def q(col, p):
        return float(df[col].quantile(p)) if len(df) else float("nan")

    checks = {
        # hard invariants
        "contains_own_school_point": (int(df.contains_school_point.sum()), len(df), "=="),
        # An OSM polygon is a surveyed boundary, not an inference - a genuinely large
        # college campus is a fact about the world, not a failure of the extractor.
        "area_within_school_norms": (
            int(((df.area_sqm >= cfg.campus_min_area_sqm)
                 & ((df.area_sqm <= cfg.area_guardrail_sqm)
                    | (df.method == "osm_polygon"))).sum()), len(df), "=="),
        # statistical invariants
        "dwellings_p95_le_2": (q("n_dwellings", 0.95), 2, "<="),
        # A raw building count is NOT a failure signal. The campuses holding the most
        # buildings here are urban multi-block schools in Ahmednagar - 15-17 footprints at
        # built_ratio 0.40-0.50 with 0-2 dwellings, which is exactly what a real city school
        # looks like. What distinguishes a hamlet grab is that the buildings are DWELLINGS
        # and the polygon is mostly empty ground between them.
        "no_dwelling_dominated_campus": (
            int(((df.n_dwellings >= 5)
                 & (df.n_dwellings / df.n_buildings.clip(lower=1) >= 0.7)).sum()), 0, "=="),
        "built_ratio_p10_ge_0.08": (q("built_ratio", 0.10), 0.08, ">="),
        "buildings_p90_le_12": (q("n_buildings", 0.90), 12, "<="),
        "has_school_block_80pct": (
            float((df.largest_building_sqm >= cfg.school_block_min_sqm).mean()), 0.80, ">="),
        "median_area_in_norms": (float(df.area_sqm.median()) if len(df) else 0,
                                 (1000, 4000), "between"),
        "no_far_conflicts": (far_conflicts, 0, "=="),
    }
    summary = {
        "n": len(df),
        "area_median": float(df.area_sqm.median()) if len(df) else 0,
        "area_p90": q("area_sqm", 0.9),
        "area_max": float(df.area_sqm.max()) if len(df) else 0,
        "buildings_median": float(df.n_buildings.median()) if len(df) else 0,
        "buildings_p90": q("n_buildings", 0.9),
        "buildings_max": float(df.n_buildings.max()) if len(df) else 0,
        "dwellings_p95": q("n_dwellings", 0.95),
        "built_ratio_median": float(df.built_ratio.median()) if len(df) else 0,
        "contains_point": f"{int(df.contains_school_point.sum())}/{len(df)}",
        "no_school_block": int((df.largest_building_sqm < cfg.school_block_min_sqm).sum()),
        "conflicts_between_campuses": conflicts,
        "conflicts_points_over_50m": far_conflicts,
        "overlaps_within_shared_campus": shared_ok,
        "by_status": df.campus_status.value_counts().to_dict() if "campus_status" in df else {},
        "checks": checks,
    }
    return df, summary


def format_summary(summary: dict) -> str:
    out = [f"campuses audited: {summary['n']}", ""]
    out.append(f"  area m2          median {summary['area_median']:.0f}  "
               f"p90 {summary['area_p90']:.0f}  max {summary['area_max']:.0f}")
    out.append(f"  buildings inside median {summary['buildings_median']:.0f}  "
               f"p90 {summary['buildings_p90']:.0f}  max {summary['buildings_max']:.0f}")
    out.append(f"  dwellings p95    {summary['dwellings_p95']:.1f}")
    out.append(f"  built ratio      median {summary['built_ratio_median']:.3f}")
    out.append(f"  contains point   {summary['contains_point']}")
    out.append(f"  no school block  {summary['no_school_block']}")
    out.append(f"  campus conflicts {summary['conflicts_between_campuses']} "
               f"({summary['conflicts_points_over_50m']} with points >50 m apart)")
    if summary["by_status"]:
        out.append(f"  status           {summary['by_status']}")
    out.append("")
    out.append("  INVARIANTS")
    for name, (got, want, op) in summary["checks"].items():
        if op == "==":
            ok = got == want
        elif op == "<=":
            ok = got <= want
        elif op == ">=":
            ok = got >= want
        else:
            ok = want[0] <= got <= want[1]
        mark = "PASS" if ok else "FAIL"
        got_s = f"{got:.2f}" if isinstance(got, float) else str(got)
        out.append(f"    [{mark}] {name:<28} got {got_s:<10} want {op} {want}")
    return "\n".join(out)
