"""Stage 3.4 - raster mask -> vector, and watertight premises assembly.

Premises = FillHoles( Difference( Union(mask3, school_buildings), buffered_roads ) ), simplified.
"""
from __future__ import annotations
import numpy as np
from shapely.geometry import LineString, Point, Polygon, shape
from shapely.ops import unary_union

from .chip import ChipGeometry
from .config import Config


def mask_to_polygon(mask: np.ndarray, chip: ChipGeometry, school_pt: Point):
    """Binary mask (H,W) -> metric-CRS polygon; keeps the part holding the school (else the largest)."""
    from rasterio import features
    from rasterio.transform import from_origin

    transform = from_origin(chip.minx, chip.maxy, chip.res, chip.res)
    polys = [shape(g) for g, v in features.shapes(mask.astype("uint8"), mask=mask.astype(bool),
                                                  transform=transform) if v == 1]
    if not polys:
        return None
    merged = unary_union(polys)
    return _pick_part(merged, school_pt)


def _pick_part(geom, pt: Point):
    parts = [g for g in getattr(geom, "geoms", [geom]) if isinstance(g, Polygon) and not g.is_empty]
    if not parts:
        return None
    holding = [p for p in parts if p.buffer(1.0).contains(pt)]
    return max(holding or parts, key=lambda p: p.area)


def assemble_premises(mask_poly, buildings, roads, school_pt: Point, cfg: Config):
    """Returns a single Polygon (metric CRS) or None."""
    pieces = [g for g in [mask_poly, *buildings] if g is not None and not g.is_empty]
    if not pieces:
        return None
    union = unary_union(pieces).buffer(0)
    if roads:
        road_poly = unary_union([r.buffer(cfg.road_half_width_m) for r in roads])
        carved = union.difference(road_poly)
        # OSM road centrelines routinely run over building footprints, so the
        # road_half_width_m buffer can erase the school's own roofs and leave _pick_part
        # holding a sliver. A road drawn across a building is a mapping artifact, not a
        # campus boundary: cut the open ground, then put the footprints back.
        roofs = [g for g in buildings if g is not None and not g.is_empty]
        union = unary_union([carved, *roofs]).buffer(0) if roofs else carved
    part = _pick_part(union, school_pt)
    if part is None:
        return None
    if cfg.fill_holes:
        part = Polygon(part.exterior)                   # FillHoles
    part = part.simplify(cfg.simplify_tol_m, preserve_topology=True)   # Douglas-Peucker
    return part if part.is_valid else part.buffer(0)


def fallback_polygon(buildings, school_pt: Point, roads, cfg: Config):
    """Building footprint + morphological buffer (or a point buffer if no roof matched)."""
    if buildings:
        base = unary_union(buildings).buffer(cfg.fallback_buffer_m)
        method = "building_buffer"
    else:
        base = school_pt.buffer(cfg.fallback_buffer_m)
        method = "point_buffer"
    return assemble_premises(base, buildings or [], roads, school_pt, cfg), method


def _aspect_ratio(geom) -> float:
    """Length/width of the minimum rotated rectangle. School blocks are elongated."""
    try:
        mrr = geom.minimum_rotated_rectangle
        xs, ys = mrr.exterior.coords.xy
        import math as _m
        sides = [_m.dist((xs[i], ys[i]), (xs[i + 1], ys[i + 1])) for i in range(4)]
        long_, short = max(sides[0], sides[1]), min(sides[0], sides[1])
        return long_ / short if short > 0 else 1.0
    except Exception:
        return 1.0


def classify_footprints(buildings, cfg: Config) -> dict:
    """id(geom) -> 'block' | 'ancillary' | 'dwelling'.

    Overture footprints here carry NO semantics - every `class`/`subtype`/`names` field is
    null, because they are ML-derived Google Open Buildings polygons. So school-vs-dwelling
    has to come from geometry. District roof sizes: median 49 m2, p90 154 m2.
    """
    out = {}
    for b in buildings:
        a = b.area
        if a >= cfg.school_block_min_sqm or (a >= cfg.school_block_elongated_min_sqm
                                             and _aspect_ratio(b) >= cfg.school_block_min_ar):
            out[id(b)] = "block"
        elif a >= cfg.ancillary_min_sqm:
            out[id(b)] = "ancillary"
        else:
            out[id(b)] = "dwelling"
    return out


def select_anchor(school_pt: Point, buildings, classes: dict, cfg: Config):
    """Pick the footprint the campus is built around. Returns (geom, method, flags).

    The old code took `min(buildings, key=distance)` with no size test, so for 98 of 334
    schools the campus was seeded on a hut and then flood-filled through the hamlet. An
    anchor must be school-scale; an elongated one wins from further away.
    """
    near = [b for b in buildings if b.distance(school_pt) <= cfg.anchor_search_m]
    if not near:
        return None, "point_core", ["no_building_match"]

    blocks = [b for b in near if classes.get(id(b)) == "block"]
    if blocks:
        def cost(b):
            d = b.distance(school_pt)
            if _aspect_ratio(b) >= cfg.anchor_min_ar:
                d -= cfg.anchor_elongation_bonus_m      # prefer long thin school blocks
            return d
        return min(blocks, key=cost), "school_block", []

    anc = [b for b in near if classes.get(id(b)) == "ancillary"]
    if anc:
        return min(anc, key=lambda b: b.distance(school_pt)), "nearest_block", ["no_school_block"]

    # only dwelling-sized roofs anywhere near: we cannot locate a campus here
    return (min(near, key=lambda b: b.distance(school_pt)), "nearest_roof",
            ["no_school_block", "dwelling_anchor"])


def campus_core(school_pt: Point, buildings, roads, cfg: Config):
    """Anchored, semantically-constrained campus.

    Growth passes only through 'block'/'ancillary' footprints, bounded by core_radius_m
    from the ANCHOR, and every non-core dwelling is then subtracted. That is what stops a
    campus becoming the hamlet: the old flood fill used `within 8 m of any roof`, which in a
    gavthan (2-6 m between houses) is a connected graph over the whole settlement.

    Returns (polygon, method, core_geoms, flags, n_dwellings_inside).
    """
    if not buildings:
        poly = school_pt.buffer(cfg.fallback_buffer_m)
        return poly, "point_core", [], ["no_building_match"], 0

    classes = classify_footprints(buildings, cfg)
    anchor, method, flags = select_anchor(school_pt, buildings, classes, cfg)
    if anchor is None:
        poly = school_pt.buffer(cfg.fallback_buffer_m)
        return poly, "point_core", [], flags, 0

    road_poly = unary_union([r.buffer(cfg.road_half_width_m) for r in roads]) if roads else None
    centre = anchor.centroid
    growable = [b for b in buildings
                if classes.get(id(b)) in ("block", "ancillary")
                and b.distance(centre) <= cfg.core_radius_m]
    if anchor not in growable:
        growable.append(anchor)

    core = {id(anchor)}
    frontier = [anchor]
    while frontier:
        cur = frontier.pop()
        reach = cur.buffer(cfg.annex_gap_m)
        for b in growable:
            if id(b) in core or not reach.intersects(b):
                continue
            if road_poly is not None:
                # a real 2-point segment. The previous code used
                # `cur.centroid.union(b.centroid).convex_hull`, whose convex hull is a
                # degenerate LineString of zero area, so the road test rarely fired and
                # clusters hopped lanes freely.
                if road_poly.intersects(LineString([cur.centroid, b.centroid])):
                    continue
            core.add(id(b))
            frontier.append(b)

    core_geoms = [b for b in buildings if id(b) in core]
    # A hard cap from the registry point as well as from the anchor: with only the anchor
    # bound, a chain of blocks walked one campus from 1,747 to 15,100 m2.
    reach = school_pt.buffer(cfg.campus_max_radius_m)
    core_geoms = [b for b in core_geoms if b is anchor or b.intersects(reach)]
    base = unary_union(core_geoms).buffer(cfg.campus_buffer_m)
    poly = assemble_premises(base, core_geoms, roads, school_pt, cfg)
    if poly is None:
        poly = unary_union(core_geoms).buffer(cfg.campus_buffer_m)

    # subtract every dwelling that is not part of the campus
    n_dwell = 0
    if not cfg.off("dwelling_exclusion"):
        strays = [b for b in buildings
                  if id(b) not in core and classes.get(id(b)) == "dwelling"
                  and b.intersects(poly)]
        n_dwell = len(strays)
        if strays:
            poly = poly.difference(
                unary_union([b.buffer(cfg.dwelling_clearance_m) for b in strays]))

    # The campus must still hold its own buildings and its own registry point - and the two
    # must stay CONNECTED. Subtracting dwellings can sever the point disc from the anchor,
    # leaving _pick_part holding only the 201 m2 disc (JAMB collapsed to 196 m2 this way).
    # A corridor from the point to the anchor keeps the campus one piece.
    disc = school_pt.buffer(cfg.point_core_m)
    corridor = LineString([school_pt, anchor.centroid]).buffer(cfg.point_core_m)
    poly = unary_union([poly, *core_geoms, disc, corridor]).buffer(0)
    part = _pick_part(poly, school_pt)
    if part is None:
        return None, None, [], flags, n_dwell
    part = part.simplify(cfg.simplify_tol_m, preserve_topology=True)
    if not part.is_valid:
        part = part.buffer(0)

    remaining = sum(1 for b in buildings
                    if id(b) not in core and classes.get(id(b)) == "dwelling"
                    and part.contains(b.centroid))
    if remaining > cfg.max_dwellings_in_campus:
        flags = flags + ["dwellings_in_campus"]
    if part.area < cfg.campus_min_area_sqm:
        flags = flags + ["core_implausible"]
    return part, method, core_geoms, flags, remaining


def building_cluster_polygon(school_pt: Point, buildings, roads, cfg: Config,
                             max_radius: float | None = None):
    """Snap school to nearest building within snap tolerance, grow a cluster of
    buildings with pairwise gaps <= gap tolerance, stop at roads, buffer.

    Growth is confined to `max_radius` of the school point. Without that bound the
    8 m gap chains house-to-house through a dense village and the "campus" becomes the
    settlement (worst observed: 130 buildings, 207 m out, 2.8 ha of houses and fields).

    Returns (polygon, method, cluster_geoms), or (None, None, []) if no building is close."""
    if not buildings:
        return None, None, []
    if max_radius is None:
        max_radius = cfg.building_cluster_radius_m
    nearest = min(buildings, key=lambda b: b.distance(school_pt))
    if nearest.distance(school_pt) > cfg.building_cluster_snap_m:
        return None, None, []
    # only buildings near the school may join; the seed always qualifies
    buildings = [b for b in buildings
                 if b is nearest or b.distance(school_pt) <= max_radius]
    road_poly = unary_union([r.buffer(cfg.road_half_width_m) for r in roads]) if roads else None
    # Grow cluster from seed building by gap distance
    cluster = {id(nearest)}
    frontier = [nearest]
    while frontier:
        cur = frontier.pop()
        buffered = cur.buffer(cfg.building_cluster_gap_m)
        for b in buildings:
            if id(b) not in cluster and buffered.intersects(b):
                # Check no road barrier between them
                if road_poly is not None:
                    line_between = cur.centroid.union(b.centroid).convex_hull
                    if road_poly.intersects(line_between):
                        continue
                cluster.add(id(b))
                frontier.append(b)
    cluster_geoms = [b for b in buildings if id(b) in cluster]
    # The campus must contain the school it describes. The cluster is only buffered by
    # building_cluster_buffer_m, but a school point is accepted up to building_cluster_snap_m
    # from its nearest building, so a point 10-25 m out produced a "campus" excluding its own
    # school - which made dist_to_premises_m nonsense (an anganwadi 9 m from the school point
    # scoring 18.8 m from its campus). Bridge the registry point into the cluster.
    base = unary_union([
        unary_union(cluster_geoms).buffer(cfg.building_cluster_buffer_m),
        school_pt.buffer(cfg.building_cluster_buffer_m),
    ])
    poly = assemble_premises(base, cluster_geoms, roads, school_pt, cfg)
    if poly is None:
        return None, None, []
    if poly.area > cfg.cluster_area_guardrail_sqm:
        # Still implausible after the radius cap (a genuinely dense core). Keep only the
        # buildings the school actually sits among rather than the whole block.
        tight = [b for b in cluster_geoms
                 if b.distance(school_pt) <= cfg.building_cluster_snap_m]
        if tight:
            base = unary_union([
                unary_union(tight).buffer(cfg.building_cluster_buffer_m),
                school_pt.buffer(cfg.building_cluster_buffer_m),
            ])
            shrunk = assemble_premises(base, tight, roads, school_pt, cfg)
            if shrunk is not None and shrunk.area < poly.area:
                return shrunk, "building_cluster", tight
    return poly, "building_cluster", cluster_geoms


def merge_shared_campuses(prem_gdf, school_pts: dict, cfg: Config, log=print,
                          school_names: dict | None = None):
    """One compound, two UDISE codes -> one geometry and a shared `campus_id`.

    23% of premises overlap another. Most of those are genuine: a Marathi and an Urdu
    section, or a primary and a secondary school, sharing one compound (Ambika, Dada
    Chaudhari, Bhatodi). Reporting them as two conflicting campuses is wrong in a different
    way from hamlet-grabbing, so schools whose registry points are within
    `shared_campus_tol_m` AND whose campuses overlap are unioned.

    Overlaps between schools further apart than that are left alone - those are the real
    "both grabbed the same hamlet" failures and must stay visible to the audit.
    """
    import geopandas as gpd
    from shapely.ops import unary_union as _uu

    if prem_gdf.empty:
        return prem_gdf
    sids = list(prem_gdf.school_id.astype(str))
    geoms = list(prem_gdf.geometry)
    parent = {s: s for s in sids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    tree_idx = prem_gdf.sindex
    merged_pairs = 0
    for i, sid in enumerate(sids):
        for j in tree_idx.query(geoms[i], predicate="intersects"):
            if j <= i:
                continue
            other = sids[j]
            pa, pb = school_pts.get(sid), school_pts.get(other)
            if pa is None or pb is None:
                continue
            inter = geoms[i].intersection(geoms[j]).area
            if inter <= 1.0:
                continue
            d = pa.distance(pb)
            same = d <= cfg.shared_campus_tol_m
            if not same and school_names and d <= cfg.shared_campus_max_dist_m:
                # one institution, two codes: overlapping ground AND a shared name
                union = geoms[i].union(geoms[j]).area
                iou = inter / union if union else 0.0
                if iou >= cfg.shared_campus_iou:
                    from .names import name_token_similarity
                    sim = name_token_similarity(school_names.get(sid),
                                                school_names.get(other))
                    same = sim >= cfg.shared_campus_name_sim
            if not same:
                continue
            ra, rb = find(sid), find(other)
            if ra != rb:
                parent[ra] = rb
                merged_pairs += 1

    groups: dict = {}
    for sid in sids:
        groups.setdefault(find(sid), []).append(sid)
    shared = {k: v for k, v in groups.items() if len(v) > 1}
    if not shared:
        prem_gdf = prem_gdf.copy()
        prem_gdf["campus_id"] = prem_gdf.school_id.astype(str)
        return prem_gdf

    by_sid = dict(zip(sids, geoms))
    out = prem_gdf.copy()
    out["campus_id"] = [find(s) for s in sids]
    new_geoms = []
    for sid, g in zip(sids, geoms):
        members = groups[find(sid)]
        new_geoms.append(_uu([by_sid[m] for m in members]).buffer(0)
                         if len(members) > 1 else g)
    out["geometry"] = new_geoms
    out["shared_with"] = [",".join(sorted(set(groups[find(s)]) - {s})) for s in sids]
    log(f"shared campuses: merged {merged_pairs} overlapping pairs into "
        f"{len(shared)} compounds covering {sum(len(v) for v in shared.values())} schools")
    return out
