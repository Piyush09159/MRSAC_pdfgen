"""Stages 2+3 orchestration: one school -> validated campus polygon."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

from .campus_grow import campus_grow_polygon
from .chip import ChipGeometry
from .config import Config
from .postprocess import (_pick_part, assemble_premises, building_cluster_polygon,
                           campus_core, fallback_polygon, mask_to_polygon)
from .prompts import build_prompts
from .vision import Auditor, Imagery, Segmenter


@dataclass
class PremisesResult:
    school_id: str
    polygon: object                       # shapely Polygon, metric CRS
    method: str                           # sam_mask3 | building_buffer | point_buffer
    area_sqm: float
    skyclip_pos: float | None = None
    skyclip_neg: float | None = None
    flags: list[str] = field(default_factory=list)
    chip: ChipGeometry | None = None
    image: np.ndarray | None = None       # kept so the pair score can reuse the same chip
    school_buildings: list = field(default_factory=list)
    # The campus cannot be recovered exactly from 0.56 m/px imagery and semantics-free
    # footprints, so the pipeline reports what it is sure of plus how sure it is, instead
    # of always emitting one confident polygon.
    core: object = None                   # anchor + annexes + point disc (high precision)
    confidence: float = 0.0               # 0-1, see PremisesBuilder._confidence
    campus_status: str = "NOT_DETECTED"   # CONFIRMED | WEAK | NOT_DETECTED
    anchor_area_sqm: float = 0.0
    n_dwellings_inside: int = 0
    # The honest second line: `polygon` is the campus we claim, `extent` is how far it
    # could plausibly reach. One line pretending to be the compound boundary is what made
    # every earlier metric circular (HANDOFF §6g); a band says what we actually know.
    extent: object = None
    dwelling_cover: float | None = None   # grow mode: stray-dwelling area / campus area


class PremisesBuilder:
    def __init__(self, cfg: Config, imagery: Imagery | None, segmenter: Segmenter | None,
                 auditor: Auditor | None):
        self.cfg, self.imagery, self.segmenter, self.auditor = cfg, imagery, segmenter, auditor

    def _is_campus_name(self, name: str) -> bool:
        n = (name or "").lower()
        return any(k in n for k in self.cfg.campus_keywords)

    def build(self, school_id: str, school_name: str, xy: tuple[float, float],
              buildings, roads, keep_image: bool = True, osm_schools=None,
              landuse=None) -> PremisesResult:
        cfg = self.cfg
        pt = Point(*xy)
        chip = ChipGeometry.centered(xy[0], xy[1], cfg.chip_size_m, cfg.chip_res_m)
        prompts = build_prompts(pt, chip, buildings, roads, cfg)
        matched = prompts.school_buildings
        flags: list[str] = []
        if not matched:
            flags.append("no_building_match")

        image = None
        poly, method, pos, neg = None, None, None, None

        # Building-cluster estimate first: it seeds the SAM prompts (box + positives) and
        # is the fallback if the mask is rejected. Without it the road negatives land
        # inside village campuses and SAM collapses onto a single roof.
        seed_poly, seed_geoms = None, []
        core_method, n_dwell = None, 0
        extent_poly, dwell_cover = None, None
        if cfg.campus_mode == "grow" and not cfg.off("campus_grow"):
            # Cost-surface geodesic campus (§6h): grow out from the anchor over a raster
            # where dwellings, major roads and farmland are expensive and open ground is
            # cheap. Measured against campus_core over all 333 anchored schools it agrees
            # with the relational decision on 82.2% of CONFIRMED pairs instead of 45.2%,
            # for the same ~3% false containment of OUTSIDE pairs.
            g = campus_grow_polygon(pt, buildings, roads, cfg, landuse=landuse)
            extent_poly, seed_poly, core_method = g.extent, g.core, g.method
            seed_geoms, n_dwell, dwell_cover = g.core_geoms, g.n_dwellings, g.dwelling_cover
            flags = [f for f in flags if f != "no_building_match"] + list(g.flags)
        elif not cfg.off("campus_core"):
            seed_poly, core_method, seed_geoms, core_flags, n_dwell = campus_core(
                pt, buildings, roads, cfg)
            flags = [f for f in flags if f != "no_building_match"] + list(core_flags)
        elif not cfg.off("building_cluster"):      # the old semantically-blind flood fill
            radius = (cfg.campus_cluster_radius_m if self._is_campus_name(school_name)
                      else cfg.building_cluster_radius_m)
            seed_poly, core_method, seed_geoms = building_cluster_polygon(
                pt, buildings, roads, cfg, max_radius=radius)

        if osm_schools and not cfg.off("osm_polygon"):
            osm_hits = [g for g in osm_schools if g is not None and not g.is_empty and g.distance(pt) <= cfg.osm_school_match_tol_m]
            if osm_hits:
                best = min(osm_hits, key=lambda g: (0 if g.contains(pt) else 1, g.distance(pt), g.area))
                part = _pick_part(best, pt)
                if part is not None:
                    poly = part if part.is_valid else part.buffer(0)
                    # An OSM school polygon is a surveyed boundary, but the registry point
                    # can sit a few metres outside it (6 of 545 did, by 2-20 m). Bridge the
                    # point in so the campus still contains the school it describes.
                    if not poly.contains(pt):
                        poly = unary_union([poly, pt.buffer(cfg.point_core_m),
                                            LineString([pt, poly.centroid])
                                            .buffer(cfg.point_core_m)]).buffer(0)
                        poly = _pick_part(poly, pt) or poly
                    method = "osm_polygon"

        if poly is None and self.imagery is not None and self.segmenter is not None:
            # Fetch the chip BEFORE prompting: the yard prompts (§6l) read the pixels to
            # find bare, smooth ground beside the block. Previously prompts were built
            # first and every positive landed on a roof.
            image = self.imagery.chip(chip)
            anchor = max(seed_geoms, key=lambda b: b.area) if seed_geoms else None
            prompts = build_prompts(pt, chip, buildings, roads, cfg, seed=seed_poly,
                                    image=image, anchor=anchor)
            matched = prompts.school_buildings or matched
            masks = self.segmenter.segment(image, prompts.points, prompts.labels,
                                           box=prompts.box_px)
            mask3 = masks[2] if len(masks) >= 3 else masks[-1]
            raw = mask_to_polygon(mask3, chip, pt)
            lo = seed_poly.area * cfg.sam_min_seed_ratio if seed_poly is not None else 0.0
            hi = seed_poly.area * cfg.sam_max_seed_ratio if seed_poly is not None else float("inf")
            if raw is None:
                flags.append("empty_mask")
            elif raw.area > cfg.area_guardrail_sqm and not self._is_campus_name(school_name):
                flags.append("area_guardrail")
            elif raw.area < lo:
                flags.append("sam_rejected_small")   # speckled mask, keep the seed
            elif raw.area > hi:
                flags.append("sam_rejected_large")
            else:
                # SAM refines inside hard constraints: clip the mask to the core plus a
                # bounded growth ring, then subtract the dwellings the core excluded. Without
                # this the mask re-admits exactly what the anchoring removed - at full scale
                # an unconstrained SAM was no better than the flood fill (median 7 roofs v 6).
                raw = self._constrain(raw, seed_poly, buildings, cfg)
                n_bleed = self._dwellings_in(raw, buildings, seed_poly, cfg)
                if raw is None or raw.is_empty:
                    flags.append("sam_outside_core")
                elif n_bleed > cfg.max_dwellings_in_campus:
                    flags.append("sam_dwelling_bleed")
                else:
                    if self.auditor is not None:
                        pos, neg = self.auditor.audit(image, mask3)
                    vetoed = (pos is not None
                              and getattr(self.auditor, "trusted", True)
                              and neg > pos + cfg.audit_margin)
                    poly = assemble_premises(raw, matched, roads, pt, cfg)
                    method = "sam_mask3"
                    if vetoed:
                        # A veto must not hand us back the WORSE geometry. Keep the
                        # constrained mask and mark it instead; at full scale this veto
                        # fired on 111 of 334 and sent them back to the flood fill.
                        flags.append("skyclip_mask_bleed")

        if poly is None and seed_poly is not None:      # safe geometric fallback
            poly, method = seed_poly, core_method or "building_cluster"
            if method != "point_core":
                flags = flags + ["fell_back_to_core"] if self.segmenter else flags
            if seed_geoms:
                matched = seed_geoms
        if poly is None:
            poly, method = fallback_polygon(matched, pt, roads, cfg)
            if poly is None:
                poly, method = pt.buffer(cfg.fallback_buffer_m), "point_buffer"

        anchor_area = max((b.area for b in seed_geoms), default=0.0)
        if method == "sam_mask3" and poly is not None and poly.area > 0:
            built = sum(b.intersection(poly).area for b in buildings
                        if b.intersects(poly)) / poly.area
            if built < cfg.min_built_ratio:
                flags = flags + ["sam_low_built"]     # vegetation / fallow bleed
        conf, status = self._confidence(poly, method, flags, n_dwell, anchor_area,
                                        seed_poly, pt, dwell_cover)
        return PremisesResult(
            school_id=school_id, polygon=poly, method=method, area_sqm=float(poly.area),
            skyclip_pos=pos, skyclip_neg=neg, flags=flags, chip=chip,
            image=image if keep_image else None, school_buildings=matched,
            core=seed_poly, confidence=conf, campus_status=status,
            anchor_area_sqm=float(anchor_area), n_dwellings_inside=int(n_dwell),
            extent=extent_poly if extent_poly is not None else poly,
            dwelling_cover=dwell_cover,
        )

    @staticmethod
    def _constrain(raw, core, buildings, cfg):
        """Clip a SAM mask to the anchored core plus a bounded growth ring, and remove the
        dwellings the core deliberately excluded."""
        if raw is None or core is None:
            return raw
        allowed = core.buffer(cfg.sam_max_growth_m)
        out = raw.intersection(allowed)
        if out.is_empty:
            return out
        if not cfg.off("dwelling_exclusion"):
            from .postprocess import classify_footprints
            classes = classify_footprints(buildings, cfg)
            strays = [b for b in buildings
                      if classes.get(id(b)) == "dwelling"
                      and not core.intersects(b) and b.intersects(out)]
            if strays:
                out = out.difference(
                    unary_union([b.buffer(cfg.dwelling_clearance_m) for b in strays]))
        out = unary_union([out, core]).buffer(0)      # never shrink below the core
        return out if not out.is_empty else raw

    @staticmethod
    def _dwellings_in(poly, buildings, core, cfg):
        if poly is None or poly.is_empty:
            return 0
        from .postprocess import classify_footprints
        classes = classify_footprints(buildings, cfg)
        return sum(1 for b in buildings
                   if classes.get(id(b)) == "dwelling"
                   and (core is None or not core.intersects(b))
                   and poly.contains(b.centroid))

    def _confidence(self, poly, method, flags, n_dwell, anchor_area, core, pt,
                    dwell_cover=None):
        """How much the campus polygon should be believed, and whether to believe it at all.

        Built only from things we can check without ground truth. Deliberately excludes
        SkyCLIP: on an unlabelled, non-stratified sample its veto rate is not evidence of
        precision, so it must not drive a published confidence.
        """
        cfg = self.cfg
        score = 0.0
        # the cost-surface campus reports which anchor it grew from as `grow_<anchor>`,
        # and the anchor is what the confidence is actually about
        base = method[5:] if method and method.startswith("grow_") else method
        if method == "osm_polygon":                     # a surveyed boundary, trust it
            return 1.0, "CONFIRMED"
        if base in ("school_block", "sam_mask3"):
            score += 0.45                               # anchored on a school-scale block
        elif base == "nearest_block":
            score += 0.25
        elif base == "nearest_roof":
            score += 0.05
        if anchor_area >= cfg.school_block_min_sqm:
            score += 0.15
        if dwell_cover is not None:
            # grow mode judges village-grabbing by dwelling AREA, not roof count - see
            # campus_grow.campus_grow_polygon for why the count is the wrong unit.
            if dwell_cover <= cfg.max_dwelling_cover / 2:
                score += 0.20
            elif dwell_cover <= cfg.max_dwelling_cover:
                score += 0.10
        elif n_dwell == 0:
            score += 0.20
        elif n_dwell <= cfg.max_dwellings_in_campus:
            score += 0.10
        if poly is not None and poly.contains(pt):
            score += 0.10
        if poly is not None and cfg.campus_min_area_sqm <= poly.area <= cfg.area_guardrail_sqm:
            score += 0.10
        if core is not None and poly is not None and method == "sam_mask3":
            inter = poly.intersection(core).area
            union = poly.union(core).area
            if union > 0 and inter / union >= 0.5:      # imagery agrees with the geometry
                score += 0.10
        for bad in ("no_school_block", "dwelling_anchor", "no_building_match",
                    "dwellings_in_campus", "core_implausible", "sam_low_built",
                    "sam_dwelling_bleed"):
            if bad in flags:
                score -= 0.25
        score = max(0.0, min(1.0, score))

        if "no_school_block" in flags or "dwelling_anchor" in flags or score < 0.35:
            return score, "NOT_DETECTED"
        if score < 0.65:
            return score, "WEAK"
        return score, "CONFIRMED"
