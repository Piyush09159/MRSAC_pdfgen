"""Stage 4 - the 7-dimensional containment feature vector."""
from __future__ import annotations
import math
from shapely.geometry import Point, box
from shapely.ops import unary_union

from .config import FEATURE_NAMES, Config  # noqa: F401
from .names import name_token_similarity
from .premises import PremisesResult



def pair_box_px(prem: PremisesResult, nursery_xy, school_xy, cfg: Config):
    """Tight pixel bbox around both points (+pad) inside the school's chip."""
    chip = prem.chip
    (c1, r1), (c2, r2) = chip.to_pixel(*school_xy), chip.to_pixel(*nursery_xy)
    pad = cfg.pair_pad_m / chip.res
    x0, x1 = sorted((c1, c2)); y0, y1 = sorted((r1, r2))
    return int(x0 - pad), int(y0 - pad), int(math.ceil(x1 + pad)), int(math.ceil(y1 + pad))


def compute_features(prem: PremisesResult, school_xy, nursery_xy, school_name, nursery_name,
                     auditor, cfg: Config, idf: dict[str, float] | None = None) -> dict:
    nur = Point(*nursery_xy)
    inside = bool(prem.polygon.contains(nur))
    d_prem = 0.0 if inside else float(prem.polygon.distance(nur))
    d_bldg = float(unary_union(prem.school_buildings).distance(nur)) if prem.school_buildings else float("nan")

    campus = float("nan"); pair = float("nan")
    if prem.skyclip_pos is not None:
        campus = prem.skyclip_pos          # best positive-prompt cosine on the masked campus crop
    if auditor is not None and prem.image is not None and prem.chip is not None:
        if prem.skyclip_pos is None:       # fallback polygons were never audited -> audit now
            campus = auditor.audit(prem.image, _rasterize(prem))[0]
        if prem.chip.contains(*nursery_xy):
            pair = auditor.pair_score(prem.image, pair_box_px(prem, nursery_xy, school_xy, cfg))

    return {
        "is_strictly_inside": int(inside),
        "dist_to_premises_m": d_prem,
        "dist_to_building_m": d_bldg,
        "skyclip_campus_score": campus,
        "skyclip_pair_score": pair,
        "premises_area_sqm": prem.area_sqm,
        "name_token_similarity": name_token_similarity(school_name, nursery_name, idf=idf,
                                                       variants=not cfg.off("names")),
    }


def _rasterize(prem: PremisesResult):
    import numpy as np
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    c = prem.chip
    return rasterize([(prem.polygon, 1)], out_shape=(c.height, c.width),
                     transform=from_origin(c.minx, c.maxy, c.res, c.res), dtype="uint8").astype(bool)

