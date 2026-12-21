"""Stage 2 - build the SAM 2 spatial prompt matrix (positives + hard negatives)."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from shapely.geometry import Point, box
from shapely.ops import polylabel

from .chip import ChipGeometry
from .config import Config


@dataclass
class PromptSet:
    points: np.ndarray            # (N, 2) float32, pixel (col,row)
    labels: np.ndarray            # (N,) int32, 1 = positive, 0 = negative
    school_buildings: list = field(default_factory=list)  # matched roof polygons (metric CRS)
    box_px: tuple | None = None   # (x0,y0,x1,y1) pixel box prompt, from the seed campus


def _parts(geom):
    return list(getattr(geom, "geoms", [geom])) if not geom.is_empty else []


def match_school_buildings(school_pt: Point, buildings, tol_m: float) -> list:
    return [b for b in buildings if b.distance(school_pt) <= tol_m]


def yard_points(school_pt: Point, chip: ChipGeometry, image, anchor, buildings, roads,
                cfg: Config, k: int = 6):
    """Positive prompts on the OPEN YARD, not on the roof.

    Every positive prompt this module produced before sat on a building - the registry
    point and the roofs' poles of inaccessibility. SAM is class-agnostic: it returns the
    visually coherent region around the prompt, so prompted on a roof it returns a roof.
    That is the whole reason the campus kept collapsing to one building.

    A rural campus is a block PLUS its assembly yard, and the yard is what distinguishes
    it from a house. So sample the open ground beside the anchor and keep the patches that
    look like a yard: bare (low excess-green) and smooth (low local texture). Those are
    the two channels measured to carry real signal - RemoteCLIP's land-cover vocabulary
    separated bare ground and roads cleanly even though "school playground" as a concept
    fired on nothing (HANDOFF §6j).

    Returns [(x, y), ...] in metric CRS, best first.
    """
    if image is None or anchor is None or anchor.is_empty:
        return []
    from shapely.ops import unary_union
    blocked = [b for b in buildings if b is not None and not b.is_empty]
    if roads:
        blocked = blocked + [r.buffer(cfg.road_half_width_m) for r in roads]
    blocked = unary_union(blocked) if blocked else None

    img = np.asarray(image).astype(np.float32)
    if img.ndim != 3 or img.shape[2] < 3:
        return []
    R, G, B = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    exg = 2.0 * G - R - B                      # vegetation: crops and trees are high
    lum = 0.299 * R + 0.587 * G + 0.114 * B

    step = max(2.0, cfg.yard_sample_step_m)
    lo, hi = cfg.yard_min_dist_m, cfg.yard_max_dist_m
    ring = anchor.buffer(hi).difference(anchor.buffer(lo))
    if ring.is_empty:
        return []
    minx, miny, maxx, maxy = ring.bounds
    half_px = max(1, int(round(cfg.yard_patch_m / (2.0 * chip.res))))
    cand = []
    y = miny
    while y <= maxy:
        x = minx
        while x <= maxx:
            p = Point(x, y)
            if ring.contains(p) and (blocked is None or not blocked.intersects(p))                     and chip.contains(x, y):
                c, r = chip.to_pixel(x, y)
                c, r = int(c), int(r)
                if half_px <= r < img.shape[0] - half_px and half_px <= c < img.shape[1] - half_px:
                    win_e = exg[r - half_px:r + half_px, c - half_px:c + half_px]
                    win_l = lum[r - half_px:r + half_px, c - half_px:c + half_px]
                    if win_l.size:
                        # a yard is bare and smooth; a field is green or furrowed, a
                        # shadowed gap between houses is dark
                        score = float(win_e.mean()) + float(win_l.std())
                        if win_l.mean() >= cfg.yard_min_brightness:
                            cand.append((score, x, y))
            x += step
        y += step
    if not cand:
        return []
    cand.sort(key=lambda z: z[0])
    out, taken = [], []
    for _s, x, y in cand:                       # spread them out, no clustering
        if all((x - ox) ** 2 + (y - oy) ** 2 > (cfg.yard_patch_m ** 2) for ox, oy in taken):
            out.append((x, y)); taken.append((x, y))
        if len(out) >= k:
            break
    return out


def build_prompts(school_pt: Point, chip: ChipGeometry, buildings, roads, cfg: Config,
                  seed=None, image=None, anchor=None) -> PromptSet:
    """`seed` is a prior estimate of the campus (the building cluster).

    It does three things that matter on dense village imagery: every building it touches
    gets a positive point, negatives inside it (plus a clearance ring) are dropped, and its
    padded bounding box becomes a box prompt. Without a seed the road negatives land inside
    the campus and SAM collapses to a single roof.
    """
    pts, lab = [], []

    def add(x, y, label):
        if chip.contains(x, y):
            pts.append(chip.to_pixel(x, y))
            lab.append(label)

    # 1. government coordinate
    add(school_pt.x, school_pt.y, 1)

    # 2. campus roofs -> pole of inaccessibility (guaranteed inside the polygon)
    matched = match_school_buildings(school_pt, buildings, cfg.building_match_tol_m)
    pos_roofs = [b for b in buildings if seed.intersects(b)] if seed is not None else matched
    pos_roofs = sorted(pos_roofs, key=lambda b: b.distance(school_pt))[: cfg.max_pos_points]
    for b in pos_roofs:
        for part in _parts(b):
            c = polylabel(part, tolerance=0.5)
            add(c.x, c.y, 1)

    # 2b. the OPEN YARD beside the block - the half of a campus that is not a roof.
    # Without these every positive sits on a building and SAM returns a building.
    if image is not None and not cfg.off("yard_prompts"):
        a = anchor if anchor is not None else (
            max(pos_roofs, key=lambda b: b.area) if pos_roofs else None)
        for x, y in yard_points(school_pt, chip, image, a, buildings, roads, cfg,
                                k=cfg.max_yard_points):
            add(x, y, 1)

    # 3. road centrelines -> negatives every N metres, but never inside the campus
    chip_box = box(chip.minx, chip.miny, chip.maxx, chip.maxy)
    guard = (seed if seed is not None else school_pt.buffer(cfg.fallback_buffer_m))         .buffer(cfg.prompt_negative_clearance_m)
    neg = []
    for r in roads:
        for seg in _parts(r.intersection(chip_box)):
            if seg.geom_type != "LineString" or seg.length == 0:
                continue
            for d in np.arange(0.0, seg.length, cfg.road_neg_spacing_m):
                p = seg.interpolate(d)
                if not guard.contains(p):
                    neg.append((p.x, p.y))
    # evenly subsample so very dense road networks don't swamp the positives; when a seed
    # supplies a box prompt the cap is far tighter (0 by default - see Config)
    cap = cfg.max_neg_points_seeded if seed is not None else cfg.max_neg_points
    if cap <= 0:
        neg = []
    elif len(neg) > cap:
        idx = np.linspace(0, len(neg) - 1, cap).astype(int)
        neg = [neg[i] for i in idx]
    for x, y in neg:
        add(x, y, 0)

    # 4. unrelated neighbouring roofs (> roof_neg_min_dist_m from school) -> negatives
    far = [b for b in buildings
           if b not in pos_roofs and b.intersects(chip_box) and not guard.intersects(b)
           and b.distance(school_pt) > cfg.roof_neg_min_dist_m]
    far.sort(key=lambda b: b.distance(school_pt))
    roof_cap = 0 if (seed is not None and cfg.max_neg_points_seeded <= 0) else cfg.max_neg_roofs
    for b in far[:roof_cap]:
        rp = b.representative_point()
        add(rp.x, rp.y, 0)

    box_px = None
    if seed is not None and not seed.is_empty:
        padded = seed.buffer(cfg.prompt_box_pad_m)
        # clamp: a box wider than sam_box_max_m is a hamlet box, not a campus box
        cx, cy = seed.centroid.x, seed.centroid.y
        half = cfg.sam_box_max_m / 2.0
        padded = padded.intersection(box(cx - half, cy - half, cx + half, cy + half))
        if padded.is_empty:
            padded = seed
        x0, y0, x1, y1 = padded.bounds
        c0, r0 = chip.to_pixel(x0, y1)       # top-left: min x, max y
        c1, r1 = chip.to_pixel(x1, y0)
        box_px = (max(0.0, c0), max(0.0, r0),
                  min(float(chip.width), c1), min(float(chip.height), r1))

    return PromptSet(
        points=np.asarray(pts, dtype=np.float32).reshape(-1, 2),
        labels=np.asarray(lab, dtype=np.int32),
        school_buildings=pos_roofs or matched,
        box_px=box_px,
    )
