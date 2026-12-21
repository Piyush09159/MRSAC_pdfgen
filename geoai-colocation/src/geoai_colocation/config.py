"""All tunable parameters, defaults taken from the blueprint."""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    # CRS: None -> auto-pick the UTM zone from the school centroid
    utm_epsg: int | None = None

    # Stage 1
    candidate_radius_m: float = 200.0
    barrier_classes: tuple[str, ...] = (
        "motorway", "trunk", "primary", "secondary", "canal", "river",
    )
    road_class_col: str = "highway"

    # Stage 2 - chip + prompts
    chip_size_m: float = 300.0
    chip_res_m: float = 0.5
    building_match_tol_m: float = 15.0
    road_neg_spacing_m: float = 15.0
    # Stage 2 prompting is seeded with the building-cluster campus estimate: negatives are
    # kept this far outside it, so road samples inside a village campus stop strangling the
    # mask (unseeded, SAM returned 718 m2 where the campus was ~1.1 ha).
    prompt_negative_clearance_m: float = 12.0
    max_pos_points: int = 12
    # Yard prompts (§6l): positive SAM points on the open ground beside the school block
    # rather than only on its roof. Sampled in an annulus round the anchor, kept where the
    # imagery is bare (low excess-green) and smooth (low local texture).
    max_yard_points: int = 6
    yard_min_dist_m: float = 6.0        # clear of the block's own eaves/shadow
    yard_max_dist_m: float = 45.0       # a rural assembly yard is well inside this
    yard_sample_step_m: float = 4.0
    yard_patch_m: float = 8.0           # window the bare/smooth test averages over
    yard_min_brightness: float = 60.0   # reject shadow gaps between houses
    prompt_box_pad_m: float = 15.0
    # With a box prompt the road/roof negatives actively hurt: measured on three campuses,
    # box+positives gave 4029/6040/3472 m2 where box+all-negatives gave 1552/1495/537.
    # Dense village road sampling contradicts the box instead of sharpening it.
    max_neg_points_seeded: int = 0
    # Stage 3 sanity check on a SAM mask, relative to the building-cluster seed. SAM
    # sometimes returns a speckled mask whose largest component is a few m2 (observed:
    # 3,472 m2 of mask spread so thin the biggest blob was 40 m2). Outside this band the
    # seed is kept instead, flagged sam_rejected_*.
    sam_min_seed_ratio: float = 0.25
    sam_max_seed_ratio: float = 3.0
    # The contrastive audit may only veto a mask when it comes from real SkyCLIP weights.
    # Generic CLIP is not tuned for overhead imagery and rated 21 of 25 village campuses
    # as "dense residential neighborhood", vetoing almost every mask; its scores are still
    # recorded as features, it just does not get a vote. A margin keeps near-ties out of it.
    audit_margin: float = 0.02
    roof_neg_min_dist_m: float = 45.0
    max_neg_points: int = 64
    max_neg_roofs: int = 16

    # Stage 3 - audit
    area_guardrail_sqm: float = 25_000.0
    campus_keywords: tuple[str, ...] = ("college", "campus")
    osm_school_match_tol_m: float = 30.0
    building_cluster_snap_m: float = 25.0
    building_cluster_gap_m: float = 8.0
    building_cluster_buffer_m: float = 10.0
    # A campus is bounded. Without a radius cap the 8 m gap chains house-to-house across a
    # dense village: the worst case absorbed 130 buildings reaching 207 m from the school
    # and called 2.8 ha of houses and fields a school. Only buildings within this radius of
    # the school point can join the cluster.
    building_cluster_radius_m: float = 60.0
    campus_cluster_radius_m: float = 120.0      # names containing college/campus
    cluster_area_guardrail_sqm: float = 15_000.0
    # --- Anchored campus extraction (replaces the semantically-blind flood fill) ---
    # District roof-size reference, measured over all 251,904 Overture footprints:
    # median 49 m2, p75 94, p90 154. So <90 m2 is the modal rural dwelling and >=150 m2
    # is the top 10%. A ZP school block is large and elongated; a house is small and square.
    school_block_min_sqm: float = 120.0
    school_block_min_ar: float = 2.2        # or elongated-but-smaller counts as a block
    # the elongated branch needs its own floor: at 60 m2 an ordinary long hut qualified as a
    # school block, which kept ISALAK (46 dwellings, no real block) CONFIRMED at 5038 m2
    school_block_elongated_min_sqm: float = 100.0
    # SAM refines a boundary INSIDE hard constraints; it does not define one. At full
    # scale, SAM box-prompted from the old hamlet blob was no better than the flood fill
    # (median 7 roofs vs 6) because the box inherited the error it was meant to fix.
    sam_box_max_m: float = 120.0            # the box may never be a hamlet box
    sam_max_growth_m: float = 25.0          # mask is clipped to core (+) this
    # SAM's remaining failure mode is unbuilt ground that looks like a playground: bare
    # fallow, orchard, tree cover. A campus that is almost entirely not-building is
    # suspect, so it loses confidence rather than being silently published.
    min_built_ratio: float = 0.08
    campus_max_radius_m: float = 90.0       # hard cap from the REGISTRY POINT, catches a
                                            # runaway anchor (one campus grew 1747 -> 15100)
    ancillary_min_sqm: float = 60.0
    dwelling_max_sqm: float = 90.0
    anchor_search_m: float = 70.0           # how far to look for a school-scale block
    anchor_min_ar: float = 1.8
    # core_radius_m / annex_gap_m / campus_buffer_m were chosen by sweeping all 18
    # combinations of (40,48,55) x (8,10,12) x (10,12) over all 545 schools against the
    # `geoai-coloc audit` invariants, not by eye. 40/8/10 won on every axis: buildings-p90
    # 11 -> 7, max 26 -> 17, far conflicts 35 -> 23, median area 2700 -> 1934 m2. The cost
    # is 5 more schools with no school-scale block inside (58 -> 63). See scratchpad/sweep.csv.
    anchor_elongation_bonus_m: float = 10.0  # an elongated block wins from 10 m further away
    annex_gap_m: float = 8.0                # growth gap, blocks/ancillaries only
    core_radius_m: float = 40.0             # measured from the ANCHOR, not the registry point
    campus_buffer_m: float = 10.0
    dwelling_clearance_m: float = 2.0       # dwellings are subtracted with this margin
    point_core_m: float = 8.0               # registry point always kept in the campus
    fill_holes: bool = False                # holes punched by dwelling subtraction are signal
    max_dwellings_in_campus: int = 2
    # grow mode only: stray-dwelling AREA as a fraction of the campus. 15% flags 34 of
    # 545 schools (6%), the same order as the 17/545 the count test flagged under
    # campus_core, but without punishing a large campus for having large edges.
    max_dwelling_cover: float = 0.15
    campus_min_area_sqm: float = 200.0
    shared_campus_tol_m: float = 20.0       # two school points this close may share a campus
    # A big institution splits across UDISE codes further apart than that: SACRED HEART
    # CONVENT + SACRED HEART MAR PRI sit 143 m apart on one campus with IoU 1.0, as do two
    # P.A.INAMDAR schools and two A.E.S. schools. Overlapping ground PLUS a shared
    # distinctive name is the same compound, not two schools grabbing one hamlet.
    shared_campus_iou: float = 0.5
    shared_campus_name_sim: float = 60.0
    shared_campus_max_dist_m: float = 200.0
    max_confirm_dist_m: float = 60.0

    # "core" = the anchored typed building growth in postprocess.campus_core (DEFAULT).
    # "grow" = cost-surface geodesic campus (campus_grow.py, HANDOFF §6h).
    #
    # `grow` was the default for part of 2026-12-02 and was REVERTED the same day. It
    # looked better on the metric I chose and was worse on the imagery. Scored blind
    # against the 9 surveyed OSM campus boundaries (with `--ablate osm_polygon`, so
    # neither run ever saw them) `core` wins on median IoU 0.291 vs 0.205 and, decisively,
    # on purity: 44.2% of the `core` polygon is really campus against 20.5% for `grow`.
    # `grow` draws a 9,064 m² median campus where the surveyed truth is 3,366 m².
    # See HANDOFF §6h for why - the cost surface has almost no cost information in it, so
    # the geodesic degenerates to Euclidean distance and the campus comes out a disc.
    campus_mode: str = "core"

    fallback_buffer_m: float = 15.0
    mask_dim_factor: float = 0.15
    positive_prompts: tuple[str, ...] = (
        "school building with playground and compound wall",
        "educational institution campus",
    )
    negative_prompts: tuple[str, ...] = (
        "dense residential neighborhood houses",
        "agricultural farmland",
    )
    pair_prompt: str = "two structures inside the same walled compound"
    pair_pad_m: float = 8.0

    # Stage 3.4 - vector assembly
    road_half_width_m: float = 4.0
    simplify_tol_m: float = 0.5

    # Stage 4
    confirmed_threshold: float = 0.78
    review_threshold: float = 0.45

    # Models
    sam2_model_id: str = "facebook/sam2-hiera-large"
    skyclip_arch: str = "ViT-L-14"
    skyclip_checkpoint: str | None = None  # path to SkyCLIP ViT-L/14 weights
    # SkyCLIP weights are a research release and are often not to hand. Generic CLIP is a
    # weaker remote-sensing judge but keeps stage 3 runnable; runs that use it are flagged
    # so the scores are never mistaken for SkyCLIP's.
    clip_fallback_pretrained: str = "laion2b_s32b_b82k"
    allow_clip_fallback: bool = True
    # Imagery for stage 2: a tiles.PROVIDERS name, an XYZ url template, or a COG/VRT path
    imagery_source: str | None = None
    imagery_zoom: int | None = None
    tile_cache_dir: str = "cache/tiles"

    # Accuracy-improvement switches (HANDOFF §6.1-6.4). Naming an item here turns it OFF,
    # which is how the before/after counts for each item are produced - see ABLATIONS.
    ablate: tuple[str, ...] = ()

    def off(self, item: str) -> bool:
        return item in self.ablate


# The four HANDOFF §6 accuracy items, each independently switchable off via Config.ablate.
ABLATIONS = {
    "road_barrier": "§6.1 drop pairs whose sight-line crosses a main road/canal (stage 1)",
    "osm_polygon": "§6.2 use an OSM amenity=school / landuse=education polygon as the premises",
    "building_cluster": "§6.3 grow a campus from the school's building cluster",
    "campus_core": "anchored typed growth; off = the old semantically-blind flood fill",
    "dwelling_exclusion": "subtract non-core dwelling footprints from the campus",
    "names": "§6.4 spelling-variant normalisation + IDF-weighted token matching",
    "campus_grow": "§6h cost-surface geodesic campus; off = postprocess.campus_core",
    "yard_prompts": "§6l SAM positives on the open yard, not only on the roof",
}


FEATURE_NAMES = [
    "is_strictly_inside", "dist_to_premises_m", "dist_to_building_m",
    "skyclip_campus_score", "skyclip_pair_score", "premises_area_sqm",
    "name_token_similarity",
]

# Thresholds for the relational (boundary-free) scorer, read straight off the 53-pair
# adjudication in eval/ground_truth_pooled.csv rather than tuned by eye. They correspond to
# a separation of ~25 m and ~36 m when no barrier is crossed.
# How far round a building you may walk before it counts as a boundary rather than
# furniture. See scoring._can_walk_round and walkaround.py.
DETOUR_MAX = 1.6

RELATIONAL_CONFIRM = 0.70
RELATIONAL_REVIEW = 0.25
