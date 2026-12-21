"""Stage-2 prompt construction, seeded with the building-cluster campus estimate.

These pin the three findings from the first real SAM run (HANDOFF §6c): negatives inside
the campus strangle the mask, a box prompt must come from the seed, and with a box the
negatives are dropped entirely.
"""
import numpy as np
import pytest

shapely = pytest.importorskip("shapely")

from shapely.geometry import LineString, Point, box   # noqa: E402

from geoai_colocation.chip import ChipGeometry        # noqa: E402
from geoai_colocation.config import Config            # noqa: E402
from geoai_colocation.prompts import build_prompts    # noqa: E402


def _scene():
    """A campus of two blocks with a road running straight through it, plus a
    neighbouring house outside - the village geometry that broke the original prompts."""
    school = Point(0, 0)
    chip = ChipGeometry.centered(0, 0, 300, 0.5)
    blocks = [box(-20, -10, -5, 10), box(5, -10, 20, 10)]
    neighbour = box(60, 60, 75, 75)
    road = LineString([(-150, 0), (150, 0)])          # crosses between the two blocks
    seed = box(-30, -20, 30, 20)                      # the cluster's campus estimate
    return school, chip, blocks + [neighbour], [road], seed


def test_unseeded_crowds_negatives_onto_the_campus():
    """The blueprint's behaviour, kept for contrast: without a seed the only protection is
    a small circle round the registry point, so road samples crowd the campus edge. On real
    village imagery that collapsed the mask to 718 m2 for a 1.1 ha campus."""
    school, chip, bldgs, roads, seed = _scene()
    cfg = Config()
    p = build_prompts(school, chip, bldgs, roads, cfg)
    assert p.box_px is None
    negs = [Point(*chip.to_world(c, r)) for c, r in p.points[p.labels == 0]]
    assert len(negs) >= 10, "expected dense road sampling"
    # protection is only fallback_buffer + clearance (27 m), so negatives reach the
    # campus edge at 30 m instead of standing clear of it
    nearest = min(q.distance(school) for q in negs)
    assert nearest <= seed.bounds[2] + 1.0, (
        f"nearest negative at {nearest:.0f} m should reach the campus extent "
        f"({seed.bounds[2]:.0f} m)")
    # and the seeded version removes them entirely
    assert (build_prompts(school, chip, bldgs, roads, cfg, seed=seed).labels == 0).sum() == 0


def test_seeding_clears_negatives_and_adds_a_box():
    school, chip, bldgs, roads, seed = _scene()
    p = build_prompts(school, chip, bldgs, roads, Config(), seed=seed)
    # with a box prompt the negatives are dropped entirely (max_neg_points_seeded = 0):
    # measured box+positives 4029/6040/3472 m2 vs box+negatives 1552/1495/537
    assert (p.labels == 0).sum() == 0
    assert p.box_px is not None
    x0, y0, x1, y1 = p.box_px
    assert 0 <= x0 < x1 <= chip.width and 0 <= y0 < y1 <= chip.height


def test_seed_box_covers_the_seed_plus_padding():
    school, chip, bldgs, roads, seed = _scene()
    cfg = Config()
    p = build_prompts(school, chip, bldgs, roads, cfg, seed=seed)
    x0, y0, x1, y1 = p.box_px
    wx0, wy1 = chip.to_world(x0, y0)       # pixel origin is top-left => max y
    wx1, wy0 = chip.to_world(x1, y1)
    pad = cfg.prompt_box_pad_m
    assert wx0 == pytest.approx(seed.bounds[0] - pad, abs=1.0)
    assert wx1 == pytest.approx(seed.bounds[2] + pad, abs=1.0)
    assert wy0 == pytest.approx(seed.bounds[1] - pad, abs=1.0)
    assert wy1 == pytest.approx(seed.bounds[3] + pad, abs=1.0)


def test_every_seed_building_gets_a_positive():
    """Both blocks must be prompted, not just the one nearest the registry point - the
    far block is what the unseeded version missed."""
    school, chip, bldgs, roads, seed = _scene()
    p = build_prompts(school, chip, bldgs, roads, Config(), seed=seed)
    pos = [Point(*chip.to_world(c, r)) for c, r in p.points[p.labels == 1]]
    for blk in bldgs[:2]:
        assert any(blk.buffer(1.0).contains(q) for q in pos), f"no positive in {blk.bounds}"
    # the neighbouring house outside the seed must not be prompted as campus
    assert not any(bldgs[2].buffer(1.0).contains(q) for q in pos)


def test_positive_count_is_capped():
    school, chip, _b, roads, _s = _scene()
    many = [box(x, -5, x + 4, 5) for x in range(-40, 40, 6)]
    seed = box(-50, -15, 50, 15)
    cfg = Config()
    p = build_prompts(school, chip, many, roads, cfg, seed=seed)
    assert (p.labels == 1).sum() <= cfg.max_pos_points + 1   # +1 for the school point


def test_seeded_negatives_can_be_re_enabled():
    school, chip, bldgs, roads, seed = _scene()
    cfg = Config(max_neg_points_seeded=6)
    p = build_prompts(school, chip, bldgs, roads, cfg, seed=seed)
    negs = p.points[p.labels == 0]
    assert 0 < len(negs) <= 6 + cfg.max_neg_roofs
    # whatever survives must still sit outside the campus + clearance
    guard = seed.buffer(cfg.prompt_negative_clearance_m)
    assert not any(guard.contains(Point(*chip.to_world(c, r))) for c, r in negs)
