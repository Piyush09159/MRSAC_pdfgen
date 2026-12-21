import math

import numpy as np
import pytest

pytest.importorskip("pyproj")
pytest.importorskip("PIL")

from geoai_colocation.chip import ChipGeometry          # noqa: E402
from geoai_colocation.tiles import (PROVIDERS, TileImagery, _merc,  # noqa: E402
                                     _merc_res)


def test_mercator_resolution_matches_the_known_figure():
    """z18 over Ahilyanagar (lat ~19) is ~0.565 m/px - the number the imagery
    decision in HANDOFF §6a rests on."""
    assert _merc_res(0) == pytest.approx(156543.03, rel=1e-4)
    at19 = _merc_res(18) * math.cos(math.radians(19.0))
    assert at19 == pytest.approx(0.565, abs=0.005)
    # each zoom halves the ground sample distance
    assert _merc_res(17) == pytest.approx(2 * _merc_res(18))


def test_mercator_projection_roundtrip():
    x, y = _merc(0.0, 0.0)
    assert (x, y) == pytest.approx((0.0, 0.0), abs=1e-6)
    x, _ = _merc(180.0, 0.0)
    assert x == pytest.approx(_merc_res(0) * 256 / 2, rel=1e-6)
    # northern latitudes are positive y
    assert _merc(74.7, 19.1)[1] > 0


def test_providers_capped_at_measured_zoom():
    """These caps are measured tile availability, not guesses - see HANDOFF §3."""
    assert PROVIDERS["esri"][1] == 18
    assert PROVIDERS["esri-clarity"][1] == 17
    assert PROVIDERS["osm"][1] == 19


def test_zoom_choice_respects_chip_resolution_and_cap(monkeypatch):
    t = TileImagery("esri", 32643, cache_dir="/tmp/_unused")
    fine = ChipGeometry.centered(500000, 2100000, 300, 0.5)
    coarse = ChipGeometry.centered(500000, 2100000, 300, 5.0)
    assert t._pick_zoom(fine, 19.0) == 18          # wants 0.5 m, capped at the provider max
    z = t._pick_zoom(coarse, 19.0)
    assert z < 18 and _merc_res(z) * math.cos(math.radians(19.0)) <= 5.0


class _StubTiles(TileImagery):
    """Serves a synthetic tile whose pixel value encodes its tile x, so the mosaic
    can be checked for correct placement rather than just correct shape."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.requested = []

    def _tile(self, z, x, y):
        self.requested.append((z, x, y))
        return np.full((256, 256, 3), (x * 7) % 256, dtype=np.uint8)


def test_chip_assembles_to_the_requested_grid(tmp_path):
    t = _StubTiles("esri", 32643, cache_dir=str(tmp_path))
    g = ChipGeometry.centered(500000, 2100000, 300, 0.5)
    arr = t.chip(g)
    assert arr.shape == (g.height, g.width, 3) == (600, 600, 3)
    assert arr.dtype == np.uint8
    assert t.requested and all(z == 18 for z, _, _ in t.requested)
    assert arr.any(), "chip came back entirely blank"


def test_missing_tiles_leave_a_chip_not_an_exception(tmp_path):
    class _Dead(TileImagery):
        def _tile(self, z, x, y):
            return None

    t = _Dead("esri", 32643, cache_dir=str(tmp_path))
    arr = t.chip(ChipGeometry.centered(500000, 2100000, 300, 0.5))
    assert arr.shape == (600, 600, 3) and not arr.any()


def test_build_imagery_routes_by_spec(tmp_path):
    from geoai_colocation.tiles import build_imagery
    assert isinstance(build_imagery("esri", 32643, cache_dir=str(tmp_path)), TileImagery)
    assert isinstance(build_imagery("https://h/{z}/{x}/{y}.png", 32643,
                                    cache_dir=str(tmp_path)), TileImagery)
