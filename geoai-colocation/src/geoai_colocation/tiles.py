"""Build imagery chips from an XYZ tile service, so the vision stage does not need a
locally hosted COG/VRT.

`vision.CogImagery` reads a raster you already have. This reads the same chips out of a
web tile pyramid: pick the zoom whose ground resolution is nearest the chip's, fetch the
covering tiles (cached on disk), mosaic them, then resample into the chip's metric grid.

Resolution available over Ahilyanagar (measured, see HANDOFF §3):
    Esri 'latest' z18 -> 156543.03 * cos(19deg) / 2**18 ~= 0.56 m/px
which is at the coarse end of the blueprint's 30-50 cm but usable for compound-scale
segmentation.

LICENSING: a tile service's terms govern derived data. Esri World Imagery is fine to view
but its terms restrict bulk download and derivative datasets, so `--imagery esri` is for
evaluation only. For production over government data use imagery you are licensed for:
ISRO/NRSC Bhuvan, a commercial Maxar/Planet order, or state orthophotos. Pass any of them
with `--imagery-url` (an XYZ template) or as a local COG.
"""
from __future__ import annotations

import hashlib
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .chip import ChipGeometry

TILE_PX = 256
EARTH_CIRCUM = 2 * math.pi * 6378137.0
ORIGIN = EARTH_CIRCUM / 2.0

PROVIDERS = {
    # name: (url template, max zoom with real tiles over this district)
    "esri": ("https://server.arcgisonline.com/arcgis/rest/services/World_Imagery/"
             "MapServer/tile/{z}/{y}/{x}", 18),
    "esri-clarity": ("https://clarity.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/"
                     "MapServer/tile/{z}/{y}/{x}", 17),
    "osm": ("https://tile.openstreetmap.org/{z}/{x}/{y}.png", 19),
}


def _merc(lon: float, lat: float) -> tuple[float, float]:
    x = lon * ORIGIN / 180.0
    y = math.log(math.tan((90 + lat) * math.pi / 360.0)) * ORIGIN / math.pi
    return x, y


def _merc_res(zoom: int) -> float:
    """Web-Mercator metres per pixel at a zoom (before the latitude correction)."""
    return EARTH_CIRCUM / (TILE_PX * 2 ** zoom)


class TileImagery:
    """XYZ tiles -> chips in the pipeline's metric CRS.

    Mirrors `vision.CogImagery`: one `chip(ChipGeometry) -> (H, W, 3) uint8` method.
    """

    def __init__(self, provider_or_url: str, epsg: int, cache_dir="cache/tiles",
                 zoom: int | None = None, max_zoom: int | None = None, workers: int = 8,
                 log=print):
        from pyproj import Transformer

        if provider_or_url in PROVIDERS:
            self.url, provider_max = PROVIDERS[provider_or_url]
            self.name = provider_or_url
        else:
            self.url, provider_max = provider_or_url, 20
            self.name = "custom"
        self.max_zoom = max_zoom if max_zoom is not None else provider_max
        self.zoom = zoom
        self.epsg = epsg
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.workers = workers
        self.log = log
        self._to_ll = Transformer.from_crs(epsg, 4326, always_xy=True)
        self._lock = threading.Lock()
        self.stats = {"fetched": 0, "cached": 0, "failed": 0}
        self._session = None

    # ---------------------------------------------------------------- tiles
    def _client(self):
        if self._session is None:
            import httpx
            self._session = httpx.Client(
                timeout=30.0, follow_redirects=True,
                headers={"User-Agent": "geoai-colocation/0.1 (research)"},
                limits=__import__("httpx").Limits(max_connections=self.workers))
        return self._session

    def _tile(self, z: int, x: int, y: int) -> np.ndarray | None:
        key = hashlib.sha1(f"{self.name}/{z}/{x}/{y}".encode()).hexdigest()
        path = self.cache / key[:2] / f"{key}.png"
        if path.exists():
            with self._lock:
                self.stats["cached"] += 1
            return self._decode(path.read_bytes())
        url = self.url.format(z=z, x=x, y=y)
        try:
            r = self._client().get(url)
            r.raise_for_status()
            body = r.content
        except Exception:
            with self._lock:
                self.stats["failed"] += 1
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        with self._lock:
            self.stats["fetched"] += 1
        return self._decode(body)

    @staticmethod
    def _decode(body: bytes) -> np.ndarray | None:
        from io import BytesIO

        from PIL import Image
        try:
            im = Image.open(BytesIO(body)).convert("RGB")
        except Exception:
            return None
        return np.asarray(im, dtype=np.uint8)

    # ---------------------------------------------------------------- chips
    def _pick_zoom(self, g: ChipGeometry, lat: float) -> int:
        """Coarsest zoom still at least as fine as the chip, capped at the provider's max.

        Coarsest, not deepest: each extra zoom quadruples the tiles fetched, and detail
        finer than the chip's own resolution is thrown away by the resample anyway.
        """
        want = g.res
        for z in range(1, self.max_zoom + 1):
            if _merc_res(z) * math.cos(math.radians(lat)) <= want:
                return z
        return self.max_zoom     # chip wants finer than the service offers; give it the best

    def chip(self, g: ChipGeometry) -> np.ndarray:
        # chip corners (metric CRS) -> lon/lat -> web mercator
        xs = [g.minx, g.maxx, g.minx, g.maxx]
        ys = [g.miny, g.miny, g.maxy, g.maxy]
        lons, lats = self._to_ll.transform(xs, ys)
        lat_mid = sum(lats) / 4
        z = self.zoom if self.zoom is not None else self._pick_zoom(g, lat_mid)

        mx, my = zip(*[_merc(lo, la) for lo, la in zip(lons, lats)])
        res = _merc_res(z)
        # pixel coords in the global mercator pyramid
        px0, px1 = (min(mx) + ORIGIN) / res, (max(mx) + ORIGIN) / res
        py0, py1 = (ORIGIN - max(my)) / res, (ORIGIN - min(my)) / res
        tx0, tx1 = int(px0 // TILE_PX), int(px1 // TILE_PX)
        ty0, ty1 = int(py0 // TILE_PX), int(py1 // TILE_PX)

        n = 2 ** z
        jobs = [(z, tx % n, ty) for tx in range(tx0, tx1 + 1) for ty in range(ty0, ty1 + 1)
                if 0 <= ty < n]
        mosaic = np.zeros(((ty1 - ty0 + 1) * TILE_PX, (tx1 - tx0 + 1) * TILE_PX, 3), np.uint8)
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            for (zz, tx, ty), arr in zip(jobs, ex.map(lambda j: self._tile(*j), jobs)):
                if arr is None:
                    continue
                oy = (ty - ty0) * TILE_PX
                ox = ((tx - tx0) % n) * TILE_PX
                if 0 <= oy < mosaic.shape[0] and 0 <= ox < mosaic.shape[1]:
                    mosaic[oy:oy + TILE_PX, ox:ox + TILE_PX] = arr[:TILE_PX, :TILE_PX]

        # crop the chip's mercator window out of the mosaic, then resample to the chip grid
        ox0, oy0 = tx0 * TILE_PX, ty0 * TILE_PX
        sub = mosaic[int(py0 - oy0): int(math.ceil(py1 - oy0)),
                     int(px0 - ox0): int(math.ceil(px1 - ox0))]
        if sub.size == 0:
            return np.zeros((g.height, g.width, 3), np.uint8)
        return _resize(sub, g.width, g.height)


def _resize(arr: np.ndarray, w: int, h: int) -> np.ndarray:
    from PIL import Image
    if arr.shape[0] == h and arr.shape[1] == w:
        return arr
    return np.asarray(Image.fromarray(arr).resize((w, h), Image.BILINEAR), dtype=np.uint8)


def build_imagery(spec: str, epsg: int, cache_dir="cache/tiles", zoom=None, log=print):
    """`spec` is a provider name, an XYZ url template, or a path to a local COG/VRT."""
    if spec in PROVIDERS or spec.startswith("http"):
        return TileImagery(spec, epsg, cache_dir=cache_dir, zoom=zoom, log=log)
    from .vision import CogImagery
    return CogImagery(spec, epsg)
