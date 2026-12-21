"""Download the context layers the government point data lacks:
OSM roads + waterways (barriers, SAM negatives) and Overture building footprints.

    pip install -e .[fetch]
    geoai-coloc fetch --schools School_Location.shp --nurseries Anganwadi_Location.shp --out data/
"""
from __future__ import annotations
from pathlib import Path
import geopandas as gpd
import pandas as pd

from .geo import load_points

PAD_DEG = 0.005  # ~500 m around the outermost points
OVERPASS_URLS = (
    "https://overpass-api.de/api",
    "https://overpass.kumi.systems/api",
    "https://maps.mail.ru/osm/tools/overpass/api",
)


def _overpass_with_fallback(fn):
    import osmnx as ox
    last_exc = None
    prev_url = ox.settings.overpass_url
    prev_to = ox.settings.requests_timeout
    ox.settings.requests_timeout = 30
    try:
        for url in OVERPASS_URLS:
            ox.settings.overpass_url = url
            try:
                return fn(ox)
            except Exception as exc:
                if "InsufficientResponseError" in type(exc).__name__ or "No matching features" in str(exc):
                    raise
                last_exc = exc
        raise last_exc
    finally:
        ox.settings.overpass_url = prev_url
        ox.settings.requests_timeout = prev_to


def _bbox(*gdfs):
    b = pd.concat([g.geometry for g in gdfs]).total_bounds
    return (b[0] - PAD_DEG, b[1] - PAD_DEG, b[2] + PAD_DEG, b[3] + PAD_DEG)  # W, S, E, N


def _first(v):
    return v[0] if isinstance(v, list) and v else v


def fetch_roads(bbox, out: Path, log=print) -> Path:
    log(f"Downloading OSM roads/waterways for bbox {tuple(round(x, 4) for x in bbox)} ...")
    g = _overpass_with_fallback(
        lambda ox: ox.features_from_bbox(bbox, tags={"highway": True, "waterway": ["river", "canal"]})
    )
    g = g[g.geom_type.isin(["LineString", "MultiLineString"])].copy()
    hw = g["highway"] if "highway" in g else pd.Series(index=g.index, dtype=object)
    ww = g["waterway"] if "waterway" in g else pd.Series(index=g.index, dtype=object)
    g["highway"] = hw.map(_first).fillna(ww.map(_first)).astype(str)
    g = g[["highway", "geometry"]].reset_index(drop=True).explode(index_parts=False)
    g.to_file(out, driver="GPKG")
    log(f"  {len(g)} road/waterway lines -> {out}")
    return out


def fetch_buildings(bbox, out: Path, log=print) -> Path:
    from overturemaps import core
    log("Downloading Overture building footprints ...")
    b = core.geodataframe("building", bbox=bbox)
    if b.crs is None:
        b = b.set_crs(4326)
    b = b[b.geom_type.isin(["Polygon", "MultiPolygon"])][["geometry"]].reset_index(drop=True)
    b.to_file(out, driver="GPKG")
    log(f"  {len(b)} buildings -> {out}")
    return out


def fetch_osm_schools(bbox, out: Path, log=print) -> Path:
    log("Downloading OSM school/education polygons ...")
    try:
        g = _overpass_with_fallback(
            lambda ox: ox.features_from_bbox(bbox, tags={"amenity": ["school", "kindergarten"], "landuse": "education"})
        )
        g = g[g.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    except Exception as exc:
        if "InsufficientResponseError" in type(exc).__name__ or "No matching features" in str(exc):
            g = gpd.GeoDataFrame(geometry=[], crs=4326)
        else:
            raise
    cols = [c for c in ("name", "amenity", "landuse") if c in g.columns]
    g = g[[*cols, "geometry"]].reset_index(drop=True)
    if g.crs is None:
        g = g.set_crs(4326)
    g.to_file(out, driver="GPKG")
    log(f"  {len(g)} OSM school polygons -> {out}")
    return out


LANDUSE_TAGS = {
    "landuse": ["farmland", "farmyard", "meadow", "orchard", "vineyard", "residential",
                "grass", "recreation_ground"],
    "leisure": ["pitch", "playground", "park", "sports_centre", "recreation_ground"],
}


def fetch_landuse(bbox, out: Path, log=print) -> Path:
    """OSM landuse/leisure polygons - the cost-surface campus reads these as ground type.

    Farmland and farmyard bound a compound as firmly as a road does; a mapped pitch or
    playground IS the school yard. Only `--campus grow` uses them (HANDOFF §6h).
    """
    log("Downloading OSM landuse / leisure polygons ...")
    try:
        g = _overpass_with_fallback(lambda ox: ox.features_from_bbox(bbox, tags=LANDUSE_TAGS))
        g = g[g.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    except Exception as exc:
        if "InsufficientResponseError" in type(exc).__name__ or "No matching features" in str(exc):
            g = gpd.GeoDataFrame(geometry=[], crs=4326)
        else:
            raise
    lu = g["landuse"].map(_first) if "landuse" in g else pd.Series(index=g.index, dtype=object)
    le = g["leisure"].map(_first) if "leisure" in g else pd.Series(index=g.index, dtype=object)
    nm = g["name"].map(_first) if "name" in g else pd.Series(index=g.index, dtype=object)
    out_g = gpd.GeoDataFrame({"kind": lu.fillna(le).astype(str), "name": nm.fillna("").astype(str)},
                             geometry=g.geometry, crs=g.crs or 4326).reset_index(drop=True)
    if out_g.crs is None:
        out_g = out_g.set_crs(4326)
    out_g.to_file(out, driver="GPKG")
    log(f"  {len(out_g)} landuse/leisure polygons -> {out}")
    return out


def fetch_context(schools_path, nurseries_path, out_dir, log=print):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    s = load_points(schools_path, None, None, "id", "name")
    n = load_points(nurseries_path, None, None, "id", "name")
    bbox = _bbox(s, n)
    fetch_roads(bbox, out_dir / "roads.gpkg", log)
    fetch_buildings(bbox, out_dir / "buildings.gpkg", log)
    fetch_osm_schools(bbox, out_dir / "osm_schools.gpkg", log)
    fetch_landuse(bbox, out_dir / "landuse.gpkg", log)
