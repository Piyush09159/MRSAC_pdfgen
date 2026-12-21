"""Loading, CRS handling and exporting helpers (geopandas)."""
from __future__ import annotations
import geopandas as gpd
import pandas as pd


def utm_epsg_for(lon: float, lat: float) -> int:
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


def id_strings(s: pd.Series) -> pd.Series:
    """Render an identifier column as clean strings.

    UDISE / AWC codes are numeric DBF fields, so pyogrio hands them back as float64 and a
    plain .astype(str) yields '27260500405.0'. The lite path reads the DBF as text and
    yields '27260500405', so the two paths would disagree on the id of the same school and
    a labels.csv exported from one could not be joined to features from the other.
    """
    if pd.api.types.is_float_dtype(s):
        if s.notna().all() and (s == s.round()).all():
            return s.astype("int64").astype(str)
    elif pd.api.types.is_integer_dtype(s):
        return s.astype("int64").astype(str)
    return s.astype(str)


def load_points(path: str, id_col: str | None, name_col: str | None,
                id_out: str, name_out: str) -> gpd.GeoDataFrame:
    """Shapefile/GeoPackage/GeoJSON (or CSV with lat,lon) -> EPSG:4326 points.

    Output columns are standardised to `id_out` and `name_out`. If `id_col` is None
    (or absent) a running index is used as the id.
    """
    if str(path).lower().endswith(".csv"):
        df = pd.read_csv(path)
        gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["lon"], df["lat"]), crs="EPSG:4326")
    else:
        gdf = gpd.read_file(path)
        if gdf.crs is None:
            raise ValueError(f"{path}: no CRS (.prj missing?) - cannot reproject")
        gdf = gdf.to_crs(4326)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    gdf["geometry"] = gdf.geometry.apply(
        lambda g: g.centroid if g.geom_type != "Point" else g)   # multipoints/polygons -> point
    for col, label in ((id_col, "id"), (name_col, "name")):
        if col and col not in gdf.columns:
            raise ValueError(f"{path}: {label} column {col!r} not found. Columns: {list(gdf.columns)}")
    gdf[id_out] = id_strings(gdf[id_col]) if id_col else gdf.index.astype(str)
    gdf[name_out] = gdf[name_col].fillna("").astype(str) if name_col else ""
    if gdf[id_out].duplicated().any():
        raise ValueError(f"{path}: id column {id_col!r} has duplicate values")
    return gdf[[id_out, name_out, "geometry"]]
