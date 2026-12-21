"""OGC GeoPackage deliverable with three relational layers."""
from __future__ import annotations
import geopandas as gpd


def write_geopackage(path, premises_gdf, pairs_gdf, review_gdf, epsg_out: int = 4326,
                     extent_gdf=None):
    """premises (Polygon) / matched_nurseries (Point, FK school_id) / qa_review_queue (Point).

    `extent_gdf`, when given, adds `campus_extent` - the looser edge of the campus
    uncertainty band, same school_id keys (HANDOFF §6h).
    """
    layers = {
        "validated_school_premises": premises_gdf,
        "matched_nurseries": pairs_gdf,
        "qa_review_queue": review_gdf,
    }
    if extent_gdf is not None and len(extent_gdf):
        layers["campus_extent"] = extent_gdf
    first = True
    for name, gdf in layers.items():
        gdf.to_crs(epsg_out).to_file(path, layer=name, driver="GPKG", mode="w" if first else "a")
        first = False
