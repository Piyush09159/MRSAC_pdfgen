"""Stage 1 - candidate (school, nursery) pairs within radius, minus barrier-separated pairs.

Two equivalent implementations:
  * candidate_pairs_memory(): shapely STRtree, no database needed
  * candidate_pairs_sql():    PostGIS (sql/stage1_candidates.sql), for district-scale runs
"""
from __future__ import annotations
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely import STRtree

from .config import Config

SQL_PATH = Path(__file__).resolve().parents[2] / "sql" / "stage1_candidates.sql"


def candidate_pairs_memory(
    schools_m: gpd.GeoDataFrame,
    nurseries_m: gpd.GeoDataFrame,
    barriers_m: gpd.GeoDataFrame | None,
    cfg: Config,
) -> pd.DataFrame:
    """Inputs must already be in the metric CRS. Returns one row per surviving pair."""
    s_geom = schools_m.geometry.values
    n_geom = nurseries_m.geometry.values
    tree = STRtree(n_geom)
    si, ni = tree.query(s_geom, predicate="dwithin", distance=cfg.candidate_radius_m)
    if len(si) == 0:
        return pd.DataFrame(columns=["school_id", "nursery_id", "straight_dist_m"])

    sp, npt = s_geom[si], n_geom[ni]
    dist = shapely.distance(sp, npt)

    keep = np.ones(len(si), dtype=bool)
    if barriers_m is not None and len(barriers_m):
        b = barriers_m
        if cfg.road_class_col in b:
            b = b[b[cfg.road_class_col].astype(str).isin(cfg.barrier_classes)]
        else:  # unknown classes: don't treat every lane/footpath as a barrier
            b = b.iloc[0:0]
        if len(b):
            lines = shapely.linestrings(
                np.stack([shapely.get_coordinates(sp), shapely.get_coordinates(npt)], axis=1)
            )
            btree = STRtree(b.geometry.values)
            hit_line, _ = btree.query(lines, predicate="intersects")
            keep[np.unique(hit_line)] = False

    out = pd.DataFrame({
        "school_idx": si[keep], "nursery_idx": ni[keep],
        "straight_dist_m": dist[keep],
    })
    out["school_id"] = schools_m["school_id"].values[out.school_idx]
    out["nursery_id"] = nurseries_m["nursery_id"].values[out.nursery_idx]
    return out.reset_index(drop=True)


def candidate_pairs_sql(dsn: str, srid: int, cfg: Config) -> pd.DataFrame:
    """Run the PostGIS version. Tables expected: raw_schools, raw_nurseries, osm_roads_waterways."""
    import psycopg  # optional extra: pip install .[db]

    if not isinstance(srid, int):
        raise TypeError("srid must be an int")
    sql = SQL_PATH.read_text().replace(":srid", str(srid)).replace(
        ":radius", repr(float(cfg.candidate_radius_m))
    )
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute(sql, {"classes": list(cfg.barrier_classes)})
        cols = [d.name for d in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=cols)
