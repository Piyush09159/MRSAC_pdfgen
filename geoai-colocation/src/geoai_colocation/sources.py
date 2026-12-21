"""Where school / anganwadi points come from.

The pipeline only ever needs `[{id, name, lat, lon}, ...]`, so the origin of those
records is pluggable. Two sources ship today:

  FileSource  - the shapefiles/CSV/GeoPackage used so far.
  ApiSource   - an HTTP endpoint returning JSON. Point it at the registry API with a
                field mapping and the rest of the pipeline is unchanged.

Add a source by subclassing PointSource and registering it in `build_source`.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Iterable


class SourceError(RuntimeError):
    """Raised when a source cannot produce usable records."""


def _num(v):
    if v is None or v == "":
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else f


def _dig(rec: dict, path: str):
    """Fetch 'a.b.c' out of nested dicts/lists; returns None if any hop is missing."""
    cur: Any = rec
    for part in path.split("."):
        if isinstance(cur, dict):
            cur = cur.get(part)
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            return None
        if cur is None:
            return None
    return cur


def normalise(records: Iterable[dict], mapping: dict[str, str], kind: str) -> list[dict]:
    """Raw API records -> the pipeline's [{id, name, lat, lon}].

    `mapping` names the field for each of id/name/lat/lon and may use dotted paths.
    Records missing coordinates, or carrying the 0,0 null island, are dropped rather
    than silently scored.
    """
    out, dropped = [], 0
    for rec in records:
        if not isinstance(rec, dict):
            dropped += 1
            continue
        lat, lon = _num(_dig(rec, mapping["lat"])), _num(_dig(rec, mapping["lon"]))
        rid = _dig(rec, mapping["id"])
        if lat is None or lon is None or rid is None:
            dropped += 1
            continue
        if not (-90 <= lat <= 90 and -180 <= lon <= 180) or (lat == 0 and lon == 0):
            dropped += 1
            continue
        rid = str(rid).strip()
        if rid.endswith(".0") and rid[:-2].isdigit():   # numeric ids arrive as floats
            rid = rid[:-2]
        out.append({"id": rid,
                    "name": str(_dig(rec, mapping["name"]) or "").strip(),
                    "lat": lat, "lon": lon})
    if not out:
        raise SourceError(
            f"{kind}: no usable records (dropped {dropped}). Check the field mapping.")
    seen, uniq = set(), []
    for r in out:                                   # the pipeline requires unique ids
        if r["id"] in seen:
            dropped += 1
            continue
        seen.add(r["id"])
        uniq.append(r)
    return uniq


class PointSource:
    kind = "base"

    def load(self) -> tuple[list[dict], list[dict]]:
        """Returns (schools, anganwadis)."""
        raise NotImplementedError

    def describe(self) -> dict:
        return {"kind": self.kind}


@dataclass
class FileSource(PointSource):
    """Shapefile / CSV / GeoPackage on disk - the current behaviour."""
    kind = "file"
    schools_path: str
    anganwadis_path: str
    school_cols: tuple = (None, None)
    aw_cols: tuple = (None, None)

    def load(self):
        from .lite import load_points_lite
        s, _, _ = load_points_lite(self.schools_path, *self.school_cols)
        a, _, _ = load_points_lite(self.anganwadis_path, *self.aw_cols)
        return s, a

    def describe(self):
        return {"kind": self.kind, "schools": str(self.schools_path),
                "anganwadis": str(self.anganwadis_path)}


DEFAULT_MAPPING = {"id": "id", "name": "name", "lat": "lat", "lon": "lon"}


@dataclass
class ApiSource(PointSource):
    """Fetch the registries from an HTTP JSON API.

    `records_path` locates the array inside the response ('' when the body *is* the
    array, 'data' for {"data": [...]}, 'result.items' for nested payloads).
    `headers` carries auth. Paging follows `page_param` until a short page arrives.
    """
    kind = "api"
    schools_url: str
    anganwadis_url: str
    school_mapping: dict = field(default_factory=lambda: dict(DEFAULT_MAPPING))
    aw_mapping: dict = field(default_factory=lambda: dict(DEFAULT_MAPPING))
    records_path: str = ""
    headers: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)
    page_param: str | None = None
    page_size: int | None = None
    timeout: float = 60.0
    verify_tls: bool = True

    def _extract(self, body) -> list[dict]:
        if self.records_path:
            body = _dig(body, self.records_path) if isinstance(body, dict) else None
        if isinstance(body, dict):
            # a single object, or an unlabelled wrapper holding exactly one array
            arrays = [v for v in body.values() if isinstance(v, list)]
            body = arrays[0] if len(arrays) == 1 else [body]
        if not isinstance(body, list):
            raise SourceError(
                f"expected a JSON array at records_path={self.records_path!r}, "
                f"got {type(body).__name__}")
        return body

    def _get(self, url: str) -> list[dict]:
        import httpx
        rows: list[dict] = []
        with httpx.Client(timeout=self.timeout, headers=self.headers,
                          verify=self.verify_tls, follow_redirects=True) as c:
            page = 1
            while True:
                params = dict(self.params)
                if self.page_param:
                    params[self.page_param] = page
                try:
                    r = c.get(url, params=params)
                    r.raise_for_status()
                except Exception as exc:
                    raise SourceError(f"GET {url} failed: {exc}") from exc
                try:
                    batch = self._extract(r.json())
                except json.JSONDecodeError as exc:
                    raise SourceError(f"GET {url} did not return JSON: {exc}") from exc
                rows.extend(batch)
                if not self.page_param or not batch:
                    break
                if self.page_size and len(batch) < self.page_size:
                    break
                if page > 500:                      # refuse to page forever
                    break
                page += 1
        return rows

    def load(self):
        s = normalise(self._get(self.schools_url), self.school_mapping, "schools")
        a = normalise(self._get(self.anganwadis_url), self.aw_mapping, "anganwadis")
        return s, a

    def describe(self):
        return {"kind": self.kind, "schools": self.schools_url,
                "anganwadis": self.anganwadis_url,
                "school_mapping": self.school_mapping, "aw_mapping": self.aw_mapping,
                "records_path": self.records_path, "paged": bool(self.page_param)}


def build_source(cfg: dict) -> PointSource:
    """Build a source from a plain dict (the /api/source body, or a JSON file)."""
    kind = (cfg.get("kind") or "file").lower()
    if kind == "file":
        return FileSource(
            schools_path=cfg["schools"], anganwadis_path=cfg["anganwadis"],
            school_cols=tuple(cfg.get("school_cols", (None, None))),
            aw_cols=tuple(cfg.get("aw_cols", (None, None))))
    if kind == "api":
        return ApiSource(
            schools_url=cfg["schools"], anganwadis_url=cfg["anganwadis"],
            school_mapping={**DEFAULT_MAPPING, **cfg.get("school_mapping", {})},
            aw_mapping={**DEFAULT_MAPPING, **cfg.get("aw_mapping", {})},
            records_path=cfg.get("records_path", ""),
            headers=cfg.get("headers", {}), params=cfg.get("params", {}),
            page_param=cfg.get("page_param"), page_size=cfg.get("page_size"),
            timeout=float(cfg.get("timeout", 60.0)),
            verify_tls=bool(cfg.get("verify_tls", True)))
    raise SourceError(f"unknown source kind {kind!r} (expected 'file' or 'api')")
