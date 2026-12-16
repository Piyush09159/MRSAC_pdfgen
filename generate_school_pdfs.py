#!/usr/bin/env python3
"""Create one static, one-school map PDF per school from CSV files.

This intentionally does not use a browser. It downloads map tiles directly,
composes them with Pillow, and draws the labels/lines/card with ReportLab.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.pdfgen import canvas


PAGE_W, PAGE_H = landscape(A4)
MAP_W, MAP_H = 1800, 1273
TILE_SIZE = 256
NATIVE_TILE_MAX_ZOOM = 17
TILE_SOURCES = (
    ("esri_clarity", "https://clarity.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"),
    ("esri_latest", "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"),
    ("openstreetmap", "https://tile.openstreetmap.org/{z}/{x}/{y}.png"),
)
USER_AGENT = "School-Anganwadi-PDF-Generator/1.0"


def clean(value: str | None) -> str:
    return str(value or "").strip()


def number(value: str, field: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {field}: {value!r}") from exc


def read_csv(path: Path, required: set[str]) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path} is empty")
    actual = set(rows[0])
    missing = required - actual
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
    return rows


def safe_filename(value: str) -> str:
    return re.sub(r'[<>:"/\\|?*]', "_", value).rstrip(" .") or "unnamed"


def load_data(data_dir: Path):
    schools_raw = read_csv(data_dir / "schools.csv", {"school_id", "school_name", "lat", "lon"})
    aw_raw = read_csv(data_dir / "anganwadis.csv", {"anganwadi_id", "anganwadi_name", "lat", "lon"})
    mappings_raw = read_csv(data_dir / "mappings.csv", {"school_id", "anganwadi_id", "status"})

    schools = {}
    for row in schools_raw:
        sid = clean(row["school_id"])
        schools[sid] = {
            "id": sid,
            "name": clean(row["school_name"]),
            "lat": number(row["lat"], "school latitude"),
            "lon": number(row["lon"], "school longitude"),
        }
    anganwadis = {}
    for row in aw_raw:
        aid = clean(row["anganwadi_id"])
        anganwadis[aid] = {
            "id": aid,
            "name": clean(row["anganwadi_name"]),
            "lat": number(row["lat"], "Anganwadi latitude"),
            "lon": number(row["lon"], "Anganwadi longitude"),
        }

    mappings = []
    for row in mappings_raw:
        sid, aid = clean(row["school_id"]), clean(row["anganwadi_id"])
        if sid in schools and aid in anganwadis:
            mappings.append({"school_id": sid, "anganwadi_id": aid, "status": clean(row["status"]).upper()})

    confirmed_schools = {
        row["school_id"] for row in mappings
        if row["status"] in {"CONFIRMED_INSIDE", "CONFIRMED"}
    }
    effective = []
    for row in mappings:
        is_confirmed = row["status"] in {"CONFIRMED_INSIDE", "CONFIRMED"}
        is_promoted_review = row["status"] in {"NEEDS_QA_REVIEW", "REVIEW", "REVIEW_REQUIRED"} and row["school_id"] in confirmed_schools
        if is_confirmed or is_promoted_review:
            effective.append(row)
    return schools, anganwadis, effective


def mercator(lat: float, lon: float, zoom: int) -> tuple[float, float]:
    scale = TILE_SIZE * (2 ** zoom)
    lat = max(-85.05112878, min(85.05112878, lat))
    x = (lon + 180.0) / 360.0 * scale
    sine = math.sin(math.radians(lat))
    y = (0.5 - math.log((1 + sine) / (1 - sine)) / (4 * math.pi)) * scale
    return x, y


def inverse_mercator(x: float, y: float, zoom: int) -> tuple[float, float]:
    scale = TILE_SIZE * (2 ** zoom)
    lon = x / scale * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * y / scale))))
    return lat, lon


def choose_view(points: list[dict], width: int, height: int, zoom_override: int | None = None) -> tuple[int, float, float]:
    projected = [(lat, lon) for lat, lon in ((p["lat"], p["lon"]) for p in points)]
    if len(projected) == 1:
        lat, lon = projected[0]
        # Roughly 250 m around a single school at a high, useful zoom.
        span_lat, span_lon = 0.0024, 0.0028
        projected = [(lat - span_lat, lon - span_lon), (lat + span_lat, lon + span_lon)]
    chosen = max(10, min(25, int(zoom_override))) if zoom_override is not None else 15
    if zoom_override is None:
        for zoom in range(19, 9, -1):
            xy = [mercator(lat, lon, zoom) for lat, lon in projected]
            if max(x for x, _ in xy) - min(x for x, _ in xy) <= width * 0.62 and max(y for _, y in xy) - min(y for _, y in xy) <= height * 0.72:
                chosen = zoom
                break
    xy = [mercator(lat, lon, chosen) for lat, lon in projected]
    cx = (min(x for x, _ in xy) + max(x for x, _ in xy)) / 2 + width * 0.13
    cy = (min(y for _, y in xy) + max(y for _, y in xy)) / 2 - height * 0.08
    return chosen, cx, cy


def download_tile(cache: Path, zoom: int, tx: int, ty: int) -> Image.Image:
    n = 2 ** zoom
    tx %= n
    last_error = None
    for source_name, source_url in TILE_SOURCES:
        key = cache / f"{source_name}_{zoom}_{tx}_{ty}.tile"
        try:
            if not key.exists():
                url = source_url.format(z=zoom, x=tx, y=ty)
                request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(request, timeout=25) as response:
                    payload = response.read()
                # Esri can return HTTP 200 with a tiny placeholder image saying
                # "Map data not yet available". Never cache or paint that tile.
                if source_name.startswith("esri") and len(payload) < 3000:
                    raise OSError("provider returned an unavailable-data placeholder")
                key.write_bytes(payload)
            return Image.open(key).convert("RGB")
        except Exception as exc:
            last_error = exc
            key.unlink(missing_ok=True)
    raise OSError(f"all imagery sources failed: {last_error}")


def download_static_export(cache: Path, zoom: int, left: float, top: float) -> Image.Image:
    """Fallback to one ArcGIS export image when tile requests are unavailable."""
    right, bottom = left + MAP_W, top + MAP_H
    north, west = inverse_mercator(left, top, zoom)
    south, east = inverse_mercator(right, bottom, zoom)
    params = urllib.parse.urlencode({
        "bbox": f"{west},{south},{east},{north}",
        "bboxSR": "4326", "imageSR": "4326", "size": f"{MAP_W},{MAP_H}",
        "format": "jpg", "f": "image", "transparent": "false",
    })
    url = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export?" + params
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=35) as response:
        payload = response.read()
    if len(payload) < 10000:
        raise OSError("static imagery export was unavailable")
    export_path = cache / f"static_export_{zoom}_{round(left)}_{round(top)}.jpg"
    export_path.write_bytes(payload)
    return Image.open(export_path).convert("RGB").resize((MAP_W, MAP_H), Image.Resampling.BICUBIC)


def make_map(points: list[dict], cache: Path, zoom_override: int | None = None) -> tuple[Image.Image, int, float, float]:
    zoom, cx, cy = choose_view(points, MAP_W, MAP_H, zoom_override)
    # Esri has native imagery up to about z18 for this area. Higher dashboard
    # zooms are supported by upscaling the native tile crop, like Leaflet's
    # maxNativeZoom behavior, instead of requesting empty z19-z25 tiles.
    tile_zoom = min(zoom, NATIVE_TILE_MAX_ZOOM)
    scale = 2 ** (zoom - tile_zoom)
    source_w = max(4, math.ceil(MAP_W / scale) + 4)
    source_h = max(4, math.ceil(MAP_H / scale) + 4)
    tile_cx, tile_cy = cx / scale, cy / scale
    source_left, source_top = tile_cx - source_w / 2, tile_cy - source_h / 2
    left, top = cx - MAP_W / 2, cy - MAP_H / 2
    first_x, first_y = math.floor(source_left / TILE_SIZE), math.floor(source_top / TILE_SIZE)
    last_x, last_y = math.floor((source_left + source_w - 1) / TILE_SIZE), math.floor((source_top + source_h - 1) / TILE_SIZE)
    mosaic = Image.new("RGB", ((last_x - first_x + 1) * TILE_SIZE, (last_y - first_y + 1) * TILE_SIZE), "#dce8e7")
    try:
        for ty in range(first_y, last_y + 1):
            for tx in range(first_x, last_x + 1):
                tile = download_tile(cache, tile_zoom, tx, ty)
                mosaic.paste(tile, ((tx - first_x) * TILE_SIZE, (ty - first_y) * TILE_SIZE))
        crop_left = int(round(source_left - first_x * TILE_SIZE))
        crop_top = int(round(source_top - first_y * TILE_SIZE))
        native = mosaic.crop((crop_left, crop_top, crop_left + source_w, crop_top + source_h))
        image = native.resize((MAP_W, MAP_H), Image.Resampling.BICUBIC) if scale != 1 else native
        # left/top remain in the requested zoom's coordinate system so pins
        # continue to land correctly on the upscaled imagery.
        left, top = cx - MAP_W / 2, cy - MAP_H / 2
        return image, zoom, left, top
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        try:
            print(f"  tile requests unavailable ({exc}); trying static imagery export", file=sys.stderr)
            return download_static_export(cache, zoom, left, top), zoom, left, top
        except Exception as export_exc:
            print(f"  imagery unavailable ({export_exc}); using a neutral map background", file=sys.stderr)
            bg = Image.new("RGB", (MAP_W, MAP_H), "#e7efee")
            draw = ImageDraw.Draw(bg)
            for x in range(0, MAP_W, 80):
                draw.line((x, 0, x, MAP_H), fill="#d5e1df", width=1)
            for y in range(0, MAP_H, 80):
                draw.line((0, y, MAP_W, y), fill="#d5e1df", width=1)
            return bg, zoom, left, top


def page_point(point: dict, zoom: int, left: float, top: float) -> tuple[float, float]:
    x, y = mercator(point["lat"], point["lon"], zoom)
    return x - left, MAP_H - (y - top)


def draw_pin(pdf: canvas.Canvas, x: float, y: float, color: colors.Color, label: str, radius: float = 9) -> None:
    pdf.setStrokeColor(colors.HexColor("#facc15"))
    pdf.setLineWidth(2.4)
    pdf.circle(x, y, radius + 4, stroke=1, fill=0)
    pdf.setFillColor(color)
    pdf.setStrokeColor(colors.white)
    pdf.setLineWidth(1.6)
    pdf.circle(x, y, radius, stroke=1, fill=1)
    pdf.setFillColor(colors.white)
    pdf.setFont("Helvetica-Bold", 8.5)
    pdf.drawCentredString(x, y - 3, label)


def draw_card(pdf: canvas.Canvas, school: dict, linked: list[dict]) -> None:
    card_w = 288
    aw_h = 34 + 28 * len(linked) if linked else 0
    card_h = 94 + aw_h if linked else 86
    x, y = PAGE_W - card_w - 24, PAGE_H - card_h - 24
    pdf.setFillColor(colors.Color(1, 1, 1, alpha=0.96))
    pdf.setStrokeColor(colors.HexColor("#e2e8f0"))
    pdf.setLineWidth(0.8)
    pdf.roundRect(x, y, card_w, card_h, 12, stroke=1, fill=1)

    section_x, section_w = x + 12, card_w - 24
    sy = y + card_h - 76
    pdf.setFillColor(colors.HexColor("#eff6ff"))
    pdf.setStrokeColor(colors.HexColor("#bfdbfe"))
    pdf.roundRect(section_x, sy, section_w, 62, 8, stroke=1, fill=1)
    pdf.setFillColor(colors.HexColor("#475569"))
    pdf.setFont("Helvetica-Bold", 8)
    pdf.drawString(section_x + 10, sy + 47, "SCHOOL #1")
    pdf.setFillColor(colors.HexColor("#1f2937"))
    pdf.setFont("Helvetica-Bold", 11)
    school_lines = simpleSplit(school["name"], "Helvetica-Bold", 11, section_w - 20)
    for i, line in enumerate(school_lines[:2]):
        pdf.drawString(section_x + 10, sy + 31 - i * 13, line)
    pdf.setFillColor(colors.HexColor("#64748b"))
    pdf.setFont("Helvetica", 8.5)
    pdf.drawString(section_x + 10, sy + 9, f"UDISE ID - {school['id']}")

    if not linked:
        return
    ay = y + 12
    ah = aw_h
    pdf.setFillColor(colors.HexColor("#f0fdf4"))
    pdf.setStrokeColor(colors.HexColor("#bbf7d0"))
    pdf.roundRect(section_x, ay, section_w, ah, 8, stroke=1, fill=1)
    pdf.setFillColor(colors.HexColor("#475569"))
    pdf.setFont("Helvetica-Bold", 8)
    pdf.drawString(section_x + 10, ay + ah - 17, "ANGANWADIS")
    row_y = ay + ah - 36
    for i, aw in enumerate(linked, 1):
        if i > 1:
            pdf.setStrokeColor(colors.HexColor("#bbf7d0"))
            pdf.line(section_x + 10, row_y + 10, section_x + section_w - 10, row_y + 10)
            row_y -= 8
        pdf.setFillColor(colors.HexColor("#16a34a"))
        pdf.circle(section_x + 18, row_y + 2, 9, stroke=0, fill=1)
        pdf.setFillColor(colors.white)
        pdf.setFont("Helvetica-Bold", 8.5)
        pdf.drawCentredString(section_x + 18, row_y - 1, str(i))
        pdf.setFillColor(colors.HexColor("#1f2937"))
        pdf.setFont("Helvetica", 9.5)
        name_lines = simpleSplit(aw["name"] or aw["id"], "Helvetica", 9.5, section_w - 52)
        pdf.drawString(section_x + 34, row_y + 4, name_lines[0][:48])
        pdf.setFillColor(colors.HexColor("#64748b"))
        pdf.setFont("Helvetica", 8)
        pdf.drawString(section_x + 34, row_y - 9, f"Anganwadi ID - {aw['id']}")
        row_y -= 28


def create_pdf(path: Path, school: dict, linked: list[dict], cache: Path, zoom_override: int | None = None) -> None:
    points = [school, *linked]
    image, zoom, left, top = make_map(points, cache, zoom_override)
    pdf = canvas.Canvas(str(path), pagesize=landscape(A4), pageCompression=1)
    pdf.drawImage(ImageReader(image), 0, 0, width=PAGE_W, height=PAGE_H, preserveAspectRatio=False, mask="auto")

    school_xy = page_point(school, zoom, left, top)
    aw_xy = [page_point(aw, zoom, left, top) for aw in linked]
    pdf.saveState()
    pdf.setLineCap(1)
    for x, y in aw_xy:
        pdf.setStrokeColor(colors.HexColor("#86efac"))
        pdf.setLineWidth(8)
        pdf.line(school_xy[0] / MAP_W * PAGE_W, school_xy[1] / MAP_H * PAGE_H, x / MAP_W * PAGE_W, y / MAP_H * PAGE_H)
        pdf.setStrokeColor(colors.HexColor("#16a34a"))
        pdf.setLineWidth(2.5)
        pdf.line(school_xy[0] / MAP_W * PAGE_W, school_xy[1] / MAP_H * PAGE_H, x / MAP_W * PAGE_W, y / MAP_H * PAGE_H)
    pdf.restoreState()
    sx, sy = school_xy[0] / MAP_W * PAGE_W, school_xy[1] / MAP_H * PAGE_H
    draw_pin(pdf, sx, sy, colors.HexColor("#2563eb"), "1", 10)
    for i, (x, y) in enumerate(aw_xy, 1):
        draw_pin(pdf, x / MAP_W * PAGE_W, y / MAP_H * PAGE_H, colors.HexColor("#16a34a"), str(i), 8)
    draw_card(pdf, school, linked)
    pdf.setFillColor(colors.Color(1, 1, 1, alpha=0.85))
    pdf.roundRect(8, 8, 142, 13, 2, stroke=0, fill=1)
    pdf.setFillColor(colors.HexColor("#475569"))
    pdf.setFont("Helvetica", 6.5)
    pdf.drawString(12, 12, "Map data: Esri imagery or OpenStreetMap fallback")
    pdf.showPage()
    pdf.save()


def main() -> int:
    parser = argparse.ArgumentParser(description="Create one PDF per school from CSV files.")
    parser.add_argument("--data", type=Path, default=Path("data"), help="folder containing schools.csv, anganwadis.csv and mappings.csv")
    parser.add_argument("--output", type=Path, default=Path("output/pdf"), help="PDF output folder")
    parser.add_argument("--cache", type=Path, default=Path(".map_cache"), help="map tile cache folder")
    parser.add_argument("--zoom", type=int, help="fixed map zoom from 10 to 25; omit for automatic fit")
    parser.add_argument("--school", action="append", help="generate only this UDISE ID; repeat for multiple IDs")
    args = parser.parse_args()
    schools, anganwadis, effective = load_data(args.data)
    wanted = set(args.school or schools)
    unknown = sorted(wanted - set(schools))
    if unknown:
        raise SystemExit(f"Unknown school ID(s): {', '.join(unknown)}")
    links_by_school: dict[str, list[dict]] = {sid: [] for sid in wanted}
    for link in effective:
        if link["school_id"] in links_by_school:
            links_by_school[link["school_id"]].append(anganwadis[link["anganwadi_id"]])
    args.output.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    for sid in sorted(wanted):
        school = schools[sid]
        linked = sorted(links_by_school[sid], key=lambda item: (item["name"], item["id"]))
        filename = f"{sid}_{safe_filename(school['name'])}.pdf"
        destination = args.output / filename
        print(f"Creating {destination.name} ({len(linked)} mapped Anganwadi(s))")
        create_pdf(destination, school, linked, args.cache, args.zoom)
    print(f"Done: {len(wanted)} PDF(s) written to {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ValueError as exc:
        raise SystemExit(f"Input error: {exc}")
