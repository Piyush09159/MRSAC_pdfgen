#!/usr/bin/env python3
"""Local command centre for the map and one-school PDF exports."""

from __future__ import annotations

import argparse
import json
import mimetypes
import threading
import uuid
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from generate_school_pdfs import create_pdf, load_data, safe_filename


ROOT = Path(__file__).parent.resolve()
DATA = ROOT / "data"
CACHE = ROOT / ".map_cache"
PDF_DIR = ROOT / "output" / "pdf_dashboard"
MAP_HTML = ROOT / "out_map" / "map_v11.html"
PANEL_HTML = ROOT / "command_center_overlay.html"
SCHOOLS, ANGANWADIS, EFFECTIVE_LINKS = load_data(DATA)
LINKS_BY_SCHOOL = {sid: [] for sid in SCHOOLS}
for link in EFFECTIVE_LINKS:
    if link["school_id"] in LINKS_BY_SCHOOL:
        LINKS_BY_SCHOOL[link["school_id"]].append(ANGANWADIS[link["anganwadi_id"]])
BATCHES = {}
BATCH_LOCK = threading.Lock()


def payload_data():
    return {
        "schools": [
            {"id": sid, "name": s["name"], "lat": s["lat"], "lon": s["lon"], "mapped_count": len(LINKS_BY_SCHOOL[sid])}
            for sid, s in sorted(SCHOOLS.items(), key=lambda item: item[1]["name"].lower())
        ],
        "anganwadis": len(ANGANWADIS),
        "mapped": sum(len(v) for v in LINKS_BY_SCHOOL.values()),
    }


def run_batch(job_id: str, school_ids: list[str], zoom: int | None):
    state = BATCHES[job_id]
    batch_dir = PDF_DIR / f"batch_{job_id}"
    batch_dir.mkdir(parents=True, exist_ok=True)
    try:
        for index, sid in enumerate(school_ids, 1):
            with BATCH_LOCK:
                state["current"] = SCHOOLS[sid]["name"]
                state["completed"] = index - 1
            destination = batch_dir / f"{sid}_{safe_filename(SCHOOLS[sid]['name'])}.pdf"
            create_pdf(destination, SCHOOLS[sid], sorted(LINKS_BY_SCHOOL[sid], key=lambda a: (a["name"], a["id"])), CACHE, zoom)
            with BATCH_LOCK:
                state["files"].append(destination.name)
                state["completed"] = index
        archive = PDF_DIR / f"school_pdfs_{job_id}.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
            for filename in state["files"]:
                bundle.write(batch_dir / filename, filename)
        with BATCH_LOCK:
            state["archive"] = str(archive)
            state["current"] = ""
            state["done"] = True
    except Exception as exc:
        with BATCH_LOCK:
            state["error"] = str(exc)
            state["current"] = ""
            state["done"] = True


def start_batch(school_ids: list[str], zoom: int | None) -> str:
    job_id = uuid.uuid4().hex[:12]
    BATCHES[job_id] = {"total": len(school_ids), "completed": 0, "current": "", "files": [], "done": False, "error": "", "archive": ""}
    threading.Thread(target=run_batch, args=(job_id, school_ids, zoom), daemon=True).start()
    return job_id


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print(f"[command-centre] {self.address_string()} - {fmt % args}")

    def send_bytes(self, content: bytes, content_type: str, status: int = 200, disposition: str | None = None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        if disposition:
            self.send_header("Content-Disposition", disposition)
        self.end_headers()
        self.wfile.write(content)

    def send_json(self, value, status: int = 200):
        self.send_bytes(json.dumps(value).encode("utf-8"), "application/json; charset=utf-8", status)

    def do_GET(self):
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        if parsed.path in {"/", "/index.html"}:
            # Serve one integrated document: map_v11 is the map engine and the
            # command-centre panel is injected into that same page. There is no
            # iframe or separately running map application.
            page = MAP_HTML.read_text(encoding="utf-8").replace("</body>", PANEL_HTML.read_text(encoding="utf-8") + "</body>", 1)
            return self.send_bytes(page.encode("utf-8"), "text/html; charset=utf-8")
        if parsed.path == "/api/data":
            return self.send_json(payload_data())
        if parsed.path == "/api/school":
            sid = query.get("id", [""])[0]
            school = SCHOOLS.get(sid)
            if not school:
                return self.send_json({"error": "Unknown school"}, 404)
            return self.send_json({"school": school, "anganwadis": sorted(LINKS_BY_SCHOOL[sid], key=lambda a: (a["name"], a["id"]))})
        if parsed.path == "/pdf":
            return self.pdf_response(query)
        if parsed.path == "/api/batch/status":
            job = BATCHES.get(query.get("id", [""])[0])
            return self.send_json(job or {"error": "Unknown batch"}, 404 if job is None else 200)
        if parsed.path == "/api/batch/download":
            job = BATCHES.get(query.get("id", [""])[0])
            if not job or not job.get("done") or not job.get("archive"):
                return self.send_json({"error": "Batch is not ready"}, 409)
            archive = Path(job["archive"])
            return self.send_bytes(archive.read_bytes(), "application/zip", disposition='attachment; filename="school_pdfs.zip"')
        if parsed.path == "/health":
            return self.send_json({"ok": True})
        return self.send_bytes(b"Not found", "text/plain; charset=utf-8", 404)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != "/api/batch/start":
            return self.send_bytes(b"Not found", "text/plain; charset=utf-8", 404)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(size) or b"{}")
            requested = body.get("school_ids") or []
            school_ids = list(dict.fromkeys(str(sid) for sid in requested))
            if body.get("all"):
                school_ids = sorted(SCHOOLS)
            if not school_ids or any(sid not in SCHOOLS for sid in school_ids):
                return self.send_json({"error": "Choose at least one valid school"}, 400)
            zoom = body.get("zoom")
            zoom = max(10, min(25, int(zoom))) if zoom is not None else None
            return self.send_json({"job_id": start_batch(school_ids, zoom), "total": len(school_ids)})
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            return self.send_json({"error": str(exc)}, 400)

    def pdf_response(self, query):
        sid = query.get("school", [""])[0]
        if sid not in SCHOOLS:
            return self.send_json({"error": "Choose a valid school"}, 400)
        try:
            zoom = int(query.get("zoom", [""])[0]) if query.get("zoom", [""])[0] else None
        except ValueError:
            zoom = None
        zoom = max(10, min(25, zoom)) if zoom is not None else None
        PDF_DIR.mkdir(parents=True, exist_ok=True)
        suffix = f"_z{zoom}" if zoom is not None else "_auto"
        destination = PDF_DIR / f"preview_{sid}{suffix}.pdf"
        create_pdf(destination, SCHOOLS[sid], sorted(LINKS_BY_SCHOOL[sid], key=lambda a: (a["name"], a["id"])), CACHE, zoom)
        disposition = None
        if query.get("download", ["0"])[0] == "1":
            disposition = f'attachment; filename="{sid}_{SCHOOLS[sid]["name"]}.pdf"'
        return self.send_bytes(destination.read_bytes(), "application/pdf", disposition=disposition)


def main():
    parser = argparse.ArgumentParser(description="Open the School and Anganwadi command centre")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Command centre: {url}")
    print("Press Ctrl+C to stop it.")
    if not args.no_open:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
