"""FastAPI service: hosts the GUI and runs the model on demand.

    pip install -e .[serve]
    geoai-coloc serve --schools ... --anganwadis ... --port 8000

The GUI is served from `/`; it fetches results from the API rather than having them
baked in, so pressing **Run** re-reads the configured source and re-scores. Point the
source at an HTTP registry API (POST /api/source) and nothing else changes.

Endpoints
    GET  /                 the GUI
    GET  /api/health       liveness + whether a result is loaded
    GET  /api/source       the configured data source
    POST /api/source       switch source (file or api) - see sources.build_source
    POST /api/run          start a run (background); returns a job
    GET  /api/run/status   progress of the current/last run
    GET  /api/results      the view model the GUI renders
    GET  /api/schools      paginated schools  (?q=&limit=&offset=&has_inside=)
    GET  /api/anganwadis   paginated anganwadis (?q=&status=&limit=&offset=)
    GET  /api/pairs        candidate pairs with features (?school_id=&status=)
    GET  /api/labels       recorded QA labels
    POST /api/labels       record one {school_id, nursery_id, label}
    GET  /api/labels.csv   labels as CSV for `geoai-coloc train`
"""
from __future__ import annotations

import csv
import io
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import Config
from .sources import PointSource, SourceError, build_source


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class RunState:
    """Holds the configured source, the last result, and the labels. Guarded by a lock
    because a run happens on a worker thread while requests read from the event loop."""

    def __init__(self, source: PointSource | None, cfg: Config,
                 labels_path: Path | None = None):
        self.lock = threading.Lock()
        self.source = source
        self.cfg = cfg
        self.view_model: dict | None = None
        self.features = None            # pandas DataFrame
        self.labels: dict[str, dict] = {}
        self.labels_path = labels_path
        self.job = {"state": "idle", "started": None, "finished": None,
                    "message": "no run yet", "error": None, "log": []}
        if labels_path and labels_path.exists():
            self._load_labels()

    # ---- labels persist to disk so they survive a restart
    def _load_labels(self):
        try:
            with open(self.labels_path, newline="", encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    sid, nid = str(row["school_id"]), str(row["nursery_id"])
                    self.labels[f"{sid}|{nid}"] = {
                        "school_id": sid, "nursery_id": nid, "label": int(row["label"])}
        except Exception:
            pass

    def save_labels(self):
        if not self.labels_path:
            return
        self.labels_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.labels_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["school_id", "nursery_id", "label"])
            for r in self.labels.values():
                w.writerow([r["school_id"], r["nursery_id"], r["label"]])

    def log(self, msg: str):
        self.job["log"].append(f"{_now()}  {msg}")
        self.job["message"] = msg
        del self.job["log"][:-200]


def _run_pipeline(state: RunState, roads: str | None, buildings: str | None,
                  osm_schools: str | None, model: str | None,
                  landuse: str | None = None):
    """Load points from the source and score them. Runs on a worker thread."""
    import pandas as pd
    from .lite import run_lite_points

    t0 = time.time()
    try:
        state.log(f"loading from {state.source.describe().get('kind')} source")
        schools, aws = state.source.load()
        state.log(f"loaded {len(schools)} schools, {len(aws)} anganwadis")

        use_full = bool(roads or buildings)
        if use_full:
            state.log("scoring with footprints (full pipeline)")
            feats, vm = _run_full(state, schools, aws, roads, buildings, osm_schools,
                                  model, landuse=landuse)
        else:
            state.log("scoring without footprints (lite)")
            feats, vm = run_lite_points(state.cfg, schools, aws, model_path=model,
                                        log=state.log)

        with state.lock:
            state.features = feats
            state.view_model = vm
        c = vm["counts"]
        state.log(f"done in {time.time()-t0:.1f}s - inside {c['CONFIRMED_INSIDE']}, "
                  f"review {c['NEEDS_QA_REVIEW']}, outside {c['OUTSIDE_SEPARATE']}, "
                  f"no school {c['NO_SCHOOL_NEARBY']}")
        state.job.update(state="done", finished=_now(), error=None)
    except Exception as exc:                      # surface the reason in the UI
        state.job.update(state="error", finished=_now(),
                         error=f"{type(exc).__name__}: {exc}")
        state.log(f"FAILED: {type(exc).__name__}: {exc}")
        state.job["traceback"] = traceback.format_exc()[-4000:]


def _run_full(state: RunState, schools, aws, roads, buildings, osm_schools, model,
              landuse=None):
    """Footprint pipeline over in-memory points (no shapefile round-trip)."""
    import geopandas as gpd
    import pandas as pd
    from shapely.geometry import Point

    from .pipeline import run_from_frames

    mk = lambda recs, idc, nmc: gpd.GeoDataFrame(
        {idc: [r["id"] for r in recs], nmc: [r["name"] for r in recs]},
        geometry=[Point(r["lon"], r["lat"]) for r in recs], crs=4326)
    s = mk(schools, "school_id", "school_name")
    n = mk(aws, "nursery_id", "nursery_name")
    feats, vm, _prem, _epsg, _nurseries_m, _ext = run_from_frames(
        state.cfg, s, n, roads, buildings, osm_schools, model_path=model, log=state.log,
        segment_all=True,      # the GUI should be able to show every school's campus
        landuse_path=landuse)
    return feats, vm


def create_app(state: RunState, roads=None, buildings=None, osm_schools=None, model=None,
               landuse=None):
    from fastapi import Body, FastAPI, HTTPException, Query
    from fastapi.responses import HTMLResponse, PlainTextResponse

    app = FastAPI(title="GeoAI School & Anganwadi Co-location", version="0.1.0")
    ctx = {"roads": roads, "buildings": buildings, "osm_schools": osm_schools,
           "model": model, "landuse": landuse}

    @app.get("/", response_class=HTMLResponse)
    def index():
        return HTMLResponse(SHELL)

    @app.get("/favicon.ico")
    def favicon():
        # a tiny inline mark keeps the browser from logging a 404 on every load
        from fastapi.responses import Response
        svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16">'
               '<rect width="16" height="16" rx="3" fill="#16a34a"/>'
               '<circle cx="8" cy="8" r="3" fill="#fff"/></svg>')
        return Response(svg, media_type="image/svg+xml")

    @app.get("/api/health")
    def health():
        return {"ok": True, "has_results": state.view_model is not None,
                "run": state.job["state"], "time": _now()}

    @app.get("/api/source")
    def get_source():
        return {"source": state.source.describe() if state.source else None,
                "context": {k: v for k, v in ctx.items() if v}}

    @app.post("/api/source")
    def set_source(cfg: dict = Body(...)):
        try:
            state.source = build_source(cfg)
        except (SourceError, KeyError) as exc:
            raise HTTPException(400, f"bad source config: {exc}")
        return {"source": state.source.describe()}

    @app.post("/api/run")
    def start_run(opts: dict = Body(default={})):
        if state.job["state"] == "running":
            raise HTTPException(409, "a run is already in progress")
        if state.source is None:
            raise HTTPException(400, "no data source configured; POST /api/source first")
        state.job.update(state="running", started=_now(), finished=None,
                         error=None, log=[], message="starting")
        use = {**ctx, **{k: v for k, v in opts.items() if k in ctx}}
        if opts.get("mode") == "lite":
            use["roads"] = use["buildings"] = use["osm_schools"] = use["landuse"] = None
        threading.Thread(target=_run_pipeline, args=(state,), kwargs={
            "roads": use["roads"], "buildings": use["buildings"],
            "osm_schools": use["osm_schools"], "model": use["model"],
            "landuse": use["landuse"]}, daemon=True).start()
        return {"started": True, "job": state.job["state"]}

    @app.get("/api/run/status")
    def run_status():
        return state.job

    @app.get("/api/results")
    def results():
        if state.view_model is None:
            raise HTTPException(404, "no results yet - POST /api/run")
        return state.view_model

    def _need_vm():
        if state.view_model is None:
            raise HTTPException(404, "no results yet - POST /api/run")
        return state.view_model

    def _page(rows, limit, offset):
        return {"total": len(rows), "limit": limit, "offset": offset,
                "items": rows[offset: offset + limit]}

    @app.get("/api/schools")
    def schools(q: str = "", has_inside: bool | None = None,
                limit: int = Query(100, le=2000), offset: int = 0):
        vm = _need_vm()
        rows = vm["schools"]
        if q:
            ql = q.lower()
            rows = [s for s in rows if ql in s["name"].lower() or ql in s["id"].lower()]
        if has_inside is not None:
            rows = [s for s in rows if bool(s["inside"]) is has_inside]
        rows = sorted(rows, key=lambda s: (-len(s["inside"]), -len(s["review"]), s["name"]))
        return _page(rows, limit, offset)

    @app.get("/api/anganwadis")
    def anganwadis(q: str = "", status: str = "",
                   limit: int = Query(100, le=2000), offset: int = 0):
        vm = _need_vm()
        rows = vm["anganwadis"]
        if status:
            rows = [a for a in rows if a["status"] == status]
        if q:
            ql = q.lower()
            rows = [a for a in rows if ql in a["name"].lower() or ql in a["id"].lower()]
        return _page(rows, limit, offset)

    @app.get("/api/pairs")
    def pairs(school_id: str = "", nursery_id: str = "", status: str = "",
              limit: int = Query(200, le=5000), offset: int = 0):
        if state.features is None:
            raise HTTPException(404, "no results yet - POST /api/run")
        df = state.features
        if school_id:
            df = df[df.school_id == school_id]
        if nursery_id:
            df = df[df.nursery_id == nursery_id]
        if status:
            df = df[df.status == status]
        # NaN is not JSON; .where on a float column coerces None back to NaN, so the
        # frame has to become object dtype before the holes can be filled with null.
        rows = df.astype(object).where(df.notna(), None).to_dict("records")
        return _page(rows, limit, offset)

    @app.get("/api/campuses")
    def campuses(status: str = "", q: str = "", min_conf: float = 0.0,
                 limit: int = Query(200, le=2000), offset: int = 0):
        """Every school's detected campus and how much it should be believed."""
        vm = _need_vm()
        rows = [{"school_id": s["id"], "name": s["name"], "lat": s["lat"], "lon": s["lon"],
                 "campus_status": s.get("campus"), "campus_confidence": s.get("conf"),
                 "method": s.get("method"), "area_sqm": s.get("area"),
                 "anganwadis_inside": len(s["inside"]), "needs_review": len(s["review"])}
                for s in vm["schools"]]
        if status:
            rows = [r for r in rows if (r["campus_status"] or "NONE") == status]
        if q:
            ql = q.lower()
            rows = [r for r in rows if ql in r["name"].lower() or ql in r["school_id"].lower()]
        if min_conf:
            rows = [r for r in rows if (r["campus_confidence"] or 0) >= min_conf]
        rows.sort(key=lambda r: (r["campus_confidence"] is None, r["campus_confidence"] or 0))
        return _page(rows, limit, offset)

    @app.get("/api/campuses/summary")
    def campus_summary():
        """Detection quality at a glance - the number to watch between runs."""
        vm = _need_vm()
        from collections import Counter
        c = Counter((s.get("campus") or "NONE") for s in vm["schools"])
        m = Counter((s.get("method") or "none") for s in vm["schools"])
        confs = [s["conf"] for s in vm["schools"] if s.get("conf") is not None]
        confs.sort()
        pct = lambda p: confs[int(p * (len(confs) - 1))] if confs else None
        return {"schools": len(vm["schools"]), "by_status": dict(c), "by_method": dict(m),
                "confidence": {"median": pct(0.5), "p10": pct(0.1), "p90": pct(0.9)},
                "not_detected": c.get("NOT_DETECTED", 0) + c.get("NONE", 0)}

    @app.get("/api/campuses/{school_id}")
    def campus_detail(school_id: str):
        vm = _need_vm()
        hit = [s for s in vm["schools"] if s["id"] == school_id]
        if not hit:
            raise HTTPException(404, f"no school {school_id}")
        s = hit[0]
        geom = [f for f in vm["premises"]["features"]
                if str(f["properties"].get("school_id")) == school_id]
        return {"school": s, "premises": geom[0] if geom else None,
                "anganwadis": [a for a in vm["anganwadis"] if a["school_id"] == school_id]}

    @app.get("/api/labels")
    def get_labels():
        return {"count": len(state.labels), "items": list(state.labels.values())}

    @app.post("/api/labels")
    def post_label(item: dict = Body(...)):
        try:
            sid, nid = str(item["school_id"]), str(item["nursery_id"])
            lab = item["label"]
        except KeyError as exc:
            raise HTTPException(400, f"missing field {exc}")
        key = f"{sid}|{nid}"
        if lab is None:                                   # clear
            state.labels.pop(key, None)
        else:
            if int(lab) not in (0, 1):
                raise HTTPException(400, "label must be 0, 1 or null")
            state.labels[key] = {"school_id": sid, "nursery_id": nid, "label": int(lab)}
        state.save_labels()
        return {"count": len(state.labels)}

    @app.get("/api/labels.csv", response_class=PlainTextResponse)
    def labels_csv():
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["school_id", "nursery_id", "label"])
        for r in state.labels.values():
            w.writerow([r["school_id"], r["nursery_id"], r["label"]])
        return PlainTextResponse(buf.getvalue(), media_type="text/csv", headers={
            "Content-Disposition": 'attachment; filename="labels.csv"'})

    return app


def serve(source_cfg: dict, cfg: Config, host="127.0.0.1", port=8000, roads=None,
          buildings=None, osm_schools=None, model=None, labels="labels.csv",
          autorun=True, landuse=None):
    import uvicorn
    state = RunState(build_source(source_cfg) if source_cfg else None, cfg,
                     Path(labels) if labels else None)
    app = create_app(state, roads, buildings, osm_schools, model, landuse=landuse)
    if autorun and state.source is not None:
        threading.Thread(target=_run_pipeline, args=(state,), kwargs={
            "roads": roads, "buildings": buildings, "osm_schools": osm_schools,
            "model": model, "landuse": landuse}, daemon=True).start()
        state.job.update(state="running", started=_now(), message="initial run")
    print(f"\n  GUI    http://{host}:{port}/\n  API    http://{host}:{port}/docs\n")
    uvicorn.run(app, host=host, port=port, log_level="warning")


# The page: the map UI from report.py plus a control strip that drives the API.
def _build_shell() -> str:
    from .report import TEMPLATE
    boot = """
const RUN = document.getElementById('runBtn'), MODE = document.getElementById('mode');
const MSG = document.getElementById('msg'), DOT = document.getElementById('dot');
function setBusy(b, text){
  RUN.disabled = b; DOT.className = 'dot-' + (b ? 'busy' : 'idle');
  if (text != null) MSG.textContent = text;
}
async function loadResults(){
  const r = await fetch('/api/results');
  if (!r.ok) { setBusy(false, 'No results yet - press Run'); return false; }
  startApp(await r.json());
  return true;
}
async function poll(){
  const j = await (await fetch('/api/run/status')).json();
  MSG.textContent = j.message || j.state;
  if (j.state === 'running') { setTimeout(poll, 700); return; }
  setBusy(false);
  if (j.state === 'error') { DOT.className = 'dot-err'; MSG.textContent = j.error; return; }
  await loadResults();
}
RUN.onclick = async () => {
  setBusy(true, 'starting...');
  const r = await fetch('/api/run', {method:'POST', headers:{'Content-Type':'application/json'},
                                     body: JSON.stringify({mode: MODE.value})});
  if (!r.ok) { setBusy(false, (await r.json()).detail || 'failed'); DOT.className='dot-err'; return; }
  poll();
};
window.__onLabel = (sid, aid, label) =>
  fetch('/api/labels', {method:'POST', headers:{'Content-Type':'application/json'},
                        body: JSON.stringify({school_id:sid, nursery_id:aid, label})})
    .catch(() => {});
(async () => {
  try {
    const L = await (await fetch('/api/labels')).json();
    window.__seedLabels = Object.fromEntries(
      L.items.map(r => [`${r.school_id}|${r.nursery_id}`, r]));
  } catch (e) {}
  const h = await (await fetch('/api/health')).json();
  const src = await (await fetch('/api/source')).json();
  document.getElementById('src').textContent =
    src.source ? `${src.source.kind}: ${String(src.source.schools).split(/[\\\\/]/).pop()}` : 'none';
  if (h.run === 'running') { setBusy(true, 'running...'); poll(); }
  else if (h.has_results) {
    // loadResults() alone left the strip reading 'loading...' forever on a page
    // opened after a run had already finished; show that run's own outcome line.
    await loadResults();
    let m = 'ready';
    try { m = (await (await fetch('/api/run/status')).json()).message || m; } catch (e) {}
    setBusy(false, m);
  }
  else setBusy(false, 'press Run to score');
})();
"""
    bar = """<div id="bar">
 <button id="runBtn">▶ Run model</button>
 <select id="mode" title="lite = points only; full = with roads and building footprints">
  <option value="full">full (footprints)</option><option value="lite">lite (points only)</option>
 </select>
 <span class="dot-idle" id="dot"></span><span id="msg">loading…</span>
 <span class="src">source: <b id="src">…</b></span>
 <a href="/docs" target="_blank">API</a>
</div>"""
    css = """
#bar{display:flex;align-items:center;gap:10px;padding:8px 14px;background:#18181b;color:#fff;
 font:13px/1.4 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;flex:none}
#bar button{font:inherit;font-weight:600;padding:6px 14px;border:0;border-radius:6px;
 background:#16a34a;color:#fff;cursor:pointer}
#bar button:disabled{background:#3f3f46;cursor:default}
#bar select{font:inherit;padding:5px 8px;border-radius:6px;border:1px solid #3f3f46;
 background:#27272a;color:#fff}
#bar a{color:#a1a1aa;margin-left:auto;text-decoration:none;font-size:12px}
#bar a:hover{color:#fff}
#msg{color:#d4d4d8;font-size:12px;max-width:46vw;overflow:hidden;text-overflow:ellipsis;
 white-space:nowrap}
#bar .src{color:#71717a;font-size:12px}
#bar .src b{color:#d4d4d8;font-weight:500}
.dot-idle,.dot-busy,.dot-err{width:9px;height:9px;border-radius:50%;flex:none;background:#52525b}
.dot-busy{background:#facc15;animation:pulse 1s infinite}
.dot-err{background:#dc2626}
@keyframes pulse{50%{opacity:.3}}
html,body{display:flex;flex-direction:column}
#app{flex:1;min-height:0}
"""
    html = (TEMPLATE
            .replace("__TITLE__", "GeoAI School &amp; Anganwadi Co-location")
            .replace("</style>", css + "</style>")
            .replace('<div id="app">', bar + '\n<div id="app">')
            .replace("__BOOTSTRAP__", boot))
    assert "__DATA__" not in html, "server shell must not inline data"
    return html


SHELL = _build_shell()
