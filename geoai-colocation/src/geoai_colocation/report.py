"""Interactive map UI (single self-contained HTML file, Leaflet from CDN).

Lists every school and anganwadi, groups anganwadis under the school they sit inside,
and highlights the selection on a satellite / street map.
Pure Python (no geo deps) so it can be built and tested anywhere.
"""
from __future__ import annotations
import json
import math
from pathlib import Path

from .config import DETOUR_MAX

STATUS_ORDER = ["CONFIRMED_INSIDE", "NEEDS_QA_REVIEW", "OUTSIDE_SEPARATE", "NO_SCHOOL_NEARBY"]


def _clean(v):
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


def build_view_model(schools, anganwadis, pairs, premises_features, title="School & Anganwadi Co-location",
                     extent_features=None, city=None):
    """schools/anganwadis: [{id, name, lat, lon}]; pairs: [{school_id, nursery_id, prob, status,
    dist_m}]; premises_features: GeoJSON features (EPSG:4326) with properties.school_id."""
    best = {}  # anganwadi id -> best pair
    for p in pairs:
        cur = best.get(str(p["nursery_id"]))
        if cur is None or p["prob"] > cur["prob"]:
            best[str(p["nursery_id"])] = p

    sch = {str(s["id"]): {"id": str(s["id"]), "name": s.get("name") or "", "lat": s["lat"], "lon": s["lon"],
                          "inside": [], "review": [],
                          # campus quality, so the map can show what was actually detected
                          "campus": None, "conf": None, "method": None, "area": None}
           for s in schools}
    # premises properties carry the campus verdict; attach it to the school record
    for f in premises_features:
        pr = f.get("properties", {})
        sid = str(pr.get("school_id"))
        if sid in sch:
            sch[sid].update(campus=pr.get("campus_status"), conf=pr.get("campus_confidence"),
                            method=pr.get("method"), area=pr.get("area_sqm"))
    aws = []
    for a in anganwadis:
        aid = str(a["id"])
        p = best.get(aid)
        rec = {"id": aid, "name": a.get("name") or "", "lat": a["lat"], "lon": a["lon"],
               "status": "NO_SCHOOL_NEARBY", "school_id": None, "prob": None, "dist_m": None,
               "sep_m": None, "roads": None, "blds": None,
               "walk": None, "ratio": None}
        if p is not None:
            sid = str(p["school_id"])
            rec.update(status=p["status"], school_id=sid, prob=round(float(p["prob"]), 3),
                       dist_m=_clean(round(float(p["dist_m"]), 1)) if p.get("dist_m") is not None else None,
                       sep_m=_clean(round(float(p["sep_m"]), 1)) if p.get("sep_m") is not None else None,
                       # the two features that, with sep_m, ARE the decision - so the map can
                       # show the evidence instead of a polygon that does not drive the verdict
                       roads=_clean(p.get("major_crossings")), blds=_clean(p.get("buildings_on_path")),
                       # the detour test: was there a road-free way round those buildings,
                       # and how far round. This is what lets a building be forgiven.
                       walk=_clean(p.get("walk_ok")), ratio=_clean(p.get("detour_ratio")))
            if sid in sch:
                if p["status"] == "CONFIRMED_INSIDE":
                    sch[sid]["inside"].append(aid)
                elif p["status"] == "NEEDS_QA_REVIEW":
                    sch[sid]["review"].append(aid)
        aws.append(rec)

    counts = {k: 0 for k in STATUS_ORDER}
    for a in aws:
        counts[a["status"]] += 1
    return {
        "title": title,
        "schools": list(sch.values()),
        "anganwadis": aws,
        "city": city or "",
        "premises": {"type": "FeatureCollection", "features": premises_features},
        "extent": {"type": "FeatureCollection", "features": list(extent_features or [])},
        "counts": {"schools": len(sch), "anganwadis": len(aws),
                   "schools_with_inside": sum(1 for s in sch.values() if s["inside"]),
                   "campus_confirmed": sum(1 for s in sch.values() if s["campus"] == "CONFIRMED"),
                   "campus_weak": sum(1 for s in sch.values() if s["campus"] == "WEAK"),
                   "campus_not_detected": sum(1 for s in sch.values()
                                              if s["campus"] == "NOT_DETECTED"),
                   "campus_none": sum(1 for s in sch.values() if s["campus"] is None),
                   **counts},
    }


def write_map(path, view_model) -> Path:
    data = json.dumps(view_model, ensure_ascii=False, default=_clean, allow_nan=False)
    data = data.replace("</", "<\\/")
    html = (TEMPLATE.replace("__DETOUR_MAX__", repr(float(DETOUR_MAX)))
            .replace("__TITLE__", view_model["title"])
            .replace("__BOOTSTRAP__", "startApp(__DATA__);")
            .replace("__DATA__", data))
    path = Path(path)
    path.write_text(html, encoding="utf-8")
    return path


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
/* --rv is #f2a600, not #d97706: against --in it scores CVD dE 8.7 (protan) where #d97706
   scored 6.2, i.e. a red-green colourblind reviewer could not reliably separate "inside"
   from "needs review" - the two states the whole product turns on. Verified with the
   dataviz palette validator. --rv-ink is the TEXT amber; the mark colour is too light to
   read as type (2.05:1 on white), so colour identifies marks and ink carries words. */
:root{--in:#16a34a;--rv:#f2a600;--rv-ink:#92400e;--out:#64748b;--none:#a1a1aa;--sch:#2563eb;
 --hl:#facc15;--bd:#e4e4e7;--mut:#71717a}
*{box-sizing:border-box}html,body{margin:0;height:100%;font:14px/1.4 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:#18181b}
#app{display:flex;height:100%}
#side{width:380px;display:flex;flex-direction:column;border-right:1px solid var(--bd);background:#fff}
#map{flex:1}
header{padding:12px 14px 8px;border-bottom:1px solid var(--bd)}
h1{font-size:15px;margin:0 0 8px}
/* The place name leads, because the next version of this map is a different city and the
   reader must never be in doubt which one they are looking at. */
.city{font-size:19px;font-weight:650;letter-spacing:-.2px;margin:0 0 1px;display:flex;
 align-items:baseline;gap:7px}
.city .sub{font-size:11px;font-weight:400;color:var(--mut);letter-spacing:0}
.kicker{font-size:11px;color:var(--mut);margin:0 0 9px}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:6px}
.stat{border:1px solid var(--bd);border-radius:8px;padding:6px;text-align:center;cursor:pointer}
.stat b{display:block;font-size:17px;font-variant-numeric:tabular-nums}
.stat span{font-size:11px;color:var(--mut)}
/* Breakdown of every anganwadi by state. A proportion bar, not a pie: four parts of one
   known whole, read by length against a shared baseline. 2px surface gaps between
   segments so adjacent fills never touch, which is also the secondary encoding the
   validator requires for the in/review pair. */
.bar{display:flex;gap:2px;height:13px;margin:10px 0 5px;border-radius:7px;overflow:hidden}
.bar i{display:block;height:100%;min-width:3px;cursor:pointer}
.bar i:first-child{border-radius:7px 0 0 7px}.bar i:last-child{border-radius:0 7px 7px 0}
.barkey{display:flex;flex-wrap:wrap;gap:3px 11px;font-size:11px;color:var(--mut)}
.barkey span{display:flex;align-items:center;gap:4px;cursor:pointer}
.barkey em{width:8px;height:8px;border-radius:2px;flex:none}
.barkey b{color:#18181b;font-variant-numeric:tabular-nums;font-weight:600}
.barkey span:hover b{text-decoration:underline}
.tabs{display:flex;border-bottom:1px solid var(--bd)}
.tab{flex:1;padding:9px 4px;border:0;background:none;font:inherit;font-size:13px;cursor:pointer;border-bottom:2px solid transparent;color:var(--mut)}
.tab.on{color:#18181b;border-color:#18181b;font-weight:600}
.tools{display:flex;gap:6px;padding:8px 10px;border-bottom:1px solid var(--bd)}
.tools input,.tools select{font:inherit;font-size:13px;padding:6px 8px;border:1px solid var(--bd);border-radius:6px}
.tools input{flex:1;min-width:0}
#detail{display:none;padding:10px 14px;background:#fefce8;border-bottom:1px solid var(--bd)}
#detail h2{font-size:14px;margin:0 0 4px}#detail .x{float:right;border:0;background:none;font-size:18px;cursor:pointer;line-height:1}
#detail .sub{font-size:12px;color:var(--mut);margin-bottom:6px}
#list{flex:1;overflow:auto}
.item{padding:9px 14px;border-bottom:1px solid #f4f4f5;cursor:pointer;display:flex;gap:8px;align-items:flex-start}
.item:hover{background:#fafafa}.item.sel{background:#fef9c3}
.dot{width:10px;height:10px;border-radius:50%;margin-top:4px;flex:none;border:1px solid #fff;box-shadow:0 0 0 1px #0002}
.sq{border-radius:2px;background:var(--sch)}
.nm{font-weight:500}.meta{font-size:12px;color:var(--mut)}
.chip{display:inline-block;font-size:11px;padding:1px 6px;border-radius:9px;color:#fff;margin-right:4px}
.mini{padding:4px 0;cursor:pointer;font-size:13px;display:flex;align-items:center;justify-content:space-between;gap:6px}.mini:hover .mnm{text-decoration:underline}
.qa{display:flex;gap:5px;margin-top:6px;align-items:center;flex-wrap:wrap}
.qbtn{font:inherit;font-size:11px;padding:2px 8px;border:1px solid var(--bd);border-radius:6px;background:#fff;cursor:pointer;line-height:1.4}
.qbtn:hover{background:#f4f4f5}
.qbtn.yes.on{background:#16a34a;color:#fff;border-color:#16a34a;font-weight:600}
.qbtn.no.on{background:#dc2626;color:#fff;border-color:#dc2626;font-weight:600}
.ltag{display:inline-block;font-size:11px;padding:1px 6px;border-radius:9px;margin-left:4px;font-weight:600}
.ltag.y{background:#dcfce7;color:#166534}.ltag.n{background:#fee2e2;color:#991b1b}
.empty{padding:20px;color:var(--mut);text-align:center}
.names{display:flex;align-items:center;gap:8px;padding:6px 10px;border-bottom:1px solid var(--bd);font-size:12px;color:var(--mut)}
.names label{display:flex;align-items:center;gap:5px;cursor:pointer}
.leaflet-tooltip.tip{font:12px/1.45 system-ui,sans-serif;max-width:270px;white-space:normal;padding:6px 8px}
.leaflet-tooltip.lbl{background:#000000b3;color:#fff;border:0;box-shadow:none;font:11px/1.2 system-ui,sans-serif;padding:1px 5px;white-space:nowrap}
.leaflet-tooltip.lbl:before{display:none}
.leaflet-tooltip.lbl.s{background:#1e3a8ae6;font-weight:600}
.pop{font:13px/1.45 system-ui,sans-serif;min-width:210px;max-width:290px}
.pop h3{margin:0 0 2px;font-size:14px}
.pop .pid{font-size:11px;color:var(--mut);margin-bottom:5px}
.pop ol{margin:4px 0 0;padding-left:19px}
.pop li{margin-bottom:3px}
.pop .nmi{font-weight:500}
.foot{padding:8px 10px;border-top:1px solid var(--bd);display:flex;justify-content:space-between;align-items:center;font-size:12px;color:var(--mut);gap:6px}
.foot-btns{display:flex;gap:6px}
.foot button{font:inherit;font-size:12px;padding:5px 10px;border:1px solid var(--bd);border-radius:6px;background:#fff;cursor:pointer}
.legend{background:#fff;padding:8px 10px;border-radius:8px;box-shadow:0 1px 4px #0003;font-size:12px;line-height:1.7}
.legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px;vertical-align:-1px}
@media (max-width:760px){#app{flex-direction:column-reverse}#side{width:100%;height:52%;border-right:0;border-top:1px solid var(--bd)}#map{height:48%;flex:none}
 header{padding:8px 10px 6px}h1{display:none}.stat b{font-size:15px}}
</style></head><body>
<div id="app">
 <aside id="side">
  <header>
   <h1 class="city" id="city"></h1>
   <p class="kicker" id="title">__TITLE__</p>
   <div class="stats" id="stats"></div>
   <div class="bar" id="bar"></div>
   <div class="barkey" id="barkey"></div>
  </header>
  <div class="tabs">
   <button class="tab on" data-t="inside">Inside schools</button>
   <button class="tab" data-t="schools">Schools</button>
   <button class="tab" data-t="aw">Anganwadis</button>
  </div>
  <div class="tools"><input id="q" placeholder="Search name or ID…" type="search">
   <select id="f"></select></div>
  <div class="names"><label><input type="checkbox" id="showNames"> Show names on map</label>
   <span id="lblNote"></span></div>
  <div id="detail"></div>
  <div id="list"></div>
  <div class="foot"><span id="shown"></span><div class="foot-btns"><button id="labelsCsv" title="Export Confirm/Reject decisions for geoai-coloc train">Labels CSV (0)</button><button id="csv">Download CSV</button></div></div>
 </aside>
 <div id="map"></div>
</div>
<script>
function startApp(D){
if (window.__appMap) { try { window.__appMap.remove(); } catch(e){} window.__appMap=null; }
const ST = {
 CONFIRMED_INSIDE:{label:"Inside school",color:"#16a34a"},
 NEEDS_QA_REVIEW:{label:"Needs review",color:"var(--rv)"},
 OUTSIDE_SEPARATE:{label:"Outside / separate",color:"#64748b"},
 NO_SCHOOL_NEARBY:{label:"No school within 200 m",color:"#a1a1aa"}};
const S = Object.fromEntries(D.schools.map(s=>[s.id,s]));
const A = Object.fromEntries(D.anganwadis.map(a=>[a.id,a]));
const esc = s => String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const pct = p => p==null ? "" : Math.round(p*100)+"%";
const chip = st => `<span class="chip" style="background:${ST[st].color}">${ST[st].label}</span>`;

// ---------------- review labels (localStorage -> labels.csv)
let LABELS = {};
try { LABELS = JSON.parse(localStorage.getItem("coloc_labels") || "{}") || {}; } catch (e) {}
// when served by the API, labels live on the server so they outlast a browser profile
if (window.__seedLabels) LABELS = window.__seedLabels;
const pairKey = (sid, aid) => `${sid}|${aid}`;
const getLabel = (sid, aid) => LABELS[pairKey(sid, aid)]?.label;
const labelTag = (sid, aid) => {
  const l = getLabel(sid, aid);
  return l===1 ? `<span class="ltag y">✓ Confirmed</span>` : l===0 ? `<span class="ltag n">✕ Rejected</span>` : "";
};
const qaButtons = (sid, aid, compact=false) => {
  if (!sid) return "";
  const l = getLabel(sid, aid);
  return `<button class="qbtn yes${l===1?" on":""}" data-qa="1" data-sid="${esc(sid)}" data-aid="${esc(aid)}" title="Confirm inside school">${compact?"✓":"✓ Confirm"}</button>`+
         `<button class="qbtn no${l===0?" on":""}" data-qa="0" data-sid="${esc(sid)}" data-aid="${esc(aid)}" title="Reject / outside school">${compact?"✕":"✕ Reject"}</button>`;
};
function updateLabelCount(){
  const n = Object.keys(LABELS).length;
  const b = document.getElementById("labelsCsv");
  if (b) b.textContent = `Labels CSV (${n})`;
}
function setLabel(sid, aid, val){
  const k = pairKey(sid, aid);
  let now = val;
  if (LABELS[k]?.label === val) { delete LABELS[k]; now = null; }   // click again to clear
  else LABELS[k] = {school_id: String(sid), nursery_id: String(aid), label: val};
  try { localStorage.setItem("coloc_labels", JSON.stringify(LABELS)); } catch (e) {}
  if (window.__onLabel) window.__onLabel(String(sid), String(aid), now);
  updateLabelCount();
  const L_ = document.getElementById("list"), scroll = L_.scrollTop;
  render();
  L_.scrollTop = scroll;
  if (sel) { sel.k==="s" ? selectSchool(sel.id, true) : selectAw(sel.id, true); }
}
function wireQa(root){
  root.querySelectorAll("[data-qa]").forEach(btn=>btn.onclick=e=>{
    e.stopPropagation();
    setLabel(btn.dataset.sid, btn.dataset.aid, Number(btn.dataset.qa));
  });
}

// ---------------- map
const map = L.map("map",{preferCanvas:true,zoomControl:true});
window.__appMap = map;
// ---- basemaps. Free, no key: Esri Clarity (older but sharper archive), Esri World Imagery (newest), OSM.
// Optional keyed layers (free tiers): open map.html?maptiler=KEY or map.html?mapbox=TOKEN
//
// maxNativeZoom is the deepest zoom that actually has tiles over Ahilyanagar; past it Leaflet
// upscales instead of requesting a tile that does not exist. Measured against both Esri endpoints
// at 12 schools spanning the full data extent (lon 74.56-74.94):
//   Clarity  z16,z17 real; z18+ -> HTTP 404.
//   latest   z16-z18 real; z19+ -> HTTP 200 carrying the 2521-byte "Map data not yet available"
//            placeholder (byte-identical everywhere), which Leaflet cannot detect as an error.
//   OSM      to z19; z20 -> HTTP 400.
// So these caps are what keeps grey "Map data not available" tiles off the map - do not raise them
// without re-probing .../World_Imagery/MapServer/tilemap/{z}/{y}/{x}/1/1 for this area.
const esriUrl = h => `https://${h}/arcgis/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}`;
const BASE = {
 "Satellite – Esri latest": L.tileLayer(esriUrl("server.arcgisonline.com"),{maxZoom:20,maxNativeZoom:18,attribution:"Imagery © Esri, Maxar, Earthstar Geographics"}),
 "Satellite – Esri Clarity": L.tileLayer(esriUrl("clarity.maptiles.arcgis.com"),{maxZoom:20,maxNativeZoom:17,attribution:"Imagery © Esri, Maxar, Earthstar Geographics"}),
 "Street map – OSM": L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",{maxZoom:20,maxNativeZoom:19,attribution:"© OpenStreetMap contributors"})};
const QS = new URLSearchParams(location.search);
if (QS.get("maptiler")) BASE["Satellite – MapTiler"] = L.tileLayer(`https://api.maptiler.com/maps/satellite/256/{z}/{x}/{y}.jpg?key=${encodeURIComponent(QS.get("maptiler"))}`,{maxZoom:20,attribution:"© MapTiler © OpenStreetMap contributors"});
if (QS.get("mapbox")) BASE["Satellite – Mapbox"] = L.tileLayer(`https://api.mapbox.com/styles/v1/mapbox/satellite-v9/tiles/256/{z}/{x}/{y}?access_token=${encodeURIComponent(QS.get("mapbox"))}`,{maxZoom:20,attribution:"© Mapbox © Maxar"});
let baseName = "Satellite – Esri latest";   // newest imagery and the deepest real zoom (18) here
try { const b = localStorage.getItem("coloc_base"); if (b && BASE[b]) baseName = b; } catch (e) {}
if (QS.get("maptiler")) baseName = "Satellite – MapTiler"; else if (QS.get("mapbox")) baseName = "Satellite – Mapbox";
BASE[baseName].addTo(map);
map.on("baselayerchange", e => { try { localStorage.setItem("coloc_base", e.name); } catch (err) {} });
const premLayer = {}, schMarker = {}, awMarker = {};
// Campus polygons are coloured by how much the detection should be believed, not by
// whether an anganwadi sits in them: a confident campus and a guess must not look alike.
const CAMP = {CONFIRMED:{c:"#16a34a",label:"Campus detected"},
              WEAK:{c:"var(--rv-ink)",label:"Campus uncertain"},
              NOT_DETECTED:{c:"#dc2626",label:"Campus NOT found"}};
const campOf = s => (s && s.campus) || null;

// ---------------- names on the map
// The sidebar already held every name, but nothing on the *map* said what you were
// looking at: hovering a campus outline or clicking it told you nothing. These build
// the hover text and the click popup, so the map answers "what is this, and which
// anganwadis are in it" without moving your eyes off it.
const MUT = "#71717a";
// kept in step with config.DETOUR_MAX - how far round a building may be walked before it
// counts as a boundary (scoring._can_walk_round)
const DETOUR_MAX = __DETOUR_MAX__;
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const IN = css("--in") || "#16a34a", RV_INK = css("--rv-ink") || "#92400e";
const awLine = aid => {
  const a = A[aid]; if (!a) return esc(aid);
  return `${esc(a.name||aid)}${a.sep_m!=null?` <span style="color:${MUT}">· ${a.sep_m} m</span>`:""}`;
};
function campusTip(s){
  const cm = CAMP[s.campus], n = s.inside.length, r = s.review.length;
  return `<b>${esc(s.name||s.id)}</b><br><span style="color:${MUT}">school ${esc(s.id)}</span>`+
    (cm?`<br><span style="color:${cm.c}">${cm.label}</span>${s.area?` <span style="color:${MUT}">· ${s.area.toLocaleString()} m²</span>`:""}`:"")+
    (n?`<br><b style="color:#16a34a">${n} anganwadi${n>1?"s":""} inside</b><br>`+s.inside.map(a=>"• "+awLine(a)).join("<br>")
      :`<br><span style="color:${MUT}">no anganwadi confirmed inside</span>`)+
    (r?`<br><b style="color:var(--rv-ink)">${r} to review</b><br>`+s.review.map(a=>"• "+awLine(a)).join("<br>"):"");
}
const schoolTip = s => campusTip(s) + `<br><span style="color:${MUT}">click for details</span>`;
// The evidence behind one verdict, in the order the scorer weighs it. Everything here is a
// measured input, not a model output - a reviewer can check each line against the imagery.
function linkTip(a, s){
  const ev = [];
  if(a.sep_m!=null) ev.push(`<b>${a.sep_m} m</b> apart`);
  ev.push(a.roads ? `<b style="color:#dc2626">${a.roads} major road${a.roads>1?"s":""} crossing</b>`
                  : `no road between`);
  if(a.blds){
    // A building on the line is only a boundary if you cannot walk round it. Say which.
    if(a.walk===true && a.ratio!=null && a.ratio<=DETOUR_MAX)
      ev.push(`${a.blds} building${a.blds>1?"s":""} beside the line, <b style="color:${IN}">`+
              `walked round in ${Math.round(a.ratio*100-100)}% extra</b>`);
    else if(a.walk===true)
      ev.push(`<b style="color:${RV_INK}">${a.blds} building${a.blds>1?"s":""} between</b>`+
              ` — ${a.ratio!=null?`${Math.round(a.ratio*100-100)}% longer`:"a long way"} to walk round`);
    else
      // if a road is on the line it is the road that blocked the walk, and the line above
      // already says so - do not blame the buildings for it twice
      ev.push(a.roads ? `${a.blds} building${a.blds>1?"s":""} between`
        : `<b style="color:#dc2626">${a.blds} building${a.blds>1?"s":""} between, no way round</b>`);
  } else ev.push(`no building between`);
  return `<b style="color:${ST[a.status].color}">${ST[a.status].label}</b>`+
    `<br>${esc(s.name||s.id)}<br>${esc(a.name||a.id)}`+
    `<br><span style="color:${MUT}">${ev.join(" · ")}</span>`+
    (a.prob!=null?`<br><span style="color:${MUT}">score ${a.prob}</span>`:"");
}
function awTip(a){
  const s = S[a.school_id];
  return `<b>${esc(a.name||a.id)}</b><br><span style="color:${MUT}">anganwadi ${esc(a.id)}</span>`+
    `<br><span style="color:${ST[a.status].color}">${ST[a.status].label}</span>`+
    (a.prob!=null?` <span style="color:${MUT}">· score ${pct(a.prob)}</span>`:"")+
    (s?`<br>school: <b>${esc(s.name||s.id)}</b>${a.sep_m!=null?` <span style="color:${MUT}">· ${a.sep_m} m apart</span>`:""}`:"");
}
function schoolPopupHtml(s){
  const cm = CAMP[s.campus];
  const li = ids => `<ol>`+ids.map(a=>`<li><span class="nmi">${esc(A[a].name||a)}</span>`+
      `<br><span style="font-size:11px;color:${MUT}">${esc(a)}`+
      `${A[a].sep_m!=null?" · "+A[a].sep_m+" m from the school point":""}`+
      `${A[a].prob!=null?" · score "+pct(A[a].prob):""}</span></li>`).join("")+`</ol>`;
  return `<div class="pop"><h3>${esc(s.name||"(no name)")}</h3><div class="pid">School · ${esc(s.id)}</div>`+
    (cm?`<div><span class="chip" style="background:${cm.c}">${cm.label}</span> `+
        `<span style="font-size:11px;color:${MUT}">${s.conf!=null?Math.round(s.conf*100)+"% confidence":""}`+
        `${s.area?" · "+s.area.toLocaleString()+" m²":""}</span>`+
        // without this, a 99%-scoring pair sitting under "Needs review" looks like a bug
        (s.campus==="NOT_DETECTED"?`<div style="font-size:11px;color:#dc2626;margin-top:3px">`+
          `No school-scale building found here, so confirmations for this school are held at `+
          `review however high they score.</div>`:"")+`</div>`
       :`<div style="font-size:12px;color:${MUT}">No campus computed (no anganwadi within 200 m).</div>`)+
    (s.inside.length?`<div style="margin-top:6px"><b style="color:#16a34a">Anganwadis inside (${s.inside.length})</b></div>${li(s.inside)}`
       :`<div style="margin-top:6px;color:${MUT}">No anganwadi confirmed inside.</div>`)+
    (s.review.length?`<div style="margin-top:7px"><b style="color:var(--rv-ink)">Needs review (${s.review.length})</b></div>${li(s.review)}`:"")+
    `</div>`;
}
function awPopupHtml(a){
  const s = S[a.school_id];
  return `<div class="pop"><h3>${esc(a.name||"(no name)")}</h3><div class="pid">Anganwadi · ${esc(a.id)}</div>`+
    `<div><span class="chip" style="background:${ST[a.status].color}">${ST[a.status].label}</span>`+
    (a.prob!=null?`<span style="font-size:11px;color:${MUT}">score ${pct(a.prob)}</span>`:"")+`</div>`+
    (s?`<div style="margin-top:6px">Matched school<br><span class="nmi">${esc(s.name||s.id)}</span>`+
       `<br><span style="font-size:11px;color:${MUT}">${esc(s.id)}`+
       `${a.sep_m!=null?" · "+a.sep_m+" m apart":""}`+
       `${a.dist_m!=null?" · "+a.dist_m+" m from the campus outline":""}</span></div>`
      : "")+`</div>`;
}
// offset up-left so the popup does not sit on top of the campus outline it describes
const POPOPT = {maxWidth:290, autoPan:false, closeOnClick:false, closeButton:true,
                offset:L.point(0, -14), autoPanPadding:L.point(20, 20)};
const openPop = (lat, lon, html) =>
  L.popup(POPOPT).setLatLng([lat, lon]).setContent(html).openOn(map);
// The uncertainty band (HANDOFF §6h): how far the campus could plausibly reach, drawn
// UNDER the campus itself so the solid line stays the claim and this stays the doubt.
// Non-interactive, or it would swallow every click meant for the campus below it.
const gExt = L.geoJSON(D.extent || {type:"FeatureCollection", features:[]},
  {style:()=>({color:"#2563eb",weight:1,dashArray:"2 5",fillOpacity:.04,interactive:false}),
   interactive:false});   // OFF by default: see the note on gPrem below
// The campus polygon is OFF BY DEFAULT and both layers above are opt-in.
//
// It is a building footprint plus a buffer, median 1,934 m2 where a real rural campus is
// 4,000-15,000 m2, and it does NOT drive the verdict: `is_strictly_inside` ranks pairs at
// AUC 0.717 while the plain separation ranks them at 0.981. Drawing it by default invites a
// reviewer to judge containment by eye against the weakest signal in the project, which is
// worse than showing nothing. Six methods failed to improve it (HANDOFF §5, §6h, §6j-l);
// the cause is physical - a schoolyard is visually identical to any other bare ground at
// 0.56 m/px, and SAM 3 scores 0% on the "school" class from above.
const gPrem = L.geoJSON(D.premises,{style:f=>{const st=f.properties.campus_status;
  const c=(CAMP[st]||{}).c||"#2563eb";
  return {color:c,weight:st==="NOT_DETECTED"?2.5:1.5,
          dashArray:st==="CONFIRMED"?null:"5 4",fillOpacity:st==="NOT_DETECTED"?.05:.12}},
  onEachFeature:(f,l)=>{const sid=String(f.properties.school_id);premLayer[sid]=l;
    if(S[sid]) l.bindTooltip(()=>campusTip(S[sid]),{sticky:true,className:"tip"});
    l.on("click",()=>selectSchool(sid))}});
const gLinks = L.layerGroup().addTo(map), gSch = L.layerGroup().addTo(map), gAw = L.layerGroup().addTo(map), gHl = L.layerGroup().addTo(map), gLbl = L.layerGroup().addTo(map);
// THE LINK IS THE DECISION, so it is the primary object on this map. Its length is
// `separation_m` and what crosses it is `major_crossings` / `buildings_on_path`; those three
// numbers are the entire input to both the rule and the model. Hovering a link shows the
// evidence that produced the verdict, which is what a reviewer actually needs to check.
D.anganwadis.forEach(a=>{
  if((a.status==="CONFIRMED_INSIDE"||a.status==="NEEDS_QA_REVIEW") && S[a.school_id]){
    const s=S[a.school_id], conf=a.status==="CONFIRMED_INSIDE";
    L.polyline([[a.lat,a.lon],[s.lat,s.lon]],
      {color:ST[a.status].color,weight:conf?4:3,opacity:.95,
       dashArray:conf?null:"6 5"})
     .bindTooltip(()=>linkTip(a,s),{sticky:true,className:"tip"})
     .on("click",()=>selectAw(a.id)).addTo(gLinks);
    // a white casing under the coloured line so it stays readable over dark imagery
    L.polyline([[a.lat,a.lon],[s.lat,s.lon]],
      {color:"#fff",weight:conf?6.5:5.5,opacity:.55,interactive:false}).addTo(gLinks).bringToBack();}
  awMarker[a.id]=L.circleMarker([a.lat,a.lon],{radius:6,color:"#fff",weight:1.5,fillColor:ST[a.status].color,fillOpacity:1})
   .bindTooltip(()=>awTip(a),{className:"tip",direction:"top"}).on("click",()=>selectAw(a.id)).addTo(gAw);});
D.schools.forEach(s=>{
  schMarker[s.id]=L.circleMarker([s.lat,s.lon],{radius:7,color:"#1e3a8a",weight:2,fillColor:"#3b82f6",fillOpacity:1})
   .bindTooltip(()=>schoolTip(s),{className:"tip",direction:"top"}).on("click",()=>selectSchool(s.id)).addTo(gSch);});
L.control.layers(BASE,
  {"Co-location links (the verdict)":gLinks,"Schools":gSch,"Anganwadis":gAw,"Names":gLbl,
   "Building footprint — not used for the verdict":gPrem,
   "Footprint uncertainty band":gExt}).addTo(map);
const legend = L.control({position:"bottomright"});
legend.onAdd = () => {const d=L.DomUtil.create("div","legend");
  d.innerHTML=`<i style="background:#3b82f6;border-radius:2px"></i>School<br>`+
   Object.values(ST).map(v=>`<i style="background:${v.color}"></i>${v.label}`).join("<br>")+
   `<br><b style="font-size:11px">Link = the decision</b>`+
   `<div style="font-size:10.5px;color:#71717a;max-width:170px;line-height:1.35;margin-top:3px">`+
   `A solid line is confirmed, dashed means review. Its <b>length</b>, and whether a <b>road</b> `+
   `or <b>buildings</b> cross it, are the whole input to the verdict — hover a line to read them.`+
   `<br><br>Hover anything for its name. Click a school for the anganwadis in it.`+
   `<br><br>The building outline layer is <b>off by default</b>: it is a footprint plus a buffer, `+
   `not a surveyed campus, and it does not decide anything.</div>`;
  return d;};
legend.addTo(map);
const all=[...D.schools,...D.anganwadis].map(p=>[p.lat,p.lon]);
all.length ? map.fitBounds(all,{padding:[20,20]}) : map.setView([22,79],5);

// ---------------- selection
let sel=null;
function clearHl(){gHl.clearLayers();Object.values(premLayer).forEach(l=>gPrem.resetStyle(l));}
function ring(lat,lon,r=16){L.circleMarker([lat,lon],{radius:r,color:"#facc15",weight:3,fill:false}).addTo(gHl);}
function selectSchool(id,keepView){
  const s=S[id]; if(!s) return; sel={k:"s",id}; clearHl();
  const pl=premLayer[id];
  if(pl){pl.setStyle({color:"#facc15",weight:4,fillOpacity:.25});pl.bringToFront();if(!keepView)map.fitBounds(pl.getBounds(),{maxZoom:19,padding:[70,70]});}
  else if(!keepView) map.setView([s.lat,s.lon],19);
  ring(s.lat,s.lon); [...s.inside,...s.review].forEach(a=>ring(A[a].lat,A[a].lon,11));
  const li = ids => ids.map(a=>`<div class="mini" data-aw="${esc(a)}"><span class="mnm">${chip(A[a].status)}${esc(A[a].name||a)} <span class="meta">${pct(A[a].prob)}</span></span><span style="display:flex;gap:4px;flex:none">${qaButtons(s.id,a,true)}</span></div>`).join("");
  const cm=CAMP[s.campus];
  const campLine = cm
    ? `<div style="margin-bottom:6px"><span class="chip" style="background:${cm.c}">${cm.label}</span>`+
      `<span class="meta">${s.conf!=null?"confidence "+Math.round(s.conf*100)+"%":""}`+
      `${s.area?" · "+s.area.toLocaleString()+" m²":""}${s.method?" · "+esc(s.method):""}</span>`+
      (s.campus==="NOT_DETECTED"?`<div class="meta" style="color:#dc2626">No school-scale building found here — anganwadi matches for this school are capped at review.</div>`:"")+
      `</div>`
    : `<div class="meta" style="margin-bottom:6px">No campus computed (no anganwadi within 200 m, so this school was not segmented).</div>`;
  showDetail(`<b>School</b> · ${esc(s.id)}`,s.name, campLine+
    (s.inside.length?`<div class="meta">Anganwadis inside (${s.inside.length})</div>${li(s.inside)}`:`<div class="meta">No anganwadi confirmed inside.</div>`)+
    (s.review.length?`<div class="meta" style="margin-top:6px">Needs review (${s.review.length})</div>${li(s.review)}`:""));
  openPop(s.lat, s.lon, schoolPopupHtml(s));   // the answer on the map, not only in the sidebar
  markSel();
}
function selectAw(id,keepView){
  const a=A[id]; if(!a) return; sel={k:"a",id}; clearHl();
  ring(a.lat,a.lon); const s=S[a.school_id];
  if(s && (a.status==="CONFIRMED_INSIDE"||a.status==="NEEDS_QA_REVIEW")){
    const pl=premLayer[s.id]; if(pl){pl.setStyle({color:"#facc15",weight:4,fillOpacity:.25});}
    ring(s.lat,s.lon,11); if(!keepView) map.fitBounds([[a.lat,a.lon],[s.lat,s.lon]],{maxZoom:19,padding:[80,80]});
  } else if(!keepView) map.setView([a.lat,a.lon],19);
  showDetail(`<b>Anganwadi</b> · ${esc(a.id)}`,a.name,
    `${chip(a.status)}${a.prob!=null?`<span class="meta">score ${pct(a.prob)}</span>`:""}`+
    (s?`<div class="mini" data-s="${esc(s.id)}" style="margin-top:6px"><span class="mnm">Nearest school: <b>${esc(s.name||s.id)}</b>${a.dist_m!=null?` <span class="meta">· ${a.dist_m} m from premises</span>`:""}</span></div>`:"" )+
    (a.school_id?`<div class="qa">${qaButtons(a.school_id,a.id,false)}</div>`:""));
  openPop(a.lat, a.lon, awPopupHtml(a));
  markSel();
}
function showDetail(kind,name,body){
  const d=document.getElementById("detail"); d.style.display="block";
  d.innerHTML=`<button class="x" title="Close">×</button><div class="sub">${kind}</div><h2>${esc(name||"(no name)")}</h2>${body}`;
  d.querySelector(".x").onclick=()=>{d.style.display="none";sel=null;clearHl();map.closePopup();markSel();};
  d.querySelectorAll("[data-aw]").forEach(e=>e.onclick=()=>selectAw(e.dataset.aw));
  d.querySelectorAll("[data-s]").forEach(e=>e.onclick=()=>selectSchool(e.dataset.s));
  wireQa(d);
}
function markSel(){document.querySelectorAll(".item").forEach(e=>e.classList.toggle("sel",!!sel&&e.dataset.k===sel.k&&e.dataset.id===sel.id));}

// ---------------- lists
let tab="inside";
const FILTERS={
 inside:[["CONFIRMED_INSIDE","Confirmed only"],["both","Confirmed + review"],["NEEDS_QA_REVIEW","Review only"]],
 schools:[["all","All schools"],["camp_ok","Campus detected"],["camp_weak","Campus uncertain"],
          ["camp_no","Campus NOT found"],["camp_none","No campus computed"],
          ["with","With anganwadi inside"],["review","With review cases"],["without","No anganwadi inside"]],
 aw:[["all","All statuses"],...Object.entries(ST).map(([k,v])=>[k,v.label])]};
function setFilters(){document.getElementById("f").innerHTML=FILTERS[tab].map(([v,l])=>`<option value="${v}">${l}</option>`).join("");}
const match=(q,...xs)=>!q||xs.some(x=>String(x??"").toLowerCase().includes(q));
let rows=[];
function render(){
  const q=document.getElementById("q").value.trim().toLowerCase(), f=document.getElementById("f").value;
  let html="";
  if(tab==="schools"){
    rows=D.schools.filter(s=>match(q,s.name,s.id)&&(f==="all"
      ||(f==="camp_ok"&&s.campus==="CONFIRMED")||(f==="camp_weak"&&s.campus==="WEAK")
      ||(f==="camp_no"&&s.campus==="NOT_DETECTED")||(f==="camp_none"&&!s.campus)
      ||(f==="with"&&s.inside.length)||(f==="review"&&s.review.length)||(f==="without"&&!s.inside.length)))
      .sort((a,b)=>b.inside.length-a.inside.length||b.review.length-a.review.length||a.name.localeCompare(b.name));
    html=rows.map(s=>{const cm=CAMP[s.campus];
      const cchip=cm?`<span class="chip" style="background:${cm.c}">${cm.label}${s.conf!=null?" "+Math.round(s.conf*100)+"%":""}</span>`
                    :`<span class="chip" style="background:#a1a1aa">No campus computed</span>`;
      return `<div class="item" data-k="s" data-id="${esc(s.id)}"><span class="dot sq"></span><div style="flex:1;min-width:0"><div class="nm">${esc(s.name||"(no name)")}</div>
      <div class="meta">${esc(s.id)}${s.area?" · "+s.area.toLocaleString()+" m²":""}${s.method?" · "+esc(s.method):""}</div>
      <div>${cchip}${s.inside.length?`<span class="chip" style="background:#16a34a">${s.inside.length} inside</span>`:""}${s.review.length?`<span class="chip" style="background:var(--rv);color:#3f2d06">${s.review.length} review</span>`:""}</div></div></div>`}).join("");
  } else {
    const ok = tab==="aw" ? (a=>f==="all"||a.status===f)
      : (a=>f==="both"?(a.status==="CONFIRMED_INSIDE"||a.status==="NEEDS_QA_REVIEW"):a.status===f);
    rows=D.anganwadis.filter(a=>ok(a)&&match(q,a.name,a.id,S[a.school_id]&&S[a.school_id].name))
      .sort((a,b)=>STO[a.status]-STO[b.status]||(b.prob??-1)-(a.prob??-1));
    html=rows.map(a=>{const s=S[a.school_id];return `<div class="item" data-k="a" data-id="${esc(a.id)}"><span class="dot" style="background:${ST[a.status].color}"></span><div style="flex:1;min-width:0">
      <div class="nm">${esc(a.name||"(no name)")}${a.school_id?labelTag(a.school_id,a.id):""}</div><div class="meta">${esc(a.id)}${a.prob!=null?" · score "+pct(a.prob):""}</div>
      ${s&&tab==="inside"?`<div class="meta">in <b>${esc(s.name||s.id)}</b></div>`:s?`<div class="meta">nearest school: ${esc(s.name||s.id)}</div>`:""}
      <div class="qa">${tab==="aw"?chip(a.status):""}${a.school_id?qaButtons(a.school_id,a.id,false):""}</div></div></div>`}).join("");
  }
  const L_=document.getElementById("list"); L_.innerHTML=html||`<div class="empty">Nothing matches.</div>`;
  L_.querySelectorAll(".item").forEach(e=>e.onclick=()=>e.dataset.k==="s"?selectSchool(e.dataset.id):selectAw(e.dataset.id));
  wireQa(L_);
  document.getElementById("shown").textContent=`${rows.length} shown`; markSel();
}
const STO=Object.fromEntries(Object.keys(ST).map((k,i)=>[k,i]));
document.querySelectorAll(".tab").forEach(b=>b.onclick=()=>{document.querySelectorAll(".tab").forEach(x=>x.classList.toggle("on",x===b));tab=b.dataset.t;setFilters();render();});
document.getElementById("q").oninput=render; document.getElementById("f").onchange=render;

// stats (clickable shortcuts)
const C=D.counts;
document.getElementById("city").innerHTML =
  `${esc(D.city||"All areas")}<span class="sub">${C.schools.toLocaleString()} schools · `+
  `${C.anganwadis.toLocaleString()} anganwadis</span>`;
// Four headline counts. "Campus found" is gone: it counted polygons, which do not decide
// anything, so it was the most prominent number on screen and the least meaningful.
// "Schools with one inside" replaces it - that is the deliverable, per school.
document.getElementById("stats").innerHTML=[
 ["schools",C.schools,"Schools",""],
 ["aw",C.anganwadis,"Anganwadis",""],
 ["inside",C.CONFIRMED_INSIDE,"Inside a school","color:var(--in)"],
 ["review",C.NEEDS_QA_REVIEW,"Need review","color:var(--rv-ink)"]]
 .map(([k,n,l,st])=>`<div class="stat" data-k="${k}"><b style="${st}">${n.toLocaleString()}</b>`+
   `<span>${l}</span></div>`).join("");

// The proportion bar: all anganwadis, split by state. Every segment is labelled with its
// own count in the key below, so identity never rests on colour alone.
const SEG=[["CONFIRMED_INSIDE","Inside a school","var(--in)"],
           ["NEEDS_QA_REVIEW","Need review","var(--rv)"],
           ["OUTSIDE_SEPARATE","Outside / separate","var(--out)"],
           ["NO_SCHOOL_NEARBY","No school nearby","var(--none)"]];
const totAw=Math.max(C.anganwadis,1);
document.getElementById("bar").innerHTML=SEG.filter(([k])=>C[k]>0)
  .map(([k,l,c])=>`<i data-k="${k}" style="background:${c};flex:${C[k]}" `+
    `title="${l}: ${C[k]} of ${totAw} (${(100*C[k]/totAw).toFixed(1)}%)"></i>`).join("");
document.getElementById("barkey").innerHTML=SEG
  .map(([k,l,c])=>`<span data-k="${k}"><em style="background:${c}"></em>`+
    `<b>${(C[k]||0).toLocaleString()}</b> ${l}</span>`).join("");
// One plain-language sentence, because a government reader wants the answer, not a chart.
document.getElementById("barkey").insertAdjacentHTML("beforeend",
  `<span style="cursor:default;width:100%;margin-top:3px;color:var(--mut)">`+
  `<b>${(C.schools_with_inside||0).toLocaleString()}</b> of `+
  `<b>${C.schools.toLocaleString()}</b> schools have at least one anganwadi on their premises`+
  `</span>`);
// clicking a segment or its key entry filters the list to that state
const jumpTo=k=>{const t=(k==="OUTSIDE_SEPARATE"||k==="NO_SCHOOL_NEARBY")?"aw":"inside";
  document.querySelector(`.tab[data-t="${t}"]`).click();
  const f=document.getElementById("f"); f.value=k; render();};
document.querySelectorAll("#bar i,#barkey span[data-k]").forEach(e=>
  e.onclick=()=>jumpTo(e.dataset.k));
document.querySelectorAll(".stat").forEach(e=>e.onclick=()=>{
  const k=e.dataset.k;
  if(k==="review"){jumpTo("NEEDS_QA_REVIEW");return;}
  if(k==="inside"){jumpTo("CONFIRMED_INSIDE");return;}
  document.querySelector(`.tab[data-t="${k==="aw"?"aw":"schools"}"]`).click();
  document.getElementById("f").value=""; render();});

// CSV of the current list
document.getElementById("csv").onclick=()=>{
  const q=v=>`"${String(v??"").replace(/"/g,'""')}"`;
  const out = tab==="schools"
   ? [["school_id","school_name","lat","lon","anganwadis_inside","inside_ids","needs_review"],...rows.map(s=>[s.id,s.name,s.lat,s.lon,s.inside.length,s.inside.join(";"),s.review.length])]
   : [["anganwadi_id","anganwadi_name","lat","lon","status","score","school_id","school_name","dist_to_premises_m"],
      ...rows.map(a=>[a.id,a.name,a.lat,a.lon,a.status,a.prob,a.school_id,S[a.school_id]?.name,a.dist_m])];
  const blob=new Blob(["﻿"+out.map(r=>r.map(q).join(",")).join("\n")],{type:"text/csv"});
  const u=URL.createObjectURL(blob),x=document.createElement("a");x.href=u;x.download=`colocation_${tab}.csv`;x.click();URL.revokeObjectURL(u);};
// Export Confirm/Reject labels as labels.csv (for `geoai-coloc train`)
document.getElementById("labelsCsv").onclick=()=>{
  const q=v=>`"${String(v??"").replace(/"/g,'""')}"`;
  const recs=Object.values(LABELS);
  const out=[["school_id","nursery_id","label"],...recs.map(r=>[r.school_id,r.nursery_id,r.label])];
  const blob=new Blob([out.map(r=>r.map(q).join(",")).join("\n")+"\n"],{type:"text/csv;charset=utf-8"});
  const u=URL.createObjectURL(blob),x=document.createElement("a");x.href=u;x.download="labels.csv";x.click();URL.revokeObjectURL(u);};
// ---------------- permanent name labels on the map (capped + viewport-only, or 1369
// labels would land at once and nothing would be readable)
const NO_ICON = L.divIcon({className:"", iconSize:[0,0]});
let namesOn = false;
function drawLabels(){
  gLbl.clearLayers();
  const note = document.getElementById("lblNote");
  if(!namesOn){ note.textContent = ""; return; }
  if(map.getZoom() < 15){ note.textContent = "zoom in to see names"; return; }
  const b = map.getBounds(), CAP = 250; let n = 0;
  const add = (lat, lon, text, cls, dir, off) => {
    L.marker([lat, lon], {icon:NO_ICON, interactive:false, keyboard:false})
     .bindTooltip(esc(text), {permanent:true, direction:dir, offset:off, className:cls})
     .addTo(gLbl); n++;
  };
  for(const s of D.schools){ if(n>=CAP) break;
    if(b.contains([s.lat,s.lon])) add(s.lat,s.lon,s.name||s.id,"lbl s","top",[0,-8]); }
  for(const a of D.anganwadis){ if(n>=CAP) break;
    if(b.contains([a.lat,a.lon])) add(a.lat,a.lon,a.name||a.id,"lbl","bottom",[0,8]); }
  note.textContent = n>=CAP ? CAP+"+ labels - zoom in" : n+(n===1?" label":" labels");
}
map.on("moveend", drawLabels);
const nameBox = document.getElementById("showNames");
try { if(localStorage.getItem("coloc_names")==="1"){ nameBox.checked = true; namesOn = true; } } catch(e){}
nameBox.onchange = e => { namesOn = e.target.checked;
  try { localStorage.setItem("coloc_names", namesOn?"1":"0"); } catch(err){}
  drawLabels(); };
drawLabels();

updateLabelCount();
setFilters(); render();
document.getElementById('title').textContent = D.title || document.title;
}
__BOOTSTRAP__
</script></body></html>
"""
