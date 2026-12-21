# GeoAI School & Nursery Co-Location Pipeline

Implements the 4-stage blueprint: **Filter → Segment → Validate → Score**.

| Stage | Module | What it does |
|---|---|---|
| 1 | `stage1.py`, `sql/stage1_candidates.sql` | 200 m pairing in UTM + road/waterway barrier pruning (in-memory STRtree or PostGIS) |
| 2 | `prompts.py`, `vision.py` (SAM 2) | positive (school pt, roof poles) / negative (road samples, far roofs) prompts → Mask 3 |
| 3 | `vision.py` (SkyCLIP), `premises.py`, `postprocess.py` | area guardrail, contrastive audit, fallback to building+15 m, union/road-diff/fill-holes/simplify |
| 4 | `features.py`, `names.py`, `scoring.py`, `export.py` | 7 features → calibrated XGBoost → CONFIRMED / REVIEW / OUTSIDE → GeoPackage |

## Install
    pip install -e .            # core
    pip install -e .[vision]    # torch, open_clip, SAM 2 (GPU box)
    pip install -e .[db,dev]

## Quick start with the Location_Data shapefiles
    pip install -e .[fetch,dev]
    geoai-coloc inspect School_Location.shp          # find the ID / name columns
    geoai-coloc inspect Anganwadi_Location.shp
    geoai-coloc fetch --schools School_Location.shp --nurseries Anganwadi_Location.shp --out data/
    geoai-coloc run --schools School_Location.shp --nurseries Anganwadi_Location.shp \
        --school-id-col <ID> --school-name-col <NAME> --nursery-id-col <ID> --nursery-name-col <NAME> \
        --roads data/roads.gpkg --buildings data/buildings.gpkg --osm-schools data/osm_schools.gpkg \
        --no-vision --out out/
    # open out/map.html in a browser

`--ablate ITEM` (repeatable) turns one accuracy improvement off — `road_barrier`, `osm_polygon`,
`building_cluster`, `names` — so its contribution can be measured against an otherwise identical run.

## How a campus is found

Overture footprints in this district carry **no semantics** (`class`, `subtype`, `names` are
100% null - they are ML-derived Google Open Buildings), so "which building is the school" has
to come from geometry. District roof sizes: median 49 m2, p90 154 m2.

1. **Classify** every footprint as block / ancillary / dwelling (area + elongation).
2. **Anchor** on the nearest school-scale block within 70 m.
3. **Grow** only through blocks and ancillaries, bounded from the anchor and from the
   registry point. Never through dwellings - in a gavthan houses sit 2-6 m apart, so an
   unconstrained flood fill returns the whole settlement.
4. **Subtract** stray dwellings; reconnect the anchor to the registry point.
5. Optionally **refine with SAM 2** inside those constraints (`--imagery`), which adds the
   yard inside the compound that footprints cannot see.

Every campus carries **`campus_status`** (CONFIRMED / WEAK / **NOT_DETECTED**) and
**`campus_confidence`**. A campus we could not locate never yields a confirmed pair - those
are capped at review, because telling the state "we could not find this campus" beats
asserting an anganwadi sits inside what is actually someone's house.

    geoai-coloc run ... --segment-all          # a campus for every school, not just paired
    geoai-coloc audit --out out_all --schools ... --buildings ...   # invariant scorecard

`audit` checks properties a true campus must have **without ground truth** (contains its own
school point, not dwelling-dominated, no two campuses claiming the same ground, area within
school-plot norms). Use it to tell a real improvement from a number that merely moved.

## Server (GUI + JSON API)
    pip install -e .[serve]
    geoai-coloc serve --schools School_Location.shp --anganwadis Anganwadi_Location.shp         --roads data/roads.gpkg --buildings data/buildings.gpkg --port 8000
    # GUI http://127.0.0.1:8000/   ·   OpenAPI docs /docs

The served GUI is the same map UI, but it **fetches** results from the API instead of having
them baked into the file, and a **Run model** button re-reads the data source and re-scores
(full = with footprints, lite = points only).

| Endpoint | |
|---|---|
| `GET /api/results` | the view model the GUI renders |
| `GET /api/schools`, `/api/anganwadis`, `/api/pairs` | paginated, filterable (`q`, `status`, `school_id`, …) |
| `POST /api/run`, `GET /api/run/status` | start a run / poll progress and log |
| `GET/POST /api/source` | inspect or switch the data source at runtime |
| `GET/POST /api/labels`, `GET /api/labels.csv` | QA labels, persisted server-side |
| `GET /api/campuses` | every school's campus + confidence (filter `status`, `q`, `min_conf`) |
| `GET /api/campuses/summary` | status / method mix and confidence percentiles |
| `GET /api/campuses/{school_id}` | one school, its premises GeoJSON and its anganwadis |

**Data sources are pluggable** (`sources.py`): `kind: "file"` reads the shapefiles, `kind: "api"`
fetches both registries over HTTP. Give it the URLs plus a field mapping (dotted paths allowed,
e.g. `loc.coords.lat`), optional auth headers and paging, and the rest of the pipeline is
unchanged — see HANDOFF §6b for a worked example.

## Map UI (out/map.html, and the served GUI)
Single HTML file, opens in any browser (needs internet for map tiles). Satellite / street basemap.
- **Inside schools** tab: every anganwadi found inside a school, with the school name and score.
- **Schools** tab: all schools, sorted by how many anganwadis are inside; click one to highlight its
  premises polygon and the anganwadis inside it.
- **Anganwadis** tab: all anganwadis with status (Inside / Needs review / Outside / No school within 200 m).
- Search by name or ID, filter, and download the current list as CSV.
- **Confirm / Reject** on every pair for QA labelling. Decisions are kept in `localStorage`
  (key `coloc_labels`, so they are per-browser-profile) and **Labels CSV** exports
  `school_id,nursery_id,label` ready for `geoai-coloc train`. Clicking the same button again clears
  the label; the button shows a live count.

Basemaps: Esri latest (default), Esri Clarity, OSM, plus optional `?maptiler=KEY` / `?mapbox=TOKEN`.
Each layer's `maxNativeZoom` is pinned to the deepest zoom that actually has imagery over the data area
(past it Leaflet upscales), which is what prevents Esri's undetectable "Map data not yet available"
placeholder tiles. Re-probe before changing — see HANDOFF §3.

## Vision stage (SAM 2)
    pip install torch --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build
    pip install -e .[vision]
    geoai-coloc run ... --imagery esri --max-schools 25 --out out_vision/

`--imagery` takes a tile provider (`esri`, `esri-clarity`, `osm`), any XYZ url template, or a
local COG/VRT — `tiles.py` turns tiles into georeferenced chips, so no raster hosting is needed.
Runs on CPU at ~6 s/school (no GPU required); `--max-schools N` limits a trial run.

Prompts are **seeded** with the building-cluster campus estimate: positives on its buildings,
its padded bbox as a box prompt, and negatives suppressed. That matters — unseeded, the
blueprint's road negatives land inside a village campus and SAM collapses onto a single roof.
See HANDOFF §6c for the measurements.

Without SkyCLIP weights the auditor falls back to generic CLIP, which still fills the
`skyclip_*` features but is **not trusted to veto a mask** (untuned CLIP rejected 21 of 25
village campuses as "dense residential neighborhood").

**Imagery licensing:** `--imagery esri` is for evaluation only — Esri's terms restrict
derivative datasets. For production use imagery you are licensed for (ISRO/NRSC Bhuvan, a
commercial order, or state orthophotos).

## Later stages
    # with real SkyCLIP weights
    geoai-coloc run ... --imagery esri --skyclip-ckpt skyclip_vitl14.pt --out out/
    # label ~350 pairs -> labels.csv (school_id,nursery_id,label), then train and re-run with --model
    geoai-coloc train --features out/pair_features.csv --labels labels.csv --out model.joblib
    geoai-coloc run ... --model model.joblib

Inputs: point shapefiles/GeoPackage/GeoJSON (reprojected from their .prj) or CSV with `lat,lon`. Pick columns with
`--school-id-col/--school-name-col/--nursery-id-col/--nursery-name-col`. `--roads` (needs a `highway` column) and `--buildings` are optional.
Output: `school_nursery_colocation.gpkg` (`validated_school_premises`, `matched_nurseries`, `qa_review_queue`) + `pair_features.csv`.

## Decisions where the blueprint was ambiguous
- **Mask 3**: SAM 2 sorts multimask output by predicted IoU, so masks are re-sorted by area to get sub-part < object < context.
- **Area guardrail**: >25,000 m² (name lacks "college"/"campus") goes straight to the building+buffer fallback.
- Fallback polygons also get the road-difference step. Features that need imagery are NaN under `--no-vision`.
- IndicBERT name similarity is not wired in; `names.py` uses RapidFuzz token-set ratio after stripping stopwords (IndicBERT is a drop-in later).
- Heuristic scorer is a stand-in until labels exist; thresholds 0.78 / 0.45 are in `Config`.

## Not yet done
TiTiler tile fetching (local COG/VRT only), Prefect flow + GPU batching, FastAPI serving, QGIS QA project.
