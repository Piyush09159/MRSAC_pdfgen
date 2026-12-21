# HANDOFF — GeoAI School & Anganwadi Co-location

Read this first. It is the full context of the project so far; README.md has install/usage.

## 1. Goal
Government data has two point registries and no boundaries:
- **Schools** (UDISE) and **Anganwadis** (AWC, i.e. nurseries).
Decide, for every anganwadi, whether it sits **inside a school's campus**, and show it on a map UI that
lists all schools, all anganwadis, and the anganwadis inside each school (highlighted on the map).

Design source: the blueprint PDF "GeoAI Pipeline for Co-Located School & Nursery Detection"
(4 stages: Filter → Segment → Validate → Score). Summary in §4.

## 2. Data (Location_Data/)
| File | Records | ID col | Name col | CRS |
|---|---|---|---|---|
| School_Location.shp | 545 | `udise_code` | `school_nam` | WGS84 (EPSG:4326) |
| Anganwadi_Location.shp | 824 | `awc_code` | `awc_name` | WGS84 |

Extent lon 74.56–74.94, lat 18.80–19.28 (Ahilyanagar/Ahmednagar, Maharashtra → UTM 43N, EPSG:32643).
Checked clean: no duplicate codes, no empty names, geometry == lat/lon attribute columns.
**Missing:** roads, building footprints, satellite imagery, ground-truth labels.
Names: schools mostly "Z.P.P.SCHOOL <VILLAGE>"; AWCs like "Kalewadi", "Jeur-Gavthan", "137 Kedgaon Eknath Nagar".

## 3. Current state
| Area | State |
|---|---|
| **Ground truth** | **EXISTS, WITH LIMITS.** 53 pairs adjudicated from open imagery - `eval/ground_truth_pooled.csv` (23 yes / 21 no / 9 genuinely undecidable). 24 judged blind. **Not field-verified**, and it is **9% of the 588 candidate pairs, deliberately over-sampled on the hard band** (labelled median separation 28 m vs 97 m district-wide), so precision/recall describe the band where the decision is hard, not a district success rate. There is **no ground-truth count** of how many anganwadis are really co-located. |
| **Scoring (`relational.py` + `scoring.relational_probability`)** | **Default since 2026-11-27.** Boundary-free: separation + major-road crossings + buildings on the path. AUC **0.994** vs **0.924** for the polygon route on the same labels. End-to-end against the ground truth the pipeline scores **100% precision (18/18) at 78.3% recall**: 0 true pairs rejected, 0 false pairs confirmed. See §6g, and §6i for the obsolete veto that was costing 17.4 pp of that recall. |
| Campus polygon | **`campus_core` (anchored building cluster) - unchanged, still the default.** A cost-surface alternative (`campus_grow.py`, `--campus grow`) was built and briefly defaulted on 2026-12-02, then **reverted**: scored blind against the surveyed OSM boundaries it loses on IoU (0.205 vs 0.291) and badly on purity (20.5% vs 44.2% of the polygon is really campus). The metric that justified it was circular. **Read §6h before touching the campus again.** Display/audit only either way - it decides no pair. |
| Campus uncertainty band | **New.** Every campus now ships a second, looser polygon (`campus_extent` layer in the .gpkg, faint dashed on the map). One line pretending to be the compound boundary is what made every earlier metric circular; a band says what is actually known. |
| OSM landuse (`data/landuse.gpkg`) | **Wired in.** 406 farmland/residential/pitch/playground polygons, fetched by `geoai-coloc fetch` and read by `--campus grow` as ground type. Farmland bounds a campus like a road does; a mapped pitch is the yard. |
| **Map UI - the polygon is OFF BY DEFAULT** | **Changed 2026-12-03 at the user's instruction ("the segmentation in the map is of no use" - correct).** The campus layer is now opt-in and renamed *"Building footprint - not used for the verdict"*. The **pair link is the primary object**: solid = confirmed, dashed = review, and hovering it shows the three numbers that ARE the decision (separation, major roads crossed, other buildings between). Rationale: `is_strictly_inside` ranks pairs at AUC 0.717 while bare separation ranks them at 0.981, so drawing the polygon by default invited a reviewer to judge containment against the weakest signal in the project. |
| **Map UI - sidebar + city header** | **New 2026-12-03.** `--city "Ahilyanagar"` prints the place name at the top (the map is built to be one of several districts). Sidebar shows 4 stat tiles (schools / anganwadis / inside / review), a **proportion bar** of all 824 anganwadis across the 4 states, and the plain sentence "81 of 545 schools have at least one anganwadi on their premises". Every segment is click-to-filter. "Campus found" was removed from the tiles - it counted polygons, which decide nothing. |
| **Map UI - colourblind fix** | **`--rv` changed #d97706 -> #f2a600.** Against `--in` the old amber scored CVD dE **6.2 (protan)**; a red-green colourblind reviewer could not reliably separate *inside* from *needs review*, the two states the product turns on. #f2a600 scores **8.7**. Verified with the dataviz palette validator; `--rv-ink` (#92400e) carries amber *text*, since the mark colour is only 2.05:1 on white. |
| **Pair classifier (`models/pair_logreg_rel.joblib`)** | **Trained 2026-12-03, NOT wired in, and deliberately so.** L2 logistic regression on the 3 relational features, 41 labels, repeated 5-fold CV x20: **ROC AUC 0.978, AP 0.980**, out-of-fold 23 TP / 3 FP / 0 FN. The whole model is `z = 3.3845 - 0.06542*sep - 2.66951*major - 0.40907*bldg` (verified to reproduce sklearn to 2.2e-16). **Bare `separation_m` with no training scores 0.981 - higher.** District-wide it would confirm 144 pairs vs the rule's 90, out to 49.7 m separation, where every adjudicated pair beyond 31.9 m is a NO. That is extrapolation, not learning. Keep the rule until there are labels in the 30-60 m band. |
| **`geoai-coloc train` is broken for small label files** | Boosted trees default to `min_samples_leaf=20`, which exceeds the ~32-row training folds at n=41, so every fold returns the class prior and all feature sets score identically (observed: AUC 0.283 for all three). Use logistic regression below a few hundred labels. |
| **Detour test (`walkaround.py`)** — "can you just walk round it?" | **NEW 2026-12-04, wired in and shipped.** A building on the straight line is only a boundary if you cannot get round it; a road is a boundary wherever you meet it. So when `buildings_on_path > 0`, a 2 m occupancy grid over the pair's bbox + 60 m pad runs Dijkstra (8-conn, no corner-cutting) with other buildings and `MAJOR_WAYS` as obstacles. Road-free route at `detour_ratio <= DETOUR_MAX` (1.6) → the building penalty is dropped. **Costs ~0 s** (full district 15.7 s, was ~20 s). Measured: of 145 building-only pairs, **131 found a route and 0 were walled off** — median detour ratio **1.048**, p90 1.226, only 5 above 1.6. District: 90→**92 CONFIRMED**, 32→**36 REVIEW**, 466→**460 OUTSIDE** (8 pairs moved, all upward, all with ratio 1.00–1.31). **On the 41 labelled pairs NOTHING changes** — 18 TP / 0 FP / 5 FN at *every* cap from 0 to ∞. The ground truth cannot validate or refute this change; it is justified by the mechanism, not by a measured gain. |
| **Why the road veto survives a successful detour** | Of 353 pairs with a road on the line, 47 had a road-free route round it. 4 of those are in the labelled set and **all 4 are true negatives**, with detour ratios 3.09–6.70. Forgiving roads would have cost 4 false positives. Separately, this is what justifies `DETOUR_MAX = 1.6`: real "walk round a block" ratios top out at 1.97 and cluster at 1.05, while "went somewhere else entirely" starts at 3.09. The gap is empty. |
| **`buildings_on_path` is partly a corridor artefact** | 24 of the 131 routed pairs have `detour_ratio` exactly 1.000 *with 2–3 buildings counted* — the straight line was never actually blocked. Cause: `relational.buildings_on_path` counts footprints touching a **4 m corridor** around the segment, while the detour grid blocks only cells whose centre is inside a footprint. So ~18% of the building counts were buildings *beside* the line, not on it. The detour test removes their penalty; the count itself is still reported as-is. |
| Map UI - names | **Fixed.** Hover any school, anganwadi **or campus outline** for its name; click a school for a map popup naming every anganwadi inside it with distance and score; "Show names on map" draws permanent labels. Verified in real Chrome, no console errors. |
| `geoai-coloc lite` (pure Python, no GDAL) | Run end-to-end on the real data. |
| `geoai-coloc fetch` | **Executed.** 9,425 OSM road/waterway lines, 251,904 Overture buildings, 12 OSM school polygons → `data/`. |
| `geoai-coloc run --no-vision` (roads + buildings + OSM polygons) | **Executed end-to-end, ~9 s.** Canonical output is `out_full/`. |
| Map UI `map.html` (`report.py`) | Verified in **real Chrome** (Playwright driving the installed browser), real tiles. Confirm/Reject + labels.csv round-trip verified. |
| Unit tests | **98 pass, none skipped** (16 relational + 15 campus-grow + 12 walkaround). |
| **School detector** (`models/giga_convnext_small.pt`) | **NEW.** UNICEF Giga's recipe rebuilt on our 545 UDISE points (they publish no weights). ConvNeXt-Small, free Esri tiles, CPU. Held-out AUPRC **0.922** vs empty land, but only ROC AUC **0.778** vs built-up non-schools - good at "school vs nothing", weak at "school vs any building". Yields `eval/suspect_school_points.csv`: 12 registry points that do not look like schools. See §6k. |
| `train` → `run --model` loop | **Verified** (labels.csv from the UI joins `pair_features.csv` and trains). |
| Imagery for stage 2 (`tiles.py`) | **Built.** XYZ tiles -> georeferenced chips, disk-cached. `--imagery esri` needs no local raster. Verified chips land on the right campus. |
| SAM 2 (`vision.py`) | **Executed.** Full 4-stage pipeline ran on CPU over 25 schools with `--imagery esri`; 24/25 premises came from `sam_mask3`. ~6 s/school. |
| SkyCLIP | **Executed.** Official SkyScript ViT-B/32 weights loaded, `trusted=True`, audit has its vote back. Rejects 14 of 25 SAM masks as campus bleed - see §6d. |
| `geoai-coloc serve` (FastAPI GUI + JSON API) | **Built and verified.** Hosts the GUI, runs the model on a Run button, pluggable data source (file **or HTTP API**). |
| Prefect orchestration, IndicBERT | Not built. |

### Results — full run, `--no-vision`, roads + buildings (`out_full/`)
588 candidate pairs (621 before road-barrier pruning), 334 schools segmented.
Per **anganwadi** (best pair, of 824): CONFIRMED_INSIDE 102 · NEEDS_QA_REVIEW 50 · OUTSIDE_SEPARATE 244 · NO_SCHOOL_NEARBY 428.
Per **pair** (588): CONFIRMED 105 · REVIEW 52 · OUTSIDE 431.
Premises method: `building_cluster` 328 · `point_buffer` 5 · `osm_polygon` 1.
Premises area: median 3,045 m² (min 16, max 28,042) vs the lite run's flat 707 m² circle.

**lite vs full**: they agree on 492 of 588 shared pairs (83.7%). 73 pairs are *promoted* by real
footprints (a 15 m circle was too small — a real campus reaches the anganwadi) and 23 are *demoted*
(the circle flattered pairs that a real campus boundary separates). The remaining 33 lite pairs are
dropped by the road barrier.

Lite run for comparison (15 m circle premises, no roads/buildings): 78 · 54 · 285 · 407.
Note the old §3 lite baseline of 95/49/273/407 is **not reproducible** — it predates the §6.4 name
work that is now also wired into `lite.py`.

### Per-item effect of the §6 accuracy work (measured via `--ablate`, one variable at a time)
`--ablate ITEM` turns an item **off**; see `ABLATIONS` in `config.py`. Counts are per anganwadi.

| Item | Confirmed | Review | Outside | NoSchool | Pairs changed |
|---|---|---|---|---|---|
| §6.1 road_barrier off→on | 101→101 | 61→60 | 255→235 | 407→428 | 33 pairs dropped (all already OUTSIDE) |
| §6.2 osm_polygon off→on | 101→101 | 60→60 | 235→235 | 428→428 | **0 — no measurable effect** |
| §6.3 building_cluster off→on | 99→**101** | 47→**60** | 250→**235** | 428→428 | **60** |
| §6.4 names off→on | 101→101 | 77→**60** | 218→**235** | 428→428 | 22 (all REVIEW→OUTSIDE) |

- **§6.3 is the dominant lever** — it supplies the premises for 328 of 334 segmented schools.
- **§6.2 is implemented and correct but inert here**: OSM has only 12 school polygons for 545 schools,
  and just one lies within 30 m of a school point. Do not spend more time on it without better OSM coverage.
- **§6.4 only ever shrinks the review queue** (−22%); it never changes a confirmation.

### Decisions already made (keep unless there is evidence)
- Without footprints: `z = 3.0 − 0.10·r + 1.0·name/100` (r = school→AWC metres, 0 if inside the 15 m circle).
  Name weight was cut 2.0 → 1.0 because every AWC in a village shares the village name.
- **With footprints** (rewritten this session): `z = 0.35 + 1.22·inside − 0.045·d − 0.003·min(db,100) + 0.9·name`.
  The previous `−2.0 + 4.0·inside − …` used a *step* on `is_strictly_inside`, which made CONFIRMED exactly
  equivalent to "inside" and sent anganwadis 0.1 m outside straight to OUTSIDE — the review queue collapsed to
  6 pairs. The premises edge is an inferred 10 m buffer, not a surveyed wall, so distance must stay continuous.
  Review band is now ~0–12 m outside, widening to ~33 m when names agree. Pinned by
  `test_heuristic_drift_band_with_buildings`.
- Thresholds: ≥0.78 CONFIRMED_INSIDE, 0.45–0.77 NEEDS_QA_REVIEW, else OUTSIDE_SEPARATE. Best pair per AWC wins.
- SAM 2 multimask output is sorted by IoU, not size → re-sorted by area; largest = "Mask 3" (campus).
- Area guardrail 25,000 m² → straight to fallback (building + 15 m) unless name has college/campus.
  It is applied to SAM masks only, **not** to `building_cluster` (largest cluster seen: 28,043 m²).
- Minor OSM ways (footway, path, service, track…) are not barriers and are not cut out of campuses.
- Name stopwords in `names.py` are tuned for Maharashtra; gavthan is NOT a stopword (it is variant-folded).
- **Road cuts never erase a building.** OSM centrelines routinely run over footprints, so the 4 m road buffer
  was deleting the school's own roof and leaving `_pick_part` holding a sliver (worst case: 18.7 m² "campus").
  `assemble_premises` now subtracts roads from the open ground and unions the footprints back.
  Pinned by `test_road_cut_keeps_school_buildings`.
- **A cluster campus always contains its own school point.** The cluster is buffered by
  `building_cluster_buffer_m` (10 m) but a school point is accepted up to `building_cluster_snap_m`
  (25 m) from its nearest building, so 65 of 334 campuses (19%) excluded the school they describe —
  making `dist_to_premises_m` nonsense (an anganwadi 9.0 m from the school point scored 18.8 m from
  its campus). The base now unions in a 10 m buffer around the registry point: 65 misses → 18, worst
  case 18.2 m → 5.6 m, and 9 pairs moved (CONFIRMED 107→112, REVIEW 63→58). The residual 18 are
  genuinely road-separated. Pinned by `test_cluster_campus_contains_its_school`.
- **A cluster campus is bounded in size.** With only an 8 m gap rule and no radius limit the
  flood-fill chained house-to-house through dense villages: the worst campus absorbed **130
  buildings reaching 207 m** from the school and called 2.8 ha of houses and fields a school
  campus; 16% of campuses exceeded 0.8 ha. Growth is now confined to
  `building_cluster_radius_m` (60 m, or `campus_cluster_radius_m` 120 m when the name contains
  college/campus), with `cluster_area_guardrail_sqm` (15,000) as a backstop that falls back to
  the buildings within snap distance. Max area 28,146 → 13,781 m², 99th pct 18,311 → 11,029,
  nothing above 1.4 ha. 13 pairs demoted, all of them campuses that had swallowed open ground.
  Pinned by `test_cluster_does_not_sprawl_across_a_village`.
- **Identifiers are strings without a trailing `.0`.** `udise_code`/`awc_code` are numeric DBF fields, so
  `astype(str)` produced `27260500405.0` in the `run` path while `lite` produced `27260500405` — a labels.csv
  from one map would not join the other's features. `geo.id_strings()` normalises; pinned by
  `test_id_strings_match_the_lite_path`.

### Map UI basemaps (the "Map data not available" issue) — RESOLVED, verified with real tiles
Measured against both Esri endpoints at 12 schools spanning the full data extent:

| Layer | Real tiles to | Past that |
|---|---|---|
| Esri **latest** (`server.arcgisonline.com`) | **z18** | z19+ → HTTP **200** with the 2521-byte "Map data not yet available" placeholder (byte-identical everywhere) — Leaflet cannot detect it |
| Esri **Clarity** (`clarity.maptiles.arcgis.com`) | **z17** | z18+ → honest HTTP 404 |
| OSM | z19 | z20 → HTTP 400 |

The old §3 note had Clarity and latest **the wrong way round**. `maxNativeZoom` is now 18 / 17 / 19, and
**Esri latest is the default** (newest imagery, deepest real zoom here). Past the cap Leaflet upscales instead
of requesting a tile that does not exist.
Verified by driving `out_lite/map.html` in real Chrome over 3 basemaps × 6 schools × z15–20:
**2141 tile responses, 0 bad, 0 JS errors.** Do NOT raise these caps without re-probing
`.../World_Imagery/MapServer/tilemap/{z}/{y}/{x}/1/1`. Do NOT use Google tiles without an API key (ToS).

## 4. Pipeline (module map)
| Stage | Modules | What |
|---|---|---|
| 1 Filter | `stage1.py`, `sql/` | UTM, STRtree 200 m pairs, drop pairs whose sight-line crosses motorway/trunk/primary/secondary/canal/river |
| 2 Segment | `chip.py`, `prompts.py`, `vision.Sam2Segmenter` | 300 m chip @0.5 m; positives = school pt + roof pole-of-inaccessibility (roofs ≤15 m); negatives = road samples every 15 m (≤64) + roofs >45 m (≤16) |
| 3 Validate | `premises.py`, `campus_grow.py`, `postprocess.py`, `vision.SkyClipAuditor` | **default `--campus grow`:** cost raster (dwellings / major roads / farmland expensive, open ground cheap) + geodesic region-grow from the anchor block; 30 m budget for the campus, 45 m for the uncertainty band (§6h). `--campus core` = the old anchored building-cluster growth |
| 4 Score | `features.py`, `names.py`, `relational.py`, `scoring.py` | **default `--scorer relational`:** separation + major-road crossings + buildings on the path, no boundary involved (§6g). The 7 features still travel in `pair_features.csv` and still feed `--model` |
| Output | `export.py`, `report.py`, `lite.py`, `pipeline.py` | GeoPackage (4 layers, incl. `campus_extent`), `pair_features.csv`, `anganwadi_status.csv`, `map.html` |
| Data | `fetch.py` | OSM roads/waterways + OSM school polygons + **OSM landuse/leisure** (osmnx) + Overture buildings (overturemaps) for the data bbox |

7 features: is_strictly_inside, dist_to_premises_m, dist_to_building_m, skyclip_campus_score, skyclip_pair_score,
premises_area_sqm, name_token_similarity.

## 5. Tasks for the next session (in order)

### 2026-12-04 — the detour test is in; what it did and did not do

`walkaround.py` answers the right question for buildings and is now live (see §3). Two
honest limits to carry forward:

1. **It is almost always "yes".** 131 of 131 routed pairs found a way round; nothing was
   ever walled off by buildings alone. So in practice the change *deletes* the building
   penalty for all but 5 pairs rather than conditioning it. That is defensible — two points
   20-35 m apart are essentially never enclosed by footprints — but it means
   `buildings_on_path` now contributes almost nothing, and the scorer is closer to
   "distance + road veto" than the 3-feature formula suggests.
2. **The 5 false negatives cannot be fixed this way.** All five sit at 26.7-31.9 m with
   `major_crossings = 0`, `buildings_on_path` 0 or 1 and `detour_ratio` 1.0. They fail on
   **distance alone**, inside the 25-36 m band that the adjudication showed is 5 YES /
   5 NO / 5 AMBIG. No geometry feature resolves them; only the ICDS co-location register
   does (action 2 below).

Next, in order:
- **Audit the 6 new OUTSIDE→REVIEW pairs against imagery** (ids in the table below). They
  are all 32-35 m with 2-3 buildings beside the line. If they adjudicate YES, the 36 m
  ceiling is too tight and the distance coefficient — not the building term — is what needs
  moving. This is the cheapest label-generating action available.
  `27260501201/27522120106 (32.0 m) · 27260503302/27522120730 (34.7) ·
   27260503901/27522120505 (34.1) · 27260504102/27522130305 (34.7) ·
   27260508601/27522130124 (33.5) · 27260509303/27522120726 (33.9)`
- **Narrow the corridor or drop it.** With the detour test in place, `corridor_m = 4.0` in
  `relational.relational_features` is double-counting: it inflates the count, then the grid
  forgives it. Measure `corridor_m = 0` (true intersection) and see whether the detour test
  still earns its keep.
- **Tighten the window pad.** `pad_m = 60.0` sets how far a detour may wander. It was not
  tuned; the 5 pairs above ratio 1.6 are the only ones it could affect.


### 2026-12-03: THE ANSWER IS DATA, NOT A SEVENTH MODEL. Do these two first.
Confirmed with the user that this is a live government problem statement, and it is the
**Sept 3 2025 MWCD + DoSEL co-location programme** (14.02 lakh AWCs nationally, 2.9 lakh
already co-located; Maharashtra July 2025 putting AWCs in unused ZP classrooms).

1. **Request UDISE+ field 2.12(a) `land area (m2)` and field 2.4 `boundary wall type` for
   the 545 schools.** Highest-leverage item in the project. There are **4** usable
   ground-truth campus polygons today, which is why segmentation quality is *unmeasurable*
   rather than merely unmeasured; land area makes it **545 labels** overnight. Field 2.4
   also says which schools HAVE a wall - code 5 (no boundary wall) means there is no
   boundary in the world to find, so stop trying on that subset. UDISE codes already join
   (545/545 verified).
2. **Request the ICDS co-location register for Ahilyanagar** (District Programme Officer).
   It is simultaneously the deliverable and the training set - likely hundreds of labelled
   pairs vs the 53 hand-adjudicated, including the 30-60 m band where we have **zero**.

Then, with no new data needed:
3. **Add the scheme's 2-AWC-per-school cap** - guidelines forbid more than two; our output
   has schools with more. Free precision: rank by probability, keep top 2, flag the rest.
4. **Add a third class `MAPPED_NEARBY`** (<=500 m urban / <=1 km rural). The programme has
   *three* categories (physically co-located / mapped to a nearby school / neither); our
   466 `OUTSIDE_SEPARATE` collapses two of them into one bucket.
5. Review-queue view: the 32 REVIEW pairs sorted with jump-to-pair, not amber lines to hunt.

**DO NOT** try a seventh segmentation method. SAM 3 (Nov 2026, text-promptable) scores
**0% on the AID "school" class** in every configuration, and 1.08% on "playground"; the
authors write *"accuracy falls to near zero for human-designated architectural properties
like schools, churches, and city centers."* Box prompts beat text by **55 mAP** on DIOR,
which is the configuration we already run. Our RemoteCLIP zero-detections result was the
state of the art reproducing itself, not a bug. See §6l and arXiv:2607.09583.

Cadastral is the only route that could genuinely solve campus extent: **SVAMITVA**
(Maharashtra 37,371/37,839 villages flown, 1:500 GIS, via MoPR/NIC - not a public download)
or **Bhu-Naksha** (`mahabhunakasha.mahabhumi.gov.in`; 721,620 Maharashtra parcels already
published ODbL at HuggingFace `Ashutosh99/maharashtra-cadastral-tier-a`, but Ahilyanagar is
NOT among its 3 districts, and most geometry is bbox not polygon). Probing that endpoint was
blocked by the sandbox as unauthorised access; it needs the user's explicit go-ahead.


### State as of 2026-12-02 - THE CAMPUS WAS REWRITTEN TOO, READ §6h THEN §6g
Canonical output is now **`out_grow/`** (relational scorer + cost-surface campus).
`out_campuscore/` is the same run with `--campus core`, kept as the reproducible baseline
for the §6h table. `out_rel/` is the previous run and `out_all/` the polygon-scored one
before that. `out_final/` is empty - the SAM run was killed by the OS for low memory and
has not been re-run; **do not start it without being asked.**

    geoai-coloc run --no-vision --segment-all       --schools ../Location_Data/School_Location.shp --school-id-col udise_code --school-name-col school_nam       --nurseries ../Location_Data/Anganwadi_Location.shp --nursery-id-col awc_code --nursery-name-col awc_name       --roads ../data/roads.gpkg --buildings ../data/buildings.gpkg       --osm-schools ../data/osm_schools.gpkg --landuse ../data/landuse.gpkg       --out ../out_grow                                             # ~19 s, every school

Pairs (`out_grow/`): **90 CONFIRMED / 32 REVIEW / 466 OUTSIDE** of 588.
Per anganwadi (824): **89 inside a school campus**, 31 need review. 82 schools host at least one.
(It was 73/49/466 until the obsolete campus veto was scoped to the polygon route - §6i.
The campus rewrite itself changed no pair: it is display-only.)
Campus: **493 CONFIRMED / 8 WEAK / 44 NOT_DETECTED** of 545, median area 4,562 m².
`--campus core` restores the old campus; `--scorer legacy` restores the old decision.

### The previous state block (2026-11-27), kept because the numbers are still referenced

    geoai-coloc run --no-vision --segment-all       --schools ../Location_Data/School_Location.shp --school-id-col udise_code --school-name-col school_nam       --nurseries ../Location_Data/Anganwadi_Location.shp --nursery-id-col awc_code --nursery-name-col awc_name       --roads ../data/roads.gpkg --buildings ../data/buildings.gpkg --osm-schools ../data/osm_schools.gpkg       --out ../out_rel                                                # ~20 s, every school

Pairs (`out_rel/`): **73 CONFIRMED / 49 REVIEW / 466 OUTSIDE** of 588.
Against the previous run: 40 pairs newly confirmed (mostly 8-12 m pairs the polygon had
parked in review), 22 confirmations withdrawn - including one at **62 m** and one that
crossed a major road. No confirmation now exceeds 24.4 m separation, and none crosses a road.

`--scorer legacy` (or supplying `--model`) restores the polygon-based route.

    geoai-coloc run ... --no-vision --segment-all --out out_all        # fast, every school
    geoai-coloc audit --out out_all --schools ... --buildings ...      # 7/9 invariants pass
    geoai-coloc serve ...                                              # GUI on :8000

Campus detection: **486 CONFIRMED / 15 WEAK / 44 NOT_DETECTED** of 545.
Pairs: 55 CONFIRMED_INSIDE / 102 NEEDS_QA_REVIEW / 431 OUTSIDE.
The drop from 105 confirmations (old flood fill) to 55 is **deliberate** - the old number
rested on hamlet polygons, and the advisor measured that 46% of them were unsupportable.

### Segmentation: STOP. Six methods, one cause (read §6l, §6h, §6j)
SAM-on-roof, cost-surface grow, Delineate Anything, open-vocabulary text, SAM-on-yard,
and a campus-scale classifier have all failed, all because **a school yard is visually
identical to bare dirt at 0.56 m/px and the compound wall is sub-pixel**. There are also
only **4 usable ground-truth campus polygons** in the district, so segmentation quality
cannot even be measured. The co-location deliverable does not need a boundary and is
better without one (AUC 0.994 relational vs 0.786 point-in-polygon). Next useful step is
labels, not models.

### Still failing, in priority order
1. **`no_far_conflicts` = 19.** Two campuses >50 m apart still claim overlapping ground.
   Same-name institutional merging removed 13 of 32; the rest need either tighter campuses
   or a rule that splits contested ground between the two anchors.
2. **`no_dwelling_dominated_campus` = 2.** One is already WEAK-flagged (SOKEWADI); two are
   `osm_polygon` school grounds that genuinely contain staff housing. Arguably correct -
   consider exempting surveyed polygons here as was done for the area norm.
3. **63 campuses have no school-scale block** inside them. These are the schools where
   Google Open Buildings simply has no large footprint; they are the natural first batch
   for manual review and are already `NOT_DETECTED` or `WEAK`.
4. **No ground truth.** Everything above is invariants and eyeballing. §7 below is unchanged
   and is still the single highest-value task: label the campuses, not just the pairs, and
   stratify by `campus_status`. `audit --csv` gives a ready-made worklist sorted by risk.


Done in the session of 2026-11-26: §5.1–5.5 below as they previously read, i.e. environment + tests,
map tiles, fetch + full run, §6.1–6.4, and §6.5's Confirm/Reject UI + labels.csv. See §3 for results.

**The one thing that now matters most: there is still no ground truth.** Every number in §3 is the
heuristic grading its own homework. The UI can collect labels and the `train` → `run --model` loop is
verified end-to-end, but **zero real labels have been recorded**.

0. **Note the counts moved** after the cluster-sprawl and campus-containment fixes; §3 has the
   current figures. Re-measure `--ablate` deltas before quoting the old per-item table.
1. **Label ~350 stratified pairs** in the served GUI (`geoai-coloc serve`, labels persist
   server-side) or in `out_full/map.html` — all 63 review pairs, plus a sample of
   confirmed and outside. Confirm/Reject, then "Labels CSV" → `labels.csv`.
   Decisions live in `localStorage` under `coloc_labels`, so **use one browser profile and export before
   clearing site data**. Then:
   `geoai-coloc train --features out_full/pair_features.csv --labels labels.csv --out model.joblib`
   and re-run with `--model`. Report precision/recall of the current heuristic against those labels
   **before** retraining — that is the first honest accuracy number this project will have.
2. **Re-tune the footprint heuristic against the labels.** The coefficients in §3 were chosen to give a
   sensible drift band, not fitted to data. In particular check the 0.45 review threshold and the 0.9 name
   weight. `--ablate` makes each §6 item's contribution measurable again after any change.
3. **§6.6 one-school assignment**: best-pair already guarantees ≤1 school per AWC; still flag schools with
   >3 AWCs inside for review.
4. **Residual known defect (low priority, 6 of 334 schools).** When a school point sits across a mapped road
   from its own building, the premises is the sliver on the school's side (smallest 16 m²). Only 2 candidate
   pairs are close enough for it to matter and both are already in the review queue. Fix by anchoring
   `_pick_part` on the building cluster rather than the school point, if it ever shows up in the labels.
5. **§6.7 imagery stage**: SAM 2 + SkyCLIP need 30–50 cm imagery + a GPU; `vision.py` is still unexecuted.
6. Later: Prefect batching, FastAPI serving, IndicBERT for names.

### Reproducing the §3 numbers
```
pytest -q                                            # 13 pass
geoai-coloc fetch     --schools ../Location_Data/School_Location.shp \
                      --nurseries ../Location_Data/Anganwadi_Location.shp --out ../data
geoai-coloc run       ... --roads ../data/roads.gpkg --buildings ../data/buildings.gpkg \
                      --osm-schools ../data/osm_schools.gpkg --no-vision --out ../out_full
geoai-coloc run       ... --ablate building_cluster --out ../out_abl   # one item off
```
`out/`, `out_baseline/`, `out_improved/`, `out_nobarrier/`, `out_osmsch/` are **stale** artifacts from an
earlier session, produced before the scorer/road-cut/id fixes. `out_full/` and `out_lite/` are current.

## 6. Accuracy plan (no labels exist yet — measure with a hand-checked sample)
Status: **1–5 implemented and measured** (see the §3 table for each item's effect; 2 is inert on this
data). 6 is partly done, 7 is not started.

1. ✅ **Roads as barriers** (OSM): drops pairs across main roads — applied in `run`; lite has no roads.
2. ✅ **OSM school polygons** (`fetch_osm_schools`, `premises.build`): a school point in/within 30 m of an
   `amenity=school|kindergarten` / `landuse=education` polygon uses it as the premises (method `osm_polygon`).
   **Inert on this data** — 12 polygons district-wide, 1 match, 0 status changes.
3. ✅ **Building-cluster campus** (`postprocess.building_cluster_polygon`): snap to the nearest Overture
   building within 25 m, grow a cluster with gaps ≤ 8 m, stop at roads, buffer 10 m. The main premises
   source (328 of 334 schools) and the largest accuracy lever (60 pairs changed).
4. ✅ **Better names** (`names.py`): gavthan/gaothan/gathon/goathan/gavathan, wasti/vasti, wadi/vadi folded
   to a canonical form before matching, and tokens weighted by IDF over all AWC names so a village name
   shared by many AWCs earns little credit. Shrinks the review queue 22%, never changes a confirmation.
5. ✅ **Review UI → labels** (`report.py`): Confirm / Reject on every pair in both the list and the detail
   panel, decisions in `localStorage.coloc_labels`, "Labels CSV" exports `school_id,nursery_id,label`.
   Click-toggles-off clears a label; the button shows a live count. Verified in real Chrome including
   persistence across reload, and the export joins `pair_features.csv` for `geoai-coloc train`.
   **Still to do: record actual labels** — see §5.1.
6. ◐ **One-school assignment**: an AWC belongs to at most one school (already best-pair); still need to flag
   schools with >3 AWCs inside for review.
7. **Imagery stage** (needs 30–50 cm imagery + GPU): SAM 2 + SkyCLIP per the blueprint.

Acceptance: every change keeps tests green, and the PR/commit message states before/after counts per status.

## 6a. Imagery for the vision stage (`tiles.py`)
The blueprint's stage 2 needed 30-50 cm imagery and a local COG, which was the stated blocker.
It is not a blocker: **Esri World Imagery has real tiles to z18 over this whole district**
(measured at 12 schools, HANDOFF §3), and z18 at lat 19 deg is
`156543.03 * cos(19) / 2**18 = 0.565 m/px` - the coarse end of the blueprint's range but enough
for compound-scale segmentation. `tiles.TileImagery` picks the zoom whose ground resolution is
finer than the chip's, fetches the covering tiles (cached under `cache/tiles/`), mosaics and
resamples into the chip grid - the same `chip(ChipGeometry) -> (H,W,3) uint8` interface as
`CogImagery`, so stage 2 does not know the difference.

    geoai-coloc run ... --imagery esri --max-schools 20     # no local raster needed

**Licensing matters here.** Esri's terms permit viewing but restrict bulk download and
derivative datasets, so `--imagery esri` is for evaluation only. For production over
government data use imagery you are licensed for - ISRO/NRSC **Bhuvan** (Indian government,
the natural fit), a commercial Maxar/Planet order, or state orthophotos - passed as an XYZ
template or a COG path. `--imagery` accepts all three forms.

## 6c. Stage 2/3 actually running (SAM 2), and what it took
`pip install torch --index-url https://download.pytorch.org/whl/cpu` then `pip install -e .[vision]`.
Note sam2 publishes as **`sam-2`**, so `sam2 @ git+...` fails pip's name check - pyproject now
uses the `sam-2 @ ...` form.

    geoai-coloc run ... --imagery esri --max-schools 25 --out out_vision
    # 25 schools, CPU, ~6 s/school after a one-off model download

Three things had to change before the blueprint's stage 2 produced anything usable:

1. **Prompts are seeded with the building-cluster estimate.** `build_prompts(..., seed=poly)`
   puts positives on every building the seed touches, drops negatives inside it, and passes
   the seed's padded bbox as a **box prompt**. Unseeded, the blueprint's road negatives land
   *inside* a village campus and SAM collapses onto one roof: 718 m² where the campus was 1.1 ha.
2. **With a box prompt the negatives must go** (`max_neg_points_seeded = 0`). Measured on three
   campuses - box+positives gave **4029 / 6040 / 3472 m²**, box+all-negatives gave **1552 / 1495 / 537**.
3. **An untrusted auditor may not veto geometry.** Generic CLIP rated **21 of 25** village campuses
   as "dense residential neighborhood" and flagged `skyclip_mask_bleed`, so only 2 masks survived.
   `SkyClipAuditor.trusted` is now False for fallback weights; its scores still populate
   `skyclip_campus_score` / `skyclip_pair_score`, it just has no vote. 2/25 -> **24/25** masks kept.

Guardrails: a mask outside `[0.25, 3.0] x seed area` is rejected (`sam_rejected_small/large`) -
SAM occasionally returns a speckled mask whose largest component is 40 m² out of 3,472 m² total.

**Result on the 25-school sample:** SAM area / cluster area ratio median **1.31**, range 0.21-2.93.
It revises the campus *both ways* - up where footprints miss the playground inside the compound
wall (27260500301: cluster 1,443 m² -> SAM 3,601 m², visually a correct rural campus), down where
the cluster had swallowed neighbours (27260501201: 7,578 -> 4,160 m²). This is the first method in
the project that sees the **yard**, not just the roofs.

Still open: SkyCLIP weights (the audit is the blueprint's precision lever and is currently inert);
a full 334-school CPU run (~35 min); no ground truth, so "better" here is geometry plus eyeballing.

## 6f. Campus confidence, the audit, and seeing every school
Three things landed on top of the §6e rewrite.

### Every school gets a campus (`--segment-all`)
Only schools with an anganwadi inside the candidate radius were ever segmented, so **211 of
545 schools had no campus at all** and could not be inspected. `--segment-all` segments every
school; the server turns it on always, because the campus is useful on its own.
Result: 545 campuses, **487 CONFIRMED / 14 WEAK / 44 NOT_DETECTED**.

### `geoai-coloc audit` - invariants instead of vibes
The project kept measuring *movement* (counts changing between runs) and reading it as
*correctness*. `audit.py` checks properties a true campus must have with no labels at all:

    geoai-coloc audit --out out_all --schools Location_Data/School_Location.shp       --school-id-col udise_code --buildings data/buildings.gpkg --csv audit.csv

Scorecard on `out_all` (545 campuses): **7 pass, 2 fail**.

| invariant | got | want | |
|---|---|---|---|
| contains_own_school_point | 545 | == 545 | PASS |
| area_within_school_norms | 545 | == 545 | PASS |
| dwellings_p95_le_2 | 2.0 | <= 2 | PASS |
| no_dwelling_dominated_campus | 2 | == 0 | **FAIL** |
| built_ratio_p10_ge_0.08 | 0.14 | >= 0.08 | PASS |
| buildings_p90_le_12 | 8 | <= 12 | PASS |
| has_school_block_80pct | 0.88 | >= 0.80 | PASS |
| median_area_in_norms | 1934 m2 | 1000-4000 | PASS |
| no_far_conflicts | 19 | 0 | **FAIL** |

Distribution: area median 1934 / p90 4171 m2; buildings inside median 3 / p90 8;
built ratio median 0.249; 63 campuses have no school-scale block.

**A mis-calibrated invariant was corrected, and the correction matters.** The first version
tested `buildings_p90 <= 6` and failed. Inspecting the offenders showed they are *urban
multi-block schools* in Ahmednagar - 15-17 footprints at built ratio 0.40-0.50 with 0-2
dwellings, which is what a real city school looks like. A raw building count is not a failure
signal; what distinguishes a hamlet grab is that the buildings are **dwellings** and the
polygon is mostly empty ground. The test is now `no_dwelling_dominated_campus`
(>=5 dwellings AND >=70% of buildings are dwellings) plus a built-ratio floor. This is
stricter about the real failure and no longer punishes dense legitimate campuses.

### Parameters were swept, not guessed
All 18 combinations of `core_radius_m` (40/48/55) x `annex_gap_m` (8/10/12) x
`campus_buffer_m` (10/12) were run over all 545 schools and scored on these invariants
(`scratchpad/sweep.csv`). The settings in use at the time (55/12/12) were the **worst row**.
**40/8/10** won on every axis: buildings-p90 11 -> 7, max 26 -> 17, far conflicts 35 -> 23,
median area 2700 -> 1934 m2, at a cost of 5 more schools with no school block (58 -> 63).

### Shared campuses are merged, not reported as conflicts
23% of premises overlapped another, but most were a Marathi and an Urdu section (or primary
and secondary) sharing one compound. `merge_shared_campuses` unions campuses whose school
points are within `shared_campus_tol_m` (20 m) **and** whose geometry overlaps, giving them one
`campus_id` and a `shared_with` list. 545 schools -> **505 campuses, 76 schools sharing**.
Merging on proximity alone was too tight: a large institution splits across UDISE codes
further than 20 m - SACRED HEART CONVENT + SACRED HEART MAR PRI are **143 m apart with
IoU 1.0**, as are two P.A.INAMDAR schools and two A.E.S. schools. So campuses that overlap
with `IoU >= shared_campus_iou` (0.5) **and** share a distinctive name
(`shared_campus_name_sim` 60) are merged too. Result: **57 pairs merged into 52 compounds
covering 109 schools**; conflicts 55 -> **38**, of which **19** have points >50 m apart.
Those 19 are the remaining genuine failures and the audit keeps them visible.

### SAM re-seeded from the core
With the box derived from the anchored core and the mask clipped to `core (+) sam_max_growth_m`
with dwellings subtracted, on 40 **stratified** schools: 31 of 40 masks accepted,
**area 2698 -> 3604 m2 (+34%) with roofs unchanged at median 4** - SAM is adding the *yard*
inside the compound, not re-admitting houses. Built-up ratio 0.212 -> 0.180, and only
**2 of 31** fall under `min_built_ratio` (0.08), the vegetation/fallow bleed mode; those now
lose confidence via a `sam_low_built` flag rather than being published silently.
A SkyCLIP veto no longer hands back the *worse* geometry - the constrained mask is kept and
flagged instead.

### API
`/api/campuses` (filter by `status`, `q`, `min_conf`), `/api/campuses/summary`
(status/method mix + confidence percentiles) and `/api/campuses/{school_id}` (school +
premises GeoJSON + its anganwadis). The map colours each campus by verdict - green
CONFIRMED, amber WEAK, red NOT_DETECTED - with matching filters in the Schools tab and a
plain-English warning in the detail panel when no school-scale building was found.

## 6e. CAMPUS, first rewrite - why the flood fill had to go, and what replaced it
(Superseded as the default by §6h; still live behind `--campus core`.)
The §6.3 building-cluster method was not a tuning problem, it was the wrong primitive.
Three measurements killed it:

* **Chaotic in the seed.** Nudge the registry point **5 m** (less than its own positional
  error) in 8 directions and re-run: **25% of campuses change shape by IoU < 0.5**, 41% by
  IoU < 0.9, worst area swing **20x**. Whether one house falls inside the 8 m gap decides
  whether 20 more join.
* **Net-negative.** Raw school->AWC point distance alone predicts `is_strictly_inside` at
  **AUC 0.969**. The polygon moved ~25% of decisions and **48 of 105 confirmations (46%)**
  rested on a premises in a flood-fill failure bucket. We were more accurate without it.
* **No semantics to fall back on.** Re-queried Overture directly: `subtype`, `class`,
  `names`, `height` are **100% null** across all 472 buildings near Jamb - they are
  ML-derived Google Open Buildings. There is no `class=school` to key on, ever, so
  school-vs-dwelling must come from geometry.

Also a real bug: the road-barrier test built `cur.centroid.union(b.centroid).convex_hull`,
whose convex hull of two points is a **degenerate zero-area LineString**, so the check
almost never fired and clusters hopped lanes freely. Now a proper 2-point `LineString`.

### What replaced it: `postprocess.campus_core`
District roof reference (all 251,904 footprints): median **49 m2**, p75 94, p90 154.
So <90 m2 is the modal rural dwelling; a ZP school block is large and elongated.
1. `classify_footprints` -> block / ancillary / dwelling, from area + aspect ratio of the
   minimum rotated rectangle. The elongated branch has its own area floor
   (`school_block_elongated_min_sqm`) or a 64 m2 long hut qualifies as a school.
2. `select_anchor` -> nearest **school-scale block** within 70 m, elongation worth 10 m of
   distance. The old `min(buildings, key=distance)` seeded **98 of 334 campuses on a hut**.
3. Growth passes **only through block/ancillary** footprints, bounded both by
   `core_radius_m` from the anchor and `campus_max_radius_m` from the registry point.
4. Every non-core **dwelling is subtracted**, then core + point disc + a **corridor** from
   point to anchor are unioned back (without the corridor, subtraction severed the point
   from the anchor and JAMB collapsed to a 196 m2 disc).

### Measured, 334 schools, `--no-vision`
| invariant | old flood fill | anchored core |
|---|---|---|
| roofs inside: median / p90 / max | 6 / 25 / **61** | **4 / 12 / 26** |
| premises with >=20 roofs | **49** | **4** |
| premises with >=8 roofs | 149 | 84 |
| premises with no roof >=150 m2 | 147 | **101** |
| **contains its own school point** | 316 / 334 | **334 / 334** |
| median / max area m2 | 2445 / 13781 | 2625 / 15300 |
| overlapping pairs | 50 | 53 |

The cases this started from: **JAMB 5448 -> 1872 m2 (WEAK)**, ISALAK 8033 -> 2700 (WEAK),
NIMBLAK 11313 -> 5265, SAVATANAGAR 10418 -> 3022. Pinned by `tests/test_campus_core.py`.

### Campus confidence - the pipeline can now say "I don't know"
A surveyed compound wall is **not recoverable** from 0.56 m/px imagery plus semantics-free
footprints. So `validated_school_premises` now carries `campus_confidence` (0-1),
`campus_status` (CONFIRMED / WEAK / **NOT_DETECTED**), `anchor_area_sqm` and
`n_dwellings_inside`. Built only from checkable evidence - anchor class, dwellings inside,
point containment, area plausibility, SAM-vs-core IoU. **SkyCLIP is deliberately excluded**:
on an unlabelled non-stratified sample its veto rate is not evidence of precision.

**The gate that matters:** a pair whose school is `NOT_DETECTED` can never be
`CONFIRMED_INSIDE` - it is capped at review. Current run: 292 CONFIRMED / 13 WEAK /
**29 NOT_DETECTED**, capping 9 confirmations.

### Still open
`>=8 roofs` is 84, not the ~30 the advisor's prototype reached; 3 campuses still exceed
10,000 m2; overlaps went 50 -> 53. Next: merge genuinely shared campuses
(`shared_campus_tol_m`), then re-seed SAM from the **core** (not the old cluster) and re-run
**stratified** - §6c/§6d used `groups[:25]`, the first 25 ids, which excluded every
hamlet-grab case, so those conclusions are not safe.

## 6d. SkyCLIP (stage 3 contrastive audit) - running for real
Weights **are** published, by the SkyScript authors, despite earlier notes here saying otherwise:
`https://opendatasharing.s3.us-west-2.amazonaws.com/SkyScript/ckpt/{NAME}.zip`
  * `SkyCLIP_ViT_B32_top50pct.zip` - **1.5 GB**, in use (`--skyclip-arch ViT-B-32`)
  * `SkyCLIP_ViT_L14_top30pct.zip` - 4.5 GB, better but a long download; `skyclip_arch` default
    is still ViT-L-14, so pass `--skyclip-arch` to match whichever checkpoint you use.

    geoai-coloc run ... --imagery esri       --skyclip-ckpt models/SkyCLIP_ViT_B32_top50pct.zip --skyclip-arch ViT-B-32

Two things were needed to load them:
1. **The zip is a training run, not a bare checkpoint** (`.../epoch_20.pt` inside).
   `vision.resolve_skyclip_checkpoint` accepts the zip or a directory, unpacks once beside
   itself and picks the highest `epoch_N.pt` (numerically - `epoch_10` beats `epoch_9`).
2. **torch >= 2.6 refuses them under `weights_only=True`.** They carry numpy-scalar training
   metadata, and were pickled under numpy 1 as `numpy.core.multiarray.scalar`; numpy 2 renamed
   that module to `numpy._core`, so registering the callable allowlists only the *new* spelling
   and the load still fails. `_allow_numpy_scalars_in_checkpoints` registers **both** names via
   `add_safe_globals((fn, full_name))`. The safe loader stays on - `weights_only=False` would
   re-enable arbitrary pickle execution and is not used.

### What the audit actually changes (same 25 schools, only the weights differ)
| | generic CLIP (untrusted) | SkyCLIP (trusted) |
|---|---|---|
| premises from `sam_mask3` | 24 | **10** |
| fell back to `building_cluster` | 1 | **14** |
| `skyclip_mask_bleed` rejections | 0 | **14** |
| campus score mean (range) | 0.183 (0.114-0.250) | **0.230 (0.191-0.276)** |
| pairs CONFIRMED / REVIEW / OUTSIDE | 14 / 8 / 10 | 13 / 10 / 9 |

SkyCLIP rejects **more than half** of SAM's masks as bleeding past the campus, and scores
overhead crops both higher and in a tighter band - the remote-sensing tuning showing through.
So the audit is **not** redundant on this terrain: it is the precision filter the blueprint
intended, and it moves confirmations into review rather than out of the queue entirely.

Caveat: "rejects 14/25" is not by itself evidence it is *right*. Whether SkyCLIP's vetoes are
correct needs the labels from §5.1 - it could equally be over-strict on small rural campuses.

## 6b. The server (`geoai-coloc serve`)
`pip install -e .[serve]`, then:
```
geoai-coloc serve --schools Location_Data/School_Location.shp   --anganwadis Location_Data/Anganwadi_Location.shp   --roads data/roads.gpkg --buildings data/buildings.gpkg   --osm-schools data/osm_schools.gpkg --labels labels.csv --port 8000
```
GUI on `/`, OpenAPI docs on `/docs`. The GUI **fetches** its data instead of having it baked
in (`report.TEMPLATE` is now a `startApp(D)` function; the static export bootstraps it with
inline JSON, the server bootstraps it from `/api/results`). The **Run model** button re-reads
the source and re-scores; the mode selector picks full (footprints) or lite (points only).

**Swapping the file registry for the real API** — the point of `sources.py`. No pipeline change:
```
curl -X POST localhost:8000/api/source -H 'Content-Type: application/json' -d '{
  "kind": "api",
  "schools":    "https://registry.example/api/schools",
  "anganwadis": "https://registry.example/api/awcs",
  "records_path": "data.items",
  "school_mapping": {"id":"udise_code","name":"school_name","lat":"latitude","lon":"longitude"},
  "aw_mapping":     {"id":"awc_code","name":"awc_name","lat":"lat","lon":"lon"},
  "headers": {"Authorization": "Bearer ..."},
  "page_param": "page", "page_size": 500}'
curl -X POST localhost:8000/api/run
```
`--source-config FILE.json` sets the same thing at startup. Mappings accept dotted paths
(`loc.coords.lat`). Records without usable coordinates, on null island, or with duplicate ids
are dropped, and a source that yields nothing raises rather than scoring an empty set.
Labels POST to `/api/labels` and persist to `--labels` on disk (server-side now, so they
survive a browser profile change), exported at `/api/labels.csv`.

## 6h. THE COST-SURFACE CAMPUS - built, measured wrong, REVERTED the same day

> **STATUS: `--campus grow` is EXPERIMENTAL and NOT the default. It was the default for
> part of 2026-12-02 and was reverted after a user said the segmentation had got worse
> and the imagery agreed with them.** Everything below the "What went wrong" heading is
> the original write-up, kept because the reasoning about *why* SAM is the wrong tool is
> still sound and the failure is instructive.

### What went wrong: I measured the polygon against our own answers
The number that justified the switch was *"the drawn campus contains 89% of CONFIRMED
pairs, up from 45%"*. That is a **tautology**. The relational scorer confirms pairs under
~25 m separation; `grow` draws a region 30 m of cost-distance from the school block; on
terrain with no mapped features that region is a **disc of radius 30 m**, which contains
every pair under 30 m by construction. Containment of our own confirmations is not a
quality measure. It is exactly the circularity §6g was written to eliminate, reintroduced
six sections later, and the OUTSIDE-containment guard did not catch it because far-apart
pairs sit outside a 30 m disc regardless.

**The cost surface had almost no cost in it.** 406 OSM landuse polygons across a district
with 545 schools: most schools have no landuse polygon, no road within 30 m, and dwellings
on one side only. Uniform cost means the geodesic degenerates to Euclidean distance, so the
campus comes out circular. On the imagery the circles are unmistakable - one swallows ~40
houses of a gavthan, another sits in open cropland.

### The blind test that settled it - AND WHY IT WAS ALSO WRONG

> **Read this before quoting the table below.** The OSM `amenity=school` polygons are not
> all campus boundaries. Measured against Overture footprints, **5 of the 12 are 100%
> built** - they are traced BUILDING outlines - and they are the small ones (937, 1,099,
> 2,700, 3,366, 9,786 m²) that dominate the table. IoU against a building outline rewards
> whichever method hugs the roof and punishes whichever draws the yard. That is backwards
> for campus segmentation, and it is why `core` "won" and SAM "lost" below.
>
> Restricted to the 7 polygons that are genuinely grounds, only **4** match a school we
> segment (`eval/osm_iou_grounds.csv`) - and there the ordering reverses, with all three
> means inside 0.03 of each other. **n=4 cannot rank three methods.**
>
> **Conclusion: this project has NO usable ground truth for campus segmentation.** 12
> candidate polygons, 5 invalid, 4 usable. Hand-labelled campus polygons are the only way
> out, and that is now the top segmentation task.

### The contaminated table (kept as the record of the mistake)
The 12 surveyed OSM school boundaries are the only external truth this project has for
*segmentation*. They cannot be used while `osm_polygon` is in the pipeline, because the
pipeline is handed them - all 17 matched schools used `method=osm_polygon`. Re-run both
modes with `--ablate osm_polygon` (`out_blind_core/`, `out_blind_grow/`) and they become
genuine held-out truth. `eval/osm_iou_blind.csv`:

| | median IoU | covers the real campus | **is really campus** | median area |
|---|---|---|---|---|
| `core` | **0.291** | 99.9% | **44.2%** | 4,217 m² |
| `grow` | 0.205 | 91.9% | 20.5% | 9,064 m² |
| surveyed truth | - | - | - | 3,366 m² |

Mean IoU 0.348 vs 0.257; `grow` wins on 6 of 17. The decisive column is purity: **four
fifths of a `grow` polygon is not campus.** Note `core` is also too big (4,217 m² against
3,366 m² truth) - it is the better of two imperfect answers, not a good one. n is small:
17 school points against 9 distinct boundaries.

### What to keep from this
- The cost-surface machinery is sound and tested; what it lacks is **evidence to put in
  the raster**. Vector data alone cannot shape it. The imagery channels (bare-yard
  detection from ExG and local texture) were always the missing half and are now clearly
  prerequisite, not an optional refinement.
- **Never score a campus by how many of our own confirmations it contains.** The guard is
  now `tests/test_campus_grow.py::test_grow_is_still_the_worse_campus_and_must_not_be_the_default`,
  which pins the blind result and asserts the default.
- `eval/campus_coherence.csv` is retained **as a record of the discredited metric**, not as
  evidence.

### The UI work from this session stands
It is independent of which campus is drawn: hover names on schools, anganwadis and campus
outlines; click-a-school popup listing the anganwadis inside; "Show names on map"; the
`campus_extent` uncertainty band.

---

### Original write-up (reasoning retained, conclusion superseded)

### The question that started it
"Find a better way to segment the school campus, and let me see which anganwadis are in
it." Two separate problems, and only one of them turned out to be a modelling problem.

### Why SAM 2 was never going to do this
SAM 2 is class-agnostic and promptable: at a school point on a 0.56 m/px rural chip it
returns the visually coherent region around the prompt, which is either one roof or the
whole hamlet. Measured at full scale, 111 of 334 masks were flagged as campus bleed and an
unconstrained SAM was no better than the flood fill it replaced (median 7 roofs inside the
campus versus 6). No prompt fixes that, because the model has no notion of "school".

A trained segmenter is not available either: there are **12 OSM school polygons** in the
whole district (19 `amenity=school` points, 3% coverage). You cannot train a U-Net on 12
examples, and transfer from foreign school datasets will not survive rural Maharashtra at
this resolution.

### What a campus actually is
Not a texture - a **reachable region**. One or two school-scale blocks plus the open
assembly yard beside them, bounded by the things that really bound a compound: a road, a
canal, a field edge, somebody else's house. That is a geodesic problem, so `campus_grow.py`
paints the evidence into a cost raster (2 m cells, 300 m window) and grows outward from the
anchor block until a cost budget runs out.

| ground | cost per metre | source |
|---|---|---|
| open / school block / ancillary / mapped pitch | 1.0 | - |
| OSM `landuse=residential` | 2.5 | `data/landuse.gpkg` |
| minor road, track, footway | 3.0 | `data/roads.gpkg` |
| farmland / farmyard / meadow / orchard | 10.0 | `data/landuse.gpkg` |
| dwelling-class footprint (<120 m², not the school's) | 20.0 | `data/buildings.gpkg` |
| major road, river, canal | 50.0 | `data/roads.gpkg` |

**Nothing may cost less than 1.0.** The first version used 0.3 inside school blocks, which
let the solver find routes *shorter* than the straight line - geometrically impossible, and
it pulled one NO pair from 48.8 m apart down to a 25.5 m "geodesic" by routing through
roofs. With the floor in place `geodesic / separation` is a clean detour factor. There is a
test guarding this (`test_geodesic_is_never_shorter_than_the_separation`).

### The budget was swept, not chosen
All 333 anchored schools, budgets 20-50 m:

| budget | median area | median stray dwellings | CONFIRMED contained | OUTSIDE contained |
|---|---|---|---|---|
| 20 m | 2,126 m² | 0 | 72.6% | 2.2% |
| **30 m** | **3,581 m²** | **1** | **82.2%** | **3.4%** |
| 35 m | 4,356 m² | 1 | 83.6% | 5.2% |
| 50 m | 6,767 m² | 3 | 93.2% | 8.6% |

30 m is the knee: 35 m buys 1.4 pp more agreement for 1.8 pp more false containment and 36
more dwelling-polluted campuses. (Those are pre-merge numbers; after the shared-campus
merge the full run reaches 89.0%.)

### Result, `out_grow/` vs `out_campuscore/` (`eval/campus_coherence.csv`)
| | campus_core | **grow** |
|---|---|---|
| CONFIRMED pairs the drawn campus contains | 45.2% | **89.0%** |
| REVIEW pairs contained | 36.7% | **69.4%** |
| OUTSIDE pairs falsely contained | 2.8% | 4.7% |
| campus median area | 1,934 m² | 4,562 m² |
| campus CONFIRMED / WEAK / NOT_DETECTED | 486 / 15 / 44 | 493 / 8 / 44 |

**+43.8 pp of coherence for +1.9 pp of false containment.** Pair statuses are
byte-identical between the two runs: the campus decides nothing.

### The honest negative result: the geodesic does NOT improve the decision
It was measured against the 53-pair ground truth (44 decidable) before anything was wired in:

| scorer | AUC |
|---|---|
| straight-line separation | 0.9834 |
| cost-surface geodesic | 0.9876 |
| detour factor alone | 0.9607 |
| anganwadi dwelling-density | 0.6366 |
| **relational probability (unchanged, still the default)** | **0.9938** |

On 44 pairs a 0.004 AUC gap is one comparison - noise. More to the point, the geodesic
blocks **exactly the same 18 of 21 NO pairs** that the straight-line `major_crossings` test
already blocked, and zero YES pairs. It is the same evidence in a more expensive form, so
the scorer was left alone.

The 3 NO pairs **nothing** catches are all the same shape: *"school yard visible; AW outside
it among houses"*, *"AW on open ground outside the cluster"*, *"road between; AW on far
side"* (the road is unmapped in OSM). No road separates them; what separates them is a
compound wall. OSM has **2** barrier ways in the district and a wall is not resolvable at
0.56 m/px on a rural school. So the residual ~7% error is at the **data resolution limit**,
not a choice of algorithm, and no further vector cleverness will move it.

### Dwelling pollution is measured by area, not roof count
A cost-surface campus fills the open ground between buildings, so it legitimately clips a
couple of neighbouring roofs at its edge: the raw count went 0 -> 2 (median) and sent 224
perfectly good campuses to WEAK. The scale-free measure is stray-dwelling **area** as a
fraction of the campus - median 3.9%, p90 12.2%, max 38.4% - so `Config.max_dwelling_cover`
= 0.15 flags 34 of 545 (6%), the same order as the 17/545 the count test flagged.

### Two polygons, not one
`validated_school_premises` is the campus we claim (30 m budget); `campus_extent` is how far
it could plausibly reach (45 m). The map draws the second as a faint dashed halo. A single
line pretending to be the compound boundary is precisely what made every pre-§6g metric
circular, and this is the cheapest way not to repeat that.

### The UI half of the question
The sidebar always held every name; the **map** said nothing. Now:
- hover a school, an anganwadi **or a campus outline** -> name, ID, campus status, and the
  names of the anganwadis inside it;
- click a school (marker or outline) -> a map popup naming every anganwadi inside, with
  separation and score, plus the review list;
- "Show names on map" -> permanent labels, viewport-only and capped at 250 (1,369 at once
  is unreadable), hidden below zoom 15.

Verified in real Chrome via Playwright: popup, tooltips and labels all render, no console
errors.

### What this does not fix
- The 25 m / 36 m scorer thresholds are **still in-sample** (§6g). 126 unadjudicated chips
  remain in the scratchpad; that is still the cheapest next win.
- 5 of the 9 genuinely-undecidable pairs still get a confident verdict.
- OSM road coverage has holes - one of the 3 residual NO errors is a road that exists in
  imagery and not in OSM.
- Imagery channels (bare-yard detection from ExG and local texture) are designed but not
  built. That is the one remaining open-data avenue with headroom, and it is the only thing
  that could address the "AW among the houses" case. Sentinel-2 would be a step **backwards**
  here: 10 m pixels on a 60 x 40 m yard.

## 6g. THE SCORER REWRITE - the polygon was worse than the distance it was built on

Four iterations tuned the campus polygon. None of them could be checked, because
`is_strictly_inside` was defined by that same polygon: every metric was self-referential.
So ground truth was made the only way open data allows - by reading imagery.

**How the labels were made.** `scratchpad` scripts render a chip per candidate pair (Esri
z18, Overture footprints in cyan, OSM roads in orange, school blue / anganwadi red).
Pass 1 adjudicated 29 pairs - but printed `sep 27 m` on each chip, so those labels were
*not* independent of the distance baseline they were about to score. Pass 2 fixed that:
36 fresh pairs, no distance text, randomised metres-per-pixel, no scalebar, shuffled
filenames, key written outside the chip directory. 24 were adjudicated blind.
Pooled: **53 pairs, 23 yes / 21 no / 9 undecidable** -> `eval/ground_truth_pooled.csv`.

**What the labels showed.**

| ranking signal | AUC (44 decisive pairs) |
|---|---|
| straight-line separation | **0.983** |
| old pipeline status | 0.924 |
| old `is_strictly_inside` | 0.786 |

A single number the pipeline already had beat the entire structure built on top of it.
On the blind pass alone, separation separated yes from no *perfectly* (yes max 30.4 m,
no min 34.1 m, AUC 1.000).

**Why.** The registry point is a median 9.3 m - p90 66.9 m - from the nearest school-scale
block, and only 20% of school points fall inside any footprint at all. Growing a 1-metre
boundary from ML roof polygons and then testing it with points that wrong adds noise, not
information. Co-location is also almost never "same building": exactly **2** of 824
anganwadis share a footprint with a school.

**The decision boundary, read off the data rather than tuned:**

| separation | labels in that band | rule |
|---|---|---|
| <= 25 m | 18 yes, 0 no | CONFIRMED (precision 100%, 95% CI 81-100) |
| 25-36 m | 5 yes, 5 no, 5 undecidable | REVIEW, always - a coin flip for a careful human too |
| > 36 m | 0 yes | OUTSIDE |

Two features override a short separation, both verified in the imagery:
`major_crossings` (a motorable road or river cut by the line - a compound is not crossed by
a public road) and `buildings_on_path` (other roofs on the line - a schoolyard is empty
ground, a village is not). Tracks and footpaths are counted in `barrier_crossings` for
diagnosis but deliberately **not** scored: they often run inside a compound.

**Name similarity was removed from scoring.** It produced the only false promotion in the
evaluation - identical village names across a road (#67). Every anganwadi in a village
repeats the village name.

**Open data that was checked and rejected.** OSM has **2** `barrier` ways in the whole
district, so compound walls cannot come from OSM; and at Esri z18 (0.565 m/px) walls are not
resolvable on rural schools. What *is* visible, and what a human actually judges on, is the
open compacted yard. `data/landuse.gpkg` (406 polygons: 210 farmland, 157 residential) and
`data/places.gpkg` (65 villages) were fetched for the "is this a field?" guard but are not
wired into scoring yet.

**Caveat that matters.** The 25 m / 36 m thresholds were read off these same 53 pairs, so
the precision/recall above are in-sample and optimistic. The AUC comparison is fair - the
old pipeline was tuned against invariants, never against these labels - but a clean estimate
needs a fresh held-out set. Adjudicating the remaining 126 chips in
`scratchpad/labelset/` is the cheapest next win.

**Also unresolved:** of the 9 pairs a careful human could not decide, only 4 are routed to
review; the other 5 get a confident verdict they arguably should not.

## 6i. THE CAMPUS VETO - an obsolete rule that was costing 17 points of recall

Found while answering "what is the precision against ground truth", which is exactly the
kind of thing that only surfaces when you measure the **pipeline** rather than a component.

`pipeline.py` carried this rule since the polygon era:

> A campus we could not locate must never produce a confident answer: cap every pair
> belonging to it at review.

Sound when the polygon decided the pair. Since §6g it does not: the relational scorer
claims the two points are close with no barrier between them, and says nothing whatever
about a polygon. An undetected campus is therefore no reason to doubt it - but the veto was
still firing, on all 44 NOT_DETECTED schools.

Measured against `eval/ground_truth_pooled.csv`, the cap demoted **4 true pairs and zero
false ones**:

| separation | score | campus | truth |
|---|---|---|---|
| 5.9 m | 0.99 | NOT_DETECTED | YES |
| 10.5 m | 0.98 | NOT_DETECTED | YES |
| 14.6 m | 0.96 | NOT_DETECTED | YES |
| 24.1 m | 0.77 | NOT_DETECTED | YES |

| | with the veto | **veto scoped to the polygon route** |
|---|---|---|
| precision | 14/14 = 100% | **18/18 = 100%** |
| recall | 14/23 = 60.9% | **18/23 = 78.3%** |
| district CONFIRMED pairs | 73 | **90** |

The fix is a one-line guard: `polygon_decided = model is not None or scorer != "relational"`.
`--scorer legacy` and `--model` still cap (verified: 20 confirmations capped, 101/75/412).

**Documentation error this exposed.** §6g quotes "CONFIRMED recall 78% vs 35%". That was
the scorer measured *in isolation* on `relational_eval.csv`. The pipeline that actually
shipped was running at 60.9%, because of this veto. The two numbers now agree again, but
the lesson stands: quote end-to-end numbers, not component numbers, or the veto hides.

## 6j. THREE NEW MODELS TESTED - and the finding that explains every failure so far

Asked on 2026-12-03 why the project was stuck on SAM 2 + SkyCLIP. Fair question: both were
named in the blueprint before anyone had looked at this data. Three alternatives were
found, downloaded and measured the same day. Total cost: ~750 MB of weights, about four
minutes of compute, no GPU.

### The one-line finding
**School PRESENCE is visually detectable at 0.56 m/px. Campus EXTENT is not.**
That single sentence accounts for SAM's bleed, SkyCLIP's useless veto, the cost-surface
discs, and the 3 residual pair errors. The boundary information is not in the pixels.

### 1. Delineate Anything v2 - REJECTED (measured)
`MykolaL/DelineateAnything`, AGPL-3.0, YOLO11 instance segmentation, trained on FBIS-73M
(73M field instances, 61 countries), resolution-agnostic 0.25-10 m. 125 MB, **0.73 s per
chip on CPU** - against SAM's 3.6 GB and ~15 s.

The architectural fit looked perfect: a compound is a parcel, bounded by the same walls and
hedges as a field, and it emits instance polygons directly. It also promised a
**non-circular** test - the model has never seen our registry points or our labels, so
"same parcel" scored on the 44 adjudicated pairs is honest.

Result (`eval/delineate_eval.csv`):

| | |
|---|---|
| school point falls **inside** a parcel | **8 / 44** |
| anganwadi point inside a parcel | 9 / 44 |
| median gap, school point to nearest parcel | 4.2 m |
| "same parcel" precision | 4/4 = 100% |
| **"same parcel" recall** | **4/23 = 17.4%** |
| **accuracy** | **56.8%** (always-say-different scores 52%) |
| relational scorer, same 44 pairs | 100% / 78.3% / 88.6% |

It is a *field* model. On rural chips it draws beautiful crop-field boundaries; in villages
it draws individual rooftops. The school compound - building plus yard inside a wall - is
exactly the structure it skips, and the school point lands in the gaps.

### 2. RemoteCLIP open-vocabulary "school yard" - REJECTED (measured)
`chendelong/RemoteCLIP` ViT-B/32, 605 MB, loads into open_clip with all keys matched. A
drop-in upgrade on the generic CLIP we have been silently falling back to, and the way to
test SegEarth-OV's idea without its mmseg stack: slide 30 m patches, score against text.

Over 4 school chips, ~440 patches each, the class **"a satellite image of a school
playground and open yard" won ZERO patches.** Meanwhile "bare dirt open ground" landed
correctly on actual bare earth and "paved road" on roads - so the land-cover vocabulary
works fine. The failure is specific and it is the whole story: **a school yard looks exactly
like any other patch of bare dirt.** What makes it campus is what stands beside it, not how
it looks. No text prompt can recover that, which is why SkyCLIP never had a chance either.

### 3. UNICEF Giga's recipe, rebuilt on our data - WORKS (measured)
Giga publishes **no trained weights** - it is a training pipeline needing commercial 60 cm
Maxar. But its method is cheap and we have what it needs: positives from a school registry
(545 UDISE points), negatives sampled nearby. Reproduced with a frozen RemoteCLIP backbone
and a linear probe - no fine-tuning, no GPU - on **free Esri tiles**:

| | |
|---|---|
| chips | 150 school / 150 negative (300-800 m away, >250 m from any school) |
| ROC AUC | **0.854** |
| AUPRC | **0.828** (Giga reports >0.96 on fine-tuned ConvNeXt + 60 cm Maxar) |
| accuracy @0.5 | 79.7% |
| cost | 0.22 s/chip |

0.83 AUPRC from a *linear probe on frozen features* is a real signal. Fine-tuning and more
chips would close much of the gap to Giga's 0.96.

### What this means for the project
- **Stop trying to recover the campus boundary from imagery.** Four methods have now failed
  for the same reason, and the reason is the data, not the model.
- **The pair decision - the actual deliverable - does not need a boundary** and already runs
  at 100% precision / 78.3% recall on geometry alone (§6g, §6i).
- The school-ness classifier is the one new asset. Two honest uses:
  1. **Select among candidate campus polygons** - score the crop under each and pick the one
     that looks most like a school. This is the only version of "combine the models" that
     is not three weak signals voting with nothing to tune them against.
  2. **Flag mislocated registry points.** Only 20% of school points fall inside any building
     footprint; a chip that does not look like a school is a point worth re-checking. This
     may be worth more to the state than the co-location answer.
- Higher-resolution imagery (~30 cm) is the only thing that would make compound walls
  resolvable. That is a data purchase, not a model choice.

### Licence warning
Delineate Anything is **AGPL-3.0 on code and weights**. Rejected on merit, so moot - but if
it is ever revisited for a government deliverable, legal review first. RemoteCLIP's repo is
Apache-2.0; its checkpoint licence is not stated on the model page.

### Reproduce
Scratchpad scripts (session-local): `da_smoke.py`, `da_eval.py`, `yard_probe.py`,
`giga_probe.py`. Artifacts kept: `eval/delineate_eval.csv`,
`eval/giga_probe_scores.npy`. `ultralytics` was added to the venv; weights cache in
`models/hf/` (~750 MB, gitignored - **do not commit**).

## 6k. A SCHOOL DETECTOR THAT WORKS - and exactly how far it can be trusted

Giga publishes **no weights** (0 GitHub releases, nothing on HF, no checkpoint dir). So
their recipe was rebuilt on our data, from their own `configs/cnn_configs/convnext_small.yaml`.

| Giga | here |
|---|---|
| ConvNeXt-Small, ImageNet-pretrained, 300x300 m chips | same |
| Adam 1e-5, ReduceLROnPlateau, label smoothing 0.1, patience 7, AUPRC/F2 | same |
| 60 cm Maxar (commercial) | **free Esri z18, ~0.56 m/px** |
| full fine-tune, GPU | **last stage + head, CPU, 43 min** |

Data: all 545 UDISE points as positives, 545 negatives sampled 350-1200 m away and >300 m
from any school. 75/15/10 split; the test set drove neither training nor early stopping.
Converged at epoch 18 (val AUPRC 0.946), early-stopped at 25. `models/giga_convnext_small.pt`.

### Headline, and the correction to it
| | AUPRC | ROC AUC |
|---|---|---|
| held-out test, easy negatives | **0.922** | 0.938 |
| held-out test, **built-up non-schools** | 0.227 (chance 0.074) | **0.778** |
| *contaminated: all 545 schools vs built-up* | *0.827* | *0.883* |

**Two traps, both fallen into and both caught.**

1. **Easy negatives flatter the model.** The sampled negatives average **9 buildings per
   chip against 114 for schools**, 16% are completely empty, and only 33% have >=20
   buildings (vs 93% of school chips). So AUPRC against them substantially measures
   "built-up vs field". 600 **hard negatives** were built to fix this: >=50 buildings in
   the chip, >300 m from any school. It took 4,085 samples to find 600, which is itself a
   finding - schools and villages nearly coincide here.
2. **Scoring all 545 schools includes the 419 it trained on.** Mean score **0.950 for
   trained-on schools vs 0.834 held-out** - plain memorisation. Any metric over all 545 is
   inflated. Only the 48 held-out schools are honest, so the CIs are wide.

AUPRC is not comparable across those rows (48 vs 600 makes chance 0.074). **ROC AUC is:
0.883 -> 0.778.**

### What it can and cannot do
- **CAN**: tell school-like ground from empty land (AUPRC 0.922). This is the easy axis.
- **CANNOT**: tell a school from any other built-up place - **62% of built-up non-schools
  score >0.5**. The top false positives are ordinary dense housing (see
  `scratchpad/giga_false_positives.png`). **Do not use this to discover unmapped schools.**

### The deliverable: `eval/suspect_school_points.csv`
All 545 registry points ranked by school-likeness. Valid *because* it only needs the easy
axis - a registry point in a bare field is wrong whether or not the model could tell a
school from a temple.

4 points below 0.2, 5 below 0.3, 12 below 0.5. The bottom four, confirmed by eye:

| school | score | what the imagery shows |
|---|---|---|
| Z.P.P.SCHOOL JADHAVMALA | 0.111 | open farmland |
| CHATRAPATI SHIVAJI MADHAYMIK VIDYALAYA KAPURWADI | 0.162 | scrub / riverbed |
| RAU ENGLISH MEDIUM SCHOOL KARJUNE KHARE | 0.177 | crop fields |
| Z.P.P.SCHOOL MANJARSUMBA | 0.180 | bare field |

This matters beyond tidiness: only 20% of school points fall inside any building footprint,
and every co-location decision rests on point accuracy. A wrong point is an error no scorer
can recover from.

Spotted free: **PANDIT NEHARU VIDYALAYA (27261500401)** and **PANDIT NEHARU HINDI VIDYALAYA
(27261500405)** sit 15 m apart - two UDISE codes on one coordinate. Shared campus or
duplicate; worth a look.

### Next, if resumed
- More chips and a full fine-tune would close the memorisation gap; 1,090 is small.
- Train *against the hard negatives* rather than only evaluating on them - that is the only
  way to lift the 0.778.
- Threshold: F2 peaks at **0.27**, not 0.5. Never assume 0.5 for this model.

### Artifacts
`models/giga_convnext_small.pt`, `models/giga_chips.npz` (1,090), `models/hard_negatives.npz`
(600), `eval/suspect_school_points.csv`, `eval/giga_all_scores.npy`, `eval/hard_neg_scores.npy`.
Scratchpad: `chip_chunk.py`, `hard_neg.py`, `giga_train.py`, `giga_apply.py`, `hard_eval.py`.
**`models/` is ~1 GB of weights and chips - do not commit.**

> Chip extraction must stay chunked in separate processes: the single-process version
> reached **9.2 GB** after 32 minutes and wrote nothing. Chunked it runs 60 chips in 14 s
> and is restartable.

## 6l. FOUR GATE TESTS ON THE "PROPOSE THEN CLASSIFY" ARCHITECTURE - all negative

The proposal (user's, and a good one): use Delineate Anything to carve the scene into
parcels, use a school classifier to recognise the school, and assemble the campus from the
parcels the classifier likes. Region-proposal + classifier is a sound, standard design and
it uses each model for what it is good at. **It does not survive contact with this data.**
Four cheap gate tests, each run BEFORE building the thing it gates. Total ~1 hour.

### Gate 1 - yard prompts for SAM (implemented, unmeasurable)
Every positive SAM prompt this repo ever produced sat on a building: the registry point
and roof poles-of-inaccessibility. SAM is class-agnostic, so prompted on a roof it returns
a roof - that is *why* the campus kept collapsing to one building. `prompts.yard_points()`
now samples the open ground in an annulus round the anchor and keeps patches that are bare
(low excess-green) and smooth (low local texture); `premises.build` fetches the chip before
prompting so the pixels are available. `--ablate yard_prompts` turns it off.

Measured on 14 schools, sam2-hiera-small, same schools both arms: **11 of 14 polygons
changed**, some doubling (3,086 -> 5,592 m²), some halving (2,187 -> 763 m²). Median area
2,614 -> 2,237 m². **Whether that is better is unknown and unknowable here** - 4 usable
ground-truth polygons. Code is kept and OFF by default is NOT set; it only fires under
`--imagery`, which is not the default path.

### Gate 2 - can Delineate's parcels tessellate? NO (17.9%)
A campus can only be assembled from parcels if parcels cover the ground. 25 school chips:

| | median |
|---|---|
| parcels per chip | 274 |
| fraction of the chip inside any parcel | 21.0% |
| fraction of OPEN GROUND inside a parcel | 21.0% |
| **...within 50 m of the school point (the yard)** | **17.9%** |

24 of 25 chips below 40%. Delineate emits **sparse detections** - roofs and fields - and
leaves everything between them as gap. The yard is in the gap. Same fact as the earlier
containment failure (school point inside a parcel in 8/44), seen from the other side.
A tessellating proposer (SLIC, or SAM's automatic mask generator) would be needed instead.

### Gate 3 - can the 300 m detector score campus-sized crops? NO
20 schools, crop centred ON the school vs 310 m away:

| crop | on-school | off-school | correctly separated |
|---|---|---|---|
| **50 m** | 0.475 | 0.435 | **40% - worse than chance** |
| 80 m | 0.599 | 0.484 | 70% |
| 120 m | 0.836 | 0.438 | 75% |
| 300 m (its training size) | 0.930 | 0.447 | 75% |

It works at >=120 m. A rural campus is 40-80 m across and a greedy merge operates on
10-60 m regions - exactly where the scorer is at chance. **The assembler would have had no
gradient to climb.**

### Gate 4 - retrain the scorer AT campus scale: 0.767, too weak
Hypothesis: gate 3 is a scale mismatch, not an information limit. 545 chips at **70 m**
centred on school points vs 545 centred on dwelling-sized footprints (25-120 m²) >200 m
from any school - both classes contain a building, so the only difference is which.

**Held-out ROC AUC 0.767, AUPRC 0.791, accuracy 70.6%** (val peaked 0.878 -> overfitting on
1,090 chips; 163 held-out chips, wide CIs). `models/school_70m.pt`.

The hypothesis was **partly right**: 0.767 against 0.50 at 50 m is real, so the campus does
carry *some* visual signature. But a greedy merge makes 20-40 sequential decisions and a
70%-reliable scorer compounds error. Pre-registered bands were >0.85 build / 0.70-0.85 weak
/ <0.70 dead. This landed in the middle band.

### Decision: the assembler was NOT built
1. **It could not be validated.** 4 usable ground-truth polygons. Shipping a polygon
   checked only by eye is exactly how the §6h cost-surface campus got in and had to be
   reverted the same day.
2. **The deliverable does not need it.** Co-location is 100% precision / 78.3% recall with
   no boundary, and point-in-polygon measures *worse* (AUC 0.786 vs 0.994).
3. Hours of work driven by a 0.767 scorer, for a display polygon.

### The finding, now from four more angles
**School presence is visible at 0.56 m/px; campus extent is not.** Gates 2-4 are three
independent confirmations. The blocker is imagery resolution (a compound wall is sub-pixel;
OSM has 2 barrier ways in the district), not model choice. Six methods have now failed for
this one reason - see also §6h, §6j.

### If resumed, in this order
1. **Adjudicate ~250 more pairs** (have 53). Unblocks honest thresholds, real CIs, and a
   pair classifier. This is the only cheap thing left that moves the actual deliverable.
2. ~30 cm imagery. The sole step change; procurement, not modelling.
3. Cadastral parcel polygons (Bhu-Naksha / village revenue maps). Would solve it exactly -
   those ARE legal premises boundaries. Ruled out as government data, noted in case that
   changes.

### Artifacts
`models/school_70m.pt`, `models/chips_small/` (1,090 at 70 m), `out_sam_roof/`,
`out_sam_yard/`. Scratchpad: `da_coverage.py`, `crop_sanity.py`, `small_chips.py`,
`small_train.py`, `pair_chips.py`, `pair_clf.py`.

## 7. Commands
```
geoai-coloc inspect Location_Data/School_Location.shp
geoai-coloc lite --schools Location_Data/School_Location.shp --anganwadis Location_Data/Anganwadi_Location.shp --out out_lite
geoai-coloc fetch --schools Location_Data/School_Location.shp --nurseries Location_Data/Anganwadi_Location.shp --out data/
geoai-coloc run --schools Location_Data/School_Location.shp --nurseries Location_Data/Anganwadi_Location.shp \
  --school-id-col udise_code --school-name-col school_nam --nursery-id-col awc_code --nursery-name-col awc_name \
  --roads data/roads.gpkg --buildings data/buildings.gpkg --osm-schools data/osm_schools.gpkg \
  --landuse data/landuse.gpkg --no-vision --segment-all --out out_grow/
geoai-coloc run ... --campus core --out out_campuscore/    # the §6h campus baseline
geoai-coloc run ... --scorer legacy --out out_all/         # the §6g scorer baseline
geoai-coloc train --features out_full/pair_features.csv --labels labels.csv --out model.joblib
geoai-coloc run ... --model model.joblib --out out_model/

# measure one accuracy item by turning it off (repeatable):
geoai-coloc run ... --ablate road_barrier --ablate names --out out_abl/
```

## 8. Rules
- Keep the 4-stage design and the 7 feature names (models depend on them).
- Data is government/confidential: don't upload it anywhere or commit it to a public repo.
- Update this file's §3 and §5 at the end of each session.
