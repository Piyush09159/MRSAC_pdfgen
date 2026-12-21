import json
from geoai_colocation.report import build_view_model, write_map


def _vm():
    schools = [{"id": "S1", "name": "ZP School Rampur", "lat": 18.5, "lon": 73.8},
               {"id": "S2", "name": "GPS Shivaji Nagar", "lat": 18.51, "lon": 73.81}]
    aws = [{"id": "A1", "name": "AWC Rampur", "lat": 18.5001, "lon": 73.8001},
           {"id": "A2", "name": "AWC Ward 4", "lat": 18.5009, "lon": 73.8009},
           {"id": "A3", "name": "AWC Far </script>", "lat": 18.6, "lon": 73.9}]
    pairs = [{"school_id": "S1", "nursery_id": "A1", "prob": 0.93, "status": "CONFIRMED_INSIDE", "dist_m": 0.0},
             {"school_id": "S2", "nursery_id": "A1", "prob": 0.10, "status": "OUTSIDE_SEPARATE", "dist_m": 150.0},
             {"school_id": "S1", "nursery_id": "A2", "prob": 0.6, "status": "NEEDS_QA_REVIEW", "dist_m": float("nan")}]
    prem = [{"type": "Feature", "properties": {"school_id": "S1"},
             "geometry": {"type": "Polygon", "coordinates": [[[73.7998, 18.4998], [73.8003, 18.4998],
                                                              [73.8003, 18.5003], [73.7998, 18.4998]]]}}]
    return build_view_model(schools, aws, pairs, prem)


def test_view_model():
    vm = _vm()
    a = {x["id"]: x for x in vm["anganwadis"]}
    assert a["A1"]["status"] == "CONFIRMED_INSIDE" and a["A1"]["school_id"] == "S1"   # best pair wins
    assert a["A2"]["status"] == "NEEDS_QA_REVIEW" and a["A2"]["dist_m"] is None      # NaN cleaned
    assert a["A3"]["status"] == "NO_SCHOOL_NEARBY"
    s = {x["id"]: x for x in vm["schools"]}
    assert s["S1"]["inside"] == ["A1"] and s["S1"]["review"] == ["A2"] and s["S2"]["inside"] == []
    assert vm["counts"]["CONFIRMED_INSIDE"] == 1 and vm["counts"]["schools_with_inside"] == 1


def test_write_map(tmp_path):
    p = write_map(tmp_path / "map.html", _vm())
    html = p.read_text()
    assert "AWC Far <\\/script>" in html and "__DATA__" not in html
    assert "coloc_labels" in html and "labels.csv" in html and "data-qa" in html
    # the UI is a function so the server can feed it fetched data; the static export
    # bootstraps it with the view model inlined
    assert "function startApp(D){" in html and "__BOOTSTRAP__" not in html
    data = html.split("\nstartApp(", 1)[1].rsplit(");", 1)[0]
    vm = json.loads(data.replace("<\\/", "</"))
    assert vm["counts"]["CONFIRMED_INSIDE"] == 1
