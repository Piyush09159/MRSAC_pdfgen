import json
import time

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient            # noqa: E402

from geoai_colocation.config import Config           # noqa: E402
from geoai_colocation.server import RunState, create_app  # noqa: E402
from geoai_colocation.sources import (ApiSource, SourceError,  # noqa: E402
                                      build_source, normalise)


# ---------------------------------------------------------------- sources
def test_normalise_maps_and_filters():
    recs = [
        {"code": 1, "nm": "School A", "y": "18.5", "x": "73.8"},
        {"code": 2.0, "nm": "School B", "y": 18.6, "x": 73.9},
        {"code": 3, "nm": "no coords", "y": None, "x": 73.9},
        {"code": 4, "nm": "null island", "y": 0, "x": 0},
        {"code": 5, "nm": "off globe", "y": 999, "x": 73.9},
        {"code": 1, "nm": "duplicate id", "y": 18.7, "x": 73.7},
    ]
    out = normalise(recs, {"id": "code", "name": "nm", "lat": "y", "lon": "x"}, "schools")
    assert [r["id"] for r in out] == ["1", "2"]      # floats lose .0, junk dropped, id unique
    assert out[0]["lat"] == 18.5 and out[0]["lon"] == 73.8
    assert out[1]["name"] == "School B"


def test_normalise_nested_paths():
    recs = [{"id": "s1", "name": "X", "loc": {"coords": {"lat": 18.5, "lon": 73.8}}}]
    out = normalise(recs, {"id": "id", "name": "name",
                           "lat": "loc.coords.lat", "lon": "loc.coords.lon"}, "schools")
    assert out[0]["lat"] == 18.5


def test_normalise_rejects_all_bad():
    with pytest.raises(SourceError):
        normalise([{"id": 1}], {"id": "id", "name": "n", "lat": "a", "lon": "b"}, "schools")


def test_build_source_validates_kind():
    with pytest.raises(SourceError):
        build_source({"kind": "carrier-pigeon", "schools": "a", "anganwadis": "b"})
    s = build_source({"kind": "api", "schools": "http://x/s", "anganwadis": "http://x/a",
                      "school_mapping": {"id": "udise"}})
    assert isinstance(s, ApiSource) and s.school_mapping["id"] == "udise"
    assert s.school_mapping["lat"] == "lat"          # defaults fill the rest


def test_api_source_extracts_wrapped_arrays():
    s = ApiSource("http://x/s", "http://x/a", records_path="data.items")
    assert s._extract({"data": {"items": [{"a": 1}]}}) == [{"a": 1}]
    s2 = ApiSource("http://x/s", "http://x/a")
    assert s2._extract([{"a": 1}]) == [{"a": 1}]
    assert s2._extract({"results": [{"a": 1}]}) == [{"a": 1}]   # single unlabelled array
    with pytest.raises(SourceError):
        s2._extract("not json array")


# ---------------------------------------------------------------- server
class _FakeSource:
    kind = "fake"

    def __init__(self, schools, aws):
        self._s, self._a = schools, aws

    def load(self):
        return self._s, self._a

    def describe(self):
        return {"kind": self.kind, "schools": "fake", "anganwadis": "fake"}


def _state(tmp_path):
    schools = [{"id": "S1", "name": "ZP School Rampur", "lat": 18.5000, "lon": 73.8000},
               {"id": "S2", "name": "ZP School Faraway", "lat": 18.9000, "lon": 74.4000}]
    aws = [{"id": "A1", "name": "Rampur", "lat": 18.50005, "lon": 73.80005},   # ~7 m
           {"id": "A2", "name": "Elsewhere", "lat": 18.7000, "lon": 74.0000}]  # far
    return RunState(_FakeSource(schools, aws), Config(), tmp_path / "labels.csv")


def _run_and_wait(c):
    assert c.post("/api/run", json={"mode": "lite"}).status_code == 200
    for _ in range(100):
        j = c.get("/api/run/status").json()
        if j["state"] != "running":
            return j
        time.sleep(0.1)
    raise AssertionError("run did not finish")


def test_run_and_results(tmp_path):
    c = TestClient(create_app(_state(tmp_path)))
    assert c.get("/api/health").json()["has_results"] is False
    assert c.get("/api/results").status_code == 404      # nothing scored yet

    job = _run_and_wait(c)
    assert job["state"] == "done", job.get("error")

    vm = c.get("/api/results").json()
    assert vm["counts"]["schools"] == 2 and vm["counts"]["anganwadis"] == 2
    a = {x["id"]: x for x in vm["anganwadis"]}
    assert a["A1"]["status"] == "CONFIRMED_INSIDE"       # 7 m from its school
    assert a["A2"]["status"] == "NO_SCHOOL_NEARBY"

    assert c.get("/api/health").json()["has_results"] is True


def test_list_endpoints_filter_and_page(tmp_path):
    c = TestClient(create_app(_state(tmp_path)))
    _run_and_wait(c)

    s = c.get("/api/schools", params={"q": "rampur"}).json()
    assert s["total"] == 1 and s["items"][0]["id"] == "S1"
    assert c.get("/api/schools", params={"has_inside": True}).json()["total"] == 1

    a = c.get("/api/anganwadis", params={"status": "NO_SCHOOL_NEARBY"}).json()
    assert [x["id"] for x in a["items"]] == ["A2"]

    page = c.get("/api/anganwadis", params={"limit": 1, "offset": 1}).json()
    assert page["total"] == 2 and len(page["items"]) == 1

    pairs = c.get("/api/pairs", params={"school_id": "S1"}).json()
    assert pairs["total"] == 1 and pairs["items"][0]["nursery_id"] == "A1"
    # NaN must survive the JSON trip as null, not crash the encoder
    assert "dist_to_building_m" in pairs["items"][0]


def test_labels_roundtrip_and_persist(tmp_path):
    state = _state(tmp_path)
    c = TestClient(create_app(state))
    assert c.post("/api/labels", json={"school_id": "S1", "nursery_id": "A1",
                                       "label": 1}).json()["count"] == 1
    assert c.post("/api/labels", json={"school_id": "S2", "nursery_id": "A2",
                                       "label": 0}).json()["count"] == 2
    csv_text = c.get("/api/labels.csv").text
    assert csv_text.splitlines()[0] == "school_id,nursery_id,label"
    assert "S1,A1,1" in csv_text and "S2,A2,0" in csv_text

    # clearing a label removes it
    assert c.post("/api/labels", json={"school_id": "S1", "nursery_id": "A1",
                                       "label": None}).json()["count"] == 1
    assert c.post("/api/labels", json={"school_id": "S1", "nursery_id": "A1",
                                       "label": 7}).status_code == 400
    assert c.post("/api/labels", json={"school_id": "S1"}).status_code == 400

    # a fresh state reads them back off disk
    again = RunState(None, Config(), tmp_path / "labels.csv")
    assert len(again.labels) == 1


def test_source_switch_is_validated(tmp_path):
    c = TestClient(create_app(_state(tmp_path)))
    assert c.post("/api/source", json={"kind": "nope"}).status_code == 400
    r = c.post("/api/source", json={"kind": "api", "schools": "http://h/s",
                                    "anganwadis": "http://h/a",
                                    "school_mapping": {"id": "udise_code"}})
    assert r.status_code == 200 and r.json()["source"]["kind"] == "api"
    assert c.get("/api/source").json()["source"]["school_mapping"]["id"] == "udise_code"


def test_gui_is_served_without_inlined_data(tmp_path):
    c = TestClient(create_app(_state(tmp_path)))
    html = c.get("/").text
    assert "function startApp(D){" in html
    assert "__DATA__" not in html and "__BOOTSTRAP__" not in html
    assert 'id="runBtn"' in html and "/api/results" in html
    # labels must reach the server, not just the browser's localStorage
    assert "window.__onLabel" in html and "__seedLabels" in html


def test_favicon_is_served(tmp_path):
    """Browsers request it on every load; a 404 shows up as a console error."""
    c = TestClient(create_app(_state(tmp_path)))
    r = c.get("/favicon.ico")
    assert r.status_code == 200 and "svg" in r.headers["content-type"]


def test_run_reports_source_failure(tmp_path):
    class Boom:
        kind = "boom"

        def load(self):
            raise SourceError("registry API returned 503")

        def describe(self):
            return {"kind": "boom"}

    state = _state(tmp_path)
    state.source = Boom()
    c = TestClient(create_app(state))
    job = _run_and_wait(c)
    assert job["state"] == "error" and "503" in job["error"]
    assert c.get("/api/results").status_code == 404


def test_campus_endpoints(tmp_path):
    """The campus verdict must be reachable from the API, not only drawn on the map."""
    c = TestClient(create_app(_state(tmp_path)))
    assert c.get("/api/campuses").status_code == 404        # nothing scored yet
    _run_and_wait(c)

    allc = c.get("/api/campuses").json()
    assert allc["total"] == 2
    assert {"school_id", "campus_status", "campus_confidence", "method"} <= set(allc["items"][0])

    s = c.get("/api/campuses/summary").json()
    assert s["schools"] == 2 and "by_status" in s and "by_method" in s

    one = c.get("/api/campuses/S1").json()
    assert one["school"]["id"] == "S1"
    assert c.get("/api/campuses/NOPE").status_code == 404

    # filters narrow rather than error
    assert c.get("/api/campuses", params={"q": "rampur"}).json()["total"] <= 2
    assert c.get("/api/campuses", params={"min_conf": 2.0}).json()["total"] == 0
