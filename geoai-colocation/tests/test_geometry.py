import pytest
shapely = pytest.importorskip("shapely")

from geoai_colocation.chip import ChipGeometry
from geoai_colocation.config import Config


def test_prompts_and_assembly():
    from shapely.geometry import LineString, Point, box
    from geoai_colocation.postprocess import assemble_premises, fallback_polygon
    from geoai_colocation.prompts import build_prompts

    cfg = Config()
    school = Point(0, 0)
    chip = ChipGeometry.centered(0, 0, 300, 0.5)
    roof = box(-10, -10, 10, 10)
    far_roof = box(80, 80, 90, 90)
    road = LineString([(-140, 40), (140, 40)])
    ps = build_prompts(school, chip, [roof, far_roof], [road], cfg)
    assert ps.labels[0] == 1 and tuple(ps.points[0]) == (300.0, 300.0)
    assert (ps.labels == 1).sum() == 2           # school point + roof pole
    assert (ps.labels == 0).sum() >= 15          # road samples + far roof
    assert ps.school_buildings == [roof]

    mask_poly = box(-30, -30, 30, 60)            # bleeds across the road at y=40
    prem = assemble_premises(mask_poly, [roof], [road], school, cfg)
    assert prem.contains(school) and prem.bounds[3] <= 40 - cfg.road_half_width_m + 1e-6
    fb, method = fallback_polygon([roof], school, [road], cfg)
    assert method == "building_buffer" and fb.area > roof.area

    from geoai_colocation.postprocess import building_cluster_polygon
    adj_roof = box(15, -5, 25, 5)               # 5 m gap from roof (<= 8 m cluster gap)
    across_road = box(-5, 45, 5, 55)            # across road at y=40
    cl_poly, cl_method, cl_bldgs = building_cluster_polygon(
        school, [roof, adj_roof, across_road], [road], cfg)
    assert cl_method == "building_cluster"
    assert len(cl_bldgs) == 2 and across_road not in cl_bldgs
    assert cl_poly.contains(adj_roof.centroid)
