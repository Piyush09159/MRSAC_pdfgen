"""Boundary-free co-location evidence.

The campus polygon was the decision object for four iterations of this project. Measured
against 53 hand-adjudicated pairs it turned out to be worse than the straight-line distance
it was built on: distance ranks pairs at AUC 0.983, the pipeline's status at 0.893 and its
`is_strictly_inside` flag at 0.786. Growing a boundary from ML roof footprints, in a district
where the registry point is a median 9.3 m (p90 67 m) from the nearest school-scale block,
destroys information rather than adding it.

So the decision is made here instead, from evidence that needs no boundary:

  separation_m        straight-line school point -> anganwadi point. The single best signal.
  major_crossings     motorable roads / rivers cut by that segment. A compound is not
                      crossed by a public road, so this is the one feature that reliably
                      overrides a short distance (see pair #62 and #67 in eval/).
  buildings_on_path   OTHER footprints sitting on the segment. A schoolyard is empty ground;
                      a village is not. Catches the cases where no road is mapped (#82).

`barrier_crossings` counts every mapped line, including tracks and footpaths, which often run
*inside* a compound - it is reported for diagnosis but deliberately not scored.
"""
from __future__ import annotations

from shapely.geometry import LineString

# A compound can contain a track or a footway; it cannot contain a through road or a river.
MAJOR_WAYS = frozenset({
    "motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential",
    "motorway_link", "trunk_link", "primary_link", "secondary_link", "river", "canal",
})


def relational_features(school_xy, nursery_xy, roads=None, roads_index=None,
                        buildings=None, buildings_index=None, corridor_m: float = 4.0,
                        endpoint_tol_m: float = 3.0) -> dict:
    """Evidence for 'same premises' that never needs a campus boundary."""
    seg = LineString([school_xy, nursery_xy])
    out = {
        "separation_m": float(seg.length),
        "barrier_crossings": 0,
        "major_crossings": 0,
        "buildings_on_path": 0,
    }
    if roads is not None and roads_index is not None and seg.length > 0:
        for i in roads_index.query(seg, predicate="intersects"):
            row = roads.iloc[i]
            if not row.geometry.intersects(seg):
                continue
            out["barrier_crossings"] += 1
            if str(getattr(row, "highway", "")) in MAJOR_WAYS:
                out["major_crossings"] += 1
    if buildings is not None and buildings_index is not None and seg.length > 0:
        from shapely.geometry import Point
        a, b = Point(*school_xy), Point(*nursery_xy)
        corridor = seg.buffer(corridor_m)
        n = 0
        for i in buildings_index.query(corridor, predicate="intersects"):
            g = buildings.geometry.iloc[i]
            if not g.intersects(corridor):
                continue
            # the two facilities' own roofs are not obstacles between them
            if g.contains(a) or g.contains(b) or g.distance(a) < endpoint_tol_m \
                    or g.distance(b) < endpoint_tol_m:
                continue
            n += 1
        out["buildings_on_path"] = n
    return out
