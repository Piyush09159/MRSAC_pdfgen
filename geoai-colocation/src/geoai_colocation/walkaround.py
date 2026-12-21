"""Can you walk around it? - a detour test for pairs the straight line condemns.

`relational.py` asks one question: what sits on the segment between the school point and
the anganwadi point. That is the right question for a ROAD - a public road between two
facilities means two compounds, and you cannot un-cross it by walking further. It is the
wrong question for a BUILDING. A schoolyard with a classroom block in the middle of it
puts a roof on the straight line while both points stay inside the same wall, and the
scorer then demotes a true co-location to review for the crime of having a building in it.

So when a building is on the line, ask the better question instead: *is there any way to
get from one point to the other without leaving the block?* Obstacles are the other
buildings and the major ways of `relational.MAJOR_WAYS`. If a road-free route exists and
it is not a long way round, the buildings were furniture, not a boundary, and their
penalty is dropped. If the only route crosses a road, or there is no route at all inside
the window, the buildings stand as evidence and the penalty stays.

How: a 2 m occupancy grid over the pair's bounding box padded by 60 m, Dijkstra with
8-connectivity and no corner-cutting (a diagonal step needs both of its orthogonal
neighbours free, or the path would squeeze through a wall's corner). Roads are widened to
a 4 m band so that no diagonal step can slip between two cell centres of the same line.
The window edge is a wall, which is deliberate: a road clipped at the edge must not become
a stub you can walk around.

Grid, not a visibility graph, for two reasons: it makes the window boundary a wall for
free, and it takes road lines as obstacles without needing their endpoints. The cost is
quantisation - path lengths are accurate to roughly a cell - which is far below the
precision the detour ratio is used at.
"""
from __future__ import annotations

import heapq
import math

import numpy as np
import shapely
from shapely.geometry import Point, box
from shapely.ops import unary_union

from .relational import MAJOR_WAYS

_SQRT2 = math.sqrt(2.0)
_NEIGH = ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
          (-1, -1, _SQRT2), (-1, 1, _SQRT2), (1, -1, _SQRT2), (1, 1, _SQRT2))


def walk_around(school_xy, nursery_xy, roads=None, roads_index=None,
                buildings=None, buildings_index=None, *,
                cell_m: float = 2.0, pad_m: float = 60.0,
                road_half_width_m: float = 2.0, endpoint_tol_m: float = 3.0,
                endpoint_free_m: float = 4.0, max_separation_m: float = 150.0) -> dict:
    """Shortest road-free, building-free walk between the two points.

    Returns ``walk_ok`` (a route exists), ``walk_len_m`` (its length) and
    ``detour_ratio`` (that length over the straight-line separation, >= 1). All three are
    None/False when the pair is further apart than ``max_separation_m``, where the distance
    term has already decided the answer and the grid would only cost time.
    """
    out = {"walk_ok": None, "walk_len_m": None, "detour_ratio": None}
    ax, ay = float(school_xy[0]), float(school_xy[1])
    bx, by = float(nursery_xy[0]), float(nursery_xy[1])
    sep = math.hypot(bx - ax, by - ay)
    if sep > max_separation_m:
        return out
    if sep <= cell_m:                      # same cell: nothing can be between them
        return {"walk_ok": True, "walk_len_m": round(sep, 1), "detour_ratio": 1.0}

    win = box(min(ax, bx) - pad_m, min(ay, by) - pad_m,
              max(ax, bx) + pad_m, max(ay, by) + pad_m)
    a, b = Point(ax, ay), Point(bx, by)

    obstacles = []
    if buildings is not None and buildings_index is not None:
        for i in buildings_index.query(win, predicate="intersects"):
            g = buildings.geometry.iloc[i]
            # the pair's own two roofs are not obstacles between them (same rule as
            # relational.buildings_on_path, or every pair would be walled in at the start)
            if g.contains(a) or g.contains(b) \
                    or g.distance(a) < endpoint_tol_m or g.distance(b) < endpoint_tol_m:
                continue
            obstacles.append(g)
    if roads is not None and roads_index is not None:
        for i in roads_index.query(win, predicate="intersects"):
            row = roads.iloc[i]
            if str(getattr(row, "highway", "")) in MAJOR_WAYS:
                obstacles.append(row.geometry.buffer(road_half_width_m))

    # ---- occupancy grid
    minx, miny, maxx, maxy = win.bounds
    nx = max(2, int(math.ceil((maxx - minx) / cell_m)))
    ny = max(2, int(math.ceil((maxy - miny) / cell_m)))
    xs = minx + (np.arange(nx) + 0.5) * cell_m
    ys = miny + (np.arange(ny) + 0.5) * cell_m
    gx, gy = np.meshgrid(xs, ys, indexing="ij")

    if obstacles:
        blocked = shapely.contains_xy(unary_union(obstacles).intersection(win),
                                      gx.ravel(), gy.ravel()).reshape(nx, ny)
    else:
        blocked = np.zeros((nx, ny), dtype=bool)

    # A point can legitimately sit inside a neighbour's footprint (registry points are a
    # median 4 m from the nearest roof) or inside a road band. Free a small disk around
    # each endpoint, or a correct pair would be unreachable from its own start cell.
    for px, py in ((ax, ay), (bx, by)):
        near = ((gx - px) ** 2 + (gy - py) ** 2) <= endpoint_free_m ** 2
        blocked &= ~near

    si = (int((ax - minx) / cell_m), int((ay - miny) / cell_m))
    ti = (int((bx - minx) / cell_m), int((by - miny) / cell_m))
    si = (min(max(si[0], 0), nx - 1), min(max(si[1], 0), ny - 1))
    ti = (min(max(ti[0], 0), nx - 1), min(max(ti[1], 0), ny - 1))

    length = _dijkstra(blocked, si, ti, nx, ny, cell_m)
    if length is None:
        return {"walk_ok": False, "walk_len_m": None, "detour_ratio": None}
    return {"walk_ok": True, "walk_len_m": round(length, 1),
            "detour_ratio": round(max(1.0, length / sep), 3)}


def _dijkstra(blocked, start, goal, nx, ny, cell_m) -> float | None:
    """8-connected shortest path length in metres, or None if the goal is walled off."""
    if blocked[start] or blocked[goal]:
        return None
    dist = np.full((nx, ny), np.inf)
    dist[start] = 0.0
    seen = np.zeros((nx, ny), dtype=bool)
    heap = [(0.0, start[0], start[1])]
    while heap:
        d, i, j = heapq.heappop(heap)
        if seen[i, j]:
            continue
        seen[i, j] = True
        if (i, j) == goal:
            return d * cell_m
        for di, dj, w in _NEIGH:
            u, v = i + di, j + dj
            if u < 0 or v < 0 or u >= nx or v >= ny or blocked[u, v] or seen[u, v]:
                continue
            # no corner-cutting: a diagonal step may not pass through a wall's corner
            if di and dj and (blocked[i + di, j] or blocked[i, j + dj]):
                continue
            nd = d + w
            if nd < dist[u, v]:
                dist[u, v] = nd
                heapq.heappush(heap, (nd, u, v))
    return None
