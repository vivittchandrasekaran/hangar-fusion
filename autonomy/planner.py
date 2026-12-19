"""Motion and view planning from the sensor-built occupancy map.

Rover  : 8-connected A* on a 2D cost grid (object cells below rover height and
         fixed hangar structure, inflated by footprint + clearance), with
         line-of-sight path shortening. Perimeter and under-object views.
Drone  : straight-line or 3D A* on the inflated occupancy grid with unknown
         space inside the object box treated as blocked; greedy next-best-view
         over object surface cells not yet seen by a dense sensor.
Crane  : serpentine Zivid raster over the object footprint with head heights
         from the measured height map (+ margin where the top is unobserved).
"""
from __future__ import annotations

import heapq

import numpy as np
from scipy import ndimage

SQ2 = np.sqrt(2.0)


# ----------------------------------------------------------------------- 2D A*
def astar2d(blocked, s, g, max_expand=400000):
    """blocked: (X, Y) bool; s, g: cell tuples. Returns list of cells or None."""
    X, Y = blocked.shape
    if blocked[g]:
        return None
    nb = [(1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1), (1, 1, SQ2), (1, -1, SQ2), (-1, 1, SQ2), (-1, -1, SQ2)]
    h = lambda c: np.hypot(c[0] - g[0], c[1] - g[1])
    openq = [(h(s), 0.0, s)]
    came = {s: None}
    cost = {s: 0.0}
    n = 0
    while openq and n < max_expand:
        _, c, cur = heapq.heappop(openq)
        if cur == g:
            path = [cur]
            while came[path[-1]] is not None:
                path.append(came[path[-1]])
            return path[::-1]
        if c > cost[cur]:
            continue
        n += 1
        for dx, dy, w in nb:
            nx, ny = cur[0] + dx, cur[1] + dy
            if 0 <= nx < X and 0 <= ny < Y and not blocked[nx, ny]:
                nc = c + w
                if nc < cost.get((nx, ny), 1e18):
                    cost[(nx, ny)] = nc
                    came[(nx, ny)] = cur
                    heapq.heappush(openq, (nc + h((nx, ny)), nc, (nx, ny)))
    return None


def line_free2d(blocked, a, b):
    n = int(np.ceil(np.hypot(b[0] - a[0], b[1] - a[1]) * 2)) + 1
    xs = np.round(np.linspace(a[0], b[0], n)).astype(int)
    ys = np.round(np.linspace(a[1], b[1], n)).astype(int)
    return not blocked[xs, ys].any()


def shorten(path, free_fn):
    if not path:
        return path
    out = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not free_fn(path[i], path[j]):
            j -= 1
        out.append(path[j])
        i = j
    return out


class RoverPlanner:
    def __init__(self, omap, static_blocked, footprint_r, clearance, height):
        self.m = omap
        self.static = static_blocked
        self.r = footprint_r + clearance
        self.height = height

    def blocked(self):
        m = self.m
        zc = int(np.ceil((self.height + 0.25) / m.res))
        occ = m.occupied[:, :, :zc].any(2)
        b = occ | self.static
        rr = int(np.ceil(self.r / m.res))
        g = np.indices((2 * rr + 1, 2 * rr + 1)) - rr
        disk = np.hypot(g[0], g[1]) * m.res <= self.r
        return ndimage.binary_dilation(b, structure=disk)

    def cell(self, xy):
        c = np.floor((np.asarray(xy[:2]) - self.m.lo[:2]) / self.m.res).astype(int)
        return int(np.clip(c[0], 0, self.m.shape[0] - 1)), int(np.clip(c[1], 0, self.m.shape[1] - 1))

    def xy(self, c):
        return self.m.lo[:2] + (np.asarray(c) + 0.5) * self.m.res

    def plan(self, start_xy, goal_xy, blocked=None):
        b = self.blocked() if blocked is None else blocked
        s, g = self.cell(start_xy), self.cell(goal_xy)
        b = b.copy()
        b[s] = False                                     # robot is where it is
        path = astar2d(b, s, g)
        if path is None:
            return None
        path = shorten(path, lambda a, c: line_free2d(b, a, c))
        return [self.xy(c) for c in path[1:]]


def perimeter_goals(omap, comp, standoff, spacing, blocked2d):
    """Viewpoints on the iso-distance contour around the object's floor projection."""
    foot = comp.any(2)
    if not foot.any():
        return []
    dist = ndimage.distance_transform_edt(~foot) * omap.res
    band = (np.abs(dist - standoff) < omap.res * 0.75) & ~blocked2d
    cells = np.argwhere(band)
    if len(cells) == 0:
        return []
    # order along the contour by angle about the footprint centroid, then thin by spacing
    cen = np.argwhere(foot).mean(0)
    ang = np.arctan2(cells[:, 1] - cen[1], cells[:, 0] - cen[0])
    cells = cells[np.argsort(ang)]
    out, last = [], None
    for c in cells:
        p = omap.lo[:2] + (c + 0.5) * omap.res
        if last is None or np.linalg.norm(p - last) >= spacing:
            # look direction: towards the nearest footprint cell
            out.append(p)
            last = p
    return out


def under_object_goals(omap, comp, spacing, blocked2d, min_clear=1.2):
    """Floor cells beneath overhanging object parts (wings, fuselage belly) the rover can reach."""
    floor = omap.column_floor(comp)
    over = np.isfinite(floor) & (floor > min_clear)
    ok = over & ~blocked2d
    step = max(1, int(round(spacing / omap.res)))
    cells = [c for c in np.argwhere(ok) if c[0] % step == 0 and c[1] % step == 0]
    return [omap.lo[:2] + (np.asarray(c) + 0.5) * omap.res for c in cells]


def order_tour(start, pts):
    """Greedy nearest-neighbour tour."""
    pts = [np.asarray(p) for p in pts]
    out, cur = [], np.asarray(start)
    while pts:
        d = [np.linalg.norm(p - cur) for p in pts]
        i = int(np.argmin(d))
        cur = pts.pop(i)
        out.append(cur)
    return out


# ----------------------------------------------------------------------- 3D
class DronePlanner:
    def __init__(self, omap, clearance, max_alt, obj_box):
        self.m = omap
        self.clear = clearance
        self.max_alt = max_alt
        self.box = obj_box
        self.refresh()

    def refresh(self):
        self.B = self.m.blocked(self.clear, include_unknown_box=self.box)
        self.B[:, :, int(self.max_alt / self.m.res):] = True
        self.B[:, :, : int(np.ceil(0.6 / self.m.res))] = True        # stay > 0.6 m above the floor

    def free(self, p, extra=None):
        i = self.m.index(np.asarray(p)[None])[0]
        if not self.m.inside(i[None])[0]:
            return False
        if extra is not None and extra(p):
            return False
        return not self.B[tuple(i)]

    def line_free(self, a, b, extra=None):
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = int(np.ceil(np.linalg.norm(b - a) / (self.m.res * 0.5))) + 2
        pts = a + np.linspace(0, 1, n)[:, None] * (b - a)
        idx = self.m.index(pts)
        if not self.m.inside(idx).all():
            return False
        if extra is not None and any(extra(p) for p in pts[:: max(1, n // 20)]):
            return False
        return not self.B[tuple(idx.T)].any()

    def plan(self, a, b, extra=None, max_expand=150000):
        if self.line_free(a, b, extra):
            return [np.asarray(b, float)]
        # 3D A* on a 2x coarser lattice
        k = 2
        Bc = self.B[::k, ::k, ::k]
        if extra is not None:
            Bc = Bc.copy()
        res = self.m.res * k
        to_c = lambda p: tuple(np.clip(np.floor((np.asarray(p) - self.m.lo) / res).astype(int), 0,
                                       np.array(Bc.shape) - 1))
        to_p = lambda c: self.m.lo + (np.asarray(c) + 0.5) * res
        s, g = to_c(a), to_c(b)
        nbs = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)]
        h = lambda c: np.sqrt((c[0] - g[0]) ** 2 + (c[1] - g[1]) ** 2 + (c[2] - g[2]) ** 2)
        openq = [(h(s), 0.0, s)]
        came, cost, n = {s: None}, {s: 0.0}, 0
        while openq and n < max_expand:
            _, c, cur = heapq.heappop(openq)
            if cur == g:
                path = [cur]
                while came[path[-1]] is not None:
                    path.append(came[path[-1]])
                pts = [to_p(q) for q in path[::-1]]
                pts[0], pts[-1] = np.asarray(a, float), np.asarray(b, float)
                sh = shorten(pts, lambda u, v: self.line_free(u, v, extra))
                return sh[1:]
            if c > cost[cur]:
                continue
            n += 1
            for d in nbs:
                q = (cur[0] + d[0], cur[1] + d[1], cur[2] + d[2])
                if min(q) < 0 or q[0] >= Bc.shape[0] or q[1] >= Bc.shape[1] or q[2] >= Bc.shape[2]:
                    continue
                if Bc[q] and q != g:
                    continue
                if extra is not None and extra(to_p(q)):
                    continue
                nc = c + np.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)
                if nc < cost.get(q, 1e18):
                    cost[q] = nc
                    came[q] = cur
                    heapq.heappush(openq, (nc + h(q), nc, q))
        return None


def surface_cells(omap, comp):
    """Object surface cells (occupied, touching non-object) with outward normals."""
    surf = comp & ~ndimage.binary_erosion(comp)
    sm = ndimage.gaussian_filter(comp.astype(np.float32), 1.0)
    gx, gy, gz = np.gradient(sm)
    idx = np.argwhere(surf)
    n = -np.stack([gx[surf], gy[surf], gz[surf]], 1)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    return idx, omap.centers(idx), n


def camera_axis(yaw, pitch_down):
    return np.array([np.cos(pitch_down) * np.cos(yaw), np.cos(pitch_down) * np.sin(yaw), -np.sin(pitch_down)])


def view_gain(cam_p, axis, pts, nrm, need, hfov, vfov, rng=(0.6, 4.5), occl=None):
    """Number of needed surface cells inside the frustum, in range and facing the camera."""
    v = pts - cam_p
    d = np.linalg.norm(v, axis=1)
    u = v / (d[:, None] + 1e-9)
    cos_ax = u @ axis
    ok = need & (d > rng[0]) & (d < rng[1]) & (cos_ax > np.cos(np.radians(min(hfov, vfov) / 2)))
    ok &= np.einsum("ij,ij->i", nrm, -u) > 0.35
    if occl is not None and ok.any():
        ok[ok] = occl(cam_p, pts[ok])
    return ok


def drone_candidates(pts, nrm, standoff, pitch_down, max_alt, step=6):
    """One candidate per sampled surface cell: camera on the surface normal side, facing it."""
    out = []
    sel = np.arange(0, len(pts), step)
    for i in sel:
        n = nrm[i]
        yaw = np.arctan2(-n[1], -n[0]) if np.hypot(n[0], n[1]) > 0.2 else 0.0
        for dyaw in ((0.0,) if np.hypot(n[0], n[1]) > 0.2 else (0.0, np.pi / 2, np.pi, -np.pi / 2)):
            ax = camera_axis(yaw + dyaw, pitch_down)
            p = pts[i] - standoff * ax
            if 0.8 < p[2] < max_alt:
                out.append((p, yaw + dyaw))
    return out


# ----------------------------------------------------------------------- crane
def crane_raster(omap, comp, top_known, footprint_xy, overlap, standoff, lens_offset, unknown_margin,
                 head_r, z_limits):
    """Serpentine lanes along x (bridge axis). Returns list of lanes; each lane is a list of
    (x, y, head_z) capture positions."""
    H = omap.heightmap(comp)
    foot = np.isfinite(H)
    if not foot.any():
        return []
    Hm = np.where(foot, H + np.where(top_known, 0.0, unknown_margin), -np.inf)
    fx, fy = footprint_xy
    sx, sy = fx * (1 - overlap), fy * (1 - overlap)
    cells = np.argwhere(foot)
    lo = omap.lo[:2] + cells.min(0) * omap.res
    hi = omap.lo[:2] + (cells.max(0) + 1) * omap.res
    # max height under head + footprint, dilated by head radius
    r = int(np.ceil((max(fx, fy) / 2 + head_r) / omap.res))
    Hd = ndimage.maximum_filter(np.where(foot, Hm, -1e9), size=2 * r + 1)
    footd = ndimage.binary_dilation(foot, iterations=int(np.ceil(0.3 / omap.res)))
    lanes = []
    ys = np.arange(lo[1] + sy / 2, hi[1] - sy / 2 + sy, sy)
    for li, y in enumerate(ys):
        xs = np.arange(lo[0] + sx / 2, hi[0] - sx / 2 + sx, sx)
        lane = []
        for x in xs:
            c = np.floor((np.array([x, y]) - omap.lo[:2]) / omap.res).astype(int)
            # footprint has object cells?
            cx0 = max(c[0] - int(fx / 2 / omap.res), 0)
            cx1 = c[0] + int(fx / 2 / omap.res) + 1
            cy0 = max(c[1] - int(fy / 2 / omap.res), 0)
            cy1 = c[1] + int(fy / 2 / omap.res) + 1
            # object must lie under the central half of the footprint (no captures of bare floor)
            qx, qy = max(1, int(fx / 4 / omap.res)), max(1, int(fy / 4 / omap.res))
            if not foot[max(c[0] - qx, 0):c[0] + qx + 1, max(c[1] - qy, 0):c[1] + qy + 1].any():
                continue
            hz = Hd[c[0], c[1]] + standoff + lens_offset
            if hz > z_limits[1]:
                continue                        # surface too high for the hoist range: skip, never clip
            hz = float(max(hz, z_limits[0]))
            lane.append((float(x), float(y), hz))
        if lane:
            lanes.append(lane if li % 2 == 0 else lane[::-1])
    return lanes
