"""Coarse 3D occupancy map of the hangar interior built only from sensor data.

Cells: log-odds score (int16). Rays carve free space, endpoints that are not
explained by the known hangar add occupancy. The known hangar structure is a
static mask. The map drives exploration, path planning (rover / drone / crane
clearance), the crane height map and the object bounding box for cropping.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

HIT, MISS, OCC_T, FREE_T, CLAMP = 3, -1, 3, -2, 30


class OccupancyMap:
    def __init__(self, hangar, res=0.25, lo=(-40.0, -36.0, 0.0), hi=(40.0, 36.0, 20.0)):
        self.res = res
        self.lo = np.array(lo, float)
        self.shape = tuple(np.round((np.array(hi) - self.lo) / res).astype(int))
        self.score = np.zeros(self.shape, np.int16)
        self.seen = np.zeros(self.shape, bool)
        # static mask: cells occupied by the known hangar (never object)
        c = self.centers(np.indices(self.shape).reshape(3, -1).T)
        d = hangar.distance(c).reshape(self.shape)
        self.hangar = d < res * 0.9

    # ----------------------------------------------------------------- indexing
    def index(self, pts):
        return np.floor((pts - self.lo) / self.res).astype(int)

    def centers(self, idx):
        return self.lo + (np.asarray(idx) + 0.5) * self.res

    def inside(self, idx):
        return np.all((idx >= 0) & (idx < self.shape), axis=1)

    # ----------------------------------------------------------------- update
    def integrate(self, origin, pts, object_mask, max_carve=40.0):
        """origin: sensor position (world); pts: world points; object_mask: True where the
        point is NOT explained by the known hangar (candidate object surface)."""
        if len(pts) == 0:
            return
        origin = np.asarray(origin, float)
        v = pts - origin
        L = np.linalg.norm(v, axis=1)
        keep = L > 0.2
        v, L, pts, object_mask = v[keep], L[keep], pts[keep], object_mask[keep]
        u = v / L[:, None]
        step = self.res * 0.7
        n = np.minimum(np.floor((L - self.res) / step), max_carve / step).astype(int)
        n = np.maximum(n, 0)
        tot = n.sum()
        if tot:
            ray = np.repeat(np.arange(len(L)), n)
            k = np.arange(tot) - np.repeat(np.cumsum(n) - n, n)
            s = origin + u[ray] * (k[:, None] * step + step * 0.5)
            idx = self.index(s)
            idx = idx[self.inside(idx)]
            flat = np.unique(np.ravel_multi_index(idx.T, self.shape))
            sc = self.score.reshape(-1)
            sc[flat] = np.maximum(sc[flat] + MISS, -CLAMP)
            self.seen.reshape(-1)[flat] = True
        idx = self.index(pts[object_mask])
        idx = idx[self.inside(idx)]
        if len(idx):
            flat, cnt = np.unique(np.ravel_multi_index(idx.T, self.shape), return_counts=True)
            sc = self.score.reshape(-1)
            sc[flat] = np.minimum(sc[flat] + HIT * np.minimum(cnt, 3), CLAMP)
            self.seen.reshape(-1)[flat] = True

    # ----------------------------------------------------------------- queries
    @property
    def occupied(self):
        return (self.score >= OCC_T) & ~self.hangar

    @property
    def free(self):
        return self.seen & (self.score <= FREE_T)

    @property
    def unknown(self):
        return ~self.seen & ~self.hangar

    def object_component(self, min_cells=30):
        """Largest connected cluster of occupied cells (the unknown object)."""
        occ = ndimage.binary_closing(self.occupied, iterations=1) & ~self.hangar
        lab, n = ndimage.label(occ, structure=np.ones((3, 3, 3)))
        if n == 0:
            return np.zeros(self.shape, bool)
        sizes = ndimage.sum(occ, lab, index=np.arange(1, n + 1))
        keep = np.zeros(self.shape, bool)
        big = np.argmax(sizes) + 1
        keep |= lab == big
        # also keep secondary clusters close to the main one (detached parts, e.g. gear)
        main = ndimage.binary_dilation(keep, iterations=8)
        for i in np.where(sizes >= min_cells)[0] + 1:
            if i != big and np.any(main & (lab == i)):
                keep |= lab == i
        return keep

    def object_bbox(self, margin=0.5):
        comp = self.object_component()
        if not comp.any():
            return None
        idx = np.argwhere(comp)
        lo = self.centers(idx.min(0)) - self.res / 2 - margin
        hi = self.centers(idx.max(0)) + self.res / 2 + margin
        lo[2] = max(lo[2], -0.05)
        return lo, hi

    def heightmap(self, comp=None):
        """Max occupied z per (x, y) column; -inf where the column holds no object cells."""
        comp = self.object_component() if comp is None else comp
        z = np.where(comp, np.arange(self.shape[2])[None, None, :], -1).max(2)
        h = np.where(z >= 0, self.lo[2] + (z + 1) * self.res, -np.inf)
        return h

    def column_floor(self, comp=None):
        """Lowest occupied z per column (underside of wings / fuselage)."""
        comp = self.object_component() if comp is None else comp
        z = np.where(comp, np.arange(self.shape[2])[None, None, :], 10 ** 6).min(2)
        return np.where(z < 10 ** 6, self.lo[2] + z * self.res, np.inf)

    def blocked(self, inflate_m, include_unknown_box=None):
        """Occupied (object) cells dilated by a clearance; optionally unknown cells inside a box."""
        b = self.occupied.copy()
        if include_unknown_box is not None:
            lo, hi = (self.index(np.array(include_unknown_box[0])), self.index(np.array(include_unknown_box[1])))
            lo, hi = np.clip(lo, 0, np.array(self.shape) - 1), np.clip(hi, 0, np.array(self.shape) - 1)
            u = np.zeros(self.shape, bool)
            u[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1, lo[2]:hi[2] + 1] = True
            b |= u & self.unknown
        r = int(np.ceil(inflate_m / self.res))
        if r > 0:
            g = np.indices((2 * r + 1,) * 3) - r
            ball = (np.sqrt((g ** 2).sum(0)) * self.res) <= inflate_m + 1e-6
            b = ndimage.binary_dilation(b, structure=ball)
        return b | self.hangar
