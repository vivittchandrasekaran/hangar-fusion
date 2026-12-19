"""Radar-based discovery of an unknown object in the hangar.

Background model: the KNOWN hangar is ray cast from each radar's surveyed
pose with a simple radar-equation SNR model, giving the strongest expected
background return per (range bin, azimuth bin) cell. A detection is
foreground when no background return is expected in its cell or when it is
clearly stronger than the background. Foreground detections that persist
over many frames are converted to world points and clustered in the floor
plane; the result is a coarse region of interest (ROI) for the rover.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from common.geometry import make_T, rpy_to_R

AZ_BIN_DEG = 4.0


def radar_T(r):
    return make_T(rpy_to_R(0.0, np.radians(r["pitch_down_deg"]), np.radians(r["yaw_deg"])), r["xyz"])


class RadarDiscovery:
    def __init__(self, hangar, radars_cfg, sensor_cfg):
        self.h = hangar
        self.radars = radars_cfg
        self.rres = sensor_cfg["range_resolution_m"]["value"]
        self.rmax = sensor_cfg["max_range_m"]["value"]
        self.rmin = sensor_cfg["sim"]["min_report_range_m"]
        self.bg = {rid: self._background(radar_T(r)) for rid, r in radars_cfg.items()}

    def _cell(self, r, az):
        return np.floor(r / self.rres).astype(int), np.floor(np.degrees(az) / AZ_BIN_DEG).astype(int)

    def _background(self, T):
        az = np.radians(np.arange(-62, 62, 0.25))
        el = np.radians(np.arange(-20, 20, 0.25))
        A, E = np.meshgrid(az, el)
        A, E = A.ravel(), E.ravel()
        d = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], 1)
        dw = d @ T[:3, :3].T
        t, n = self.h.cast(np.repeat(T[:3, 3][None], len(dw), 0), dw)
        ok = np.isfinite(t) & (t < self.rmax) & (t > self.rmin - 2 * self.rres)
        cosi = np.abs(np.einsum("ij,ij->i", n, dw))
        snr = 60.0 - 40 * np.log10(np.maximum(t, 1.0) / 5.0) + 10 * np.log10(np.maximum(cosi, 0.05))
        rb, ab = self._cell(t[ok], A[ok])
        bg = {}
        for k1, k2, s in zip(rb, ab, snr[ok]):
            for dk in (-1, 0, 1):                 # range noise tolerance
                key = (k1 + dk, k2)
                if s > bg.get(key, -1e9):
                    bg[key] = s
        return bg

    def foreground(self, rid, frames, margin_db=5.0):
        bg = self.bg[rid]
        T = radar_T(self.radars[rid])
        pts, cells = [], []
        for f in frames:
            if len(f) == 0:
                continue
            rb, ab = self._cell(f[:, 0], f[:, 1])
            for i in range(len(f)):
                s_bg = max(bg.get((rb[i], ab[i] + da), -1e9) for da in (-1, 0, 1))
                if f[i, 3] > s_bg + margin_db:
                    cells.append((rb[i], ab[i]))
                    r, az, el = f[i, :3]
                    p = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]) * r
                    pts.append(T[:3, :3] @ p + T[:3, 3])
        if not pts:
            return np.zeros((0, 3)), 0
        pts, cells = np.array(pts), np.array(cells)
        # persistence: keep cells reported in >= 25 % of frames (false alarms are random)
        _, inv, cnt = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
        keep = cnt[inv.ravel()] >= max(2, 0.25 * len(frames))
        return pts[keep], int(keep.sum())

    def cluster(self, pts, res=1.0):
        """Largest floor-plane cluster of foreground points -> ROI (xy box, padded)."""
        if len(pts) < 5:
            return None
        lo = np.array([-40.0, -36.0])
        shape = (80, 72)
        idx = np.clip(np.floor((pts[:, :2] - lo) / res).astype(int), 0, np.array(shape) - 1)
        grid = np.zeros(shape, int)
        np.add.at(grid, (idx[:, 0], idx[:, 1]), 1)
        occ = ndimage.binary_closing(grid >= 2, iterations=3)
        lab, n = ndimage.label(occ)
        if n == 0:
            return None
        sizes = ndimage.sum(grid, lab, index=np.arange(1, n + 1))
        # an object seen from two sides gives separate returns (self-occlusion); keep every
        # persistent cluster with a significant share of the foreground returns
        main = np.isin(lab, np.where(sizes >= 0.1 * sizes.max())[0] + 1)
        clusters = []
        for i in np.where(sizes >= 0.1 * sizes.max())[0] + 1:
            c = np.argwhere(lab == i)
            clusters.append({"xy_lo": (lo + c.min(0) * res).tolist(), "xy_hi": (lo + (c.max(0) + 1) * res).tolist(),
                             "returns": int(sizes[i - 1])})
        cells = np.argwhere(main)
        xy_lo = lo + cells.min(0) * res
        xy_hi = lo + (cells.max(0) + 1) * res
        inside = np.all((pts[:, :2] >= xy_lo) & (pts[:, :2] <= xy_hi), axis=1)
        return {"xy_lo": xy_lo.tolist(), "xy_hi": xy_hi.tolist(),
                "centroid": pts[inside, :2].mean(0).tolist(), "n_points": int(inside.sum()),
                "z_max_est": float(np.percentile(pts[inside, 2], 95)), "clusters": clusters}
