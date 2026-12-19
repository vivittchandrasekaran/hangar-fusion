"""TRUTH SIDE. Sensor measurement models.

Every function takes the TRUE sensor pose (known only to the simulator) and
returns measurements in the SENSOR'S OWN FRAME, with noise, range limits,
field-of-view limits, dropouts and first-surface occlusion. No world
coordinates, mesh ids or hit labels leave this module through the server.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from common.geometry import R_BODY_FROM_OPTICAL, intrinsics, pinhole_rays, tag_corners

ROOT = Path(__file__).resolve().parent.parent


class Lidar:
    """Livox Mid-360 using the real non-repetitive scan pattern."""

    def __init__(self, cfg: dict, rng: np.random.Generator):
        self.c = cfg["sim"]
        self.rng = rng
        pat = np.loadtxt(ROOT / cfg["scan_pattern"]["value"], delimiter=",", skiprows=1,
                         usecols=(1, 2), dtype=np.float32)
        az = np.radians(pat[:, 0])
        el = np.radians(90.0 - pat[:, 1])          # file gives zenith angle
        self.dirs = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], 1)
        self.cursor = 0
        self.points_per_scan_real = int(cfg["point_rate_hz"]["value"] * self.c["integration_s"])

    def scan(self, world, T_ws: np.ndarray):
        n_real = self.points_per_scan_real
        idx = (self.cursor + np.arange(n_real)) % len(self.dirs)
        self.cursor = (self.cursor + n_real) % len(self.dirs)
        idx = self.rng.choice(idx, self.c["sim_points_per_scan"], replace=False)
        d_s = self.dirs[idx].astype(np.float64)
        # angular noise
        d_s = d_s + self.rng.normal(0, np.radians(self.c["angular_noise_deg"]), d_s.shape)
        d_s /= np.linalg.norm(d_s, axis=1, keepdims=True)
        d_w = d_s @ T_ws[:3, :3].T
        o_w = np.repeat(T_ws[:3, 3][None], len(d_w), 0)
        t, _, _ = world.cast(o_w, d_w)
        ok = (t > self.c["min_range_m"]) & (t < self.c["max_range_m"])
        r = t[ok] + self.rng.normal(0, self.c["range_noise_m"], ok.sum())
        return (self.dirs[idx][ok] * r[:, None]).astype(np.float32)


class DepthCamera:
    """Intel RealSense D455 active stereo. Returns a depth image (metres, 0 = invalid)."""

    def __init__(self, cfg: dict, rng: np.random.Generator):
        self.c = cfg["sim"]
        self.rng = rng
        self.w, self.h = self.c["width_px"], self.c["height_px"]
        hf, vf = cfg["fov_deg"]["value"]
        self.K = intrinsics(self.w, self.h, hf, vf)
        self.rays = pinhole_rays(self.w, self.h, hf, vf)
        # disparity noise uses the NATIVE focal length (1280 px wide)
        native_w = cfg["resolution"]["value"][0]
        self.f_native = (native_w / 2) / np.tan(np.radians(hf) / 2)
        self.baseline = cfg["baseline_m"]["value"]

    def capture(self, world, T_ws: np.ndarray) -> np.ndarray:
        R = T_ws[:3, :3] @ R_BODY_FROM_OPTICAL
        d_w = self.rays @ R.T
        o_w = np.repeat(T_ws[:3, 3][None], len(d_w), 0)
        t, nrm, _ = world.cast(o_w, d_w)
        z = t * self.rays[:, 2]
        cos_inc = np.abs(np.einsum("ij,ij->i", nrm, d_w))
        ok = np.isfinite(z) & (z > self.c["min_range_m"]) & (z < self.c["max_range_m"]) & (cos_inc > 0.17)
        ok &= self.rng.random(len(z)) > self.c["dropout_probability"]
        sigma = z ** 2 * self.c["subpixel_disparity"] / (self.f_native * self.baseline)
        sigma = sigma / np.maximum(cos_inc, 0.3)        # grazing surfaces are noisier
        zn = z + self.rng.normal(0, 1, len(z)) * sigma
        depth = np.where(ok, zn, 0.0).astype(np.float32)
        return np.round(depth / 0.001) * 0.001          # 1 mm depth units (Z16)

    def ray_dirs(self):
        return self.rays


class StructuredLight:
    """Zivid 2+ LR110. Returns an organised point cloud (H, W, 3) in the optical frame, NaN = invalid."""

    def __init__(self, cfg: dict, rng: np.random.Generator):
        self.c = cfg["sim"]
        self.rng = rng
        self.w, self.h = self.c["width_px"], self.c["height_px"]
        hf, vf = cfg["fov_deg"]["value"]
        self.rays = pinhole_rays(self.w, self.h, hf, vf)

    def capture(self, world, T_ws: np.ndarray) -> np.ndarray:
        R = T_ws[:3, :3] @ R_BODY_FROM_OPTICAL
        d_w = self.rays @ R.T
        o_w = np.repeat(T_ws[:3, 3][None], len(d_w), 0)
        t, nrm, _ = world.cast(o_w, d_w)
        z = t * self.rays[:, 2]
        cos_inc = np.abs(np.einsum("ij,ij->i", nrm, d_w))
        ok = np.isfinite(t) & (z > self.c["min_range_m"]) & (z < self.c["max_range_m"])
        ok &= cos_inc > np.cos(np.radians(self.c["max_incidence_deg"]))
        scale = 1.0 + self.rng.normal(0, self.c["trueness_scale_sigma"])   # per-capture trueness bias
        tn = t * scale + self.rng.normal(0, self.c["point_noise_m"], len(t)) / np.maximum(cos_inc, 0.3)
        pts = self.rays * tn[:, None]
        pts[~ok] = np.nan
        return pts.reshape(self.h, self.w, 3).astype(np.float32)


class Radar:
    """TI IWR6843ISK, phenomenological static-object detection model.

    The scene is sampled with rays on a 1 deg grid inside the 120 x 30 deg FoV.
    Returns are aggregated into range / azimuth cells (CFAR-like peak per cell),
    detected with an SNR-dependent probability, perturbed with range/angle noise,
    and mixed with false alarms. Output: (range, azimuth, elevation, snr_db) in
    the radar frame (x boresight, y left, z up).
    """

    def __init__(self, cfg: dict, rng: np.random.Generator):
        self.cfg = cfg
        self.c = cfg["sim"]
        self.rng = rng
        az = np.radians(np.arange(-60, 60 + 1e-6, self.c["ray_step_deg"]))
        el = np.radians(np.arange(-15, 15 + 1e-6, self.c["ray_step_deg"]))
        A, E = np.meshgrid(az, el)
        self.az, self.el = A.ravel(), E.ravel()
        self.dirs = np.stack([np.cos(self.el) * np.cos(self.az), np.cos(self.el) * np.sin(self.az),
                              np.sin(self.el)], 1)
        self.rmax = cfg["max_range_m"]["value"]
        self.rres = cfg["range_resolution_m"]["value"]

    def frame(self, world, T_ws: np.ndarray) -> np.ndarray:
        d_w = self.dirs @ T_ws[:3, :3].T
        o_w = np.repeat(T_ws[:3, 3][None], len(d_w), 0)
        t, nrm, _ = world.cast(o_w, d_w)
        ok = np.isfinite(t) & (t < self.rmax) & (t > self.c["min_report_range_m"])
        cos_inc = np.abs(np.einsum("ij,ij->i", nrm, d_w))
        # radar-equation SNR (relative): 1/r^4 with diffuse incidence term, 60 dB at 5 m normal
        snr = 60.0 - 40 * np.log10(np.maximum(t, 1.0) / 5.0) + 10 * np.log10(np.maximum(cos_inc, 0.05))
        snr = snr + self.rng.normal(0, 2.0, len(snr))   # fading / speckle, 2 dB
        rbin = np.floor(t / self.rres)
        abin = np.floor(np.degrees(self.az) / 4.0)       # FFT bins after zero padding
        dets = []
        keys = {}
        for i in np.where(ok)[0]:
            k = (rbin[i], abin[i])
            if k not in keys or snr[i] > snr[keys[k]]:
                keys[k] = i
        for i in keys.values():
            pd = self.c["detection_probability"] * (1.0 if snr[i] > 15 else max(snr[i], 0) / 15)
            if self.rng.random() > pd:
                continue
            dets.append([t[i] + self.rng.normal(0, self.c["range_noise_m"]),
                         self.az[i] + np.radians(self.rng.normal(0, self.c["azimuth_noise_deg"])),
                         self.el[i] + np.radians(self.rng.normal(0, self.c["elevation_noise_deg"])),
                         snr[i]])
        nfa = self.rng.poisson(self.c["false_alarms_per_frame"])
        for _ in range(nfa):
            dets.append([self.rng.uniform(self.c["min_report_range_m"], self.rmax), np.radians(self.rng.uniform(-60, 60)),
                         np.radians(self.rng.uniform(-15, 15)), self.rng.uniform(10, 20)])
        dets = np.array(dets, dtype=np.float32).reshape(-1, 4)
        if len(dets) > self.c["max_detections_per_frame"]:
            dets = dets[np.argsort(-dets[:, 3])[: self.c["max_detections_per_frame"]]]
        return dets


class UWB:
    """Qorvo DWM3001CDK two-way ranging between a tag and surveyed anchors."""

    def __init__(self, cfg: dict, anchors_true: dict, rng: np.random.Generator):
        self.c = cfg["sim"]
        self.anchors = anchors_true
        self.rng = rng
        self.max_range = cfg["max_range_m"]["value"]

    def ranges(self, world, tag_pos: np.ndarray) -> list:
        out = []
        for aid, a in self.anchors.items():
            v = a - tag_pos
            d = float(np.linalg.norm(v))
            loss = self.c["packet_loss"] if d < 40 else self.c["packet_loss_far"]
            if d > self.max_range or self.rng.random() < loss:
                continue
            t, _, _ = world.cast(tag_pos[None], (v / d)[None])
            los = not (t[0] < d - 0.3)
            r = d + self.rng.normal(0, self.c["los_noise_m"])
            if not los:
                r += self.rng.uniform(*self.c["nlos_bias_m"]) + abs(self.rng.normal(0, self.c["nlos_extra_noise_m"]))
            out.append((aid, float(r)))
        return out


class FiducialDetector:
    """AprilTag detection by a camera: corner projection with visibility and pixel noise."""

    def __init__(self, cam_cfg: dict, tags_true: list, rng: np.random.Generator):
        self.tags = tags_true
        self.rng = rng
        self.NATIVE = tuple(cam_cfg["rgb_resolution"]["value"])     # D455 RGB global-shutter sensor
        self.K = intrinsics(*self.NATIVE, *cam_cfg["rgb_fov_deg"]["value"])

    def detect(self, world, T_ws: np.ndarray) -> list:
        R = T_ws[:3, :3] @ R_BODY_FROM_OPTICAL
        o = T_ws[:3, 3]
        out = []
        for tag in self.tags:
            corners = tag_corners(tag)
            pc = (corners - o) @ R            # optical frame
            if np.any(pc[:, 2] < 0.3) or np.any(pc[:, 2] > 12.0):
                continue
            uv = (pc @ self.K.T)[:, :2] / pc[:, 2:3]
            if np.any(uv < 0) or np.any(uv[:, 0] > self.NATIVE[0]) or np.any(uv[:, 1] > self.NATIVE[1]):
                continue
            side = np.linalg.norm(uv[0] - uv[1])
            if side < 24:                       # too small to decode
                continue
            n = np.asarray(tag["normal"], float)
            view = (o - np.asarray(tag["xyz"])) / np.linalg.norm(o - np.asarray(tag["xyz"]))
            if np.dot(view, n) < 0.25:          # too oblique / back side
                continue
            d = corners - o
            dist = np.linalg.norm(d, axis=1)
            t, _, _ = world.cast(np.repeat(o[None], 4, 0), d / dist[:, None])
            if np.any(t < dist - 0.03):         # occluded corner
                continue
            uv = uv + self.rng.normal(0, 0.6, uv.shape)
            out.append({"id": int(tag["id"]), "corners_px": uv.round(2).tolist()})
        return out
