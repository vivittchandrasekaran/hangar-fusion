"""State estimation for the three platforms, from their own measurements only.

Rover : wheel odometry + IMU yaw dead reckoning, corrected by Mid-360
        scan-to-map ICP against the KNOWN hangar (walls, catwalks, roof).
Drone : VIO dead reckoning + UWB multilateration + barometer, robust weighted
        least squares; AprilTag PnP on the pad / wall tags resets the pose.
Crane : SICK laser and encoder readings + MTi attitude, with a hoist-encoder
        bias calibrated by imaging the known floor.
"""
from __future__ import annotations

import cv2
import numpy as np

from common.geometry import (R_BODY_FROM_OPTICAL, apply_T, intrinsics, inv_T, make_T, mount_T, rot_z,
                             rpy_to_R, tag_corners)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class RoverLocalizer:
    def __init__(self, hangar, pose0, lidar_mount):
        self.h = hangar
        self.pose = np.array(pose0, float)          # x, y, yaw
        self.sigma = np.array([0.05, 0.05, np.radians(2.0)])
        self.T_lidar = lidar_mount
        self.last_icp = {}

    def predict(self, odom):
        turn, dist = odom
        yaw_mid = self.pose[2] + turn
        self.pose[0] += dist * np.cos(yaw_mid)
        self.pose[1] += dist * np.sin(yaw_mid)
        self.pose[2] = wrap(yaw_mid)
        self.sigma[:2] = np.hypot(self.sigma[:2], 0.02 * abs(dist) + 0.005)
        self.sigma[2] = np.hypot(self.sigma[2], 0.01 * abs(turn) + np.radians(0.05))

    def T_body(self, pose=None):
        p = self.pose if pose is None else pose
        return make_T(rot_z(p[2]), [p[0], p[1], 0.0])

    def correct(self, pts_sensor, iters=30):
        """3-DOF point-to-plane ICP of a LiDAR scan against the known hangar."""
        p = pts_sensor[::3].astype(float)
        p_body = apply_T(self.T_lidar, p)
        est = self.pose.copy()
        gate = 1.0
        n_used = 0
        for _ in range(iters):
            w_pts = apply_T(self.T_body(est), p_body)
            q, n = self.h.closest(w_pts)
            r = np.einsum("ij,ij->i", n, w_pts - q)
            m = (np.abs(r) < gate) & (np.abs(n[:, 2]) < 0.9)      # walls/structure constrain x, y, yaw
            if m.sum() < 200:
                return False
            c = w_pts[m] - [est[0], est[1], 0]
            J = np.stack([n[m, 0], n[m, 1], n[m, 0] * -c[:, 1] + n[m, 1] * c[:, 0]], 1)
            rr = r[m]
            k = max(0.05, gate / 3)
            w = np.where(np.abs(rr) < k, 1.0, k / np.maximum(np.abs(rr), 1e-12))  # Huber
            H = J.T @ (J * w[:, None])
            if np.linalg.cond(H) > 1e6:
                return False
            dx = -np.linalg.solve(H, J.T @ (w * rr))
            est += dx
            est[2] = wrap(est[2])
            gate = max(0.15, gate * 0.8)
            n_used = m.sum()
            if np.linalg.norm(dx[:2]) < 1e-4 and abs(dx[2]) < 1e-5:
                break
        shift = np.linalg.norm(est[:2] - self.pose[:2])
        if shift > 3 * np.linalg.norm(self.sigma[:2]) + 0.3:
            return False                                       # reject implausible jump
        rms = float(np.sqrt(np.mean(rr ** 2)))
        if rms > 0.07:
            return False                                       # poor fit: keep dead reckoning
        self.pose = est
        self.sigma = np.array([0.02, 0.02, np.radians(0.15)])
        self.last_icp = {"inliers": int(n_used), "rms_m": rms}
        return True


class DroneLocalizer:
    def __init__(self, pose0, anchors, uwb_sigma, cam_cfg, mounts):
        self.pose = np.array(pose0, float)          # x, y, z, yaw
        self.sigma = np.array([0.05, 0.05, 0.05, np.radians(2.0)])
        self.anchors = {k: np.asarray(v, float) for k, v in anchors.items()}
        self.su = uwb_sigma
        self.K = intrinsics(*cam_cfg["rgb_resolution"]["value"], *cam_cfg["rgb_fov_deg"]["value"])
        self.T_cam = mounts["drone_depth"]
        self.T_tag = mounts["drone_uwb_tag"]

    def T_body(self, pose=None):
        p = self.pose if pose is None else pose
        return make_T(rot_z(p[3]), p[:3])

    def predict(self, odom):
        d = np.asarray(odom, float)
        self.pose += d
        self.pose[3] = wrap(self.pose[3])
        dist = np.linalg.norm(d[:3])
        self.sigma[:3] = np.hypot(self.sigma[:3], 0.012 * dist + 0.003)
        self.sigma[3] = np.hypot(self.sigma[3], np.radians(0.06) * dist)

    def update_uwb(self, ranges, baro_z=None):
        if len(ranges) < 2:
            return False
        A = np.array([self.anchors[a] for a, _ in ranges])
        r = np.array([v for _, v in ranges])
        lever = self.T_body()[:3, :3] @ self.T_tag[:3, 3]
        # NLOS rejection: ranges much longer than predicted from the VIO prior are blocked paths
        pred = np.linalg.norm(self.pose[:3] + lever - A, axis=1)
        gate = 3 * np.sqrt(self.su ** 2 + np.sum(self.sigma[:3] ** 2))
        keep = (r - pred) < max(gate, 0.25)
        A, r = A[keep], r[keep]
        if len(r) < 2:
            return False
        prior = self.pose[:3].copy()
        x = prior.copy()
        w = np.ones(len(r))
        for _ in range(10):
            tag = x + lever
            v = tag - A
            d = np.linalg.norm(v, axis=1)
            res = d - r
            J = v / d[:, None]
            # robust: NLOS ranges are biased long; down-weight large positive residuals
            s = np.abs(res) / self.su
            w = np.where(s < 2, 1.0, 2 / s) / self.su ** 2
            H = J.T @ (J * w[:, None]) + np.diag(1 / self.sigma[:3] ** 2)
            g = J.T @ (w * res) + (x - prior) / self.sigma[:3] ** 2
            if baro_z is not None:
                H[2, 2] += 1 / 0.07 ** 2
                g[2] += (x[2] - baro_z) / 0.07 ** 2
            dx = -np.linalg.solve(H, g)
            x += dx
            if np.linalg.norm(dx) < 1e-4:
                break
        self.pose[:3] = x
        # floor the covariance: UWB errors (NLOS, multipath) are correlated between cycles
        self.sigma[:3] = np.maximum(np.sqrt(np.diag(np.linalg.inv(H))), [0.06, 0.06, 0.05])
        return True

    def update_fiducials(self, detections, tags):
        """PnP from the D455 RGB image; tags = surveyed tag list (id, size, xyz, normal)."""
        obj, img = [], []
        bymap = {t["id"]: t for t in tags}
        for d in detections:
            if d["id"] in bymap:
                obj.append(tag_corners(bymap[d["id"]]))
                img.append(np.asarray(d["corners_px"]))
        if not obj:
            return False
        obj = np.concatenate(obj).astype(np.float64)
        img = np.concatenate(img).astype(np.float64)
        flag = cv2.SOLVEPNP_IPPE if len(obj) == 4 else cv2.SOLVEPNP_ITERATIVE
        ok, rvec, tvec = cv2.solvePnP(obj, img, self.K, None, flags=flag)
        if not ok:
            return False
        R, _ = cv2.Rodrigues(rvec)
        T_opt_world = make_T(R, tvec.ravel())
        T_world_opt = inv_T(T_opt_world)
        T_world_sensor = T_world_opt.copy()
        T_world_sensor[:3, :3] = T_world_opt[:3, :3] @ R_BODY_FROM_OPTICAL.T
        T_wb = T_world_sensor @ inv_T(self.T_cam)
        yaw = np.arctan2(T_wb[1, 0], T_wb[0, 0])
        cand = np.array([*T_wb[:3, 3], yaw])
        if np.linalg.norm(cand[:3] - self.pose[:3]) > 1.0 + 3 * np.linalg.norm(self.sigma[:3]):
            return False
        reproj = cv2.projectPoints(obj, rvec, tvec, self.K, None)[0].reshape(-1, 2)
        if np.sqrt(np.mean(np.sum((reproj - img) ** 2, 1))) > 3.0:
            return False
        dist = np.linalg.norm(tvec)
        self.pose = cand
        self.sigma = np.array([0.01 + 0.004 * dist] * 3 + [np.radians(0.3 + 0.1 * dist)])
        return True

    def apply_correction(self, T_corr):
        """Apply a world-frame rigid correction found by map registration."""
        Tb = T_corr @ self.T_body()
        self.pose = np.array([*Tb[:3, 3], np.arctan2(Tb[1, 0], Tb[0, 0])])
        self.sigma = np.minimum(self.sigma, [0.03, 0.03, 0.03, np.radians(0.5)])


class CraneLocalizer:
    """Head pose from crane sensors. The hoist bias is estimated from floor captures."""

    def __init__(self, head_cfg, imu_sim_cfg=None):
        # Bayesian fusion of the AHRS reading with the expected residual head tilt (zero mean):
        # estimate = k * reading, k = s_t^2 / (s_t^2 + s_imu^2) per axis
        st = np.asarray(head_cfg.get("residual_tilt_sigma_deg", [1e3] * 3), float)
        si = np.array([0.2, 0.2, 0.3]) if imu_sim_cfg is None else np.array(
            [imu_sim_cfg["roll_pitch_noise_deg"]] * 2 + [imu_sim_cfg["yaw_noise_deg"]])
        self.k = st ** 2 / (st ** 2 + si ** 2)
        self.tilt_sigma_deg = np.sqrt(1 / (1 / st ** 2 + 1 / si ** 2))
        self.zivid_mount = mount_T([0, 0, -head_cfg["zivid_offset_below_head_m"]], [0, 90, 0])
        self.hoist_bias = 0.0
        self.calibrated = False
        self.scale = 1.0

    def head_T(self, readings, imu):
        R = rpy_to_R(self.k[0] * imu["roll"], self.k[1] * imu["pitch"], self.k[2] * imu["yaw"])
        return make_T(R, [readings["bridge_x"], readings["trolley_y"], readings["head_z"] - self.hoist_bias])

    def zivid_T(self, readings, imu):
        return self.head_T(readings, imu) @ self.zivid_mount

    def calibrate_floor(self, samples):
        """samples: list of (readings, imu, organised optical-frame points) over empty floor.

        Fits the floor plane z = 0 in each capture to estimate the hoist bias
        (constant) by least squares over all samples.
        """
        biases = []
        for rd, imu, pts in samples:
            T = self.head_T(rd, imu) @ self.zivid_mount
            T[:3, :3] = T[:3, :3] @ R_BODY_FROM_OPTICAL
            p = pts.reshape(-1, 3)
            p = p[np.isfinite(p[:, 0])]
            if len(p) < 1000:
                continue
            w = apply_T(T, p)
            biases.append(np.median(w[:, 2]))            # floor should be at z = 0
        if biases:
            self.hoist_bias += float(np.mean(biases))
            self.calibrated = True
        return biases
