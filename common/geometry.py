"""Small rigid-body helpers shared by the simulator and the autonomy pipeline.

Contains no scene data. Conventions: world z up, sensor optical frames are
x right / y down / z forward (camera), body frames are x forward / y left / z up.
"""
from __future__ import annotations

import numpy as np


def rot_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rpy_to_R(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """ROS convention: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def R_to_rpy(R: np.ndarray) -> tuple[float, float, float]:
    pitch = -np.arcsin(np.clip(R[2, 0], -1.0, 1.0))
    roll = np.arctan2(R[2, 1], R[2, 2])
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return float(roll), float(pitch), float(yaw)


def make_T(R: np.ndarray, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, dtype=float)
    return T


def inv_T(T: np.ndarray) -> np.ndarray:
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def apply_T(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ T[:3, :3].T + T[:3, 3]


def so3_exp(w: np.ndarray) -> np.ndarray:
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def so3_log(R: np.ndarray) -> np.ndarray:
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = np.arccos(c)
    if th < 1e-9:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return w * th / (2 * np.sin(th))


# Camera optical frame (x right, y down, z forward) expressed in a body-style
# sensor frame (x forward, y left, z up).
R_BODY_FROM_OPTICAL = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)


def mount_T(xyz, rpy_deg) -> np.ndarray:
    r = np.radians(rpy_deg)
    return make_T(rpy_to_R(*r), xyz)


def pinhole_rays(width: int, height: int, hfov_deg: float, vfov_deg: float) -> np.ndarray:
    """Unit ray directions in the optical frame, row-major (H*W, 3)."""
    fx = (width / 2) / np.tan(np.radians(hfov_deg) / 2)
    fy = (height / 2) / np.tan(np.radians(vfov_deg) / 2)
    u = np.arange(width) + 0.5 - width / 2
    v = np.arange(height) + 0.5 - height / 2
    uu, vv = np.meshgrid(u, v)
    d = np.stack([uu / fx, vv / fy, np.ones_like(uu)], axis=-1).reshape(-1, 3)
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def intrinsics(width: int, height: int, hfov_deg: float, vfov_deg: float) -> np.ndarray:
    fx = (width / 2) / np.tan(np.radians(hfov_deg) / 2)
    fy = (height / 2) / np.tan(np.radians(vfov_deg) / 2)
    return np.array([[fx, 0, width / 2], [0, fy, height / 2], [0, 0, 1.0]])


def tag_corners(tag) -> np.ndarray:
    """World corners of a square fiducial from its surveyed centre, normal and size.

    Corner order (tag frame): (-x,-y), (+x,-y), (+x,+y), (-x,+y), with x = up x normal.
    """
    n = np.asarray(tag["normal"], float)
    up = np.array([0, 0, 1.0]) if abs(n[2]) < 0.9 else np.array([0, 1.0, 0])
    x = np.cross(up, n)
    x /= np.linalg.norm(x)
    y = np.cross(n, x)
    h = tag["size_m"] / 2
    c = np.asarray(tag["xyz"], float)
    return np.array([c - h * x - h * y, c + h * x - h * y, c + h * x + h * y, c - h * x + h * y])
