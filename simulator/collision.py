"""TRUTH SIDE. Collision detection with conservative sphere proxies.

Proxies are product-dimensioned sphere sets (body frame). Paths are checked at
<= 5 cm steps (swept check, no tunnelling: the step is smaller than every
proxy radius). Every contact is logged; nothing is ever removed from the log.
"""
from __future__ import annotations

import numpy as np

from common.geometry import rot_z

# (x, y, z, radius) in body frame
ROVER_SPHERES = np.array(
    [[x, y, 0.19, 0.13] for x in (-0.17, 0.0, 0.17) for y in (-0.10, 0.10)]
    + [[0.0, 0.0, 0.48, 0.09], [0.0, 0.0, 0.70, 0.06], [0.20, 0.0, 0.52, 0.07]]
)
DRONE_SPHERES = np.array(
    [[sx * 0.177, sy * 0.177, 0.05, 0.15] for sx in (-1, 1) for sy in (-1, 1)]
    + [[0.0, 0.0, 0.0, 0.12], [0.0, 0.0, -0.14, 0.09]]
)
HEAD_SPHERES = np.array(
    [[sx * 0.18, sy * 0.18, 0.0, 0.21] for sx in (-1, 1) for sy in (-1, 1)]
    + [[0.0, 0.0, 0.0, 0.25], [0.0, 0.0, -0.25, 0.10]]
)
CABLE_RADIUS = 0.30   # four-fall reeving bundle envelope
STEP = 0.05


def body_spheres(kind: str, pose: np.ndarray) -> np.ndarray:
    """pose = [x, y, z, yaw]; returns (N, 4) world spheres."""
    S = {"rover": ROVER_SPHERES, "drone": DRONE_SPHERES, "head": HEAD_SPHERES}[kind]
    R = rot_z(pose[3])
    c = S[:, :3] @ R.T + pose[:3]
    return np.concatenate([c, S[:, 3:]], 1)


def cable_spheres(head_pose: np.ndarray, hook_z: float) -> np.ndarray:
    z0 = head_pose[2] + 0.2
    if hook_z <= z0:
        return np.zeros((0, 4))
    zs = np.arange(z0, hook_z, 0.25)
    c = np.stack([np.full_like(zs, head_pose[0]), np.full_like(zs, head_pose[1]), zs], 1)
    return np.concatenate([c, np.full((len(zs), 1), CABLE_RADIUS)], 1)


def interpolate(p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    d = np.linalg.norm(p1[:3] - p0[:3])
    dyaw = np.angle(np.exp(1j * (p1[3] - p0[3])))
    n = max(2, int(np.ceil(max(d, abs(dyaw) * 0.4) / STEP)) + 1)
    s = np.linspace(0, 1, n)[:, None]
    out = p0 + s * (p1 - p0)
    out[:, 3] = p0[3] + s[:, 0] * dyaw
    return out


class CollisionChecker:
    def __init__(self, world):
        self.world = world

    def check_spheres(self, spheres: np.ndarray, ignore=()) -> list[tuple[str, float]]:
        if len(spheres) == 0:
            return []
        d = self.world.distances(spheres[:, :3])
        hits = []
        for name, dist in d.items():
            if name in ignore:
                continue
            pen = spheres[:, 3] - dist
            if np.any(pen > 0):
                hits.append((name, float(pen.max())))
        if "object" not in ignore:
            inside = self.world.object_inside(spheres[:, :3])
            if np.any(inside) and not any(h[0] == "object" for h in hits):
                hits.append(("object", 1.0))
        return hits

    def sweep(self, kind: str, poses: np.ndarray, hook_z: float | None = None):
        """Check a dense pose sequence; return (index_of_first_contact or None, hits)."""
        ignore = ("crane_bridge", "crane_trolley") if kind == "head" else ()
        sph, owner = [], []
        for i, p in enumerate(poses):
            s = body_spheres(kind, p)
            if kind == "head":
                s = np.concatenate([s, cable_spheres(p, hook_z)], 0)
            sph.append(s)
            owner.append(np.full(len(s), i))
        sph = np.concatenate(sph, 0)
        owner = np.concatenate(owner)
        d = self.world.distances(sph[:, :3])
        bad = np.zeros(len(sph), bool)
        for name, dist in d.items():
            if name not in ignore:
                bad |= sph[:, 3] - dist > 0
        bad |= self.world.object_inside(sph[:, :3])
        if not bad.any():
            return None, []
        i = int(owner[bad].min())
        return i, self.check_spheres(sph[owner == i], ignore)

    def robot_robot(self, a_kind, a_pose, b_kind, b_pose, b_hook_z=None) -> float:
        A = body_spheres(a_kind, a_pose)
        B = body_spheres(b_kind, b_pose)
        if b_kind == "head":
            B = np.concatenate([B, cable_spheres(b_pose, b_hook_z)], 0)
        if a_kind == "head":
            A = np.concatenate([A, cable_spheres(a_pose, b_hook_z if b_hook_z else 19.5)], 0)
        d = np.linalg.norm(A[:, None, :3] - B[None, :, :3], axis=2) - A[:, None, 3] - B[None, :, 3]
        return float(d.min())
