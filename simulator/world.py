"""TRUTH SIDE. Physical scene: static hangar, movable crane, hidden object.

This module (and the rest of `simulator/`) is the only code that opens the
object STL. It runs inside the simulator subprocess (simulator/server.py).
Nothing here is importable from `autonomy/` (enforced by tests).
"""
from __future__ import annotations

import numpy as np
import open3d as o3d
import trimesh

# Region of the hangar STL that holds the overhead crane (bridge girders,
# end trucks, trolley, hook block). Measured from the published STL: the crane
# is parked at x = -12 m, trolley at y = 6 m, hook bottom at z = 19.5 m.
CRANE_BOX_LO = np.array([-14.9, -36.01, 19.3])
CRANE_BOX_HI = np.array([-9.1, 36.01, 23.6])
TROLLEY_Y_BOX = (2.0, 10.0)
CRANE_PARK_X = -12.0
CRANE_PARK_Y = 6.0


def split_hangar(hangar: trimesh.Trimesh):
    """Return (static, bridge, trolley) meshes, with crane parts in the parked pose."""
    tri = hangar.vertices[hangar.faces]
    in_crane = np.all((tri >= CRANE_BOX_LO) & (tri <= CRANE_BOX_HI), axis=(1, 2))
    ty = tri[:, :, 1]
    in_trolley = in_crane & np.all((ty >= TROLLEY_Y_BOX[0]) & (ty <= TROLLEY_Y_BOX[1]), axis=1)
    in_bridge = in_crane & ~in_trolley
    static = hangar.submesh([np.where(~in_crane)[0]], append=True)
    bridge = hangar.submesh([np.where(in_bridge)[0]], append=True)
    trolley = hangar.submesh([np.where(in_trolley)[0]], append=True)
    return static, bridge, trolley


def _scene(mesh: trimesh.Trimesh) -> o3d.t.geometry.RaycastingScene:
    s = o3d.t.geometry.RaycastingScene()
    s.add_triangles(o3d.core.Tensor(mesh.vertices.astype(np.float32)),
                    o3d.core.Tensor(mesh.faces.astype(np.uint32)))
    return s


class World:
    """Ray casting and distance queries against the true scene."""

    LABELS = ("hangar", "object", "crane_bridge", "crane_trolley")

    def __init__(self, hangar_path: str, object_path: str):
        hangar = trimesh.load(hangar_path, force="mesh")
        self.object_mesh = trimesh.load(object_path, force="mesh")
        self.static, self.bridge, self.trolley = split_hangar(hangar)
        self._s_static = _scene(self.static)
        self._s_object = _scene(self.object_mesh)
        self._s_bridge = _scene(self.bridge)
        self._s_trolley = _scene(self.trolley)
        # crane offsets relative to the parked pose (true values)
        self.crane_dx = 0.0
        self.crane_dy = 0.0

    def set_crane(self, bridge_x: float, trolley_y: float) -> None:
        self.crane_dx = bridge_x - CRANE_PARK_X
        self.crane_dy = trolley_y - CRANE_PARK_Y

    def _offsets(self):
        return [
            (self._s_static, np.zeros(3)),
            (self._s_object, np.zeros(3)),
            (self._s_bridge, np.array([self.crane_dx, 0.0, 0.0])),
            (self._s_trolley, np.array([self.crane_dx, self.crane_dy, 0.0])),
        ]

    def cast(self, origins: np.ndarray, dirs: np.ndarray, include_object: bool = True):
        """First-surface hit for each ray. Returns (t, normal, label_index).

        t = inf where no surface is hit. Label is truth-side bookkeeping only and
        is never sent to the autonomy.
        """
        n = len(origins)
        best_t = np.full(n, np.inf, dtype=np.float32)
        best_n = np.zeros((n, 3), dtype=np.float32)
        best_l = np.full(n, -1, dtype=np.int8)
        for li, (scene, off) in enumerate(self._offsets()):
            if li == 1 and not include_object:
                continue
            rays = np.concatenate([origins - off, dirs], axis=1).astype(np.float32)
            ans = scene.cast_rays(o3d.core.Tensor(rays))
            t = ans["t_hit"].numpy()
            nrm = ans["primitive_normals"].numpy()
            m = t < best_t
            best_t[m] = t[m]
            best_n[m] = nrm[m]
            best_l[m] = li
        return best_t, best_n, best_l

    def distances(self, pts: np.ndarray) -> dict[str, np.ndarray]:
        """Unsigned distance of query points to each scene part."""
        out = {}
        for name, (scene, off) in zip(self.LABELS, self._offsets()):
            q = o3d.core.Tensor((pts - off).astype(np.float32))
            out[name] = scene.compute_distance(q).numpy()
        return out

    def object_inside(self, pts: np.ndarray) -> np.ndarray:
        q = o3d.core.Tensor(pts.astype(np.float32))
        return self._s_object.compute_occupancy(q).numpy() > 0.5
