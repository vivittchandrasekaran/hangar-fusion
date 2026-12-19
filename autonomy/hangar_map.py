"""Known hangar model (Hangar_model.stl is provided to the autonomy by the challenge).

Used for localisation (scan-to-map), radar background prediction, removal of
hangar points from object scans, and path planning around fixed structure.
The overhead crane is separated out so it can be placed at its MEASURED
position (crane laser readings), never at a true position.
"""
from __future__ import annotations

import numpy as np
import open3d as o3d
import trimesh

# Crane region of the published hangar STL (parked at x = -12, trolley y = 6).
CRANE_BOX_LO = np.array([-14.9, -36.01, 19.3])
CRANE_BOX_HI = np.array([-9.1, 36.01, 23.6])
TROLLEY_Y = (2.0, 10.0)
PARK_X, PARK_Y = -12.0, 6.0

FLOOR_Z = 0.0
INTERIOR_LO = np.array([-40.0, -36.0, 0.0])
INTERIOR_HI = np.array([40.0, 36.0, 31.0])


def _scene(m):
    s = o3d.t.geometry.RaycastingScene()
    s.add_triangles(o3d.core.Tensor(m.vertices.astype(np.float32)), o3d.core.Tensor(m.faces.astype(np.uint32)))
    return s


class KnownHangar:
    def __init__(self, path: str):
        mesh = trimesh.load(path, force="mesh")
        tri = mesh.vertices[mesh.faces]
        crane = np.all((tri >= CRANE_BOX_LO) & (tri <= CRANE_BOX_HI), axis=(1, 2))
        trol = crane & np.all((tri[:, :, 1] >= TROLLEY_Y[0]) & (tri[:, :, 1] <= TROLLEY_Y[1]), axis=1)
        self.static = mesh.submesh([np.where(~crane)[0]], append=True)
        self.bridge = mesh.submesh([np.where(crane & ~trol)[0]], append=True)
        self.trolley = mesh.submesh([np.where(trol)[0]], append=True)
        self.s_static, self.s_bridge, self.s_trolley = _scene(self.static), _scene(self.bridge), _scene(self.trolley)
        self.dx = self.dy = 0.0

    def set_crane(self, bridge_x: float, trolley_y: float):
        self.dx, self.dy = bridge_x - PARK_X, trolley_y - PARK_Y

    def _parts(self):
        return [(self.s_static, np.zeros(3)), (self.s_bridge, np.array([self.dx, 0, 0])),
                (self.s_trolley, np.array([self.dx, self.dy, 0]))]

    def cast(self, origins, dirs):
        t = np.full(len(origins), np.inf, np.float32)
        nrm = np.zeros((len(origins), 3), np.float32)
        for s, off in self._parts():
            r = s.cast_rays(o3d.core.Tensor(np.concatenate([origins - off, dirs], 1).astype(np.float32)))
            th = r["t_hit"].numpy()
            m = th < t
            t[m], nrm[m] = th[m], r["primitive_normals"].numpy()[m]
        return t, nrm

    def distance(self, pts) -> np.ndarray:
        d = np.full(len(pts), np.inf, np.float32)
        for s, off in self._parts():
            d = np.minimum(d, s.compute_distance(o3d.core.Tensor((pts - off).astype(np.float32))).numpy())
        return d

    def closest(self, pts):
        """Closest point and face normal on the static hangar (used by scan-to-map ICP)."""
        r = self.s_static.compute_closest_points(o3d.core.Tensor(pts.astype(np.float32)))
        return r["points"].numpy().astype(float), r["primitive_normals"].numpy().astype(float)

    def static_obstacle_grid(self, lo, res, shape, z_range):
        """Boolean 2D grid of cells blocked by fixed hangar structure within a height band."""
        xs = lo[0] + (np.arange(shape[0]) + 0.5) * res
        ys = lo[1] + (np.arange(shape[1]) + 0.5) * res
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        blocked = np.zeros(shape, bool)
        for z in np.arange(z_range[0], z_range[1] + 1e-6, res):
            q = np.stack([X.ravel(), Y.ravel(), np.full(X.size, z)], 1)
            blocked |= (self.s_static.compute_distance(o3d.core.Tensor(q.astype(np.float32))).numpy()
                        < res * 0.75).reshape(shape)
        return blocked
