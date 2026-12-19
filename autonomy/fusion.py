"""Point storage, filtering and PLY export.

Every capture is converted to world coordinates with the ESTIMATED sensor pose,
cleaned (validity, known-hangar removal, confidence), voxel-reduced and stored
on disk with its provenance. At export, the registration corrections are
applied, points are cropped to the sensed object bounding box, coarse sensor
points are suppressed where precise Zivid data exist, outliers are removed and
the result is written as binary PLY with per-point sensor and capture ids.
Processing is tiled along x to bound memory.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from common.geometry import apply_T

SENSOR_IDS = {"crane_zivid": 0, "drone_depth": 1, "rover_depth": 2, "rover_lidar": 3}


def voxel_reduce(pts, voxel, *extra):
    """Centroid per occupied voxel. extra arrays are reduced by first occurrence."""
    if len(pts) == 0:
        return (pts, *extra)
    k = np.floor(pts / voxel).astype(np.int64)
    k -= k.min(0)
    dims = k.max(0) + 1
    key = (k[:, 0] * dims[1] + k[:, 1]) * dims[2] + k[:, 2]
    uniq, first, inv = np.unique(key, return_index=True, return_inverse=True)
    cnt = np.bincount(inv).astype(np.float64)
    out = np.stack([np.bincount(inv, weights=pts[:, i]) / cnt for i in range(3)], 1).astype(np.float32)
    return (out, *[e[first] for e in extra])


def sor(pts, k=12, std_ratio=3.0):
    """Statistical outlier removal (mean k-NN distance)."""
    if len(pts) < k + 1:
        return np.ones(len(pts), bool)
    d, _ = cKDTree(pts).query(pts, k=k + 1)
    m = d[:, 1:].mean(1)
    return m < m.mean() + std_ratio * m.std()


class CaptureStore:
    def __init__(self, work_dir):
        self.dir = Path(work_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.meta = {}

    def add(self, cid, sensor, robot, t, T_est, pts_world, info=None):
        np.save(self.dir / f"c{cid:06d}.npy", pts_world.astype(np.float32))
        lo = pts_world.min(0).tolist() if len(pts_world) else None
        hi = pts_world.max(0).tolist() if len(pts_world) else None
        self.meta[cid] = {"capture_id": cid, "sensor": sensor, "robot": robot, "t": t,
                          "T_world_sensor_est": np.round(T_est, 6).tolist(), "n_points": int(len(pts_world)),
                          "bbox": [lo, hi], "correction": None, **(info or {})}

    def load(self, cid):
        return np.load(self.dir / f"c{cid:06d}.npy")

    def set_correction(self, cid, T):
        self.meta[cid]["correction"] = np.round(T, 8).tolist()

    def corrected(self, cid):
        p = self.load(cid).astype(np.float64)
        T = self.meta[cid]["correction"]
        return (apply_T(np.array(T), p) if T is not None else p).astype(np.float32)


def write_ply(path, pts, sensor, capture):
    n = len(pts)
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("sensor", "u1"), ("capture", "<u4")])
    arr = np.empty(n, dt)
    arr["x"], arr["y"], arr["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    arr["sensor"], arr["capture"] = sensor, capture
    header = ("ply\nformat binary_little_endian 1.0\n"
              "comment HANGAR-FUSION object-only stitched scan (world/hangar frame, metres)\n"
              "comment sensor: 0=crane_zivid 1=drone_depth 2=rover_depth 3=rover_lidar\n"
              f"element vertex {n}\nproperty float x\nproperty float y\nproperty float z\n"
              "property uchar sensor\nproperty uint capture\nend_header\n")
    with open(path, "wb") as f:
        f.write(header.encode())
        f.write(arr.tobytes())


def read_ply(path):
    """Reader for binary little-endian PLY with float x/y/z first (any extra vertex properties)."""
    with open(path, "rb") as f:
        hdr = b""
        while not hdr.endswith(b"end_header\n"):
            line = f.readline()
            if not line:
                raise ValueError("bad PLY header")
            hdr += line
        lines = hdr.decode(errors="replace").splitlines()
        if "format binary_little_endian 1.0" not in lines and not any(l.startswith("format ascii") for l in lines):
            raise ValueError("unsupported PLY format")
        n, props, in_vertex = 0, [], False
        tmap = {"float": "<f4", "float32": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1", "char": "i1",
                "short": "<i2", "ushort": "<u2", "int": "<i4", "uint": "<u4", "int32": "<i4", "uint32": "<u4"}
        for l in lines:
            t = l.split()
            if t[:2] == ["element", "vertex"]:
                n, in_vertex = int(t[2]), True
            elif t and t[0] == "element":
                in_vertex = False
            elif in_vertex and t[0] == "property":
                props.append((t[2], tmap[t[1]]))
        if any(l.startswith("format ascii") for l in lines):
            data = np.loadtxt(f, max_rows=n)
            return data[:, :3].astype(np.float64)
        arr = np.frombuffer(f.read(n * np.dtype(props).itemsize), dtype=np.dtype(props), count=n)
        return np.stack([arr["x"], arr["y"], arr["z"]], 1).astype(np.float64)


def export(store, hangar, bbox, cfg, out_path, tile=4.0, log=print):
    """Tile-wise merge of all stored captures into the final object-only cloud."""
    lo, hi = np.asarray(bbox[0]), np.asarray(bbox[1])
    vox = {"crane_zivid": cfg["zivid_voxel_m"], "drone_depth": cfg["depth_voxel_m"],
           "rover_depth": cfg["depth_voxel_m"], "rover_lidar": cfg["lidar_voxel_m"]}
    margin = cfg.get("hangar_margin", 0.03)
    supp = cfg["coarse_suppression_radius_m"]
    edges = np.arange(lo[0], hi[0] + tile, tile)
    caps = list(store.meta.values())
    stats = {s: 0 for s in SENSOR_IDS}
    removed = {"hangar": 0, "outside_bbox": 0, "suppressed": 0, "sor": 0}
    chunks = []
    for x0 in edges[:-1]:
        x1 = x0 + tile
        per = {s: ([], []) for s in SENSOR_IDS}
        for m in caps:
            b = m["bbox"]
            if b[0] is None or b[1][0] < x0 - 0.1 or b[0][0] > x1 + 0.1:
                continue
            p = store.corrected(m["capture_id"])
            sel = (p[:, 0] >= x0) & (p[:, 0] < x1)
            p = p[sel]
            inb = np.all((p >= lo) & (p <= hi), axis=1)
            removed["outside_bbox"] += int((~inb).sum())
            p = p[inb]
            if len(p) == 0:
                continue
            per[m["sensor"]][0].append(p)
            per[m["sensor"]][1].append(np.full(len(p), m["capture_id"], np.uint32))
        tile_pts = {}
        for s, (ps, cs) in per.items():
            if not ps:
                continue
            p, c = np.concatenate(ps), np.concatenate(cs)
            p, c = voxel_reduce(p, vox[s], c)
            near = hangar.distance(p) < margin + (0.0 if s == "crane_zivid" else 2 * vox[s])
            removed["hangar"] += int(near.sum())
            tile_pts[s] = (p[~near], c[~near])
        if "crane_zivid" in tile_pts and len(tile_pts["crane_zivid"][0]):
            tree = cKDTree(tile_pts["crane_zivid"][0])
            for s in ("drone_depth", "rover_depth", "rover_lidar"):
                if s in tile_pts and len(tile_pts[s][0]):
                    d, _ = tree.query(tile_pts[s][0], distance_upper_bound=supp)
                    keep = ~np.isfinite(d)
                    removed["suppressed"] += int((~keep).sum())
                    tile_pts[s] = (tile_pts[s][0][keep], tile_pts[s][1][keep])
        for s, (p, c) in tile_pts.items():
            if s != "crane_zivid" and len(p):
                k = sor(p, cfg["sor_neighbors"], cfg["sor_std_ratio"])
                removed["sor"] += int((~k).sum())
                p, c = p[k], c[k]
            stats[s] += len(p)
            chunks.append((p, np.full(len(p), SENSOR_IDS[s], np.uint8), c))
        log(f"  export tile x=[{x0:.1f},{x1:.1f}) -> {sum(len(t[0]) for t in tile_pts.values())} pts")
    if chunks:
        P = np.concatenate([c[0] for c in chunks])
        S = np.concatenate([c[1] for c in chunks])
        C = np.concatenate([c[2] for c in chunks])
    else:
        P, S, C = np.zeros((0, 3), np.float32), np.zeros(0, np.uint8), np.zeros(0, np.uint32)
    write_ply(out_path, P, S, C)
    return {"points": int(len(P)), "per_sensor": stats, "removed": removed}
