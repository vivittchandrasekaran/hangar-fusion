"""Post-run evaluator (truth side). Runs only after the mission has finished.

Metrics follow the challenge definition: a surface sample of the true object
is covered when an output point lies within 3 mm; points farther than 100 mm
from the surface are excluded from accuracy statistics. A 100 mm diagnostic
coverage is reported alongside. Pose errors compare the autonomy's estimated
(and registration-corrected) capture poses with the simulator's truth log.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh
from scipy.spatial import cKDTree

from autonomy.fusion import read_ply
from common.geometry import so3_log

SENSOR_NAMES = {0: "crane_zivid", 1: "drone_depth", 2: "rover_depth", 3: "rover_lidar"}


def sample_surface(mesh, n, seed=0):
    rng = np.random.default_rng(seed)
    tri = mesh.vertices[mesh.faces]
    area = mesh.area_faces
    f = rng.choice(len(area), n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    t = tri[f]
    return t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0])


def nearest_tiled(cloud, queries, max_d=0.1, tile=4.0):
    """Nearest cloud distance for each query (inf beyond max_d), tiled along x for memory."""
    out = np.full(len(queries), np.inf)
    if len(cloud) == 0:
        return out
    order = np.argsort(cloud[:, 0])
    cs = cloud[order]
    xs = cs[:, 0]
    x0, x1 = queries[:, 0].min(), queries[:, 0].max()
    for a in np.arange(x0, x1 + tile, tile):
        qm = (queries[:, 0] >= a) & (queries[:, 0] < a + tile)
        if not qm.any():
            continue
        i0, i1 = np.searchsorted(xs, [a - max_d, a + tile + max_d])
        if i1 <= i0:
            continue
        tree = cKDTree(cs[i0:i1])
        d, _ = tree.query(queries[qm], distance_upper_bound=max_d)
        out[qm] = d
    return out


def read_ply_full(path):
    """Read x, y, z and (if present) sensor ids."""
    with open(path, "rb") as f:
        hdr = b""
        while not hdr.endswith(b"end_header\n"):
            hdr += f.readline()
        text = hdr.decode()
    if "property uchar sensor" in text and "binary_little_endian" in text:
        n = int([l for l in text.splitlines() if l.startswith("element vertex")][0].split()[2])
        dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("sensor", "u1"), ("capture", "<u4")])
        with open(path, "rb") as f:
            f.seek(len(hdr))
            a = np.frombuffer(f.read(n * dt.itemsize), dt, count=n)
        return np.stack([a["x"], a["y"], a["z"]], 1).astype(np.float64), a["sensor"].copy(), a["capture"].copy()
    p = read_ply(path)
    return p, np.full(len(p), 255, np.uint8), np.zeros(len(p), np.uint32)


def pose_errors(truth, prov):
    tl = {c["capture_id"]: np.array(c["T_world_sensor"]) for c in truth["captures"]}
    out = {}
    for m in prov["captures"]:
        cid = m["capture_id"]
        if cid not in tl:
            continue
        Te = np.array(m["T_world_sensor_est"])
        if m.get("correction") is not None:
            Te = np.array(m["correction"]) @ Te
        Tt = tl[cid]
        dt = float(np.linalg.norm(Te[:3, 3] - Tt[:3, 3]))
        dr = float(np.degrees(np.linalg.norm(so3_log(Te[:3, :3].T @ Tt[:3, :3]))))
        out.setdefault(m["sensor"], []).append((dt, dr))
    res = {}
    for s, v in out.items():
        a = np.array(v)
        res[s] = {"n": len(a), "trans_mean_mm": float(a[:, 0].mean() * 1000),
                  "trans_median_mm": float(np.median(a[:, 0]) * 1000),
                  "trans_p95_mm": float(np.percentile(a[:, 0], 95) * 1000),
                  "rot_mean_deg": float(a[:, 1].mean()), "rot_p95_deg": float(np.percentile(a[:, 1], 95))}
    return res


def evaluate(object_path, out_dir, n_samples=2_000_000, log=print):
    out = Path(out_dir)
    mesh = trimesh.load(object_path, force="mesh")
    P, S, C = read_ply_full(out / "scan.ply")
    log(f"evaluating {len(P):,} points against {len(mesh.faces):,} faces ({mesh.area:.1f} m2)")
    samples = sample_surface(mesh, n_samples)
    d_s = nearest_tiled(P.astype(np.float64), samples, 0.1)
    cov3 = float(np.mean(d_s <= 0.003))
    cov100 = float(np.mean(d_s <= 0.1))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(mesh.vertices.astype(np.float32)), o3d.core.Tensor(mesh.faces.astype(np.uint32)))
    d_p = np.empty(len(P))
    for i in range(0, len(P), 2_000_000):
        d_p[i:i + 2_000_000] = scene.compute_distance(o3d.core.Tensor(P[i:i + 2_000_000].astype(np.float32))).numpy()
    inl = d_p <= 0.1
    per_sensor = {}
    for sid in np.unique(S):
        m = S == sid
        name = SENSOR_NAMES.get(int(sid), f"sensor_{sid}")
        ds = nearest_tiled(P[m], samples, 0.1)
        mi = inl & m
        per_sensor[name] = {"points": int(m.sum()),
                            "coverage_3mm": float(np.mean(ds <= 0.003)), "coverage_100mm": float(np.mean(ds <= 0.1)),
                            "rms_mm": float(np.sqrt(np.mean(d_p[mi] ** 2)) * 1000) if mi.any() else None,
                            "within_3mm_fraction": float(np.mean(d_p[m] <= 0.003)),
                            "outlier_fraction_gt_100mm": float(np.mean(~inl[m]))}
    truth = json.load(open(out / "truth_log.json"))
    coll = json.load(open(out / "collision_log.json"))
    prov = json.load(open(out / "measurement_provenance.json"))
    metrics = {
        "coverage_3mm": cov3,
        "coverage_100mm_diagnostic": cov100,
        "rms_error_mm_points_within_100mm": float(np.sqrt(np.mean(d_p[inl] ** 2)) * 1000) if inl.any() else None,
        "mean_abs_error_mm_points_within_100mm": float(np.mean(d_p[inl]) * 1000) if inl.any() else None,
        "points_total": int(len(P)),
        "points_within_3mm_fraction": float(np.mean(d_p <= 0.003)) if len(P) else 0.0,
        "outlier_fraction_gt_100mm": float(np.mean(~inl)) if len(P) else 0.0,
        "simulated_mission_time_s": truth["mission_time_s"],
        "simulated_mission_time_h": truth["mission_time_s"] / 3600,
        "collisions": coll["collision_count"],
        "per_sensor": per_sensor,
        "pose_error_by_sensor": pose_errors(truth, prov),
        "object_surface_area_m2": float(mesh.area),
        "surface_samples": n_samples,
        "method": "area-weighted uniform surface samples (seed 0); KD-tree nearest neighbour; "
                  "point-to-mesh distances by Open3D RaycastingScene",
    }
    with open(out / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=1)
    return metrics
