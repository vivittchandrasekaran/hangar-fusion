"""Benchmark voxel-downsampled versions of a scan against the ground-truth object (evaluation only).

    python scripts/benchmark_downsample.py --run outputs/b787 --object data/b787_10.stl --voxels 2 3 5 10

Writes <run>/downsample/scan_<v>mm.ply and <run>/downsample/benchmark.json.
The full-resolution scan.ply is never modified. Metrics use the same evaluator
functions and the same 2 M surface samples (seed 0) as evaluation/evaluate.py.
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluation.evaluate import nearest_tiled, read_ply_full, sample_surface  # noqa: E402
from scripts.downsample_ply import downsample  # noqa: E402


def score(ply, mesh, samples, scene):
    t0 = time.time()
    P, S, _ = read_ply_full(ply)
    d_s = nearest_tiled(P, samples, 0.1)
    d_p = np.empty(len(P))
    for i in range(0, len(P), 2_000_000):
        d_p[i:i + 2_000_000] = scene.compute_distance(o3d.core.Tensor(P[i:i + 2_000_000].astype(np.float32))).numpy()
    inl = d_p <= 0.1
    return {"file": str(ply), "points": int(len(P)), "file_size_mb": round(Path(ply).stat().st_size / 2**20, 1),
            "coverage_3mm": float(np.mean(d_s <= 0.003)), "coverage_100mm": float(np.mean(d_s <= 0.1)),
            "rms_mm": float(np.sqrt(np.mean(d_p[inl] ** 2)) * 1000),
            "evaluation_runtime_s": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--object", required=True)
    ap.add_argument("--voxels", type=float, nargs="+", default=[2, 3, 5, 10], help="mm")
    ap.add_argument("--skip-full", action="store_true")
    a = ap.parse_args()
    run = Path(a.run)
    out = run / "downsample"
    out.mkdir(exist_ok=True)
    mesh = trimesh.load(a.object, force="mesh")
    samples = sample_surface(mesh, 2_000_000)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(mesh.vertices.astype(np.float32)), o3d.core.Tensor(mesh.faces.astype(np.uint32)))
    res = []
    if not a.skip_full:
        r = score(run / "scan.ply", mesh, samples, scene)
        r["voxel_mm"] = None
        res.append(r)
        print(json.dumps(r), flush=True)
    for v in a.voxels:
        dst = out / f"scan_{v:g}mm.ply"
        t0 = time.time()
        downsample(run / "scan.ply", dst, v / 1000)
        r = score(dst, mesh, samples, scene)
        r["voxel_mm"] = v
        r["downsample_runtime_s"] = round(time.time() - t0 - r["evaluation_runtime_s"], 1)
        res.append(r)
        print(json.dumps(r), flush=True)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mb = peak / 2**20 if sys.platform == "darwin" else peak / 1024
    with open(out / "benchmark.json", "w") as f:
        json.dump({"results": res, "peak_rss_mb_benchmark_process": round(peak_mb),
                   "note": "evaluation only; same 2M surface samples (seed 0) as evaluation/evaluate.py"}, f, indent=1)


if __name__ == "__main__":
    main()
