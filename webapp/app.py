"""HANGAR-FUSION web app: upload an object STL, run the autonomous mission, inspect and download results.

    uvicorn webapp.app:app --host 0.0.0.0 --port 8000

Each job runs `main.py` in its own process (the uploaded STL goes only to the
simulator process and the post-run evaluator, exactly as on the command line).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
JOBS = Path(os.environ.get("HF_JOBS_DIR", ROOT / "outputs" / "jobs"))
HANGAR = ROOT / "data" / "Hangar_model.stl"
MAX_UPLOAD = 200 * 1024 * 1024
MAX_PARALLEL = int(os.environ.get("HF_MAX_PARALLEL", "1"))
DOWNLOADS = {"scan.ply", "run_report.json", "trajectory.json", "collision_log.json", "measurement_provenance.json",
             "metrics.json", "playback.json", "run.log"}
ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")

app = FastAPI(title="HANGAR-FUSION", version="1.0")
JOBS.mkdir(parents=True, exist_ok=True)
PROCS: dict[str, subprocess.Popen] = {}


def job_dir(job_id: str) -> Path:
    if not ID_RE.match(job_id):
        raise HTTPException(400, "bad job id")
    d = JOBS / job_id
    if not d.exists():
        # finished runs in outputs/ (e.g. the B787 reference run) are browsable read-only
        alt = ROOT / "outputs" / job_id
        if alt.exists() and (alt / "run_report.json").exists():
            return alt
        raise HTTPException(404, "unknown job")
    return d


def status_of(d: Path) -> dict:
    meta = json.loads((d / "job.json").read_text()) if (d / "job.json").exists() else {"id": d.name}
    proc = PROCS.get(d.name)
    if (d / "run_report.json").exists():
        rep = json.loads((d / "run_report.json").read_text())
        meta["state"] = rep.get("mission_state", "UNKNOWN")
        meta["metrics"] = rep.get("metrics_summary")
        meta["mission_time_s"] = rep.get("simulated_mission_time_s")
    elif proc is not None and proc.poll() is None:
        meta["state"] = "RUNNING"
    elif proc is not None:
        meta["state"] = "FAILED"
    else:
        meta.setdefault("state", "QUEUED" if not (d / "run.log").exists() else "INTERRUPTED")
    log = d / "run.log"
    if log.exists():
        lines = log.read_text(errors="replace").splitlines()
        meta["log_tail"] = [l for l in lines if not l.startswith("  export tile")][-25:]
        states = [l for l in lines if "state ->" in l]
        meta["phase"] = states[-1].split("state ->")[-1].strip() if states else "INITIALIZATION"
    meta["files"] = sorted(f.name for f in d.iterdir() if f.name in DOWNLOADS)
    return meta


@app.get("/api/health")
def health():
    return {"status": "ok", "hangar_model": HANGAR.exists(), "running_jobs": sum(p.poll() is None for p in PROCS.values()),
            "time": time.time()}


@app.post("/api/jobs")
async def create_job(object_stl: UploadFile = File(...)):
    if sum(p.poll() is None for p in PROCS.values()) >= MAX_PARALLEL:
        raise HTTPException(429, "a mission is already running; try again when it finishes")
    job_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    d = JOBS / job_id
    d.mkdir(parents=True)
    # stored under a neutral name: the original filename never reaches any process
    dst = d / "object_upload.stl"
    size = 0
    with open(dst, "wb") as f:
        while chunk := await object_stl.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD:
                shutil.rmtree(d)
                raise HTTPException(413, "file too large")
            f.write(chunk)
    try:
        import trimesh
        m = trimesh.load(dst, force="mesh")
        if len(m.faces) == 0:
            raise ValueError("no faces")
    except Exception as e:
        shutil.rmtree(d)
        raise HTTPException(400, f"not a valid STL mesh: {e}")
    (d / "job.json").write_text(json.dumps({"id": job_id, "created": time.time(), "faces": int(len(m.faces)),
                                            "bounds": np.round(m.bounds, 3).tolist()}))
    log = open(d / "run.log", "w")
    PROCS[job_id] = subprocess.Popen(
        [sys.executable, str(ROOT / "main.py"), "--hangar", str(HANGAR), "--object", str(dst), "--output", str(d)],
        stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT))
    return {"id": job_id, "state": "RUNNING"}


@app.get("/api/jobs")
def list_jobs():
    runs = []
    for base in (JOBS, ROOT / "outputs"):
        for d in sorted(base.iterdir()) if base.exists() else []:
            if d.is_dir() and d.name not in ("jobs",) and ((d / "job.json").exists() or (d / "run_report.json").exists()):
                try:
                    s = status_of(d)
                    runs.append({k: s.get(k) for k in ("id", "state", "metrics", "mission_time_s")} | {"id": d.name})
                except Exception:
                    continue
    return runs


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    return status_of(job_dir(job_id))


@app.get("/api/jobs/{job_id}/files/{name}")
def download(job_id: str, name: str):
    if name not in DOWNLOADS:
        raise HTTPException(404, "not downloadable")
    p = job_dir(job_id) / name
    if not p.exists():
        raise HTTPException(404, "not produced (yet)")
    return FileResponse(p, filename=name)


@app.get("/api/jobs/{job_id}/preview")
def preview(job_id: str, max_points: int = 1_500_000):
    """Decimated cloud for the viewer: little-endian float32 xyz + uint8 sensor per point."""
    d = job_dir(job_id)
    ply = d / "scan.ply"
    if not ply.exists():
        raise HTTPException(404, "no scan yet")
    cache = d / f"preview_{max_points}.bin"
    if not cache.exists() or cache.stat().st_mtime < ply.stat().st_mtime:
        from evaluation.evaluate import read_ply_full
        P, S, _ = read_ply_full(ply)
        if len(P) > max_points:
            idx = np.random.default_rng(0).choice(len(P), max_points, replace=False)
            P, S = P[idx], S[idx]
        cache.write_bytes(np.uint32(len(P)).tobytes() + P.astype("<f4").tobytes() + S.astype(np.uint8).tobytes())
    return Response(cache.read_bytes(), media_type="application/octet-stream")


@app.get("/api/jobs/{job_id}/scene")
def scene(job_id: str):
    """Everything the viewer draws except the clouds. Truth layers are post-run evaluation data."""
    d = job_dir(job_id)
    out = {}
    for name in ("playback.json", "collision_log.json", "metrics.json", "run_report.json"):
        p = d / name
        if p.exists():
            out[name.split(".")[0]] = json.loads(p.read_text())
    tl = d / "truth_log.json"
    if tl.exists():
        t = json.loads(tl.read_text())
        out["truth_trajectories"] = {k: v[:: max(1, len(v) // 3000)] for k, v in t["trajectories"].items()}
    from common import config
    sim = config.simulation()["installation"]
    rob = config.robots()
    out["installation"] = {"radars": sim["radars"], "uwb_anchors": sim["uwb_anchors"], "fiducials": sim["fiducials"],
                           "rover_dock": sim["rover_dock"], "drone_pad": sim["drone_pad"]}
    out["fov"] = {"zivid": [52.7, 42.2, 0.7, 1.7], "d455": [87, 58, 0.6, 6.0], "radar": [120, 30, 8, 50]}
    out["mounts"] = {"rover": rob["rover"]["mounts"], "drone": rob["drone"]["mounts"]}
    return JSONResponse(out)


@app.get("/api/jobs/{job_id}/object.stl")
def object_mesh(job_id: str):
    """Viewer-only ground-truth reference layer (never given to the autonomy)."""
    d = job_dir(job_id)
    p = d / "object_upload.stl"
    if not p.exists():
        ref = json.loads((d / "run_report.json").read_text()).get("object_reference") if (d / "run_report.json").exists() else None
        p = ROOT / ref if ref else None
    if p is None or not p.exists():
        raise HTTPException(404, "no object reference")
    return FileResponse(p, media_type="model/stl")


@app.get("/api/hangar.stl")
def hangar_mesh():
    return FileResponse(HANGAR, media_type="model/stl")


app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
