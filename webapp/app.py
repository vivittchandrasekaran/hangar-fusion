"""HANGAR-FUSION web app: upload an object STL, run the autonomous mission in the background,
follow its progress, replay it in 3D and download the stitched PLY and the run report.

    uvicorn webapp.app:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1

Design (deployment-relevant):
  * One background worker runs one mission at a time (HF_MAX_QUEUE jobs may wait in a bounded
    FIFO queue). Each mission is `main.py` in its own process group; the uploaded STL reaches only
    the simulator child process and the post-run evaluator, exactly as on the command line.
  * Job ids are random 128-bit capabilities. There is no endpoint that lists other people's
    jobs: a judge can open only the jobs whose id (link) they hold. Reference runs are shared
    only when named in HF_SHARED_RUNS.
  * State lives on disk under DATA_DIR (job.json per job), so a restart re-queues waiting jobs and
    re-runs a job interrupted by the restart once. Nothing is deleted before HF_RETENTION_HOURS
    (default 168 h > the 120 h judging window).
  * Downloads are streamed from disk (FileResponse); the viewer preview is a memory-mapped,
    subsampled copy, so the web process never loads a full multi-GB cloud.
  * Run a SINGLE uvicorn worker: the queue is in-process.
"""
from __future__ import annotations

import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
HANGAR = ROOT / "data" / "Hangar_model.stl"

DATA_DIR = Path(os.environ.get("DATA_DIR", os.environ.get("HF_DATA_DIR", ROOT / "outputs" / "webdata")))
JOBS = Path(os.environ.get("HF_JOBS_DIR", DATA_DIR / "jobs"))
REFERENCE_DIR = Path(os.environ.get("HF_REFERENCE_DIR", ROOT / "outputs"))
SHARED_RUNS = [s for s in os.environ.get("HF_SHARED_RUNS", "b787_demo").split(",") if s]
MAX_UPLOAD = int(float(os.environ.get("HF_MAX_UPLOAD_MB", "100")) * 2**20)
MAX_FACES = int(os.environ.get("HF_MAX_FACES", "3000000"))
MAX_QUEUE = int(os.environ.get("HF_MAX_QUEUE", "8"))
JOB_TIMEOUT_S = float(os.environ.get("HF_JOB_TIMEOUT_S", str(4 * 3600)))
RETENTION_H = float(os.environ.get("HF_RETENTION_HOURS", "168"))
MIN_FREE_GB = float(os.environ.get("HF_MIN_FREE_GB", "4"))
WORKER = os.environ.get("HF_DISABLE_WORKER", "0") != "1"

DOWNLOADS = {"scan.ply", "run_report.json", "trajectory.json", "collision_log.json", "measurement_provenance.json",
             "metrics.json", "run.log"}
ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
JOB_RE = re.compile(r"^[0-9a-f]{32}$")
TERMINAL = {"COMPLETED", "FAILED", "INTERRUPTED", "TIMEOUT", "REJECTED"}

JOBS.mkdir(parents=True, exist_ok=True)
Q: "queue.Queue[str]" = queue.Queue()
LOCK = threading.Lock()
CURRENT: dict = {"id": None, "proc": None}


# ------------------------------------------------------------------ job state on disk
def _meta_path(d: Path) -> Path:
    return d / "job.json"


def read_meta(d: Path) -> dict:
    try:
        return json.loads(_meta_path(d).read_text())
    except Exception:
        return {"id": d.name, "state": "UNKNOWN"}


def write_meta(d: Path, **upd) -> dict:
    with LOCK:
        m = read_meta(d) if _meta_path(d).exists() else {}
        m.update(upd)
        tmp = d / "job.json.tmp"
        tmp.write_text(json.dumps(m, indent=1))
        tmp.replace(_meta_path(d))
        return m


def job_dir(job_id: str) -> Path:
    """Resolve a job id (random capability) or a shared reference run name. Never a path."""
    if not ID_RE.match(job_id):
        raise HTTPException(400, "bad job id")
    if JOB_RE.match(job_id) and (JOBS / job_id / "job.json").exists():
        return JOBS / job_id
    if job_id in SHARED_RUNS and (REFERENCE_DIR / job_id / "run_report.json").exists():
        return REFERENCE_DIR / job_id
    raise HTTPException(404, "unknown job")


def queued_ids() -> list[str]:
    with Q.mutex:
        return list(Q.queue)


def status_of(d: Path) -> dict:
    meta = read_meta(d) if _meta_path(d).exists() else {"id": d.name, "state": "COMPLETED", "shared_reference": True}
    meta["id"] = d.name
    rep_p = d / "run_report.json"
    if rep_p.exists():
        try:
            rep = json.loads(rep_p.read_text())
            meta["mission_state"] = rep.get("mission_state")
            meta["metrics"] = rep.get("metrics_summary")
            meta["mission_time_s"] = rep.get("simulated_mission_time_s")
            meta["error"] = meta.get("error") or rep.get("error")
        except Exception:
            pass
    if meta.get("state") == "QUEUED":
        q = queued_ids()
        meta["queue_position"] = q.index(d.name) + 1 if d.name in q else None
    log = d / "run.log"
    if log.exists():
        lines = log.read_text(errors="replace").splitlines()
        meta["log_tail"] = [l for l in lines if not l.startswith("  export tile")][-25:]
        states = [l for l in lines if "state ->" in l]
        meta["phase"] = states[-1].split("state ->")[-1].strip() if states else (
            "STARTING" if meta.get("state") == "RUNNING" else None)
        sim_t = [float(m.group(1)) for m in (re.match(r"\[\s*([0-9.]+)s\]", l) for l in lines) if m]
        meta["simulated_time_s"] = max(sim_t) if sim_t else 0.0
    meta["files"] = sorted(f.name for f in d.iterdir() if f.name in DOWNLOADS)
    demo = d / "demo.json"
    if demo.exists():   # prerecorded benchmark run: large files hosted elsewhere
        dj = json.loads(demo.read_text())
        meta["demo"] = True
        meta["demo_note"] = dj.get("note")
        meta["external_files"] = {k: v for k, v in dj.items() if k in DOWNLOADS}
    meta["has_replay"] = (d / "truth_log.json").exists()
    meta["has_object"] = (d / "object_upload.stl").exists()
    return meta


# ------------------------------------------------------------------ worker
def _kill(proc: subprocess.Popen):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(20)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            pass


def run_job(job_id: str):
    d = JOBS / job_id
    if not d.exists() or read_meta(d).get("state") != "QUEUED":
        return
    write_meta(d, state="RUNNING", started=time.time())
    with open(d / "run.log", "a") as log:
        proc = subprocess.Popen(
            [sys.executable, "-u", str(ROOT / "main.py"), "--hangar", str(HANGAR),
             "--object", str(d / "object_upload.stl"), "--output", str(d)],
            stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT), start_new_session=True)
        CURRENT.update(id=job_id, proc=proc)
        try:
            rc = proc.wait(timeout=JOB_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            _kill(proc)
            rc = None
        finally:
            CURRENT.update(id=None, proc=None)
    if rc is None:
        write_meta(d, state="TIMEOUT", finished=time.time(), error=f"exceeded {JOB_TIMEOUT_S:.0f} s wall time")
        return
    rep = d / "run_report.json"
    ms = json.loads(rep.read_text()).get("mission_state") if rep.exists() else None
    if ms == "COMPLETED" and (d / "scan.ply").exists():
        write_meta(d, state="COMPLETED", finished=time.time(), returncode=rc)
    else:
        write_meta(d, state="FAILED", finished=time.time(), returncode=rc,
                   error=f"mission state {ms}" if ms else f"process exited with code {rc} (see run.log)")


def worker():
    while True:
        job_id = Q.get()
        try:
            run_job(job_id)
        except Exception as e:  # never let the worker die
            try:
                write_meta(JOBS / job_id, state="FAILED", finished=time.time(), error=f"worker error: {e}")
            except Exception:
                pass


def cleanup(now: float | None = None) -> list[str]:
    """Delete only finished jobs older than the retention period."""
    now = now or time.time()
    removed = []
    for d in JOBS.iterdir() if JOBS.exists() else []:
        if not (d.is_dir() and JOB_RE.match(d.name)):
            continue
        m = read_meta(d)
        if m.get("state") in TERMINAL and now - float(m.get("finished") or m.get("created") or now) > RETENTION_H * 3600:
            shutil.rmtree(d, ignore_errors=True)
            removed.append(d.name)
    return removed


def recover():
    """On start-up: re-queue waiting jobs; re-run (once) a job that a restart interrupted."""
    jobs = []
    for d in JOBS.iterdir():
        if d.is_dir() and JOB_RE.match(d.name) and _meta_path(d).exists():
            jobs.append((read_meta(d), d))
    for m, d in sorted(jobs, key=lambda x: x[0].get("created", 0)):
        if m.get("state") == "RUNNING":
            if m.get("restarts", 0) < 1:
                for f in d.iterdir():
                    if f.name not in ("job.json", "object_upload.stl"):
                        shutil.rmtree(f, ignore_errors=True) if f.is_dir() else f.unlink()
                write_meta(d, state="QUEUED", restarts=m.get("restarts", 0) + 1,
                           note="re-queued after a server restart interrupted the run")
                Q.put(d.name)
            else:
                write_meta(d, state="INTERRUPTED", finished=time.time(), error="interrupted twice by server restarts")
        elif m.get("state") == "QUEUED":
            Q.put(d.name)


def janitor():
    while True:
        time.sleep(3600)
        cleanup()


@asynccontextmanager
async def lifespan(_app):
    cleanup()
    if WORKER:
        recover()
        threading.Thread(target=worker, daemon=True).start()
        threading.Thread(target=janitor, daemon=True).start()
    yield
    if CURRENT["proc"] is not None:      # shutting down: stop the mission; it is re-queued on restart
        _kill(CURRENT["proc"])


app = FastAPI(title="HANGAR-FUSION", version="1.1", lifespan=lifespan)


# ------------------------------------------------------------------ upload validation
_HANGAR_BOUNDS = None


def hangar_bounds():
    global _HANGAR_BOUNDS
    if _HANGAR_BOUNDS is None:
        import trimesh
        _HANGAR_BOUNDS = trimesh.load(HANGAR, force="mesh").bounds
    return _HANGAR_BOUNDS


def validate_mesh(path: Path) -> dict:
    import trimesh
    try:
        m = trimesh.load(path, file_type="stl", force="mesh")
    except Exception as e:
        raise HTTPException(400, f"not a readable STL file ({type(e).__name__})")
    if not isinstance(m, trimesh.Trimesh) or len(m.faces) == 0:
        raise HTTPException(400, "the STL contains no triangles")
    if len(m.faces) > MAX_FACES:
        raise HTTPException(400, f"mesh has {len(m.faces):,} triangles; the limit is {MAX_FACES:,}")
    if not np.all(np.isfinite(m.vertices)) or m.area <= 0:
        raise HTTPException(400, "mesh has non-finite vertices or zero area")
    lo, hi = m.bounds
    hlo, hhi = hangar_bounds()
    if np.max(hi - lo) > np.max(hhi - hlo):
        raise HTTPException(400, f"object extent {np.round(hi - lo, 1).tolist()} m is larger than the hangar "
                                 "(the hangar STL is in metres; is the object in millimetres?)")
    if np.any(hi < hlo) or np.any(lo > hhi):
        raise HTTPException(400, f"object bounds {np.round(m.bounds, 2).tolist()} lie outside the hangar "
                                 f"{np.round(hangar_bounds(), 1).tolist()} (hangar frame, metres)")
    return {"faces": int(len(m.faces)), "bounds": np.round(m.bounds, 3).tolist()}


# ------------------------------------------------------------------ API
@app.get("/api/health")
def health():
    free = shutil.disk_usage(JOBS).free / 2**30
    return {"status": "ok", "hangar_model": HANGAR.exists(), "running": CURRENT["id"] is not None,
            "queued": Q.qsize(), "max_queue": MAX_QUEUE, "disk_free_gb": round(free, 1), "time": time.time()}


@app.post("/api/jobs")
async def create_job(request: Request, object_stl: UploadFile = File(...)):
    cl = request.headers.get("content-length")
    if cl and cl.isdigit() and int(cl) > MAX_UPLOAD + 1_000_000:
        raise HTTPException(413, f"file too large (limit {MAX_UPLOAD // 2**20} MB)")
    if Q.qsize() >= MAX_QUEUE:
        raise HTTPException(429, f"the queue is full ({MAX_QUEUE} missions waiting); please try again later")
    if shutil.disk_usage(JOBS).free / 2**30 < MIN_FREE_GB:
        raise HTTPException(507, "the server is low on disk space; please try again later")
    job_id = uuid.uuid4().hex
    d = JOBS / job_id
    d.mkdir(parents=True)
    # stored under a neutral name inside a random directory: the client filename is never used
    dst = d / "object_upload.stl"
    size = 0
    try:
        with open(dst, "wb") as f:
            while chunk := await object_stl.read(1 << 20):
                size += len(chunk)
                if size > MAX_UPLOAD:
                    raise HTTPException(413, f"file too large (limit {MAX_UPLOAD // 2**20} MB)")
                f.write(chunk)
        info = validate_mesh(dst)
    except HTTPException:
        shutil.rmtree(d, ignore_errors=True)
        raise
    write_meta(d, id=job_id, created=time.time(), state="QUEUED", upload_bytes=size, **info)
    Q.put(job_id)
    st = status_of(d)
    return {"id": job_id, "state": "QUEUED", "queue_position": st.get("queue_position"),
            "link": f"/#job={job_id}", "note": "keep this id/link: it is the only way to open this run"}


@app.get("/api/jobs")
def list_shared():
    """Only explicitly shared reference runs are listed. User jobs are private to whoever holds the id."""
    out = []
    for name in SHARED_RUNS:
        d = REFERENCE_DIR / name
        if (d / "run_report.json").exists():
            s = status_of(d)
            out.append({k: s.get(k) for k in ("id", "state", "metrics", "mission_time_s")})
    return out


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    return status_of(job_dir(job_id))


@app.get("/api/jobs/{job_id}/files/{name}")
def download(job_id: str, name: str):
    if name not in DOWNLOADS:
        raise HTTPException(404, "not downloadable")
    d = job_dir(job_id)
    p = d / name
    if not p.exists():
        raise HTTPException(404, "not produced (yet)")
    st = read_meta(d) if _meta_path(d).exists() else {"state": "COMPLETED"}
    if name == "scan.ply" and st.get("state") == "RUNNING":
        raise HTTPException(409, "the scan is still being written")
    return FileResponse(p, filename=name if d.parent == REFERENCE_DIR else f"{name}")


def _preview_bytes(ply: Path, max_points: int) -> bytes:
    """Subsample with a memory map: never holds the full cloud in RAM."""
    from scripts.downsample_ply import open_ply
    a, _ = open_ply(ply)
    n = len(a)
    if n > max_points:
        idx = np.sort(np.random.default_rng(0).choice(n, max_points, replace=False))
        sub = np.concatenate([np.asarray(a[idx[i:i + 1_000_000]]) for i in range(0, len(idx), 1_000_000)])
    else:
        sub = np.asarray(a)
    P = np.stack([sub["x"], sub["y"], sub["z"]], 1).astype("<f4")
    return np.uint32(len(sub)).tobytes() + P.tobytes() + sub["sensor"].astype(np.uint8).tobytes()


@app.get("/api/jobs/{job_id}/preview")
def preview(job_id: str, max_points: int = 1_500_000):
    """Decimated cloud for the viewer: uint32 n, float32 xyz * n, uint8 sensor * n."""
    max_points = int(np.clip(max_points, 1000, 3_000_000))
    d = job_dir(job_id)
    ply = d / "scan.ply"
    pre = d / f"preview_{max_points}.bin"
    if not ply.exists():                           # prerecorded demo ships only its preview
        pres = sorted(d.glob("preview_*.bin"), key=lambda f: int(f.stem.split("_")[1]))
        if pres:
            return FileResponse(pres[0], media_type="application/octet-stream")
    if not ply.exists() or (read_meta(d).get("state") == "RUNNING" if _meta_path(d).exists() else False):
        raise HTTPException(404, "no scan yet")
    cache_dir = d if os.access(d, os.W_OK) else DATA_DIR / "preview_cache" / job_id
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"preview_{max_points}.bin"
    if not cache.exists() or cache.stat().st_mtime < ply.stat().st_mtime:
        tmp = cache.with_suffix(".tmp")
        tmp.write_bytes(_preview_bytes(ply, max_points))
        tmp.replace(cache)
    return FileResponse(cache, media_type="application/octet-stream")


def _thin(rows, n=20000):
    return rows[:: max(1, len(rows) // n)] + ([rows[-1]] if rows and len(rows) > n else [])


@app.get("/api/jobs/{job_id}/scene")
def scene(job_id: str):
    """Everything the viewer draws except the clouds. Physical-state layers come from the
    simulator's recorded truth log (written after the mission); estimated layers from playback."""
    d = job_dir(job_id)
    out = {}
    for name in ("playback.json", "collision_log.json", "metrics.json", "run_report.json"):
        p = d / name
        if p.exists():
            out[name.split(".")[0]] = json.loads(p.read_text())
    tl = d / "truth_log.json"
    if tl.exists():
        t = json.loads(tl.read_text())
        out["truth_trajectories"] = {k: _thin(v) for k, v in t["trajectories"].items()}
        out["truth_captures"] = [{"t": c["t"], "sensor": c["sensor"], "T": c["T_world_sensor"]}
                                 for c in t["captures"]]
    from common import config
    sim = config.simulation()["installation"]
    rob = config.robots()
    out["installation"] = {"radars": sim["radars"], "uwb_anchors": sim["uwb_anchors"], "fiducials": sim["fiducials"],
                           "rover_dock": sim["rover_dock"], "drone_pad": sim["drone_pad"]}
    sens = config.sensors()

    v = lambda x: x["value"] if isinstance(x, dict) else x
    rad, lid = sens["radar_west"], sens["rover_lidar"]
    out["fov"] = {   # [horizontal_deg, vertical_deg(or [min,max]), near_m, far_m] straight from config/sensors.yaml
        "radar": [v(rad["fov_azimuth_deg"]), v(rad["fov_elevation_deg"]), rad["sim"]["min_report_range_m"],
                  v(rad["max_range_m"])],
        "rover_lidar": [v(lid["fov_horizontal_deg"]), v(lid["fov_vertical_deg"]), *v(lid["range_m"])],
        "rover_depth": [*v(sens["rover_depth"]["fov_deg"]), *v(sens["rover_depth"]["range_m"])],
        "drone_depth": [*v(sens["drone_depth"]["fov_deg"]), *v(sens["drone_depth"]["range_m"])],
        "crane_zivid": [*v(sens["crane_zivid"]["fov_deg"]), sens["crane_zivid"]["sim"]["min_range_m"],
                        sens["crane_zivid"]["sim"]["max_range_m"]],
    }
    out["mounts"] = {"rover": rob["rover"]["mounts"], "drone": rob["drone"]["mounts"]}
    crane = rob["crane"]
    park = [crane["parked_bridge_x_m"], crane["parked_trolley_y_m"]]
    out["crane"] = {"hook_bottom_z_m": crane["hook_bottom_z_m"], "park": park,
                    "zivid_offset_below_head_m": crane["head"]["zivid_offset_below_head_m"]}
    # mission-start poses (installation config; same values the simulator starts from), so the
    # viewer can show the parked robots before any replay exists
    import math
    out["initial_poses"] = {
        "rover": [*sim["rover_dock"]["xyz"][:2], 0.0, math.radians(sim["rover_dock"].get("yaw_deg", 0.0))],
        "drone": [*sim["drone_pad"]["xyz"][:2], 0.26, math.radians(sim["drone_pad"].get("yaw_deg", 0.0))],
        "head": [*park, crane["head"]["max_head_z_m"], 0.0]}
    return JSONResponse(out)


@app.get("/api/jobs/{job_id}/object.stl")
def object_mesh(job_id: str):
    """Viewer-only ground-truth reference layer of THIS job (never given to the autonomy)."""
    d = job_dir(job_id)
    p = d / "object_upload.stl"
    if not p.exists():
        ref = json.loads((d / "run_report.json").read_text()).get("object_reference") if (d / "run_report.json").exists() else None
        p = (ROOT / ref) if ref else None
        if p is not None and ROOT not in p.resolve().parents:
            p = None
    if p is None or not p.exists():
        raise HTTPException(404, "no object reference")
    return FileResponse(p, media_type="model/stl")


@app.get("/api/hangar.stl")
def hangar_mesh():
    return FileResponse(HANGAR, media_type="model/stl")


@app.get("/api/hangar/{part}.stl")
def hangar_part(part: str):
    """The supplied hangar STL split into the static building and the moving crane parts
    (bridge, trolley+hook block, in the parked pose) so the viewer can animate the crane."""
    if part not in ("static", "bridge", "trolley"):
        raise HTTPException(404, "unknown part")
    cache = DATA_DIR / "cache" / f"hangar_{part}.stl"
    if not cache.exists() or cache.stat().st_mtime < HANGAR.stat().st_mtime:
        import trimesh
        from simulator.world import split_hangar      # geometry of the KNOWN hangar only
        cache.parent.mkdir(parents=True, exist_ok=True)
        for name, m in zip(("static", "bridge", "trolley"), split_hangar(trimesh.load(HANGAR, force="mesh"))):
            m.export(DATA_DIR / "cache" / f"hangar_{name}.stl")
    return FileResponse(cache, media_type="model/stl")


app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
