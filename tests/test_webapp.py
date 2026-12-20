import io
import json
import time

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient


def _stl_bytes(offset=(0, 0, 1), scale=1.0):
    m = trimesh.creation.box(extents=(2, 1, 1))
    m.apply_scale(scale)
    m.apply_translation(offset)
    buf = io.BytesIO()
    m.export(buf, file_type="stl")
    return buf.getvalue()


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("HF_JOBS_DIR", raising=False)
    monkeypatch.setenv("HF_DISABLE_WORKER", "1")       # never start real missions in unit tests
    monkeypatch.setenv("HF_MAX_QUEUE", "2")
    monkeypatch.setenv("HF_MAX_UPLOAD_MB", "1")
    import importlib
    import webapp.app as appmod
    importlib.reload(appmod)
    with TestClient(appmod.app) as c:
        yield c, appmod


def test_health(client):
    c, _ = client
    r = c.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok" and r.json()["hangar_model"]


def test_index_served(client):
    c, _ = client
    r = c.get("/")
    assert r.status_code == 200 and "HANGAR" in r.text


@pytest.mark.parametrize("payload,code", [
    (b"not a mesh", 400),
    (_stl_bytes(scale=1000.0), 400),                    # millimetre units -> larger than the hangar
    (_stl_bytes(offset=(500, 0, 0)), 400),              # outside the hangar
    (b"\0" * (2 * 2**20), 413),                         # over the 1 MB test limit
])
def test_rejects_bad_uploads(client, payload, code):
    c, appmod = client
    r = c.post("/api/jobs", files={"object_stl": ("x.stl", payload, "application/octet-stream")})
    assert r.status_code == code, r.text
    assert not any(appmod.JOBS.iterdir())               # nothing left behind


def test_valid_upload_is_queued_private_and_neutrally_named(client):
    c, appmod = client
    r = c.post("/api/jobs", files={"object_stl": ("../../evil name.stl", _stl_bytes(), "model/stl")})
    assert r.status_code == 200, r.text
    jid = r.json()["id"]
    assert appmod.JOB_RE.match(jid)                     # 128-bit random capability
    d = appmod.JOBS / jid
    assert sorted(p.name for p in d.iterdir()) == ["job.json", "object_upload.stl"]
    st = c.get(f"/api/jobs/{jid}").json()
    assert st["state"] == "QUEUED" and st["queue_position"] == 1
    assert jid not in json.dumps(c.get("/api/jobs").json())   # never listed for other users


def test_queue_is_bounded(client):
    c, _ = client
    for _ in range(2):
        assert c.post("/api/jobs", files={"object_stl": ("a.stl", _stl_bytes(), "model/stl")}).status_code == 200
    r = c.post("/api/jobs", files={"object_stl": ("a.stl", _stl_bytes(), "model/stl")})
    assert r.status_code == 429


def test_bad_ids_and_download_whitelist(client):
    c, _ = client
    assert c.get("/api/jobs/..%2F..%2Fetc").status_code in (400, 404)
    assert c.get("/api/jobs/nonexistent/files/scan.ply").status_code == 404
    assert c.get("/api/jobs/" + "0" * 32).status_code == 404
    assert c.get("/api/hangar/../../etc/passwd.stl").status_code == 404


def test_recover_requeues_and_retention(client):
    c, appmod = client
    jid = c.post("/api/jobs", files={"object_stl": ("a.stl", _stl_bytes(), "model/stl")}).json()["id"]
    d = appmod.JOBS / jid
    # simulate a server restart while the job was running
    appmod.write_meta(d, state="RUNNING")
    (d / "run.log").write_text("partial")
    with appmod.Q.mutex:
        appmod.Q.queue.clear()
    appmod.recover()
    m = appmod.read_meta(d)
    assert m["state"] == "QUEUED" and m["restarts"] == 1 and not (d / "run.log").exists()
    # retention: a young finished job and a queued job are kept, an old finished job is removed
    appmod.write_meta(d, state="COMPLETED", finished=time.time())
    assert appmod.cleanup() == []
    appmod.write_meta(d, state="COMPLETED", finished=time.time() - (appmod.RETENTION_H + 1) * 3600)
    assert appmod.cleanup() == [jid] and not d.exists()


def test_reference_run_browsable_and_streamed(client):
    c, appmod = client
    runs = [n for n in appmod.SHARED_RUNS if (appmod.REFERENCE_DIR / n / "scan.ply").exists()]
    if not runs:
        pytest.skip("no shared reference run present")
    rid = runs[0]
    st = c.get(f"/api/jobs/{rid}").json()
    assert "scan.ply" in st["files"]
    assert c.get(f"/api/jobs/{rid}/files/truth_log.json").status_code == 404     # not downloadable
    sc = c.get(f"/api/jobs/{rid}/scene").json()
    assert {"playback", "installation", "fov", "crane"} <= set(sc)
    pv = c.get(f"/api/jobs/{rid}/preview?max_points=20000")
    assert pv.status_code == 200
    n = np.frombuffer(pv.content[:4], np.uint32)[0]
    assert n == 20000 and len(pv.content) == 4 + n * 13
    with c.stream("GET", f"/api/jobs/{rid}/files/run_report.json") as r:
        assert r.status_code == 200 and json.loads(r.read())["mission_state"]


def test_pending_job_scene_shows_start_state_without_replay(client):
    client, _ = client
    """Right after upload the viewer gets the installation and the robots' mission-start poses
    (from config) and the object for display, but no trajectories exist yet."""
    r = client.post("/api/jobs", files={"object_stl": ("x.stl", _stl_bytes(), "model/stl")})
    jid = r.json()["id"]
    st = client.get(f"/api/jobs/{jid}").json()
    assert st["has_replay"] is False and st["has_object"] is True
    sc = client.get(f"/api/jobs/{jid}/scene").json()
    assert "truth_trajectories" not in sc and "truth_captures" not in sc
    ip = sc["initial_poses"]
    assert ip["rover"][:2] == sc["installation"]["rover_dock"]["xyz"][:2]
    assert ip["drone"][:2] == sc["installation"]["drone_pad"]["xyz"][:2]
    assert ip["head"][:2] == sc["crane"]["park"]
    assert client.get(f"/api/jobs/{jid}/object.stl").status_code == 200
