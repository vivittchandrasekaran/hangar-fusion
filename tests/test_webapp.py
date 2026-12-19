import os

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_JOBS_DIR", str(tmp_path / "jobs"))
    import importlib
    import webapp.app as appmod
    importlib.reload(appmod)
    return TestClient(appmod.app), appmod


def test_health(client):
    c, _ = client
    r = c.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok" and r.json()["hangar_model"]


def test_index_served(client):
    c, _ = client
    r = c.get("/")
    assert r.status_code == 200 and "HANGAR" in r.text


def test_rejects_non_stl_upload(client):
    c, _ = client
    r = c.post("/api/jobs", files={"object_stl": ("x.stl", b"not a mesh", "application/octet-stream")})
    assert r.status_code == 400


def test_bad_job_id_and_download_whitelist(client):
    c, _ = client
    assert c.get("/api/jobs/..%2F..%2Fetc").status_code in (400, 404)
    assert c.get("/api/jobs/nonexistent/files/scan.ply").status_code == 404


def test_existing_run_browsable(client):
    c, appmod = client
    runs = [d for d in (appmod.ROOT / "outputs").iterdir() if (d / "run_report.json").exists() and (d / "scan.ply").exists()]
    if not runs:
        pytest.skip("no finished run in outputs/")
    rid = runs[0].name
    st = c.get(f"/api/jobs/{rid}").json()
    assert "scan.ply" in st["files"]
    assert c.get(f"/api/jobs/{rid}/files/truth_log.json").status_code == 404     # not downloadable
    sc = c.get(f"/api/jobs/{rid}/scene").json()
    assert "playback" in sc and "installation" in sc
    pv = c.get(f"/api/jobs/{rid}/preview?max_points=20000")
    assert pv.status_code == 200 and len(pv.content) > 1000
