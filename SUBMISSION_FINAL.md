# HANGAR-FUSION — final submission package

## Links

| Item | Link / path |
|---|---|
| GitHub repository (public) | https://github.com/vivittchandrasekaran/hangar-fusion |
| Release with B787 outputs + BOM PDF | https://github.com/vivittchandrasekaran/hangar-fusion/releases/tag/v1.0 |
| Public simulation (upload STL → background run → PLY download, 3D replay) | http://34.27.81.117 |
| BOM + system write-up PDF | `submission/HangarFusion_BOM_and_System_Writeup.pdf` |
| Sensor configuration (FoV, range, resolution, noise, datasheet links) | `config/sensors.yaml` |
| 17-rule compliance matrix | `docs/compliance.md` |
| Viewer evidence (Rule 16/17) | `docs/evidence/01..05*.png` (local), `06..08*.png` (public site, Chrome) |

## Using the public simulation (judges)

0. **No upload needed:** click **▶ Watch B787 Demo — No Upload Required**. It replays the completed B787-10
   benchmark mission from its recorded simulator data (banner: *prerecorded benchmark demo*; not a new run), with
   the 1.5 M-point preview, metrics, collision log and a link to the full 1.54 GB `scan.ply` on the GitHub release.
1. Open http://34.27.81.117, choose an STL (hangar frame, metres), click **Upload & run mission**. Right after the
   upload the object (display only; never given to the autonomy) and all robots, crane, radars, UWB anchors,
   AprilTags, pad and dock are shown at their mission-start poses, with a live progress panel (queue position,
   phase, elapsed time, log). Replay controls stay disabled until real replay data exists; when the mission
   completes, the replay loads and starts automatically. The speed selector only changes the replay animation.
2. Keep the private link shown (`/#job=<id>`); runs are queued and executed one at a time.
3. When the state is COMPLETED, download `scan.ply` and `run_report.json` from the Downloads list, and press ▶
   to replay the run (crane, robots, fields of view, captures, collisions).
Runs are kept for 168 h (7 days) after completion.

## Local reproduction

```bash
git clone https://github.com/vivittchandrasekaran/hangar-fusion && cd hangar-fusion
./setup.sh                                   # Linux: PYTHON=python3.12 ./setup.sh (see README)
# place the organiser object STL, e.g. data/b787_10.stl (not redistributed in this repo)
.venv/bin/python main.py --object data/b787_10.stl --output outputs/b787
.venv/bin/python -m pytest -q                # 47 tests (46 pass + 1 skipped in a fresh clone)
./run_local.sh                               # web app on http://localhost:8000
```

## Measured results

All runs: same code and configuration, seed 7, evaluated by `evaluation/evaluate.py` (2 M surface samples).

| Object | Where run | 3 mm cov. | 100 mm cov. | RMS | Points | Sim. time | Collisions |
|---|---|---|---|---|---|---|---|
| B787-10 (release version) | Mac, native | **26.08 %** | 90.53 % | 6.20 mm | 90,751,342 | 5.66 h | 0 (audit 0) |
| B787-10 (preserved baseline, older collision check) | Mac, native | 26.08 % | 90.53 % | 6.20 mm | 90,751,342 | 5.66 h | 0 |
| Rotated small aircraft | Mac, native | 30.80 % | 95.55 % | 9.30 mm | 9,054,970 | 2.45 h | 0 |
| Box 6×3×2 m | Mac, native | 23.09 % | 73.04 % | 14.28 mm | 3,842,335 | 1.67 h | 0 |
| Independent helicopter-like object (new pose, 37° yaw) | Docker linux/amd64 on the Mac | 31.15 % | 90.25 % | 11.34 mm | 3,617,328 | 1.18 h | 0 |
| Independent helicopter-like object | **public site** (GCE e2-standard-4) | 28.67 % | 90.96 % | 12.01 mm | 3,553,617 | 1.39 h | 0 (audit 0) |
| Rotated small aircraft (queued 2nd job) | **public site** | 31.83 % | 95.59 % | 9.10 mm | 9,223,512 | 2.61 h | 0 |
| B787-10 uploaded through the browser | **public site** | 25.60 % | 89.83 % | 5.49 mm | 89,547,487 | 5.61 h | 0 |

B787 wall time 16.7 min (Mac M-series, 8 cores). Peak RAM: 5.07 GB (autonomy + evaluator process, B787);
helicopter: 1.2 GB + 0.5 GB simulator.

Output size (B787, `outputs/b787/downsample/benchmark.json`), original points only, one per voxel:

| Voxel | Points | Size | 3 mm cov. | 100 mm cov. | RMS | Eval. time |
|---|---|---|---|---|---|---|
| full (official) | 90.75 M | 1471 MB | 26.08 % | 90.53 % | 6.20 mm | 75 s |
| 2 mm | 86.10 M | 1396 MB | 26.06 % | 90.53 % | 6.36 mm | 77 s |
| 3 mm | 71.74 M | 1163 MB | 25.84 % | 90.53 % | 6.93 mm | 71 s |
| 5 mm | 33.27 M | 540 MB | 21.05 % | 90.53 % | 9.91 mm | 30 s |
| 10 mm | 10.70 M | 173 MB | 7.29 % | 90.52 % | 15.45 mm | 9 s |

The full-resolution cloud stays the official output; thinning always cost 3 mm coverage.

## Collision logs

Every run writes `collision_log.json` (contact time, robots, penetration, pose, plus the independent robot-robot
audit). All reported missions: 0 collisions. Detection itself is demonstrated by `scripts/collision_demo.py`
(rover→object, rover→parked drone, drone→crane head with drone lost and falling, head→object: 4 events, audit
agrees) and by `tests/test_collision.py`.

## Deployment (Google Cloud)

* Project `hangar-fusion`, VM `hangar-fusion-vm`, zone us-central1-a, e2-standard-4 (4 vCPU, 16 GB RAM),
  Debian 12, 50 GB balanced persistent disk, static IP 34.27.81.117 (`hangar-fusion-ip`), firewall `allow-http-hf`
  (tcp:80). Startup script `deploy/gce_startup.sh` builds the image from GitHub and runs it with
  `--restart unless-stopped`; job data is in the Docker volume `hf-data` on the persistent disk.
* Cost: paid from the Google Cloud free-trial credit (≈ USD 0.15/h list for VM + disk + IP; ≈ USD 20–25 for
  the 120 h window plus margin). Keep the VM running for at least 120 h after submission.
* After judging, delete everything:
  ```bash
  gcloud compute instances delete hangar-fusion-vm --zone us-central1-a
  gcloud compute addresses delete hangar-fusion-ip --region us-central1
  gcloud compute firewall-rules delete allow-http-hf
  ```
* Update after a code change: `gcloud compute ssh hangar-fusion-vm --zone us-central1-a --command
  "cd /opt/hangar-fusion && sudo git pull && sudo docker build -t hangar-fusion . && sudo docker rm -f hf && sudo bash /opt/hangar-fusion/deploy/gce_startup.sh"`

## External verification

Done on 2026-12-19 from outside the server (the developer's Mac over the internet → http://34.27.81.117):

* `/api/health` OK; homepage 200; invalid upload (non-STL) rejected with 400 and a message; unknown job id 404;
  the public job list shows no private runs.
* Upload 1: an object never used during development (helicopter-like, new position, 37° yaw) → queued → full
  autonomous mission → COMPLETED in 4.8 min wall time. `scan.ply` (60 MB, 3,553,617 points, all four sensor ids,
  bounding box matches the object) downloaded and read by Open3D; `run_report.json`, `collision_log.json`, viewer
  scene and preview downloaded. 0 collisions; robot-robot audit 0/0. Peak RAM 1.0 GB + 0.4 GB.
* Upload 2 (sent while 1 was running) waited in the queue and then completed on its own (small aircraft, 157 MB PLY).
* Server: no errors or out-of-memory events in the container log; VM RAM use ≈ 1.6 GB of 16 GB during a run.
* Results differ slightly between machines for the same object and seed (helicopter: 31.15 % in Docker on the Mac,
  28.67 % on the cloud VM; small aircraft 30.80 % vs 31.83 %) because of floating-point and multithreading
  differences in the geometry libraries; each run is complete and valid.
* B787-10 uploaded through the public website: COMPLETED in 23.9 min wall time on the VM (25.60 % @ 3 mm,
  0 collisions). Its replay renders on the public site (`docs/evidence/08_public_b787_new_run.png`).
* Live viewer checked in Chrome against http://34.27.81.117: B787 demo, a freshly queued upload (object + parked
  robots + progress panel, playback disabled), and the completed B787 replay (`docs/evidence/06..08`).

## Remaining manual actions

1. Fill in the submission form: GitHub URL, public URL, upload the BOM PDF (and optionally a screen recording).
2. Optional: record a short demo video of the viewer (http://34.27.81.117, open a finished run, press ▶).
3. Keep the VM running ≥ 120 h after submission; then delete it (commands above).
4. Prices marked *estimate* / *quote required* in the BOM are not vendor quotes; replace them if you obtain quotes.
