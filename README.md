# HANGAR-FUSION

| | |
|---|---|
| **Live simulation (upload an STL, or watch the B787 demo)** | http://34.27.81.117 |
| **BOM + system write-up (PDF)** | https://github.com/vivittchandrasekaran/hangar-fusion/raw/main/submission/HangarFusion_BOM_and_System_Writeup.pdf |
| **Release (full-resolution B787 scan.ply, run reports)** | https://github.com/vivittchandrasekaran/hangar-fusion/releases/tag/v1.0 |
| **Repository** | https://github.com/vivittchandrasekaran/hangar-fusion |

## Judge quick start

1. Open http://34.27.81.117 and click **▶ Watch B787 Demo — No Upload Required**. It replays the completed
   B787-10 benchmark mission from its recorded data instantly; no new simulation runs.
2. To test your own object, choose an STL (hangar frame, metres) and click **Upload & run mission**. Your object
   and the robots appear at their start positions right away, with a progress panel.
3. Typical computation time on the cloud VM (4 vCPU, 16 GB): small objects 3–10 min (cloud helicopter test:
   4.8 min); the B787-10 took 23.9 min. Larger or more complex objects may take longer.
4. Missions run one at a time; time spent waiting in the queue comes on top.
5. You can close the browser and return later with your private job link (`http://34.27.81.117/#job=<id>`),
   shown after upload. Runs are kept for 7 days.
6. The playback speed selector (10×–3000×) only changes how fast the recorded replay is animated; it does not
   accelerate the cloud computation.
7. Full-resolution `scan.ply` files can exceed 1 GB (B787: 1.54 GB); the viewer shows a subsample.

An autonomous multi-robot system for the GrayMatter Robotics **Hangar Scan Challenge**. It finds an unknown
object in the hangar with fixed radars, maps it with a ground robot and a drone, scans it with a structured-light
camera carried by the hangar's existing overhead crane, and outputs **one stitched, object-only point cloud
(`scan.ply`) built only from simulated sensor measurements and estimated poses**.

## Hardware (real commercial products)

| Layer | Hardware | Job |
|---|---|---|
| Discovery | 2× TI IWR6843ISK mmWave radar (fixed, catwalk posts) | Find the object against a background predicted from the known hangar |
| Ground | Clearpath Jackal + Livox Mid-360 + Intel RealSense D455 | Explore, map, localise (scan-to-map ICP), image undersides |
| Air | Holybro X500 V2 (Pixhawk 6C) + RealSense D455 + Qorvo DWM3001CDK UWB tag; 4 UWB anchors; AprilTags; contact-charging pad | Side views by next-best-view, autonomous recharging |
| Precision | Zivid 2+ LR110 on a sensor head under the existing crane; SICK DL100 Pro ×2, SICK AFM60, Movella MTi-630R | Raster of the crane-reachable upward-facing surfaces (sensor precision 0.26 mm; measured stitched-cloud RMS 6.2 mm on the B787, see Results) |

18 perception sensors (limit 20), counted conservatively. Specifications with datasheet links:
`config/sensors.yaml`. Robots and crane: `config/robots.yaml`. Installation layout and mission budgets:
`config/simulation.yaml`. BOM and write-up: `submission/HangarFusion_BOM_and_System_Writeup.pdf`
($84,952 point estimate, range $59,776–$124,044; 76 % of the value has no public price and is labelled as an
estimate or quote-required — these are not vendor quotations).

## Architecture

```
 object STL ──► simulator process (truth side)            hangar STL ──► autonomy (this process)
                 true world, sensor models, motion,  ◄── whitelisted requests ───  discovery → exploration →
                 collision checks (inline, incl.          sensor-frame replies ──►  precision scan → fusion →
                 robot-robot), truth/collision logs                                 export scan.ply
                         │ after the mission
                         ▼
                 evaluator (truth side): coverage @ 3 mm / 100 mm, RMS, pose errors → metrics.json
```

* `simulator/` is the only code that opens the object STL; it runs in a spawned child process.
* `autonomy/` receives only the hangar STL path and a measurement client whose replies are checked against a
  key whitelist; it estimates every pose itself (odometry, IMU, scan-to-map ICP, UWB, AprilTags, crane encoders).
* `evaluation/` runs only after `finish`. `webapp/` serves upload, queue, progress, replay and downloads.
* Details: `docs/architecture.md`; rule-by-rule evidence: `docs/compliance.md`.

## Install

Python 3.12 is used for development and in Docker.

**macOS (Apple Silicon or Intel)**

```bash
git clone https://github.com/vivittchandrasekaran/hangar-fusion.git hangar-fusion && cd hangar-fusion
./setup.sh            # creates .venv, installs requirements.txt, builds test objects (+ viewer models if missing)
```

**Linux (Debian/Ubuntu)**

```bash
sudo apt-get install -y python3.12 python3.12-venv libgl1 libgomp1 libglib2.0-0
git clone https://github.com/vivittchandrasekaran/hangar-fusion.git hangar-fusion && cd hangar-fusion
PYTHON=python3.12 ./setup.sh
```

**Docker**

```bash
docker build --platform linux/amd64 -t hangar-fusion .          # or omit --platform on the target host
docker run -p 8000:8000 -v hf-data:/data hangar-fusion           # web app on http://localhost:8000
```

## Required input files

| File | Where | Notes |
|---|---|---|
| Hangar STL | `data/Hangar_model.stl` | The map (supplied by the organisers). Required. |
| Object STL | any path, e.g. `data/b787_10.stl` | Not included in this repo (organiser file, distributed by the organisers). Passed to `--object`; read only by the simulator and the evaluator. |

If a file is missing from your copy, place the organiser-supplied file at that path. Test objects
(box, rotated small aircraft) are generated by `scripts/make_test_objects.py`.

## Run a scan (CLI)

```bash
.venv/bin/python main.py --object data/b787_10.stl --output outputs/b787
# options: --hangar <stl> --seed N --no-eval --keep-work
```

The B787 takes ~17–23 min of wall time on an 8-core laptop (5.66 h simulated); smaller objects take 3–10 min.

| Output | Content |
|---|---|
| `scan.ply` | Binary little-endian PLY, hangar/world frame in metres; per point `sensor` (0 Zivid, 1 drone D455, 2 rover D455, 3 Mid-360) and `capture` id |
| `run_report.json` | Mission states and times, platform clocks, ROI, request counts, export statistics, metric summary, peak RAM |
| `trajectory.json` | Estimated trajectories (autonomy belief) |
| `measurement_provenance.json` | Every capture: sensor, robot, time, estimated pose, registration correction |
| `collision_log.json` | Every contact (time of contact, robots, penetration, pose) + independent robot-robot audit |
| `metrics.json` | Evaluator: 3 mm coverage, 100 mm diagnostic, RMS, per-sensor, pose errors, collisions |
| `truth_log.json`, `playback.json` | Simulator truth (evaluator/viewer only) and the autonomy's playback timeline |

Optional lighter copies (original points only, one per voxel; for viewing — they lower 3 mm coverage):
`python scripts/downsample_ply.py outputs/b787/scan.ply outputs/b787/scan_10mm.ply --voxel 0.01`.

## Web application

```bash
./run_local.sh                # http://localhost:8000  (PORT and DATA_DIR environment variables honoured)
```

Upload an STL → the mission runs in the background (one at a time, bounded FIFO queue) → follow progress →
replay it in 3D → download `scan.ply`, `run_report.json` and the logs. Each run has a random 128-bit id that acts as
its private link (`/#job=<id>`); there is no listing of other users' runs. Settings (environment):
`DATA_DIR` (job storage, default `outputs/webdata`), `HF_MAX_QUEUE` (8), `HF_MAX_UPLOAD_MB` (100),
`HF_MAX_FACES` (3,000,000), `HF_JOB_TIMEOUT_S` (14400), `HF_RETENTION_HOURS` (168 — longer than the 120 h judging
window), `HF_MIN_FREE_GB` (4), `HF_SHARED_RUNS` (reference runs in `outputs/` to list, default `b787_v2,b787`).
Run a single uvicorn worker (the queue lives in-process).

The viewer replays the simulator's recorded physical state: crane bridge, trolley, hoist falls and sensor head,
Jackal and X500 paths, sensor fields of view, capture flashes, UWB links, DL100 beams, AprilTags and collisions.
URL options for screenshots: `#job=<id>&t=<s>&focus=head|rover|drone&dist=<m>&hide=radar,pc0&pts=<n>`.

## Tests

```bash
.venv/bin/python -m pytest -q        # 47 tests (46 passed + 1 skipped in a fresh clone without outputs/)
```

Truth isolation (imports, references, reply whitelist, no evaluator access, no object-specific constants),
sensor models, collisions (object, crane, rover↔drone, drone↔crane, robot hit while waiting, timing, falls),
localisation and registration, export and downsampling provenance, web app (validation, privacy, queue bound,
restart recovery, retention, streamed preview/downloads).

## Measured results (release version, `outputs/b787_v2`, seed 7)

| Metric | B787-10 |
|---|---|
| Coverage within 3 mm (challenge score) | **26.08 %** |
| Coverage within 100 mm (diagnostic) | 90.53 % |
| RMS error, points within 100 mm | 6.20 mm |
| Points | 90,751,342 (1.47 GB) |
| Simulated mission time | 5.66 h |
| Wall time (M-series laptop) | 16.7 min |
| Collisions (inline + post-run audit) | 0 (audit 0) |
| Peak RAM, main process | 5.07 GB |

Identical to the preserved baseline run (`outputs/b787`), which used the earlier post-run-only robot-robot check.
Other objects (same code, same config): rotated small aircraft and box — see `SUBMISSION_FINAL.md`.

## Sensor assumptions

Values and their basis (datasheet / derived / estimate) are in `config/sensors.yaml`. Noise is set worse than
datasheet best case. Radar and UWB use phenomenological models (no multipath ray tracing). Crane speeds are
estimates (not published by the organisers). Full list: `docs/assumptions.md`.

## Known limitations

`docs/limitations.md`. In short: the 3 mm score is dominated by crane-reachable upward surfaces; drone/rover
surfaces are at centimetre level; the as-built hangar is assumed to equal the STL; some product models are
reconstructions (labelled).

## Deployment

See `SUBMISSION_FINAL.md` → "Deployment". Minimum host: 4 vCPU, 8 GB RAM (16 GB recommended for B787-size objects),
20 GB persistent disk mounted at `DATA_DIR`, always-on (no sleep), single instance.

## Licence and attribution

Third-party meshes keep their licences (`assets/asset_sources.json`): Clearpath Jackal (BSD-3-Clause), PX4 X500
(BSD-3-Clause), Intel RealSense D455 (Apache-2.0), Zivid (BSD-3-Clause), Livox Mid-360 community mesh and scan
pattern (MIT), TI IWR6843ISK STEP from TI design files SWRR164 (TI design-file terms). The challenge STL files belong to
the organisers.
