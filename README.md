# HANGAR-FUSION

An autonomous multi-robot system that **finds and scans an unknown object** in the GMR Hangar Scan Challenge hangar,
and outputs one stitched, object-only point cloud (`scan.ply`) built only from simulated sensor measurements.

| Layer | Hardware (real products) | Job |
|---|---|---|
| Discovery | 2× TI IWR6843ISK mmWave radar (fixed) | Find the object against a background predicted from the known hangar |
| Ground | Clearpath Jackal + Livox Mid-360 + RealSense D455 | Explore, map, localise (scan-to-map), image undersides |
| Air | Holybro X500 V2 (Pixhawk 6C) + RealSense D455 + Qorvo DWM3001CDK UWB + AprilTags | Side views by next-best-view; contact-pad recharging |
| Precision | Zivid 2+ LR110 on a sensor head under the existing crane, SICK DL100 ×2, SICK AFM60, Movella MTi-630R | Sub-mm raster of all upward-facing surfaces |

18 perception sensors (limit 20). See `config/sensors.yaml` for specs and datasheet links, and
`submission/HangarFusion_BOM_and_System_Writeup.pdf` for the BOM and write-up.

## Quick start

```bash
./setup.sh                      # creates .venv, installs requirements, builds test objects + viewer models
source .venv/bin/activate
python main.py --object data/b787_10.stl --output outputs/b787      # full mission + evaluation
./run_local.sh                  # web app at http://localhost:8000 (upload STL, watch, download)
pytest -q                       # 32 tests: truth isolation, sensors, collisions, localisation, export, web
```

`main.py --hangar <hangar.stl> --object <object.stl> --output <dir> [--seed N] [--no-eval]`

Outputs in `<dir>`:

| File | Content |
|---|---|
| `scan.ply` | Binary PLY, world frame (m), per-point `sensor` (0 Zivid, 1 drone D455, 2 rover D455, 3 Mid-360) and `capture` id |
| `run_report.json` | Mission states and times, platform clocks, ROI, request counts, export statistics, metric summary |
| `trajectory.json` | Estimated trajectories (autonomy belief) |
| `measurement_provenance.json` | Every capture: sensor, robot, time, estimated pose, registration applied |
| `collision_log.json` | Every contact (robot-environment inline, robot-robot post-hoc) |
| `metrics.json` | Post-run evaluator: 3 mm coverage, 100 mm diagnostic, RMS, per-sensor, pose errors, collisions |
| `truth_log.json` | Simulator truth (evaluator input only, never read by the autonomy) |

## Truth separation (Rules 7 and 8)

The object STL path goes only to the simulator process and, after the mission, to the evaluator.
The autonomy talks to the simulator through a validated request/response whitelist, receiving the same kinds of data
real hardware produces, and estimates every pose itself. `tests/test_truth_isolation.py` enforces this statically and
at runtime. Details: `docs/architecture.md`, `docs/compliance.md`.

## Docker

```bash
docker build -t hangar-fusion .
docker run -p 8000:8000 hangar-fusion
```

## Docs

`docs/architecture.md`, `docs/compliance.md` (17-rule matrix), `docs/assumptions.md`, `docs/limitations.md`,
`docs/hardware_sources.md`, `SUBMISSION_READINESS.md`.

## License

Original code, MIT. Third-party meshes keep their licences (`assets/asset_sources.json`).
