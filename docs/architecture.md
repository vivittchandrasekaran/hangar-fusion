# Architecture

```
            +----------------------------+        whitelisted requests         +-----------------------------+
            |  SIMULATOR PROCESS (truth) |  <-------------------------------  |  AUTONOMY PROCESS           |
 object --> |  simulator/world.py        |   multiprocessing Pipe            |  autonomy/mission.py        |
  STL       |  simulator/sensors.py      |  ------------------------------>  |   discovery / mapping /     |
            |  simulator/motion.py       |   sensor-frame data, odometry,    |   localization / planner /  |
            |  simulator/collision.py    |   clocks, battery, capture ids    |   registration / fusion     |
            |  simulator/server.py       |                                   |  autonomy/interfaces.py     |
            +-------------+--------------+                                   +--------------+--------------+
                          | truth_log.json, collision_log.json                              | scan.ply, run_report.json,
                          v (after the mission)                                              v trajectory.json, provenance
            +----------------------------+                                   +-----------------------------+
            |  EVALUATOR (truth)         |  <---- scan.ply, provenance ----  |  main.py / webapp/app.py    |
            |  evaluation/evaluate.py    |  ----> metrics.json               |  (orchestration, viewer)    |
            +----------------------------+                                   +-----------------------------+
```

## Truth separation

* `main.py` starts the simulator in a child process (`spawn`) and passes it the object STL path.
  The autonomy (`Mission`) gets only the hangar STL path and a `SimClient`. Its constructor has no object argument
  (tested).
* `simulator/server.py` validates each request against `REQUESTS` (type and parameter names/types).
* `autonomy/interfaces.py` rejects any reply key that is not on the `RESPONSES` whitelist (tested with a fake reply
  carrying `true_pose`).
* `tests/test_truth_isolation.py` parses every autonomy/common file and fails on imports of `simulator`, `evaluation`
  or references to object files or the truth log.
* Uploaded STLs are stored as `object_upload.stl`, so the filename carries no information. A test checks that
  renaming the object changes nothing (`tests/test_invariance.py`).
* The evaluator runs only after `finish`, when the simulator has written its truth log and exited.

## Collision detection

Every commanded motion (rover segment, drone leg/take-off/landing, crane move) is expanded into poses at <= 5 cm
spacing with their times and checked BEFORE it is committed: sphere proxies against the static hangar, the moving
crane, the object, and the other robots' true time-synchronised motion (`Simulator._first_contact`). Each robot's
motion is known up to its own clock; beyond that another robot is held at its current pose, so whichever robot moves
second into a shared space is stopped. A robot that waits while another moves is checked as well
(`_stationary_check`), and `finish` advances every robot to the mission end. On contact the robot stops (rover,
crane) or is lost and falls (drone); the event is stamped with the contact time. An independent post-run 0.5 s audit
of all robot pairs is recorded in `collision_log.json` (`robot_robot_audit`).

## Simulated time

Every request advances the issuing platform's clock by the real duration of the action. Examples:
* Motion uses trapezoidal profiles with datasheet or estimated speeds and accelerations.
* A Zivid capture takes 1.0 s and a crane move settles for 4 s.
* LiDAR integration takes 0.5 s, and drone charging takes 70 min.

The mission scheduler always resumes the platform with the earliest clock. Mission time is the latest clock.

## Modules (autonomy)

| Module | Role |
|---|---|
| `hangar_map.py` | Known hangar: ray casting, distance, closest point, static obstacle grid. The crane is placed at its measured position. |
| `discovery.py` | Radar background prediction from the known hangar. Foreground test, persistence, clustering into an ROI. |
| `mapping.py` | 0.25 m log-odds occupancy with ray carving. Object component, bbox, height map, inflated obstacle grids. |
| `localization.py` | Rover scan-to-map ICP. Drone VIO + UWB (NLOS rejection) + barometer + AprilTag PnP. Crane sensors with floor-calibrated hoist bias and tilt fusion. |
| `planner.py` | 2D A* (rover), 3D A* (drone), perimeter / under-object views, NBV candidates and gain, crane raster. |
| `registration.py` | Point-to-plane ICP with prior. Sparse pose graph over Zivid captures. |
| `fusion.py` | Capture store with provenance. Tiled export: hangar removal, bbox crop, voxel reduction, coarse-point suppression, SOR, binary PLY. |
| `mission.py` | State machine, scheduler, platform coroutines, deconfliction, reports. |
