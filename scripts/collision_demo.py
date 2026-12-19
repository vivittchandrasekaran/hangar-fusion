"""Deliberate-collision demonstration (Rule 17 evidence). NOT part of a mission.

    python scripts/collision_demo.py --output outputs/collision_demo

Drives the real simulator (same code as every mission) with scripted commands that cause:
  1. the rover driving into the object (box test object),
  2. the rover driving into the parked drone (robot-robot),
  3. the drone flying into the crane sensor head (robot-robot, drone lost),
  4. the crane head being lowered onto the object.
The simulator stops each motion at first contact and logs it; the run then appears in the web
viewer (HF_SHARED_RUNS=collision_demo) with every collision marked on the timeline.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from simulator.server import Simulator  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=str(ROOT / "outputs" / "collision_demo"))
    a = ap.parse_args()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    obj = ROOT / "data" / "test_objects" / "box_6x3x2.stl"
    sim = Simulator(str(ROOT / "data" / "Hangar_model.stl"), str(obj), 7, str(out))
    soc = {"rover": [], "drone": [], "crane": []}

    def log(robot, r):
        soc[robot].append([r["t"], r.get("soc", 1.0)])

    # 1. rover into the object (box spans x -1..5, y -6..-2 roughly)
    sim.rover.pose = np.array([-6.0, -4.0, 0.0, 0.0])
    sim.traj["rover"].append([0.0, *sim.rover.pose.tolist()])
    log("rover", sim.handle({"type": "rover_move", "turn": 0.0, "dist": 8.0}))
    log("rover", sim.handle({"type": "rover_move", "turn": 0.0, "dist": -2.0}))
    # 2. drone parked in the rover's way, rover drives into it
    sim.drone.pose = np.array([-8.0, 4.0, 0.26, 0.0])
    sim.traj["drone"].append([0.0, *sim.drone.pose.tolist()])
    log("drone", sim.handle({"type": "wait", "robot": "drone", "until": 60.0}))
    d = sim.drone.pose[:2] - sim.rover.pose[:2]
    turn = float(np.arctan2(d[1], d[0]) - sim.rover.pose[3])
    log("rover", sim.handle({"type": "rover_move", "turn": turn, "dist": float(np.linalg.norm(d) + 2.0)}))
    # 3. crane head hangs at 4 m; the drone takes off and flies into it
    log("crane", sim.handle({"type": "crane_move", "bridge_x": -12.0, "trolley_y": 0.0, "head_z": 4.0}))
    t_c = sim.clock["crane"]
    log("crane", sim.handle({"type": "wait", "robot": "crane", "until": t_c + 300}))
    sim.drone.pose = np.array([-16.0, 0.0, 0.26, 0.0])
    sim.traj["drone"].append([sim.clock["drone"], *sim.drone.pose.tolist()])
    log("drone", sim.handle({"type": "wait", "robot": "drone", "until": t_c + 10}))
    log("drone", sim.handle({"type": "drone_takeoff", "height": float(sim.crane.head_z - 0.26)}))
    log("drone", sim.handle({"type": "drone_move", "delta": [8.0, 0.0, 0.0, 0.0]}))
    # 4. crane head lowered onto the box top (z = 2 m)
    log("crane", sim.handle({"type": "crane_move", "bridge_x": 2.0, "trolley_y": -4.0, "head_z": 6.0}))
    log("crane", sim.handle({"type": "crane_move", "bridge_x": 2.0, "trolley_y": -4.0, "head_z": 1.0}))
    sim.handle({"type": "finish", "report": {}})

    coll = json.loads((out / "collision_log.json").read_text())
    (out / "playback.json").write_text(json.dumps({"rover": [], "drone": [], "crane": [], "radar": [], "captures": [],
                                                   "events": [{"t": e["t"], "robot": e["robot"],
                                                               "msg": f"COLLISION with {e['with']}"} for e in coll["events"]],
                                                   "soc": soc}))
    (out / "run_report.json").write_text(json.dumps({
        "mission_state": "COLLISION_DEMO", "note": "scripted deliberate collisions (Rule 17 evidence), not a mission",
        "object_reference": str(obj.relative_to(ROOT)),
        "metrics_summary": {"collisions": coll["collision_count"]}}, indent=1))
    for e in coll["events"]:
        print(f"t={e['t']:8.1f}  {e['robot']:6s} <-> {e['with']:14s} pen {e['penetration_m']:.3f} m  {e['note']}")
    print(f"{coll['collision_count']} collisions logged; audit {coll['robot_robot_audit']}")


if __name__ == "__main__":
    main()
