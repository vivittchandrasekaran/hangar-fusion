"""TRUTH SIDE. Simulator process: owns the true world and answers measurement requests.

The autonomy talks to this process only through a multiprocessing Pipe with a
fixed request whitelist (REQUESTS). Every reply contains sensor-frame
measurements, proprioceptive readings, durations, clocks and battery levels.
It never contains world poses, object geometry, hit labels or truth flags.

Each robot has its own clock (discrete-event simulation); the mission time is
the latest clock. Trajectories, capture poses and collisions are written to
truth_log.json / collision_log.json for the post-run evaluator only.
"""
from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

import numpy as np

from common import config
from common.geometry import make_T, mount_T, rot_z, rpy_to_R
from simulator.collision import CollisionChecker, body_spheres, cable_spheres, interpolate
from simulator.motion import Crane, Drone, Rover, trapezoid_time
from simulator.sensors import UWB, DepthCamera, FiducialDetector, Lidar, Radar, StructuredLight
from simulator.world import World

NUM = (int, float)

# request type -> {param: type}
REQUESTS = {
    "radar_frames": {"radar": str, "n": int},
    "rover_scan": {},
    "rover_depth": {},
    "rover_move": {"turn": NUM, "dist": NUM},
    "drone_takeoff": {"height": NUM},
    "drone_move": {"delta": list},
    "drone_land": {},
    "drone_charge": {},
    "drone_depth": {},
    "drone_fiducials": {},
    "drone_uwb": {},
    "crane_move": {"bridge_x": NUM, "trolley_y": NUM, "head_z": NUM},
    "crane_capture": {},
    "wait": {"robot": str, "until": NUM},
    "clocks": {},
    "finish": {"report": dict},
}

DRONE_GROUND_Z = 0.26        # body centre height when standing on its landing gear
PAD_TOLERANCE_M = 0.15       # contact-charging pad capture tolerance
LIDAR_SCAN_S = 0.5
DEPTH_CAPTURE_S = 0.2
ZIVID_CAPTURE_S = 1.0
UWB_CYCLE_S = 0.1


class RequestError(ValueError):
    pass


def validate(req) -> tuple[str, dict]:
    if not isinstance(req, dict) or req.get("type") not in REQUESTS:
        raise RequestError(f"request type not allowed: {req!r:.80}")
    spec = REQUESTS[req["type"]]
    params = {k: v for k, v in req.items() if k != "type"}
    if set(params) != set(spec):
        raise RequestError(f"{req['type']}: expected params {sorted(spec)}, got {sorted(params)}")
    for k, t in spec.items():
        if not isinstance(params[k], t) or isinstance(params[k], bool):
            raise RequestError(f"{req['type']}.{k}: bad type")
    return req["type"], params


class Simulator:
    def __init__(self, hangar_path: str, object_path: str, seed: int, out_dir: str):
        self.sim_cfg = config.simulation()
        self.sens = config.sensors()
        self.rob = config.robots()
        self.rng = np.random.default_rng(seed)
        self.out = Path(out_dir)
        self.world = World(hangar_path, object_path)
        self.cc = CollisionChecker(self.world)
        inst = self.sim_cfg["installation"]
        rng = self.rng

        # --- fixed installation, true values differ from survey by realistic errors
        self.radar_T = {}
        for rid, r in inst["radars"].items():
            err = rng.normal(0, 0.3, 3)
            R = rpy_to_R(np.radians(err[0]), np.radians(r["pitch_down_deg"] + err[1]),
                         np.radians(r["yaw_deg"] + err[2]))
            self.radar_T[rid] = make_T(R, np.array(r["xyz"]) + rng.normal(0, 0.01, 3))
        self.radars = {rid: Radar(self.sens[rid], rng) for rid in self.radar_T}
        surv = self.sens["uwb_anchor_1"]["sim"]["survey_error_m"]
        anchors_true = {k: np.array(v, float) + rng.normal(0, surv, 3) for k, v in inst["uwb_anchors"].items()}
        self.uwb = UWB(self.sens["drone_uwb_tag"], anchors_true, rng)
        tags_true = []
        for t in inst["fiducials"]:
            t = dict(t)
            t["xyz"] = (np.array(t["xyz"], float) + rng.normal(0, 0.003, 3)).tolist()
            tags_true.append(t)
        self.fid = FiducialDetector(self.sens["drone_depth"], tags_true, rng)

        # --- sensors
        self.lidar = Lidar(self.sens["rover_lidar"], rng)
        self.rover_cam = DepthCamera(self.sens["rover_depth"], rng)
        self.drone_cam = DepthCamera(self.sens["drone_depth"], rng)
        self.zivid = StructuredLight(self.sens["crane_zivid"], rng)

        # --- robots (true initial poses: nominal dock / pad + placement error)
        d = inst["rover_dock"]
        self.rover = Rover(self.rob["rover"], self.sens,
                           [d["xyz"][0] + rng.normal(0, 0.03), d["xyz"][1] + rng.normal(0, 0.03), 0.0,
                            np.radians(d["yaw_deg"] + rng.normal(0, 1.0))], rng)
        p = inst["drone_pad"]
        self.pad_true = np.array(p["xyz"][:2], float) + rng.normal(0, 0.01, 2)
        self.drone = Drone(self.rob["drone"], self.sens,
                           [p["xyz"][0] + rng.normal(0, 0.03), p["xyz"][1] + rng.normal(0, 0.03), DRONE_GROUND_Z,
                            np.radians(p["yaw_deg"] + rng.normal(0, 1.0))], rng)
        self.drone_crashed = False
        self.crane = Crane(self.rob["crane"], self.sens, rng)
        self.world.set_crane(self.crane.bridge, self.crane.trolley)
        self.hook_z = self.rob["crane"]["hook_bottom_z_m"]

        self.m = {k: mount_T(v["xyz"], v["rpy"]) for k, v in self.rob["rover"]["mounts"].items()}
        self.m.update({k: mount_T(v["xyz"], v["rpy"]) for k, v in self.rob["drone"]["mounts"].items()})
        self.zivid_mount = mount_T([0, 0, -self.rob["crane"]["head"]["zivid_offset_below_head_m"]], [0, 90, 0])

        # --- bookkeeping (truth side only)
        self.clock = {"radar": 0.0, "rover": 0.0, "drone": 0.0, "crane": 0.0}
        self.traj = {"rover": [[0.0, *self.rover.pose.tolist()]],
                     "drone": [[0.0, *self.drone.pose.tolist()]],
                     "head": [[0.0, *self._head_pose().tolist()]]}
        self.captures = []
        self.collisions = []
        self.counts = {}
        self.wall_start = time.time()

    # ------------------------------------------------------------------ helpers
    def _head_pose(self):
        c = self.crane
        return np.array([c.bridge + c.sway[0], c.trolley + c.sway[1], c.head_z, c.tilt[2]])

    def _T_body(self, pose):
        return make_T(rot_z(pose[3]), pose[:3])

    def _T_zivid(self):
        c = self.crane
        Th = make_T(rpy_to_R(*c.tilt), self._head_pose()[:3])
        return Th @ self.zivid_mount

    def _log_capture(self, sensor, robot, T_ws):
        cid = len(self.captures)
        self.captures.append({"capture_id": cid, "sensor": sensor, "robot": robot,
                              "t": round(self.clock[robot], 3), "T_world_sensor": np.round(T_ws, 6).tolist()})
        return cid

    def _collision(self, robot, hits, pose, note, t=None):
        for name, pen in hits:
            self.collisions.append({"t": round(self.clock[robot] if t is None else float(t), 3), "robot": robot, "with": name,
                                    "penetration_m": round(pen, 4), "pose": np.round(pose, 3).tolist(),
                                    "note": note})

    # ------------------------------------------------------------ robot-robot
    def _other_pose(self, key, t):
        """True pose of another robot at time t (it is stationary after its last logged point)."""
        tr = self.traj[key]
        a = np.asarray(tr)
        return np.stack([np.interp(t, a[:, 0], a[:, j]) for j in range(1, 5)], -1)

    def _rr_first_contact(self, kind, poses, times):
        """Inline robot-robot check of a commanded motion against the other robots' true motion.

        Each robot's motion is known up to its own clock (discrete-event scheduling). A motion
        is checked against every other robot's true motion where it is known, and against its
        current pose after that. Whichever robot moves second into a shared space is stopped at
        first contact BEFORE its state is committed, so no motion passes through another robot.
        Returns (index_of_first_contact or None, [(other_robot, penetration_m)]).
        """
        best_i, best_hit = None, []
        times = np.asarray(times, float)
        for other in ("rover", "drone", "head"):
            if other == kind:
                continue
            # beyond the other robot's clock its motion is not known yet: it is held at its current
            # pose (conservative reservation). If it later moves into this robot's path, that motion
            # is checked against this robot's then-known trajectory and stopped.
            m = np.arange(len(times))
            Q = self._other_pose(other, times)
            P = poses[m]
            if "head" in (kind, other):
                near = np.linalg.norm(P[:, :2] - Q[:, :2], axis=1) < 1.6
            else:
                near = np.linalg.norm(P[:, :3] - Q[:, :3], axis=1) < 2.0
            for j in np.where(near)[0]:
                if kind == "head":
                    d = self.cc.robot_robot(other, Q[j], "head", P[j], self.hook_z)
                else:
                    d = self.cc.robot_robot(kind, P[j], other, Q[j], self.hook_z)
                if d < 0:
                    if best_i is None or m[j] < best_i:
                        best_i, best_hit = int(m[j]), [(f"robot:{'crane' if other == 'head' else other}", -d)]
                    break
        return best_i, best_hit

    def _stationary_check(self, robot, t0, t1):
        """A waiting robot can still be hit by another robot moving during [t0, t1]: check and log."""
        key = "head" if robot == "crane" else robot
        if robot == "radar":
            return
        ts = np.arange(t0, t1, 0.25)
        if len(ts) == 0:
            return
        pose = self._other_pose(key, np.array([t0]))[0]
        i, hits = self._rr_first_contact(key, np.repeat(pose[None], len(ts), 0), ts)
        if i is not None:
            self._collision(robot, hits, pose, "hit by another robot while stationary", t=ts[i])

    def _first_contact(self, kind, poses, times, env_poses_mask=None, hook_z=None):
        """Earliest contact of a commanded motion with the environment, the object or another robot."""
        if env_poses_mask is None:
            i_env, h_env = self.cc.sweep(kind, poses, hook_z) if kind == "head" else self.cc.sweep(kind, poses)
        else:
            idx = np.where(env_poses_mask)[0]
            i_env, h_env = (None, []) if len(idx) == 0 else self.cc.sweep(kind, poses[idx])
            i_env = None if i_env is None else int(idx[i_env])
        i_rr, h_rr = self._rr_first_contact(kind, poses, times)
        if i_rr is not None and (i_env is None or i_rr < i_env):
            return i_rr, h_rr
        if i_rr is not None and i_rr == i_env:
            return i_env, h_env + h_rr
        return i_env, h_env

    def _drone_fall(self, t_contact):
        """A lost drone falls to the floor below its contact point (free fall, no rotor thrust)."""
        p = self.drone.pose.copy()
        self.traj["drone"].append([float(t_contact), *p.tolist()])
        h = max(p[2] - DRONE_GROUND_Z, 0.0)
        floor = p.copy()
        floor[2] = DRONE_GROUND_Z
        t_fall = float(np.sqrt(2 * h / 9.81))
        self.traj["drone"].append([float(t_contact) + t_fall, *floor.tolist()])
        self.drone.pose = floor
        return t_fall

    def _adv(self, robot, dt):
        self.clock[robot] += float(dt)
        if robot == "rover":
            self.rover.drain(dt)
        elif robot == "drone":
            self.drone.drain(dt)
            if self.drone.airborne and self.drone.charge <= 0 and not self.drone_crashed:
                self.drone_crashed = True
                self.drone.airborne = False
                self._collision("drone", [("battery_depleted_forced_landing", 0.0)], self.drone.pose,
                                "battery depleted in flight; drone lost")
                self._drone_fall(self.clock["drone"])
        elif robot == "crane":
            self.crane.energy_wh -= self.rob["crane"]["head"]["power_w"] * dt / 3600

    def _status(self, robot):
        out = {"t": round(self.clock[robot], 3)}
        if robot == "rover":
            out["soc"] = round(self.rover.soc, 4)
        elif robot == "drone":
            out["soc"] = round(max(self.drone.charge, 0.0), 4)
            out["ok"] = not self.drone_crashed
        elif robot == "crane":
            out["soc"] = round(self.crane.energy_wh / self.rob["crane"]["head"]["battery_wh"], 4)
        return out

    # ------------------------------------------------------------------ radar
    def radar_frames(self, radar, n):
        if radar not in self.radars:
            raise RequestError("unknown radar")
        n = int(np.clip(n, 1, 50))
        frames = [self.radars[radar].frame(self.world, self.radar_T[radar]) for _ in range(n)]
        rate = self.sens[radar]["frame_rate_hz"]["value"]
        self._adv("radar", n / rate)
        return {"frames": frames, **self._status("radar")}

    # ------------------------------------------------------------------ rover
    def rover_scan(self):
        T = self._T_body(self.rover.pose) @ self.m["rover_lidar"]
        pts = self.lidar.scan(self.world, T)
        self._adv("rover", LIDAR_SCAN_S)
        cid = self._log_capture("rover_lidar", "rover", T)
        return {"points": pts, "capture_id": cid, **self._status("rover")}

    def rover_depth(self):
        T = self._T_body(self.rover.pose) @ self.m["rover_depth"]
        depth = self.rover_cam.capture(self.world, T)
        self._adv("rover", DEPTH_CAPTURE_S)
        cid = self._log_capture("rover_depth", "rover", T)
        return {"depth": depth.reshape(self.rover_cam.h, self.rover_cam.w), "capture_id": cid,
                **self._status("rover")}

    def rover_move(self, turn, dist):
        turn = float(np.clip(turn, -np.pi, np.pi))
        dist = float(np.clip(dist, -10.0, 10.0))
        if self.rover.soc <= 0:
            return {"odom": [0.0, 0.0], "stalled": True, **self._status("rover")}
        p0 = self.rover.pose.copy()
        mid, end, meas, t_turn, t_drive = self.rover.plan_segment(turn, dist)
        seg1, seg2 = interpolate(p0, mid), interpolate(mid, end)[1:]
        path = np.concatenate([seg1, seg2])
        t0 = self.clock["rover"]
        times = np.concatenate([t0 + np.linspace(0, t_turn, len(seg1)),
                                t0 + t_turn + np.linspace(0, t_drive, len(seg2) + 1)[1:]])
        i, hits = self._first_contact("rover", path, times)
        stalled = False
        if i is not None:
            stalled = True
            stop = max(i - 1, 0)
            frac = stop / max(len(path) - 1, 1)
            self._collision("rover", hits, path[i], "contact during commanded move; rover stopped", t=times[i])
            self.rover.pose = path[stop].copy()
            meas = [meas[0] * min(1.0, frac * 2), meas[1] * max(0.0, frac * 2 - 1)]
            dt = times[stop] - t0 + 1.0
        else:
            stop = len(path) - 1
            self.rover.pose = end
            dt = t_turn + t_drive
        if stop >= len(seg1) and t_turn > 0:      # log the turn-in-place end (exact piecewise path)
            self.traj["rover"].append([float(times[len(seg1) - 1]), *seg1[-1].tolist()])
        self._adv("rover", dt)
        self.traj["rover"].append([self.clock["rover"], *self.rover.pose.tolist()])
        return {"odom": [float(meas[0]), float(meas[1])], "stalled": stalled, **self._status("rover")}

    # ------------------------------------------------------------------ drone
    def _drone_fly(self, delta, note):
        if self.drone_crashed:
            return {"odom": [0.0, 0.0, 0.0, 0.0], **self._status("drone")}
        p0 = self.drone.pose.copy()
        end, meas, dt = self.drone.plan_move(np.asarray(delta, float))
        end[2] = max(end[2], DRONE_GROUND_Z)
        path = interpolate(p0, end)
        # ground contact at takeoff / landing is intended, not a collision
        on_ground = path[:, 2] <= DRONE_GROUND_Z + 0.25
        times = self.clock["drone"] + np.linspace(0, dt, len(path))
        i, hits = self._first_contact("drone", path, times, env_poses_mask=~on_ground)
        if i is not None:
            self._collision("drone", hits, path[i], f"contact during {note}; drone lost", t=times[i])
            self.drone.pose = path[i].copy()
            dt = times[i] - self.clock["drone"] + self._drone_fall(times[i])
            self.drone_crashed = True
            self.drone.airborne = False
        else:
            self.drone.pose = end
        self._adv("drone", dt)
        if self.traj["drone"][-1][0] < self.clock["drone"]:      # (a fall may already be logged)
            self.traj["drone"].append([self.clock["drone"], *self.drone.pose.tolist()])
        baro = self.drone.pose[2] + self.rng.normal(0, 0.05)
        return {"odom": [float(v) for v in meas], "baro_z": float(baro), **self._status("drone")}

    def drone_takeoff(self, height):
        if self.drone.airborne or self.drone_crashed or self.drone.charge < 0.3:
            return {"odom": [0.0, 0.0, 0.0, 0.0], "accepted": False, **self._status("drone")}
        self.drone.airborne = True
        h = float(np.clip(height, 0.5, 5.0))
        r = self._drone_fly([0.0, 0.0, h, 0.0], "takeoff")
        r["accepted"] = True
        return r

    def drone_move(self, delta):
        if len(delta) != 4 or not all(isinstance(v, NUM) for v in delta):
            raise RequestError("delta must be [dx, dy, dz, dyaw]")
        if not self.drone.airborne:
            return {"odom": [0.0, 0.0, 0.0, 0.0], "baro_z": float(self.drone.pose[2]), **self._status("drone")}
        d = np.array(delta, float)
        d[:3] = np.clip(d[:3], -15, 15)
        alt_max = self.sim_cfg["mission"]["drone"]["max_altitude_m"]
        if self.drone.pose[2] + d[2] > alt_max + 0.5:        # PX4 geofence ceiling
            d[2] = alt_max + 0.5 - self.drone.pose[2]
        return self._drone_fly(d.tolist(), "flight")

    def drone_land(self):
        if not self.drone.airborne:
            return {"odom": [0.0, 0.0, 0.0, 0.0], "on_pad": False, **self._status("drone")}
        r = self._drone_fly([0.0, 0.0, -(self.drone.pose[2] - DRONE_GROUND_Z) - 0.3, 0.0], "landing")
        self.drone.pose[2] = DRONE_GROUND_Z
        self.drone.airborne = False
        # pad contacts report charge current: a measurable signal, not a pose
        r["on_pad"] = bool(np.linalg.norm(self.drone.pose[:2] - self.pad_true) < PAD_TOLERANCE_M)
        return r

    def drone_charge(self):
        on_pad = (not self.drone.airborne and not self.drone_crashed
                  and np.linalg.norm(self.drone.pose[:2] - self.pad_true) < PAD_TOLERANCE_M)
        if on_pad:
            dt = self.drone.charge_time_s()
            self._adv("drone", dt)
            self.drone.charge = 1.0
        return {"charged": bool(on_pad), **self._status("drone")}

    def _drone_cam_T(self):
        return self._T_body(self.drone.pose) @ self.m["drone_depth"]

    def drone_depth(self):
        T = self._drone_cam_T()
        depth = self.drone_cam.capture(self.world, T)
        self._adv("drone", DEPTH_CAPTURE_S + 0.8)          # includes stop-and-stabilise
        cid = self._log_capture("drone_depth", "drone", T)
        return {"depth": depth.reshape(self.drone_cam.h, self.drone_cam.w), "capture_id": cid,
                **self._status("drone")}

    def drone_fiducials(self):
        dets = self.fid.detect(self.world, self._drone_cam_T())
        self._adv("drone", 0.1)
        return {"detections": dets, **self._status("drone")}

    def drone_uwb(self):
        tag = (self._T_body(self.drone.pose) @ self.m["drone_uwb_tag"])[:3, 3]
        rs = self.uwb.ranges(self.world, tag)
        self._adv("drone", UWB_CYCLE_S)
        return {"ranges": rs, **self._status("drone")}

    # ------------------------------------------------------------------ crane
    def crane_move(self, bridge_x, trolley_y, head_z):
        cc = self.rob["crane"]
        bx = float(np.clip(bridge_x, *cc["bridge_x_range_m"]))
        ty = float(np.clip(trolley_y, *cc["trolley_y_range_m"]))
        hz = float(np.clip(head_z, cc["head"]["min_head_z_m"], cc["head"]["max_head_z_m"]))
        c = self.crane
        start = np.array([c.bridge, c.trolley, c.head_z])
        target, t_b, t_t, t_h, settle = c.execute(bx, ty, hz)
        T = max(t_b, t_t, t_h)
        dist = np.abs(target - start).max()
        n = max(2, int(np.ceil(dist / 0.05)) + 1)
        durs = np.array([t_b, t_t, t_h])
        s = np.linspace(0, T, n)[:, None]
        frac = np.clip(s / np.maximum(durs, 1e-9), 0, 1)
        axes = start + frac * (target - start)
        poses = np.concatenate([axes, np.zeros((n, 1))], 1)
        i, hits = self._first_contact("head", poses, self.clock["crane"] + s[:, 0], hook_z=self.hook_z)
        if i is not None:
            self._collision("crane", hits, poses[i], "sensor head / rope contact during crane move",
                            t=self.clock["crane"] + float(s[i, 0]))
            axes = axes[: max(i, 1)]
            T = T * max(i - 1, 0) / max(n - 1, 1)
        # log every axis-stop instant inside the executed part: the logged path is then the exact
        # piecewise-linear joint-space trajectory (used by the viewer and the robot-robot checks)
        t_exec = T if i is None else float(s[max(len(axes) - 1, 0), 0])
        t_c0 = self.clock["crane"]
        for tk in sorted({float(x) for x in durs if 0 < x < t_exec}):
            fk = np.clip(tk / np.maximum(durs, 1e-9), 0, 1)
            ak = start + fk * (target - start)
            self.traj["head"].append([t_c0 + tk, ak[0] + c.sway[0], ak[1] + c.sway[1], ak[2], c.tilt[2]])
        c.bridge, c.trolley, c.head_z = axes[-1]
        if t_exec > 0:
            self.traj["head"].append([t_c0 + t_exec, *self._head_pose().tolist()])
        self.world.set_crane(c.bridge, c.trolley)
        c.settle()
        self._adv("crane", T + settle)
        self.traj["head"].append([self.clock["crane"], *self._head_pose().tolist()])
        return {"readings": c.readings(), "imu": c.imu(), "stopped_on_contact": i is not None,
                **self._status("crane")}

    def crane_capture(self):
        T = self._T_zivid()
        pts = self.zivid.capture(self.world, T)
        self._adv("crane", ZIVID_CAPTURE_S)
        cid = self._log_capture("crane_zivid", "crane", T)
        return {"points": pts, "readings": self.crane.readings(), "imu": self.crane.imu(),
                "capture_id": cid, **self._status("crane")}

    # ------------------------------------------------------------------ misc
    def wait(self, robot, until):
        if robot not in self.clock:
            raise RequestError("unknown robot")
        if until > self.clock[robot]:
            self._stationary_check(robot, self.clock[robot], until)
            self._adv(robot, until - self.clock[robot])
            key = {"crane": "head"}.get(robot, robot)
            if key in self.traj:
                pose = {"rover": self.rover.pose, "drone": self.drone.pose, "head": self._head_pose()}[key]
                self.traj[key].append([self.clock[robot], *pose.tolist()])
        return self._status(robot)

    def clocks(self):
        return {"clocks": {k: round(v, 3) for k, v in self.clock.items()}}

    def _robot_robot(self):
        """Post-hoc time-synchronised robot-robot proximity check on the true trajectories."""
        tr = {k: np.array(v) for k, v in self.traj.items()}
        t_end = max(self.clock.values())
        ts = np.arange(0, t_end + 0.5, 0.5)

        def at(k):
            a = tr[k]
            out = np.stack([np.interp(ts, a[:, 0], a[:, j]) for j in range(1, 5)], 1)
            return out

        P = {k: at(k) for k in tr}
        events = []
        for a, b in (("rover", "drone"), ("rover", "head"), ("drone", "head")):
            # cheap prefilter on centre distance
            near = np.where(np.linalg.norm(P[a][:, :3] - P[b][:, :3], axis=1) < 2.0)[0]
            if b == "head":
                near = np.where(np.linalg.norm(P[a][:, :2] - P[b][:, :2], axis=1) < 1.5)[0]
            last = -10
            for i in near:
                d = self.cc.robot_robot(a, P[a][i], b, P[b][i], self.hook_z)
                if d < 0 and i - last > 4:
                    events.append({"t": float(ts[i]), "robot": a, "with": b, "penetration_m": round(-d, 4),
                                   "pose": np.round(P[a][i], 3).tolist(), "note": "robot-robot (post-run audit)"})
                    last = i
                elif d < 0:
                    last = i
        return events

    def finish(self, report):
        # bring every robot to the mission end so each robot's final idle period is also checked
        t_end = max(self.clock.values())
        for r in ("rover", "drone", "crane"):
            self.wait(r, t_end)
        audit = self._robot_robot()
        inline_rr = [c for c in self.collisions if str(c["with"]).startswith("robot:")]
        # independent cross-check: anything the audit finds that the inline check did not is logged too
        missed = [e for e in audit if not any(abs(e["t"] - c["t"]) < 2.0 for c in inline_rr)]
        self.collisions.extend(missed)
        self.out.mkdir(parents=True, exist_ok=True)
        truth = {"note": "TRUTH LOG - written by the simulator for the evaluator only; never read by autonomy",
                 "clocks": self.clock, "mission_time_s": max(self.clock.values()),
                 "trajectories": self.traj, "captures": self.captures,
                 "radar_T": {k: v.tolist() for k, v in self.radar_T.items()},
                 "crane_bias": self.crane.bias.tolist(), "requests": self.counts,
                 "wall_time_s": time.time() - self.wall_start}
        with open(self.out / "truth_log.json", "w") as f:
            json.dump(truth, f)
        with open(self.out / "collision_log.json", "w") as f:
            json.dump({"collision_count": len(self.collisions), "events": self.collisions,
                       "robot_robot_audit": {"events_found": len(audit), "not_caught_inline": len(missed)},
                       "method": "sphere proxies swept at <= 5 cm against hangar, object, crane and the other "
                                 "robots' true time-synchronised motion, inline before each motion is committed "
                                 "(robot stops / drone is lost at first contact); independent post-run 0.5 s "
                                 "robot-robot audit as a cross-check"}, f, indent=1)
        return {"mission_time_s": round(max(self.clock.values()), 3)}

    def handle(self, req):
        kind, params = validate(req)
        self.counts[kind] = self.counts.get(kind, 0) + 1
        return getattr(self, kind)(**params)


def serve(conn, hangar_path, object_path, seed, out_dir):
    """Child-process loop. Replies are ("ok", payload) or ("error", message)."""
    try:
        sim = Simulator(hangar_path, object_path, seed, out_dir)
        conn.send(("ok", {"ready": True}))
    except Exception as e:  # pragma: no cover
        conn.send(("error", f"init failed: {e}"))
        return
    while True:
        try:
            req = conn.recv()
        except EOFError:
            return
        try:
            res = sim.handle(req)
            conn.send(("ok", res))
            if req.get("type") == "finish":
                return
        except RequestError as e:
            conn.send(("error", str(e)))
        except Exception:
            conn.send(("error", traceback.format_exc(limit=3)))
