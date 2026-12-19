"""Mission state machine and discrete-event scheduler.

Each platform (radar pair, rover, crane, drone) is a Python generator that
issues measurement / motion requests and yields after each one. The scheduler
always resumes the platform with the earliest clock, so the platforms run
concurrently in simulated time and see each other's latest state (for
deconfliction) exactly as they would through a shared map server.

Mission states: INITIALIZATION -> DISCOVERY -> EXPLORATION -> PRECISION_SCAN
-> COVERAGE_COMPLETION -> RETURN -> FUSION -> EXPORT -> COMPLETED (or FAILED).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

from autonomy.discovery import RadarDiscovery
from autonomy.fusion import CaptureStore, export, voxel_reduce
from autonomy.hangar_map import KnownHangar
from autonomy.localization import CraneLocalizer, DroneLocalizer, RoverLocalizer, wrap
from autonomy.mapping import OccupancyMap
from autonomy.planner import (DronePlanner, RoverPlanner, camera_axis, crane_raster, drone_candidates,
                              order_tour, perimeter_goals, surface_cells, under_object_goals, view_gain)
from autonomy.registration import PoseGraph, delta_T, icp, normals_from_grid
from common import config
from common.geometry import R_BODY_FROM_OPTICAL, apply_T, intrinsics, make_T, mount_T, rot_z

STATES = ["INITIALIZATION", "DISCOVERY", "EXPLORATION", "PRECISION_SCAN", "COVERAGE_COMPLETION",
          "RETURN", "FUSION", "EXPORT", "COMPLETED", "FAILED"]


class Mission:
    def __init__(self, sim, hangar_path, out_dir, log=print):
        self.sim = sim
        self.log = log
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.S = config.sensors()
        self.R = config.robots()
        self.C = config.simulation()
        self.M = self.C["mission"]
        self.limit = float(self.M["max_sim_time_s"])
        self.wall0 = time.time()

        self.hangar = KnownHangar(hangar_path)
        self.map = OccupancyMap(self.hangar, res=self.C["mapping"]["coarse_voxel_m"])
        self.store = CaptureStore(self.out / "work")
        inst = self.C["installation"]
        self.inst = inst

        rm = {k: mount_T(v["xyz"], v["rpy"]) for k, v in self.R["rover"]["mounts"].items()}
        dm = {k: mount_T(v["xyz"], v["rpy"]) for k, v in self.R["drone"]["mounts"].items()}
        self.rmount, self.dmount = rm, dm
        dock = inst["rover_dock"]
        self.rover = RoverLocalizer(self.hangar, [dock["xyz"][0], dock["xyz"][1], np.radians(dock["yaw_deg"])],
                                    rm["rover_lidar"])
        pad = inst["drone_pad"]
        self.pad = np.array(pad["xyz"][:2], float)
        self.drone = DroneLocalizer([pad["xyz"][0], pad["xyz"][1], 0.26, np.radians(pad["yaw_deg"])],
                                    inst["uwb_anchors"], self.S["drone_uwb_tag"]["ranging_accuracy_m"]["value"],
                                    self.S["drone_depth"], dm)
        self.crane = CraneLocalizer(self.R["crane"]["head"], self.S["crane_head_imu"]["sim"])
        self.crane_xy = np.array([self.R["crane"]["parked_bridge_x_m"], self.R["crane"]["parked_trolley_y_m"]])
        self.crane_next = self.crane_xy.copy()
        self.head_z = self.R["crane"]["head"]["max_head_z_m"]

        self.clock = {"radar": 0.0, "rover": 0.0, "drone": 0.0, "crane": 0.0}
        self.state = "INITIALIZATION"
        self.state_log = [{"state": "INITIALIZATION", "t": 0.0}]
        self.roi = None
        self.map_ready = False
        self.rover_done = False
        self.crane_done = False
        self.drone_done = False
        self.comp = None
        self.bbox = None
        self.playback = {"rover": [], "drone": [], "crane": [], "radar": [], "captures": [], "events": [], "soc": {}}
        self.counts = {}
        self.dense_seen = None            # surface cells observed by a dense sensor
        self.zivid_sub = {}               # cid -> (pts, normals, centre) 2 cm subsample for the pose graph
        self.graph = None
        self.zivid_nodes = {}
        self.Hmeas = np.full(self.map.shape[:2], -np.inf)
        self.notes = []
        self.drone_ok = True
        self.ref = None

    # ------------------------------------------------------------------ plumbing
    def call(self, who, kind, **p):
        r = self.sim(kind, **p)
        self.counts[kind] = self.counts.get(kind, 0) + 1
        if "t" in r:
            self.clock[who] = r["t"]
        if who == "drone" and "ok" in r:
            self.drone_ok = bool(r["ok"])
        if "soc" in r:
            hist = self.playback["soc"].setdefault(who, [])
            if not hist or r["t"] - hist[-1][0] >= 10.0:
                hist.append([round(r["t"], 1), round(r["soc"], 4)])
        return r

    def set_state(self, s):
        if s != self.state:
            self.state = s
            t = max(self.clock.values())
            self.state_log.append({"state": s, "t": round(t, 2)})
            self.log(f"[{t:8.1f}s] state -> {s}")

    def event(self, robot, msg):
        self.playback["events"].append({"t": round(self.clock[robot], 2), "robot": robot, "msg": msg})
        self.log(f"[{self.clock[robot]:8.1f}s] {robot}: {msg}")

    def wait(self, robot, dt):
        self.call(robot, "wait", robot=robot, until=self.clock[robot] + dt)

    def remaining(self, robot):
        return self.limit - self.clock[robot]

    # ------------------------------------------------------------------ scheduler
    def run(self):
        tasks = {"radar": self.radar_task(), "rover": self.rover_task(),
                 "crane": self.crane_task(), "drone": self.drone_task()}
        try:
            while tasks:
                k = min(tasks, key=lambda r: self.clock[r])
                try:
                    next(tasks[k])
                except StopIteration:
                    del tasks[k]
            self.set_state("FUSION")
            result = self.fuse_and_export()
            self.set_state("COMPLETED")
            return result
        except Exception as e:
            self.set_state("FAILED")
            self.notes.append(f"FAILED: {type(e).__name__}: {e}")
            raise

    # ------------------------------------------------------------------ radar
    def radar_task(self):
        self.set_state("DISCOVERY")
        disc = RadarDiscovery(self.hangar, self.inst["radars"], self.S["radar_west"])
        n = int(self.S["radar_west"]["sim"]["frames_per_dwell"])
        pts = []
        for rid in self.inst["radars"]:
            fr = self.call("radar", "radar_frames", radar=rid, n=n)["frames"]
            p, k = disc.foreground(rid, fr)
            pts.append(p)
            self.playback["radar"].append({"radar": rid, "foreground_points": np.round(p[::3], 2).tolist(),
                                           "raw_detections": int(sum(len(f) for f in fr))})
            yield
        P = np.concatenate(pts) if pts else np.zeros((0, 3))
        roi = disc.cluster(P)
        if roi is None:
            roi = {"xy_lo": [-30.0, -26.0], "xy_hi": [30.0, 26.0], "fallback": True}
            self.notes.append("radar found no persistent foreground; full-hangar exploration fallback")
        self.roi = roi
        self.event("radar", f"ROI x[{roi['xy_lo'][0]:.0f},{roi['xy_hi'][0]:.0f}] "
                            f"y[{roi['xy_lo'][1]:.0f},{roi['xy_hi'][1]:.0f}] from {len(P)} foreground returns")

    # ------------------------------------------------------------------ rover
    def rover_lidar(self):
        r = self.call("rover", "rover_scan")
        pts_s = r["points"]
        ok = self.rover.correct(pts_s)
        T = self.rover.T_body() @ self.rmount["rover_lidar"]
        w = apply_T(T, pts_s.astype(float))
        # range + angular noise (datasheet-based sim values) -> 3 sigma gate against the known hangar
        rng = np.linalg.norm(pts_s, axis=1)
        ls = self.S["rover_lidar"]["sim"]
        sig = np.hypot(ls["range_noise_m"], rng * np.radians(ls["angular_noise_deg"])) + 0.01 * rng / 10
        far = self.hangar.distance(w) > 0.05 + 3 * sig
        self.map.integrate(T[:3, 3], w, far)
        keep = w[far]
        if len(keep):
            keep = voxel_reduce(keep, self.C["fusion"]["lidar_voxel_m"])[0]
            self.store.add(r["capture_id"], "rover_lidar", "rover", r["t"], T, keep,
                           {"icp_to_hangar": dict(self.rover.last_icp) if ok else None})
        self.playback["rover"].append([round(r["t"], 2), *np.round(self.rover.pose, 3).tolist()])
        return ok

    def depth_points(self, depth, cfg):
        sim = cfg["sim"]
        K = intrinsics(sim["width_px"], sim["height_px"], *cfg["fov_deg"]["value"])
        v, u = np.nonzero(depth > 0)
        z = depth[v, u].astype(float)
        x = (u + 0.5 - K[0, 2]) / K[0, 0] * z
        y = (v + 0.5 - K[1, 2]) / K[1, 1] * z
        f_native = (cfg["resolution"]["value"][0] / 2) / np.tan(np.radians(cfg["fov_deg"]["value"][0]) / 2)
        sigma = z ** 2 * sim["subpixel_disparity"] / (f_native * cfg["baseline_m"]["value"])
        return np.stack([x, y, z], 1), sigma

    def process_depth(self, r, T_ws, sensor, robot):
        cfg = self.S[sensor]
        p_opt, sigma = self.depth_points(r["depth"], cfg)
        T_opt = T_ws.copy()
        T_opt[:3, :3] = T_ws[:3, :3] @ R_BODY_FROM_OPTICAL
        w = apply_T(T_opt, p_opt)
        reg = None
        if sensor == "drone_depth" and self.ref is not None:
            cand = sigma < 0.03
            cand[cand] = self.hangar.distance(w[cand]) > 0.15     # object points only (reference has no floor)
            T_corr, reg = self.register_online(w[cand])
            if T_corr is not None:
                w = apply_T(T_corr, w)
                T_ws = T_corr @ T_ws
                self.drone.apply_correction(T_corr)
        far = self.hangar.distance(w) > 0.05 + 2 * sigma
        self.map.integrate(T_ws[:3, 3], w, far)
        conf = far & (sigma <= cfg["sim"]["max_confident_sigma_m"])
        keep = w[conf]
        if len(keep):
            keep = voxel_reduce(keep, self.C["fusion"]["depth_voxel_m"])[0]
        self.store.add(r["capture_id"], sensor, robot, r["t"], T_ws, keep,
                       {"median_sigma_m": float(np.median(sigma[conf])) if conf.any() else None,
                        "online_registration": reg})
        self.mark_dense(keep)
        self.playback["captures"].append({"t": round(r["t"], 2), "sensor": sensor, "cid": r["capture_id"],
                                          "pose": np.round(T_ws, 3).tolist(), "n": int(len(keep))})
        return len(keep)

    def build_reference(self):
        """Reference cloud for online drone registration: rover LiDAR (scan-to-map localised)
        plus Zivid captures, 5 cm voxels with PCA normals."""
        from scipy.spatial import cKDTree
        from autonomy.registration import estimate_normals
        parts = [self.store.load(c) for c, m in self.store.meta.items() if m["sensor"] == "rover_lidar"]
        parts += [v[0].astype(np.float32) for v in self.zivid_sub.values()]
        if not parts:
            self.ref = None
            return
        P = voxel_reduce(np.concatenate(parts).astype(np.float64), 0.05)[0].astype(np.float64)
        if len(P) < 500:
            self.ref = None
            return
        n, curv = estimate_normals(P, k=12)
        flat = curv < 0.05
        self.ref = (P[flat], n[flat], cKDTree(P[flat]))

    def register_online(self, w):
        if len(w) < 300:
            return None, None
        sub = voxel_reduce(w, 0.05)[0].astype(np.float64)
        c = sub.mean(0)
        sig_t = float(np.clip(np.linalg.norm(self.drone.sigma[:3]), 0.03, 0.5))
        sig_r = float(np.clip(self.drone.sigma[3], np.radians(0.5), np.radians(3)))
        # roll / pitch are well observed by the flight controller (gravity); yaw and position drift
        prior = np.diag(1 / np.array([np.radians(0.3), np.radians(0.3), sig_r, sig_t, sig_t, sig_t]) ** 2)
        P, N, tree = self.ref
        d, info, st = icp(sub, P, N, c, prior_info=prior, max_corr=0.25, iters=20, tree=tree, sigma=0.02)
        if not (st["ok"] and st["n"] > 150 and st["rms"] < 0.025 and st.get("inlier_frac", 0) > 0.5
                and np.linalg.norm(d[3:]) < 3 * sig_t + 0.05 and np.linalg.norm(d[:3]) < 3 * sig_r):
            return None, {"accepted": False, **{k: v for k, v in st.items()}}
        return delta_T(d, c), {"accepted": True, "rms_m": st["rms"], "n": st["n"],
                               "shift_m": float(np.linalg.norm(d[3:])), "rot_deg": float(np.degrees(np.linalg.norm(d[:3])))}

    def mark_dense(self, pts):
        if self.dense_seen is None or len(pts) == 0:
            return
        idx = self.map.index(pts)
        idx = idx[self.map.inside(idx)]
        self.dense_seen[tuple(idx.T)] = True

    def rover_goto(self, goal, step=None, scan=True):
        """Drive to goal (xy) along an A* path; LiDAR scan every `step` metres; replan if blocked."""
        step = step or self.M["rover"]["lidar_every_m"]
        planner = self.rover_planner
        for attempt in range(4):
            path = planner.plan(self.rover.pose[:2], goal)
            if path is None:
                return False
            blocked_again = False
            for wp in path:
                while True:
                    d = wp - self.rover.pose[:2]
                    dist = np.linalg.norm(d)
                    if dist < 0.15:
                        break
                    turn = wrap(np.arctan2(d[1], d[0]) - self.rover.pose[2])
                    seg = min(dist, step)
                    r = self.call("rover", "rover_move", turn=float(turn), dist=float(seg))
                    self.rover.predict(r["odom"])
                    if r["stalled"]:
                        self.event("rover", "motor stall detected (contact) - backing off")
                        r = self.call("rover", "rover_move", turn=0.0, dist=-0.5)
                        self.rover.predict(r["odom"])
                    if scan:
                        self.rover_lidar()
                    yield
                    if self.remaining("rover") < 600:
                        return False
                    b = planner.blocked()
                    if b[planner.cell(wp)] and np.linalg.norm(wp - goal) > 0.01:
                        blocked_again = True
                        break
                if blocked_again:
                    break
            if not blocked_again:
                return True
        return False

    def rover_face_and_capture(self, target_xy=None, yaw=None):
        if yaw is None:
            d = np.asarray(target_xy) - self.rover.pose[:2]
            yaw = np.arctan2(d[1], d[0])
        r = self.call("rover", "rover_move", turn=float(wrap(yaw - self.rover.pose[2])), dist=0.0)
        self.rover.predict(r["odom"])
        r = self.call("rover", "rover_depth")
        T = self.rover.T_body() @ self.rmount["rover_depth"]
        return self.process_depth(r, T, "rover_depth", "rover")

    def rover_task(self):
        rc = self.R["rover"]
        static = self.hangar.static_obstacle_grid(self.map.lo, self.map.res, self.map.shape[:2], (0.3, 1.0))
        g = self.map.centers(np.c_[np.argwhere(np.ones(static.shape, bool)), np.zeros(static.size, int)])[:, :2]
        static |= (np.linalg.norm(g - self.pad, axis=1) < 1.0).reshape(static.shape)   # drone pad keep-out
        self.rover_planner = RoverPlanner(self.map, static, rc["footprint_radius_m"],
                                          self.C["mapping"]["rover_clearance_m"], rc["height_m"])
        self.rover_lidar()
        self.event("rover", f"initial scan-to-map fix {np.round(self.rover.pose, 3).tolist()}")
        yield
        while self.roi is None:
            self.wait("rover", 1.0)
            yield
        self.set_state("EXPLORATION")
        lo = np.array(self.roi["xy_lo"]) - 7.0
        hi = np.array(self.roi["xy_hi"]) + 7.0
        lo = np.maximum(lo, [-37.0, -33.0])
        hi = np.minimum(hi, [37.0, 33.0])
        corners = [np.array([lo[0], lo[1]]), np.array([hi[0], lo[1]]), np.array([hi[0], hi[1]]),
                   np.array([lo[0], hi[1]]), np.array([lo[0], lo[1]])]
        loop = []
        for a, b in zip(corners[:-1], corners[1:]):
            n = max(1, int(np.ceil(np.linalg.norm(b - a) / 8.0)))
            loop += [a + (b - a) * k / n for k in range(n)]
        # start the loop at the corner nearest to the rover
        i0 = int(np.argmin([np.linalg.norm(p - self.rover.pose[:2]) for p in loop]))
        loop = loop[i0:] + loop[:i0 + 1]
        for g in loop[: self.M["rover"]["explore_max_goals"] + 10]:
            yield from self.rover_goto(g)
        self.update_object_model()
        self.map_ready = True
        self.event("rover", f"exploration loop done; object bbox {np.round(self.bbox[0], 1).tolist()} - "
                            f"{np.round(self.bbox[1], 1).tolist()}" if self.bbox else "exploration done, no object")
        if self.bbox is None:
            self.rover_done = True
            return
        # ---- perimeter + under-object dense views
        b2 = self.rover_planner.blocked()
        goals = perimeter_goals(self.map, self.comp, self.M["rover"]["perimeter_standoff_m"], 3.0, b2)
        under = under_object_goals(self.map, self.comp, 4.0, b2)
        tour = order_tour(self.rover.pose[:2], goals + under)
        under_set = {tuple(np.round(u, 3)) for u in under}
        views = 0
        foot = self.comp.any(2)
        fcells = self.map.centers(np.c_[np.argwhere(foot), np.zeros(foot.sum(), int)])[:, :2]
        for g in tour:
            if views >= self.M["rover"]["max_views"] or self.remaining("rover") < 900:
                break
            ok = yield from self.rover_goto(g, scan=True)
            if not ok:
                continue
            if tuple(np.round(g, 3)) in under_set:
                for k in range(3):
                    self.rover_face_and_capture(yaw=self.rover.pose[2] + k * 2 * np.pi / 3)
                    views += 1
                    yield
            else:
                near = fcells[np.argmin(np.linalg.norm(fcells - self.rover.pose[:2], axis=1))]
                self.rover_face_and_capture(target_xy=near)
                views += 1
                yield
        self.event("rover", f"{views} depth views; returning to dock")
        self.update_object_model()
        dock = np.array(self.inst["rover_dock"]["xyz"][:2])
        yield from self.rover_goto(dock)
        self.rover_done = True

    def update_object_model(self):
        comp = self.map.object_component()
        if not comp.any():
            return
        self.comp = comp
        self.bbox = self.map.object_bbox(margin=0.6)
        if self.dense_seen is None:
            self.dense_seen = np.zeros(self.map.shape, bool)

    # ------------------------------------------------------------------ crane
    def crane_move(self, x, y, z):
        self.crane_next = np.array([x, y])
        # deconfliction: wait while the drone is inside the exclusion radius of the target
        for _ in range(60):
            dz = np.linalg.norm(self.drone.pose[:2] - np.array([x, y]))
            if self.drone.pose[2] < 0.5 or dz > self.M["crane"]["exclusion_radius_m"]:
                break
            self.wait("crane", 5.0)
            yield
        r = self.call("crane", "crane_move", bridge_x=float(x), trolley_y=float(y), head_z=float(z))
        self.crane_xy = np.array([r["readings"]["bridge_x"], r["readings"]["trolley_y"]])
        self.head_z = r["readings"]["head_z"] - self.crane.hoist_bias
        self.hangar.set_crane(*self.crane_xy)
        self.playback["crane"].append([round(r["t"], 2), *np.round([*self.crane_xy, self.head_z], 3).tolist()])
        if r["stopped_on_contact"]:
            self.event("crane", "head stopped on contact (load-cell trip)")
        return r

    def crane_safe_z(self, x, y, comp_h, margin_unknown, top_known, head_r=0.45, near_m=2.0):
        """Head height for a capture at (x, y): standoff above the highest surface expected under
        the head and the Zivid footprint.

        Per 0.25 m column: Zivid-measured top if measured; else the coarse map top (+0.15 m when
        the top was observed); else, for unobserved tops, the higher of the coarse lower bound
        and the measured tops within `near_m` (+0.3 m), or coarse + margin_unknown when nothing
        is measured nearby.
        """
        fx, fy = self.zivid_footprint
        m = self.map
        r = int(np.ceil((max(fx, fy) / 2 + head_r) / m.res))
        k = int(np.ceil(near_m / m.res))
        c = np.floor((np.array([x, y]) - m.lo[:2]) / m.res).astype(int)
        sl = (slice(max(c[0] - r, 0), c[0] + r + 1), slice(max(c[1] - r, 0), c[1] + r + 1))
        big = (slice(max(c[0] - r - k, 0), c[0] + r + k + 1), slice(max(c[1] - r - k, 0), c[1] + r + k + 1))
        near = ndimage.maximum_filter(np.where(np.isfinite(self.Hmeas[big]), self.Hmeas[big], -1e9), size=2 * k + 1)
        off = (sl[0].start - big[0].start, sl[1].start - big[1].start)
        near = near[off[0]:off[0] + (sl[0].stop - sl[0].start), off[1]:off[1] + (sl[1].stop - sl[1].start)]
        near = near[: comp_h[sl].shape[0], : comp_h[sl].shape[1]]
        ch, tk, meas = comp_h[sl], top_known[sl], self.Hmeas[sl]
        unknown_est = np.where(near > -1e8, np.maximum(ch, near) + 0.3, ch + margin_unknown)
        coarse = np.where(np.isfinite(ch), np.where(tk, ch + 0.15, unknown_est), -np.inf)
        h = np.where(np.isfinite(meas), meas, coarse)
        if not np.isfinite(h).any():
            return self.M["crane"]["standoff_m"] + self.R["crane"]["head"]["zivid_offset_below_head_m"]
        # lens height L from three constraints (Zivid range 0.7-1.7 m, head body clearance)
        ii, jj = np.meshgrid(np.arange(sl[0].start, sl[0].start + h.shape[0]),
                             np.arange(sl[1].start, sl[1].start + h.shape[1]), indexing="ij")
        dx, dy = (ii - c[0]) * m.res, (jj - c[1]) * m.res
        foot = (np.abs(dx) <= fx / 2) & (np.abs(dy) <= fy / 2)
        head = np.hypot(dx, dy) <= head_r + 0.5
        hf = h[foot & np.isfinite(h)]
        hh = h[head & np.isfinite(h)]
        L = -np.inf
        if len(hf):
            L = max(np.median(hf) + self.M["crane"]["standoff_m"], hf.max() + 0.80)
        if len(hh):
            L = max(L, hh.max() + 0.55)
        if not np.isfinite(L):
            L = np.max(h[np.isfinite(h)]) + 0.55
        return L + self.R["crane"]["head"]["zivid_offset_below_head_m"]

    def process_zivid(self, r):
        P = r["points"]
        T = self.crane.zivid_T(r["readings"], r["imu"])
        T_opt = T.copy()
        T_opt[:3, :3] = T[:3, :3] @ R_BODY_FROM_OPTICAL
        N = normals_from_grid(P)
        valid = np.isfinite(P[..., 0]) & np.isfinite(N[..., 0])
        p = apply_T(T_opt, P[valid].astype(float))
        n = N[valid] @ T_opt[:3, :3].T
        rng = np.median(P[valid][:, 2]) if valid.sum() > 500 else np.nan
        if len(p) == 0:
            return 0, np.nan, None
        far = self.hangar.distance(p) > self.C["mapping"]["hangar_removal_margin_m"]
        p, n = p[far], n[far]
        self.map.integrate(T[:3, 3], p[::25], np.ones(len(p[::25]), bool))
        if len(p) < 200:
            return len(p), rng, None
        keep = voxel_reduce(p, self.C["fusion"]["zivid_voxel_m"])[0]
        self.store.add(r["capture_id"], "crane_zivid", "crane", r["t"], T, keep,
                       {"readings": r["readings"], "imu": r["imu"], "median_range_m": float(rng)})
        self.mark_dense(keep[::10])
        # measured top heights (0.25 m cells)
        idx = self.map.index(p)
        ok = self.map.inside(idx)
        flat = np.ravel_multi_index(idx[ok, :2].T, self.map.shape[:2])
        hm = self.Hmeas.reshape(-1)
        np.maximum.at(hm, flat, p[ok, 2])
        sub, sn = voxel_reduce(p, 0.02, n)
        self.zivid_sub[r["capture_id"]] = (sub, sn, p.mean(0))
        self.playback["captures"].append({"t": round(r["t"], 2), "sensor": "crane_zivid", "cid": r["capture_id"],
                                          "pose": np.round(T, 3).tolist(), "n": int(len(keep))})
        return len(keep), rng, r["capture_id"]

    def add_to_graph(self, cid):
        sub, sn, cen = self.zivid_sub[cid]
        i = self.graph.add_node(cen)
        self.zivid_nodes[cid] = i
        for cj, (tj, tn, cj_cen) in self.zivid_sub.items():
            if cj == cid or cj not in self.zivid_nodes:
                continue
            if np.linalg.norm(cj_cen[:2] - cen[:2]) > 1.3:
                continue
            d, info, st = icp(sub, tj, tn, self.graph.c, max_corr=0.02, iters=12)
            if st["ok"] and st["n"] >= 150 and st["rms"] < 0.004 and np.linalg.norm(d[3:]) < 0.05:
                self.graph.add_edge(i, self.zivid_nodes[cj], d, info * 0.02)

    def crane_task(self):
        cc = self.M["crane"]
        hz_lim = (self.R["crane"]["head"]["min_head_z_m"], self.R["crane"]["head"]["max_head_z_m"])
        fov = self.S["crane_zivid"]["fov_at_1100mm_m"]["value"]
        # image width spans world y, image height world x (camera looks down, head yaw 0)
        self.zivid_footprint = (fov[1] * cc["standoff_m"] / 1.1, fov[0] * cc["standoff_m"] / 1.1)
        while not self.map_ready:
            self.wait("crane", 5.0)
            yield
        if self.bbox is None:
            self.crane_done = True
            return
        self.set_state("PRECISION_SCAN")
        comp = self.comp
        comp_h = self.map.heightmap(comp)
        # top observed if the cell above the highest object cell is known free
        ztop = np.round((np.nan_to_num(comp_h, neginf=0.0) - self.map.lo[2]) / self.map.res).astype(int)
        ztop = np.clip(ztop, 0, self.map.shape[2] - 1)
        free = self.map.free
        top_known = np.take_along_axis(free, ztop[:, :, None], 2)[:, :, 0] & np.isfinite(comp_h)
        # ---- 1. hoist-encoder calibration on known floor near the object
        foot = ndimage.binary_dilation(comp.any(2), iterations=int(4.0 / self.map.res))
        struct = ndimage.binary_dilation(self.map.hangar[:, :, 1:int(19.0 / self.map.res)].any(2),
                                         iterations=int(1.5 / self.map.res))
        cand = np.argwhere(~foot & ~struct)
        cen = self.map.centers(np.c_[cand, np.zeros(len(cand), int)])[:, :2]
        lanes = crane_raster(self.map, comp, top_known, self.zivid_footprint, cc["overlap"], cc["standoff_m"],
                             self.R["crane"]["head"]["zivid_offset_below_head_m"], 0.4, 0.45, hz_lim)
        first = np.array(lanes[0][0][:2]) if lanes else self.crane_xy
        dist_xy = np.linalg.norm(cen - first, axis=1) + 0.3 * np.linalg.norm(cen - self.crane_xy, axis=1)
        cal = cen[np.argmin(dist_xy)]
        self.event("crane", f"hoist calibration over free floor at {np.round(cal, 2).tolist()}")
        lens = self.R["crane"]["head"]["zivid_offset_below_head_m"]
        samples = []
        r = yield from self.crane_move(cal[0], cal[1], self.head_z)
        for h in (0.95, 1.15, 1.35):
            r = yield from self.crane_move(cal[0], cal[1], h + lens)
            for _ in range(2):
                c = self.call("crane", "crane_capture")
                samples.append((c["readings"], c["imu"], c["points"]))
                yield
        b = self.crane.calibrate_floor(samples)
        self.event("crane", f"hoist bias estimate {self.crane.hoist_bias * 1000:.1f} mm from {len(b)} floor captures")
        r = yield from self.crane_move(cal[0], cal[1], min(hz_lim[1], max(comp_h[np.isfinite(comp_h)].max() + 2.0, 3.0)))
        # ---- 2. raster
        self.graph = PoseGraph(0.5 * (self.bbox[0] + self.bbox[1]),
                               [*np.radians(self.crane.tilt_sigma_deg), 0.003, 0.003, 0.003])
        t_start = self.clock["crane"]
        n_cap = 0
        done_lanes = 0
        stop = False
        for lane in lanes:
            for (x, y, _) in lane:
                if (n_cap >= cc["max_captures"] or self.clock["crane"] - t_start > cc["max_time_s"]
                        or self.remaining("crane") < 300):
                    stop = True
                    break
                z = self.crane_safe_z(x, y, comp_h, 0.4, top_known)
                if z > hz_lim[1]:
                    continue
                z = max(z, hz_lim[0])
                # sequence the axes: climb before travelling, descend after
                cur = np.array([*self.crane_xy, self.head_z])
                travel = np.linalg.norm(np.array([x, y]) - cur[:2])
                if travel > 1.5:
                    z_tr = max(self.crane_safe_z(*(0.5 * (cur[:2] + [x, y])), comp_h, 0.4, top_known), cur[2], z)
                    z_tr = max(z_tr, self.path_max_z(cur[:2], np.array([x, y]), comp_h) + 1.6)
                    z_tr = min(z_tr, hz_lim[1])
                    if z_tr > cur[2] + 0.05:
                        yield from self.crane_move(cur[0], cur[1], z_tr)
                    yield from self.crane_move(x, y, z_tr)
                    yield from self.crane_move(x, y, z)
                elif z > cur[2] + 0.02:
                    yield from self.crane_move(cur[0], cur[1], z)
                    yield from self.crane_move(x, y, z)
                else:
                    yield from self.crane_move(x, y, cur[2])
                    if z < cur[2] - 0.02:
                        yield from self.crane_move(x, y, z)
                for attempt in range(2):
                    c = self.call("crane", "crane_capture")
                    n, rng, cid = self.process_zivid(c)
                    n_cap += 1
                    if cid is not None:
                        self.add_to_graph(cid)
                    yield
                    # closed-loop standoff
                    if attempt == 0:
                        z_floor = self.crane_safe_z(x, y, comp_h, 0.15, top_known)
                        if np.isfinite(rng) and rng > cc["standoff_m"] + 0.3:
                            # surface farther than planned: lower to the nominal standoff
                            z2 = max(self.crane_safe_z(x, y, comp_h, 0.4, top_known),
                                     self.head_z - (rng - cc["standoff_m"]))
                        elif not np.isfinite(rng):
                            # empty capture proves no surface 0.7-1.7 m below the lens: descend <= 1 m
                            z2 = max(self.head_z - 1.0, z_floor)
                        else:
                            z2 = self.head_z
                        if z2 < self.head_z - 0.1:
                            yield from self.crane_move(x, y, z2)
                            continue
                    break
            if stop:
                break
            done_lanes += 1
        self.event("crane", f"raster done: {n_cap} captures, {done_lanes}/{len(lanes)} lanes, "
                            f"{len(self.graph.edges)} ICP links")
        cur = np.array([*self.crane_xy, self.head_z])
        yield from self.crane_move(cur[0], cur[1], hz_lim[1])
        self.crane_done = True

    def path_max_z(self, a, b, comp_h):
        n = int(np.linalg.norm(b - a) / 0.25) + 2
        pts = a + np.linspace(0, 1, n)[:, None] * (b - a)
        idx = np.floor((pts - self.map.lo[:2]) / self.map.res).astype(int)
        idx = np.clip(idx, 0, np.array(self.map.shape[:2]) - 1)
        hd = ndimage.maximum_filter(np.where(np.isfinite(comp_h), comp_h, 0.0), size=7)
        return float(hd[idx[:, 0], idx[:, 1]].max())

    # ------------------------------------------------------------------ drone
    def drone_fly(self, target, yaw=None):
        """Fly to target xyz (+ yaw) in <= 4 m legs with UWB updates; returns False if not ok."""
        target = np.asarray(target, float)
        for _ in range(40):
            d = target - self.drone.pose[:3]
            dist = np.linalg.norm(d)
            dyaw = 0.0 if yaw is None else wrap(yaw - self.drone.pose[3])
            if dist < 0.08 and abs(dyaw) < np.radians(2):
                return True
            leg = d if dist <= 4.0 else d / dist * 4.0
            r = self.call("drone", "drone_move", delta=[float(leg[0]), float(leg[1]), float(leg[2]), float(dyaw)])
            if not r.get("ok", True):
                return False
            self.drone.predict(r["odom"])
            u = self.call("drone", "drone_uwb")
            self.drone.update_uwb(u["ranges"], r["baro_z"])
            self.playback["drone"].append([round(u["t"], 2), *np.round(self.drone.pose, 3).tolist()])
            yield
        return True

    def drone_fiducial_fix(self, n=3):
        got = False
        for _ in range(n):
            r = self.call("drone", "drone_fiducials")
            if r["detections"] and self.drone.update_fiducials(r["detections"], self.inst["fiducials"]):
                got = True
                break
            yield
        return got

    def crane_keepout(self, p):
        R = self.M["crane"]["exclusion_radius_m"]
        if self.crane_done:
            return False
        return (np.linalg.norm(p[:2] - self.crane_xy) < R or np.linalg.norm(p[:2] - self.crane_next) < R)

    def drone_path(self, planner, goal):
        path = planner.plan(self.drone.pose[:3], goal, extra=self.crane_keepout)
        return path

    def drone_task(self):
        dc = self.M["drone"]
        while not self.map_ready:
            self.wait("drone", 5.0)
            yield
        if self.bbox is None:
            self.drone_done = True
            return
        cam = self.S["drone_depth"]
        hf, vf = cam["fov_deg"]["value"]
        pitch = np.radians(self.R["drone"]["mounts"]["drone_depth"]["rpy"][1])
        usable = self.R["drone"]["usable_fraction"]
        flight_s = self.R["drone"]["hover_time_loaded_min"]["value"] * 60
        views_total = 0
        flights = 0
        home = np.array([self.pad[0], self.pad[1], 3.0])
        while self.remaining("drone") > flight_s * 1.3 and views_total < dc["max_views"]:
            # ---- plan candidate views from the current map
            self.update_object_model()
            planner = DronePlanner(self.map, self.C["mapping"]["drone_clearance_m"], dc["max_altitude_m"],
                                   (self.bbox[0], self.bbox[1]))
            planner.B[:, :, : int(np.ceil(1.5 / self.map.res))] = True     # rover-safe floor band
            idx, pts, nrm = surface_cells(self.map, self.comp)
            cands = []
            for so in (dc["standoff_m"], dc["standoff_m"] + 0.75):
                cands += drone_candidates(pts, nrm, so, pitch, dc["max_altitude_m"], step=4)
            cands = [(p, y) for p, y in cands if planner.free(p)]
            if not cands:
                self.notes.append("drone: no free candidate viewpoints")
                break
            # visible surface cells per candidate, computed once per flight (KD-tree range prefilter)
            from scipy.spatial import cKDTree
            stree = cKDTree(pts)
            allc = np.ones(len(pts), bool)
            vis = []
            for p, yaw in cands:
                near = np.array(stree.query_ball_point(p, 4.5), int)
                if len(near) == 0:
                    vis.append(near)
                    continue
                ok = view_gain(p, camera_axis(yaw, pitch), pts[near], nrm[near], allc[near], hf, vf)
                vis.append(near[ok])
            self.build_reference()
            # ---- take off with a fresh battery
            r = self.call("drone", "drone_takeoff", height=2.75)
            if not r.get("accepted"):
                r = self.call("drone", "drone_charge")
                yield
                continue
            flights += 1
            self.drone.predict(r["odom"])
            self.event("drone", f"flight {flights} takeoff (soc {r['soc']:.2f})")
            yield
            ok = yield from self.drone_fly(self.drone.pose[:3], yaw=np.pi)
            got = yield from self.drone_fiducial_fix()
            if got:
                self.event("drone", f"AprilTag fix {np.round(self.drone.pose, 3).tolist()}")
            t_takeoff = self.clock["drone"]
            budget = flight_s * usable
            alive = True
            while alive:
                elapsed = self.clock["drone"] - t_takeoff
                ret_time = np.linalg.norm(self.drone.pose[:2] - self.pad) / 1.5 + 60
                if elapsed + ret_time + 40 > budget or views_total >= dc["max_views"]:
                    break
                need = ~self.dense_seen[tuple(idx.T)]
                best, best_s, best_i = None, 0.0, -1
                for ci, (p, yaw) in enumerate(cands):
                    if len(vis[ci]) < self.M["nbv"]["min_gain_voxels"] or self.crane_keepout(p):
                        continue
                    g = int(need[vis[ci]].sum())
                    if g < self.M["nbv"]["min_gain_voxels"]:
                        continue
                    tt = np.linalg.norm(p - self.drone.pose[:3]) / 1.5 + 4.0
                    back = np.linalg.norm(p[:2] - self.pad) / 1.5 + 60
                    if elapsed + tt + back + 40 > budget:
                        continue
                    sc = g / tt
                    if sc > best_s:
                        best, best_s, best_i = (p, yaw), sc, ci
                if best is None:
                    break
                path = self.drone_path(planner, best[0])
                cands.pop(best_i)
                vis.pop(best_i)
                if path is None:
                    continue
                for wp in path:
                    ok = yield from self.drone_fly(wp)
                    if not ok:
                        alive = False
                        break
                if not alive:
                    break
                ok = yield from self.drone_fly(best[0], yaw=best[1])
                r = self.call("drone", "drone_depth")
                T = self.drone.T_body() @ self.dmount["drone_depth"]
                self.process_depth(r, T, "drone_depth", "drone")
                views_total += 1
                yield
                if not r.get("ok", True):
                    alive = False
            if not alive or not self.drone_ok:
                self.event("drone", "drone lost - aerial task ends")
                break
            # ---- return, fiducial-guided landing, charge
            path = self.drone_path(planner, home)
            for wp in (path or [home]):
                ok = yield from self.drone_fly(wp)
            yield from self.drone_land_on_pad()
            if views_total >= dc["max_views"] or self.remaining("drone") < flight_s * 1.3 + 4200:
                break                                   # no further flight possible: no need to recharge
            r = self.call("drone", "drone_charge")
            self.event("drone", f"charging on pad: {r['charged']} (soc {r['soc']:.2f})")
            yield
            if not r["charged"]:
                self.notes.append("drone failed to dock for charging")
                break
        self.event("drone", f"aerial task done: {flights} flights, {views_total} views")
        self.drone_done = True

    def drone_land_on_pad(self):
        # hover 1.6 m east of the pad, facing west: pad tag and wall tags in view
        approach = np.array([self.pad[0] + 1.6, self.pad[1], 2.2])
        yield from self.drone_fly(approach, yaw=np.pi)
        yield from self.drone_fiducial_fix()
        yield from self.drone_fly([self.pad[0], self.pad[1], 1.0])
        for attempt in range(3):
            r = self.call("drone", "drone_land")
            self.drone.predict(r["odom"])
            self.drone.pose[2] = 0.26
            yield
            if r["on_pad"]:
                self.event("drone", "landed on charging pad")
                return True
            self.event("drone", "pad contacts open - relaunching for re-approach")
            r = self.call("drone", "drone_takeoff", height=2.0)
            self.drone.predict(r["odom"])
            yield from self.drone_fly(approach, yaw=np.pi)
            yield from self.drone_fiducial_fix()
            yield from self.drone_fly([self.pad[0], self.pad[1], 1.0])
        return False

    # ------------------------------------------------------------------ fusion
    def fuse_and_export(self):
        self.set_state("FUSION")
        t0 = time.time()
        reg = {"zivid_graph_nodes": 0, "zivid_graph_edges": 0}
        if self.graph is not None and self.graph.n:
            D = self.graph.solve()
            inv = {i: cid for cid, i in self.zivid_nodes.items()}
            for i, d in enumerate(D):
                self.store.set_correction(inv[i], delta_T(d, self.graph.c))
            reg = {"zivid_graph_nodes": self.graph.n, "zivid_graph_edges": len(self.graph.edges),
                   "median_correction_mm": float(np.median(np.linalg.norm(D[:, 3:], axis=1)) * 1000),
                   "median_rot_correction_deg": float(np.degrees(np.median(np.linalg.norm(D[:, :3], axis=1))))}
            self.log(f"pose graph: {reg}")
        reg.update(self.register_coarse())
        self.set_state("EXPORT")
        self.update_object_model()
        bbox = self.map.object_bbox(margin=0.6) if self.comp is not None else None
        if bbox is None:
            raise RuntimeError("no object detected; nothing to export")
        res = export(self.store, self.hangar, bbox, {**self.C["fusion"], "hangar_margin": self.C["mapping"]["hangar_removal_margin_m"]},
                     self.out / "scan.ply", log=self.log)
        res["registration"] = reg
        res["bbox"] = [np.round(bbox[0], 3).tolist(), np.round(bbox[1], 3).tolist()]
        res["fusion_wall_s"] = time.time() - t0
        return res

    def register_coarse(self):
        """Register drone / rover depth captures to the precise Zivid map (or LiDAR map) with a prior."""
        from scipy.spatial import cKDTree
        from autonomy.registration import estimate_normals
        ref = [v[0] for v in self.zivid_sub.values()]
        lid = [self.store.load(c) for c, m in self.store.meta.items() if m["sensor"] == "rover_lidar"]
        ref_pts = np.concatenate(ref) if ref else np.zeros((0, 3))
        if lid:
            L = voxel_reduce(np.concatenate(lid), 0.05)[0]
            ref_pts = np.concatenate([ref_pts, L]) if len(ref_pts) else L
        if len(ref_pts) < 1000:
            return {"coarse_registered": 0}
        ref_pts = voxel_reduce(ref_pts.astype(np.float64), 0.03)[0].astype(np.float64)
        nrm, curv = estimate_normals(ref_pts, k=12)
        tree = cKDTree(ref_pts)
        acc, tried = 0, 0
        for cid, m in self.store.meta.items():
            if m["sensor"] not in ("drone_depth", "rover_depth"):
                continue
            if (m.get("online_registration") or {}).get("accepted"):
                continue
            p = self.store.load(cid).astype(np.float64)
            if len(p) < 300:
                continue
            tried += 1
            sub = voxel_reduce(p, 0.05)[0].astype(np.float64)
            c = sub.mean(0)
            sig = 0.03 if m["sensor"] == "drone_depth" else 0.02
            prior = np.diag(1 / np.array([np.radians(1.0)] * 3 + [sig] * 3) ** 2)
            d, info, st = icp(sub, ref_pts, nrm, c, prior_info=prior, max_corr=0.15, iters=15, tree=tree, sigma=0.015)
            if st["ok"] and st["n"] > 200 and st["rms"] < 0.03 and np.linalg.norm(d[3:]) < 0.25:
                self.store.set_correction(cid, delta_T(d, c))
                m["registration"] = {"rms_m": st["rms"], "n": st["n"], "shift_m": float(np.linalg.norm(d[3:]))}
                acc += 1
        return {"coarse_registered": acc, "coarse_tried": tried}

    # ------------------------------------------------------------------ reports
    def reports(self, export_res):
        mission_time = max(self.clock.values())
        prov = {"note": "Every exported point carries (sensor, capture) ids; this file maps capture ids to the "
                        "estimated sensor pose, robot, time and registration applied.",
                "sensor_ids": {"crane_zivid": 0, "drone_depth": 1, "rover_depth": 2, "rover_lidar": 3},
                "captures": list(self.store.meta.values())}
        with open(self.out / "measurement_provenance.json", "w") as f:
            json.dump(prov, f)
        traj = {"note": "ESTIMATED trajectories (autonomy belief), [t, pose...]",
                "rover": self.playback["rover"], "drone": self.playback["drone"], "crane": self.playback["crane"]}
        with open(self.out / "trajectory.json", "w") as f:
            json.dump(traj, f)
        with open(self.out / "playback.json", "w") as f:
            json.dump(self.playback, f)
        report = {"mission_state": self.state, "states": self.state_log,
                  "simulated_mission_time_s": round(mission_time, 1),
                  "platform_clocks_s": {k: round(v, 1) for k, v in self.clock.items()},
                  "roi": self.roi, "requests": self.counts, "export": export_res,
                  "captures_by_sensor": {s: sum(1 for m in self.store.meta.values() if m["sensor"] == s)
                                         for s in ("crane_zivid", "drone_depth", "rover_depth", "rover_lidar")},
                  "crane_hoist_bias_estimate_m": self.crane.hoist_bias, "notes": self.notes,
                  "autonomy_wall_time_s": round(time.time() - self.wall0, 1)}
        return report
