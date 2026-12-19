"""Autonomy-side measurement interface.

The autonomy only sees the simulator through this client. Replies are checked
against a key whitelist so that no truth field can reach the pipeline, even by
accident. Nothing here knows how the simulator works internally.
"""
from __future__ import annotations


STATUS = {"t", "soc", "ok"}
RESPONSES = {
    "radar_frames": {"frames"},
    "rover_scan": {"points", "capture_id"},
    "rover_depth": {"depth", "capture_id"},
    "rover_move": {"odom", "stalled"},
    "drone_takeoff": {"odom", "baro_z", "accepted"},
    "drone_move": {"odom", "baro_z"},
    "drone_land": {"odom", "baro_z", "on_pad"},
    "drone_charge": {"charged"},
    "drone_depth": {"depth", "capture_id"},
    "drone_fiducials": {"detections"},
    "drone_uwb": {"ranges"},
    "crane_move": {"readings", "imu", "stopped_on_contact"},
    "crane_capture": {"points", "readings", "imu", "capture_id"},
    "wait": set(),
    "clocks": {"clocks"},
    "finish": {"mission_time_s"},
}


class InterfaceViolation(RuntimeError):
    pass


class SimClient:
    def __init__(self, conn):
        self.conn = conn
        self.log = []          # (type, robot clock) for the playback timeline

    def __call__(self, kind: str, **params):
        if kind not in RESPONSES:
            raise InterfaceViolation(f"unknown request {kind}")
        self.conn.send({"type": kind, **params})
        status, payload = self.conn.recv()
        if status != "ok":
            raise RuntimeError(f"simulator error on {kind}: {payload}")
        extra = set(payload) - RESPONSES[kind] - STATUS
        if extra:
            raise InterfaceViolation(f"{kind} reply carried non-whitelisted keys {sorted(extra)}")
        return payload
