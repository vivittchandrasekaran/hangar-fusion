"""TRUTH SIDE. Kinematic motion execution with realistic execution error.

The autonomy commands motion relative to its own ESTIMATED pose. The robot's
low-level controller tracks its odometry, so the TRUE motion differs from the
command by the odometry error (wheel slip, VIO drift). The odometry reported
back is what the robot's own sensors measured, not the truth.
"""
from __future__ import annotations

import numpy as np


def trapezoid_time(dist: float, vmax: float, acc: float) -> float:
    dist = abs(dist)
    if dist < 1e-9:
        return 0.0
    d_acc = vmax ** 2 / acc
    if dist < d_acc:
        return 2 * np.sqrt(dist / acc)
    return 2 * vmax / acc + (dist - d_acc) / vmax


class Rover:
    """Clearpath Jackal: skid-steer, executed as rotate-in-place then straight segments."""

    def __init__(self, cfg, sens, pose, rng):
        self.c = cfg
        self.wheel = sens["rover_wheel_odometry"]["sim"]
        self.imu = sens["rover_imu"]["sim"]
        self.pose = np.array(pose, float)          # true x, y, z, yaw
        self.rng = rng
        self.energy_wh = cfg["battery_wh"]["value"]
        self.power_w = cfg["base_power_w"]["value"] + cfg["payload_power_w"]["value"]

    def plan_segment(self, turn: float, dist: float):
        """Returns true pose samples, measured odometry and duration for one segment."""
        turn_true = turn * (1 + self.rng.normal(0, self.wheel["yaw_error_fraction"]))
        dist_true = dist * (1 + self.rng.normal(0, self.wheel["slip_fraction"]))
        drift = self.rng.normal(0, self.wheel["yaw_error_fraction"]) * abs(dist) * 0.05
        t_turn = trapezoid_time(turn, np.radians(self.c["yaw_rate_dps"]["value"]), np.radians(180))
        t_drive = trapezoid_time(dist, self.c["sim_speed_mps"], self.c["accel_mps2"]["value"])
        x, y, z, yaw = self.pose
        mid = np.array([x, y, z, yaw + turn_true])
        yaw_end = yaw + turn_true + drift
        end = np.array([x + dist_true * np.cos(yaw + turn_true + drift / 2),
                        y + dist_true * np.sin(yaw + turn_true + drift / 2), z, yaw_end])
        dt = t_turn + t_drive
        gyro = self.rng.normal(0, np.radians(self.imu["gyro_yaw_drift_deg_per_min"]) * np.sqrt(max(dt, 1e-3) / 60))
        meas = [float(turn_true + drift + gyro), float(dist + self.rng.normal(0, 0.002))]
        return mid, end, meas, t_turn, t_drive

    def drain(self, dt: float) -> None:
        self.energy_wh -= self.power_w * dt / 3600.0

    @property
    def soc(self) -> float:
        return max(0.0, self.energy_wh / self.c["battery_wh"]["value"])


class Drone:
    """Holybro X500 V2 with PX4 position control on VIO + UWB."""

    def __init__(self, cfg, sens, pose, rng):
        self.c = cfg
        self.imu = sens["drone_fc_imu"]["sim"]
        self.pose = np.array(pose, float)
        self.rng = rng
        self.flight_s_full = cfg["hover_time_loaded_min"]["value"] * 60.0
        self.charge = 1.0
        self.airborne = False

    def plan_move(self, delta: np.ndarray):
        d = np.linalg.norm(delta[:3])
        yaw_err = np.radians(self.imu["yaw_drift_deg_per_m"]) * d * self.rng.normal()
        scale = 1 + self.rng.normal(0, self.imu["vio_drift_fraction"])
        c, s = np.cos(yaw_err), np.sin(yaw_err)
        dx = scale * (c * delta[0] - s * delta[1])
        dy = scale * (s * delta[0] + c * delta[1])
        dz = delta[2] * (1 + self.rng.normal(0, 0.005))
        noise = self.rng.normal(0, self.imu["vio_drift_fraction"] * 0.5 * d + 1e-3, 3)
        end = self.pose + np.array([dx + noise[0], dy + noise[1], dz + noise[2] * 0.3, delta[3] + yaw_err])
        horiz = np.linalg.norm(delta[:2])
        dt = max(trapezoid_time(horiz, self.c["max_speed_mps"], self.c["accel_mps2"]),
                 trapezoid_time(delta[2], self.c["max_climb_mps"], self.c["accel_mps2"]),
                 abs(delta[3]) / np.radians(60)) + 0.5
        meas = (delta + np.concatenate([self.rng.normal(0, 0.002, 3), [self.rng.normal(0, 0.002)]])).tolist()
        return end, meas, dt

    def drain(self, dt: float) -> None:
        if self.airborne:
            self.charge -= dt / self.flight_s_full

    def charge_time_s(self) -> float:
        return max(0.0, 1.0 - self.charge) / 0.8 * self.c["pack_charge_time_min"]["value"] * 60.0


class Crane:
    """Existing hangar overhead crane with an added sensor head on four-fall reeving."""

    def __init__(self, cfg, sens, rng):
        self.c = cfg
        self.rng = rng
        self.bridge = cfg["parked_bridge_x_m"]
        self.trolley = cfg["parked_trolley_y_m"]
        self.head_z = cfg["head"]["max_head_z_m"]
        self.s_dl = sens["crane_bridge_laser"]["sim"]
        self.s_enc = sens["crane_hoist_encoder"]["sim"]
        self.s_imu = sens["crane_head_imu"]["sim"]
        # constant installation biases (unknown to autonomy)
        self.bias = np.array([rng.normal(0, self.s_dl["bias_m"]), rng.normal(0, self.s_dl["bias_m"]),
                              rng.normal(0, self.s_enc["bias_m"])])
        self.energy_wh = cfg["head"]["battery_wh"]
        self.sway = np.zeros(2)
        self.tilt = np.zeros(3)

    def execute(self, bx, ty, hz):
        """Controller drives each axis until its OWN sensor reads the setpoint."""
        true_target = np.array([bx, ty, hz]) - self.bias - np.array(
            [self.rng.normal(0, self.s_dl["noise_m"]), self.rng.normal(0, self.s_dl["noise_m"]),
             self.rng.normal(0, self.s_enc["noise_m"])])
        a = self.c["accel_mps2"]
        t_b = trapezoid_time(true_target[0] - self.bridge, self.c["bridge_speed_mps"], a)
        t_t = trapezoid_time(true_target[1] - self.trolley, self.c["trolley_speed_mps"], a)
        t_h = trapezoid_time(true_target[2] - self.head_z, self.c["hoist_speed_mps"], a)
        moved = max(t_b, t_t, t_h) > 0
        return true_target, t_b, t_t, t_h, (self.c["settle_time_s"] if moved else 0.0)

    def readings(self):
        n = self.rng.normal
        return {"bridge_x": float(self.bridge + self.bias[0] + n(0, self.s_dl["noise_m"])),
                "trolley_y": float(self.trolley + self.bias[1] + n(0, self.s_dl["noise_m"])),
                "head_z": float(self.head_z + self.bias[2] + n(0, self.s_enc["noise_m"]))}

    def settle(self):
        """New residual sway / tilt after a move (true values)."""
        self.sway = self.rng.normal(0, self.s_imu["sway_mm"] / 1000.0, 2)
        self.tilt = np.radians(self.rng.normal(0, self.c["head"]["residual_tilt_sigma_deg"]))

    def imu(self):
        n = self.rng.normal
        return {"roll": float(self.tilt[0] + np.radians(n(0, self.s_imu["roll_pitch_noise_deg"]))),
                "pitch": float(self.tilt[1] + np.radians(n(0, self.s_imu["roll_pitch_noise_deg"]))),
                "yaw": float(self.tilt[2] + np.radians(n(0, self.s_imu["yaw_noise_deg"])))}
