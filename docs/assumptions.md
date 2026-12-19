# Assumptions

## Installation (`config/simulation.yaml`)
* **Radars.** Two IWR6843ISK on the short-wall catwalk posts at 7.4 m, pitched 10° down, facing each other. The true mount has 1 cm / 0.3° survey error.
* **UWB anchors.** Four DWM3001CDK on the long-wall catwalk guardrails at 7.35 m and 13.35 m, total-station surveyed (2 cm error in the truth).
* **AprilTags.** One 0.4 m tag on the drone pad, three 0.8 m tags on the west wall and one on the south wall, all at 2 m height (3 mm survey error).
* **Rover dock and drone pad.** Both in the south-west corner.
* **Crane.** The crane of the hangar STL (bridge parked at x = −12 m, trolley at y = 6 m) carries a 28 kg sensor head on four-fall reeving under the hook. Crane speeds are typical VFD values, because the organisers publish none: bridge 0.5 m/s, trolley 0.33 m/s, hoist 5 m/min, 0.2 m/s² acceleration and 4 s settle.

## Sensor-model simplifications (see also `config/sensors.yaml`)
* **Image resolution.** Images are rendered at reduced resolution for CPU time:
  * D455 at 320×180, against 1280×720 native.
  * Zivid at 408×342, about 2.7 mm spacing at 1.15 m.

  Acquisition times are the real ones. Noise models use the native focal length, so per-point precision is not optimistic. Only the density is lower.
* **Radar.** Phenomenological model: ray-sampled scene, range/azimuth cells, an SNR model with 2 dB fading, detection probability, angle noise, false alarms and the cfarFovCfg range gate. Static clutter removal is disabled.
* **UWB.** Gaussian line-of-sight noise, plus a positive NLOS bias when the direct path is blocked by any geometry. Packet loss is higher beyond 40 m.
* **Wheels and VIO.** Wheel slip is 2 % of distance. VIO drifts 1 % of distance and 0.05°/m in yaw. The crane DL100 and AFM60 readings carry a constant bias plus per-reading noise.
* **Crane head.** The head settles with 2 mm sway and residual tilt of σ 0.15/0.15/0.25° (roll/pitch/yaw). The MTi-630R reads tilt with 0.2° (roll/pitch) and 0.3° (yaw) noise.
* **Surfaces.** All surfaces are matte, as the challenge states. No specular effects are modelled.
* **Robots in sensor data.** Robots do not appear in each other's sensor data (not rendered).

## Planning
* **Hangar model.** The as-built hangar matches `Hangar_model.stl`. It is used for scan-to-map localisation and hangar-point removal.
* **Unknown space.** Unknown space inside the sensed object box is blocked for the drone. For the rover it counts as free, but the rover rescans every 3 m and replans.
* **Flight limits.** The drone stays between 1.5 m and 17 m (the PX4 geofence ceiling), more than 1.0 m from occupied space and more than 4 m horizontally from the crane head.
