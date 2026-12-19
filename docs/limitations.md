# Known limitations (honest list)

1. **What limits the 3 mm score.** The Zivid on the crane is the only sensor that reaches 3 mm reliably, and it sees only upward-facing surfaces (incidence < 70°) that the crane can reach. Vertical and downward-facing surfaces come from the D455 and the LiDAR. Their centimetre-level noise and pose error mostly count for the 100 mm diagnostic, not the 3 mm score.
2. **Crane time.** The hoist is slow (5 m/min) and each capture costs move + 4 s settle + 1 s exposure. Tops that no sensor has seen need a conservative first height and a closed-loop descent. A B787 has more upward area than one 5.5 h crane budget can cover.
3. **Zivid pose accuracy.** It is limited by the head attitude (MTi 0.2°, fused with the expected residual tilt) and by the hoist encoder, whose bias is calibrated against the floor. The pose graph corrects only the degrees of freedom the overlap geometry constrains. Flat areas leave yaw and in-plane translation to the sensor prior.
4. **Drone localisation.** UWB with NLOS bias and four anchors gives decimetre-level error near large objects. Online ICP against the map improves it when enough non-planar structure is in view. The drone's 3D path planning is conservative, and unseen space inside the object box blocks it.
5. **Phenomenological models.** Radar and UWB models do not trace multipath. Radar clutter is modelled statistically.
6. **As-built hangar.** The real hangar is assumed to equal the STL. Rover scan-to-map localisation is therefore very accurate in simulation (mm-level). A real hangar would show cm-level model mismatch.
7. **Robots and sensors.** Robots are not rendered into each other's sensor data. Robot-robot collisions are checked after the run on time-synchronised trajectories, not inline.
8. **Crane rendering.** The crane bridge and trolley geometry move in the simulator (ray casting and collision), but the viewer draws them only in the parked pose from the hangar STL.
9. **Procedural models.** TI and Qorvo boards are procedural models at datasheet dimensions, because no official CAD is published (Rule 16 PARTIAL).
10. **Rover D455 not exported on the B787.** The rover D455 feeds the occupancy map, but on the B787 none of its points passed the 25 mm predicted-sigma export filter. The wing and belly undersides are 3–5 m from the camera, where D455 depth noise is 2–7 cm.
