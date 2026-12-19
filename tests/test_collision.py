import numpy as np


def test_deliberate_rover_collision_is_logged_and_stops(box_sim):
    # put the rover 3 m west of the box, facing it, and drive 5 m into it
    box_sim.rover.pose = np.array([-4.0, -4.0, 0.0, 0.0])
    r = box_sim.rover_move(0.0, 5.0)
    assert r["stalled"]
    assert box_sim.rover.pose[0] < -1.0 + 0.2      # stopped at the box face (x = -1)
    assert any(c["with"] == "object" for c in box_sim.collisions)


def test_free_motion_has_no_collision(box_sim):
    box_sim.rover.pose = np.array([-20.0, 10.0, 0.0, 0.0])
    r = box_sim.rover_move(0.0, 5.0)
    assert not r["stalled"] and not box_sim.collisions


def test_crane_head_contact_logged(box_sim):
    box_sim.crane_move(2.0, -4.0, 1.5)              # lowering into the box (top at 2 m)
    assert any(c["robot"] == "crane" for c in box_sim.collisions)


def test_robot_robot_distance_function_detects_overlap():
    from simulator.collision import CollisionChecker
    cc = CollisionChecker(world=None)
    d = cc.robot_robot("rover", np.array([0, 0, 0, 0.0]), "drone", np.array([0, 0, 0.6, 0.0]))
    assert d < 0


def _place_drone(sim, xyz):
    sim.drone.pose = np.array([*xyz, 0.0])
    sim.traj["drone"].append([sim.clock["drone"], *sim.drone.pose.tolist()])


def test_rover_cannot_drive_through_parked_drone_inline(box_sim):
    """Regression: robot-robot contact must stop the motion while it happens, not only be audited later."""
    _place_drone(box_sim, [-16.0, 10.0, 0.26])
    box_sim.wait("drone", 600.0)                      # drone parked there for 10 min
    box_sim.rover.pose = np.array([-20.0, 10.0, 0.0, 0.0])
    box_sim.traj["rover"].append([box_sim.clock["rover"], *box_sim.rover.pose.tolist()])
    r = box_sim.rover_move(0.0, 8.0)
    assert r["stalled"]
    assert box_sim.rover.pose[0] < -16.0             # stopped short of the drone, not through it
    ev = [c for c in box_sim.collisions if c["with"] == "robot:drone"]
    assert ev and ev[0]["robot"] == "rover"


def test_drone_flying_into_crane_head_is_lost(box_sim):
    box_sim.crane_move(-12.0, 6.0, 8.0)              # head hanging at z = 8 m
    hz = box_sim.crane.head_z
    box_sim.drone.airborne = True
    _place_drone(box_sim, [-16.0, 6.0, hz])
    box_sim.clock["drone"] = box_sim.clock["crane"]
    box_sim.wait("crane", box_sim.clock["crane"] + 600)   # head stays there
    box_sim.drone_move([8.0, 0.0, 0.0, 0.0])
    assert not box_sim._status("drone")["ok"]
    assert any(c["robot"] == "drone" and c["with"] == "robot:crane" for c in box_sim.collisions)
    assert box_sim.drone.pose[0] < -12.0


def test_timing_respected_no_false_robot_contact(box_sim):
    """A robot crossing a place another robot has already LEFT is not a collision."""
    box_sim.rover.pose = np.array([-20.0, 10.0, 0.0, 0.0])
    box_sim.traj["rover"].append([box_sim.clock["rover"], *box_sim.rover.pose.tolist()])
    box_sim.rover_move(0.0, 6.0)                     # rover passes x = -17 early, ends at x = -14
    _place_drone(box_sim, [-17.0, 14.0, 0.8])
    box_sim.drone.airborne = True
    box_sim.clock["drone"] = 0.0
    box_sim.wait("drone", box_sim.clock["rover"] + 5)  # drone arrives after the rover has gone
    box_sim.drone_move([0.0, -8.0, 0.0, 0.0])        # crosses the rover's old path at y = 10
    assert not [c for c in box_sim.collisions if str(c["with"]).startswith("robot:")]


def test_robot_hit_while_waiting_is_logged(box_sim):
    """The drone moves first (its clock runs ahead); the rover later waits under its path."""
    box_sim.rover.pose = np.array([-20.0, 10.0, 0.0, 0.0])
    box_sim.traj["rover"].append([0.0, *box_sim.rover.pose.tolist()])
    box_sim.drone.airborne = True
    _place_drone(box_sim, [-24.0, 10.0, 0.6])
    box_sim.drone_move([8.0, 0.0, 0.0, 0.0])          # flies through the rover's position at t ~ 2 s
    box_sim.wait("rover", box_sim.clock["drone"] + 5)
    assert any(str(c["with"]).startswith("robot:") for c in box_sim.collisions)


def test_collision_time_is_contact_time_and_lost_drone_falls(box_sim):
    box_sim.crane_move(-12.0, 6.0, 8.0)
    box_sim.wait("crane", box_sim.clock["crane"] + 600)
    box_sim.drone.airborne = True
    _place_drone(box_sim, [-20.0, 6.0, box_sim.crane.head_z])
    t0 = box_sim.clock["drone"] = box_sim.clock["crane"] - 500
    box_sim.drone_move([12.0, 0.0, 0.0, 0.0])
    ev = [c for c in box_sim.collisions if c["robot"] == "drone"][0]
    assert t0 < ev["t"] < box_sim.clock["drone"]         # stamped at contact, not at command start
    assert abs(box_sim.drone.pose[2] - 0.26) < 1e-6       # fell to the floor
    tr = np.array(box_sim.traj["drone"])
    assert np.all(np.diff(tr[:, 0]) >= 0)                 # recorded physical state is time-ordered
