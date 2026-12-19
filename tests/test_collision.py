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


def test_robot_robot_posthoc():
    from simulator.collision import CollisionChecker
    cc = CollisionChecker(world=None)
    d = cc.robot_robot("rover", np.array([0, 0, 0, 0.0]), "drone", np.array([0, 0, 0.6, 0.0]))
    assert d < 0
