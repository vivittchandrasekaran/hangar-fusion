import numpy as np

from common.geometry import apply_T, make_T, rot_z, so3_exp


def test_rover_scan_to_map_recovers_pose(box_sim):
    from autonomy.hangar_map import KnownHangar
    from autonomy.localization import RoverLocalizer
    from common.geometry import mount_T
    from common import config
    from conftest import HANGAR
    m = config.robots()["rover"]["mounts"]["rover_lidar"]
    box_sim.rover.pose = np.array([-20.0, 12.0, 0.0, 0.4])
    pts = box_sim.rover_scan()["points"]
    loc = RoverLocalizer(KnownHangar(str(HANGAR)), [-20.08, 12.06, 0.4 + np.radians(0.5)], mount_T(m["xyz"], m["rpy"]))
    assert loc.correct(pts)
    bad = RoverLocalizer(KnownHangar(str(HANGAR)), [-20.25, 12.2, 0.4 + np.radians(2)], mount_T(m["xyz"], m["rpy"]))
    bad.correct(pts)                                     # a large kick must not produce a confident wrong fix
    assert bad.last_icp == {} or np.linalg.norm(bad.pose[:2] - [-20.0, 12.0]) < 0.05
    assert np.linalg.norm(loc.pose[:2] - [-20.0, 12.0]) < 0.03
    assert abs(loc.pose[2] - 0.4) < np.radians(0.3)


def test_icp_recovers_small_transform():
    from autonomy.registration import delta_T, estimate_normals, icp
    rng = np.random.default_rng(1)
    # a curved patch (part of a cylinder) gives a fully constrained alignment
    th, z = rng.uniform(0, 2.0, 4000), rng.uniform(0, 1.5, 4000)
    tgt = np.stack([np.cos(th), np.sin(th) * 1.3, z + 0.2 * th ** 2], 1)
    n, _ = estimate_normals(tgt, 12)
    c = tgt.mean(0)
    true = np.array([0.01, -0.008, 0.012, 0.004, -0.006, 0.003])
    src = apply_T(np.linalg.inv(delta_T(true, c)), tgt)
    d, info, st = icp(src, tgt, n, c, max_corr=0.05, iters=30, sigma=0.002)
    assert st["ok"] and np.allclose(d, true, atol=2e-3)


def test_pose_graph_prior_only_returns_zero():
    from autonomy.registration import PoseGraph
    g = PoseGraph([0, 0, 0], [0.01] * 6)
    g.add_node([1, 2, 3]), g.add_node([2, 2, 3])
    assert np.allclose(g.solve(), 0)


def test_pose_graph_distributes_relative_constraint():
    from autonomy.registration import PoseGraph
    g = PoseGraph([0, 0, 0], [0.01] * 3 + [0.003] * 3)
    i, j = g.add_node([0, 0, 0]), g.add_node([0, 0, 0])
    xi = np.array([0, 0, 0, 0, 0, 0.004])
    g.add_edge(i, j, xi, np.eye(6) * 1e8)
    D = g.solve()
    assert np.allclose(D[0] - D[1], xi, atol=1e-5) and np.allclose(D[0], -D[1], atol=1e-6)


def test_fiducial_pnp_recovers_drone_pose(box_sim):
    from autonomy.localization import DroneLocalizer
    from common import config
    from common.geometry import mount_T
    inst = config.simulation()["installation"]
    dm = {k: mount_T(v["xyz"], v["rpy"]) for k, v in config.robots()["drone"]["mounts"].items()}
    box_sim.drone.pose = np.array([-36.5, -31.0, 3.0, np.pi])
    det = box_sim.drone_fiducials()["detections"]
    assert det, "wall tags should be visible"
    loc = DroneLocalizer([-36.3, -31.2, 3.1, np.pi + 0.03], inst["uwb_anchors"], 0.1, config.sensors()["drone_depth"], dm)
    assert loc.update_fiducials(det, inst["fiducials"])
    assert np.linalg.norm(loc.pose[:3] - box_sim.drone.pose[:3]) < 0.10


def test_occupancy_carves_and_marks():
    from autonomy.hangar_map import KnownHangar
    from autonomy.mapping import OccupancyMap
    from conftest import HANGAR
    m = OccupancyMap(KnownHangar(str(HANGAR)))
    pts = np.array([[0.1, 0.1, 1.1]] * 3)
    for _ in range(3):
        m.integrate(np.array([-10.0, 0.1, 1.1]), pts, np.ones(3, bool))
    assert m.occupied[tuple(m.index(pts[:1])[0])]
    assert m.free[tuple(m.index(np.array([[-5.0, 0.1, 1.1]]))[0])]
