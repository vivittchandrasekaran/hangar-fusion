import numpy as np

from common.geometry import make_T, mount_T, rot_z


def test_lidar_points_within_spec(box_sim):
    r = box_sim.rover_scan()
    d = np.linalg.norm(r["points"], axis=1)
    assert len(d) > 5000
    assert d.min() >= 0.1 - 0.1 and d.max() <= 40.0 + 0.2


def test_depth_noise_grows_with_range(box_sim):
    from common import config
    from simulator.sensors import DepthCamera
    cam = DepthCamera(config.sensors()["rover_depth"], np.random.default_rng(0))
    # camera facing the west wall from 2 m and 5 m (wall at x = -40)
    stds = []
    for dist in (2.0, 5.0):
        T = make_T(rot_z(np.pi), [-40 + dist, 0.0, 3.0])
        z = cam.capture(box_sim.world, T).reshape(cam.h, cam.w)
        c = z[cam.h // 2 - 5:cam.h // 2 + 5, cam.w // 2 - 5:cam.w // 2 + 5]
        stds.append(c[c > 0].std())
    assert stds[1] > 2 * stds[0]


def test_zivid_only_returns_inside_working_range(box_sim):
    box_sim.crane_move(2.0, -4.0, 6.0)          # lens ~3.75 m above the box top: out of range
    r = box_sim.crane_capture()
    assert np.isfinite(r["points"][..., 0]).sum() == 0
    box_sim.crane_move(2.0, -4.0, 3.4)          # ~1.15 m standoff
    r = box_sim.crane_capture()
    p = r["points"][np.isfinite(r["points"][..., 0])]
    assert len(p) > 100000 and 0.7 <= p[:, 2].min() and p[:, 2].max() <= 1.7


def test_first_surface_occlusion(box_sim):
    """Rays towards the box stop at the box, never at the wall behind it."""
    o = np.array([[-10.0, -4.0, 1.0]])
    t, _, lab = box_sim.world.cast(o, np.array([[1.0, 0.0, 0.0]]))
    assert abs(t[0] - 9.0) < 1e-3 and lab[0] == 1
    t2, _, _ = box_sim.world.cast(o, np.array([[1.0, 0.0, 0.0]]), include_object=False)
    assert t2[0] > 40


def test_radar_detects_box_against_background(box_sim):
    from autonomy.discovery import RadarDiscovery
    from autonomy.hangar_map import KnownHangar
    from common import config
    from conftest import HANGAR
    disc = RadarDiscovery(KnownHangar(str(HANGAR)), config.simulation()["installation"]["radars"],
                          config.sensors()["radar_west"])
    pts = []
    for rid in ("radar_west", "radar_east"):
        p, _ = disc.foreground(rid, box_sim.radar_frames(rid, 20)["frames"])
        pts.append(p)
    roi = disc.cluster(np.concatenate(pts))
    assert roi is not None
    c = np.array(roi["centroid"])
    assert np.linalg.norm(c - [2.0, -4.0]) < 4.0
