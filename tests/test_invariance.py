"""Hidden-truth and filename invariance of the measurement stream."""
import numpy as np

from conftest import HANGAR, SMALL, SMALL_COPY


def _stream(obj, tmp):
    from simulator.server import Simulator
    s = Simulator(str(HANGAR), str(obj), 11, str(tmp))
    out = [s.handle({"type": "radar_frames", "radar": "radar_west", "n": 3})["frames"]]
    out.append(s.handle({"type": "rover_scan"})["points"])
    return out


def test_filename_does_not_change_measurements(tmp_path):
    a = _stream(SMALL, tmp_path / "a")
    b = _stream(SMALL_COPY, tmp_path / "b")
    for fa, fb in zip(a[0], b[0]):
        assert np.array_equal(fa, fb)
    assert np.array_equal(a[1], b[1])


def test_different_object_changes_measurements(tmp_path):
    from conftest import BOX
    a = _stream(SMALL, tmp_path / "a")
    b = _stream(BOX, tmp_path / "b")
    assert not np.array_equal(a[1], b[1])


def test_sensor_count_within_rule():
    from common import config
    assert config.sensor_count() <= 20
