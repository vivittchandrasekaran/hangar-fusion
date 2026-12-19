import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
HANGAR = ROOT / "data" / "Hangar_model.stl"
BOX = ROOT / "data" / "test_objects" / "box_6x3x2.stl"
SMALL = ROOT / "data" / "test_objects" / "small_aircraft_rotated.stl"
SMALL_COPY = ROOT / "data" / "test_objects" / "zz_unnamed_object_copy.stl"


@pytest.fixture(scope="session", autouse=True)
def test_objects():
    if not BOX.exists():
        import subprocess
        subprocess.run([sys.executable, str(ROOT / "scripts" / "make_test_objects.py")], check=True)


@pytest.fixture
def box_sim(tmp_path):
    from simulator.server import Simulator
    return Simulator(str(HANGAR), str(BOX), 7, str(tmp_path))
