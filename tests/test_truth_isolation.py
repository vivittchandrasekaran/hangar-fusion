"""Static and runtime checks that the autonomy cannot reach object truth."""
import ast
import inspect

from conftest import ROOT

AUTONOMY_DIRS = ["autonomy", "common"]
FORBIDDEN_MODULES = ("simulator", "evaluation", "trimesh.sample")


def _files():
    for d in AUTONOMY_DIRS:
        yield from (ROOT / d).glob("*.py")


def test_autonomy_never_imports_truth_side():
    for f in _files():
        tree = ast.parse(f.read_text())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            for n in names:
                assert not n.startswith(FORBIDDEN_MODULES), f"{f.name} imports {n}"


def test_autonomy_has_no_object_file_references():
    for f in _files():
        text = f.read_text().lower()
        for bad in ("b787", "object.stl", "object_path", "truth_log", "scan.ply\")"):
            assert bad not in text, f"{f.name} mentions {bad}"


def test_mission_receives_no_object_argument():
    from autonomy.mission import Mission
    params = inspect.signature(Mission.__init__).parameters
    assert set(params) == {"self", "sim", "hangar_path", "out_dir", "log"}


def test_reply_whitelist_blocks_truth_fields():
    import pytest
    from autonomy.interfaces import InterfaceViolation, SimClient

    class FakeConn:
        def send(self, msg):
            self.msg = msg

        def recv(self):
            return "ok", {"points": [], "capture_id": 1, "t": 0.0, "true_pose": [0, 0, 0]}

    with pytest.raises(InterfaceViolation):
        SimClient(FakeConn())("rover_scan")


def test_server_rejects_unknown_or_malformed_requests():
    import pytest
    from simulator.server import RequestError, validate
    with pytest.raises(RequestError):
        validate({"type": "get_object_mesh"})
    with pytest.raises(RequestError):
        validate({"type": "rover_move", "turn": 0.1})
    with pytest.raises(RequestError):
        validate({"type": "rover_move", "turn": "x", "dist": 1.0})
    assert validate({"type": "rover_move", "turn": 0.1, "dist": 1})[0] == "rover_move"


def test_replies_contain_no_world_truth(box_sim):
    """Every reply key is on the whitelist (checked for one of each request kind)."""
    from autonomy.interfaces import RESPONSES, STATUS
    reqs = [{"type": "radar_frames", "radar": "radar_west", "n": 1}, {"type": "rover_scan"},
            {"type": "rover_depth"}, {"type": "rover_move", "turn": 0.0, "dist": 1.0},
            {"type": "drone_takeoff", "height": 2.0}, {"type": "drone_move", "delta": [1.0, 0.0, 0.0, 0.0]},
            {"type": "drone_depth"}, {"type": "drone_fiducials"}, {"type": "drone_uwb"},
            {"type": "drone_land"}, {"type": "crane_move", "bridge_x": -12.0, "trolley_y": 6.0, "head_z": 18.0},
            {"type": "crane_capture"}]
    for r in reqs:
        out = box_sim.handle(r)
        assert set(out) <= RESPONSES[r["type"]] | STATUS, (r["type"], set(out))


def test_no_object_specific_constants_in_configs_or_autonomy():
    """Rule 10 / 12: one configuration for every object; nothing names or sizes the sample object."""
    for f in list((ROOT / "config").glob("*.yaml")) + list(_files()):
        text = f.read_text().lower()
        for bad in ("b787", "787", "boeing", "wingspan", "fuselage_length"):
            assert bad not in text, f"{f.name} mentions {bad}"


def test_planner_has_no_access_to_coverage_metrics():
    """The autonomy never reads evaluator output (ground-truth coverage)."""
    for f in _files():
        text = f.read_text()
        for bad in ("metrics.json", "coverage_3mm", "evaluate("):
            assert bad not in text, f"{f.name} references {bad}"
