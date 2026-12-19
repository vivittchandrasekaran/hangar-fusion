"""HANGAR-FUSION end-to-end run.

    python main.py --hangar data/Hangar_model.stl --object data/b787_10.stl --output outputs/b787

Process layout (truth separation):
  * simulator process  - receives the object STL path; owns the true world.
  * autonomy (this)    - receives ONLY the hangar STL path and a measurement client.
  * evaluator          - runs after the mission is finished and the simulator has exited.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from autonomy.interfaces import SimClient  # noqa: E402
from autonomy.mission import Mission  # noqa: E402
from common import config  # noqa: E402


def run(hangar, obj, output, seed=None, evaluate=True, log=print, keep_work=False):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    seed = config.simulation()["seed"] if seed is None else seed
    t0 = time.time()
    from simulator.server import serve            # imported here: only the child process uses it
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=serve, args=(child, str(hangar), str(obj), seed, str(out)), daemon=True)
    proc.start()
    status, msg = parent.recv()
    if status != "ok":
        raise RuntimeError(msg)
    client = SimClient(parent)
    mission = Mission(client, str(hangar), out, log=log)
    export_res, err = None, None
    try:
        export_res = mission.run()
    except Exception as e:  # mission failure is reported, never hidden
        import traceback
        err = traceback.format_exc()
        log(err)
    report = mission.reports(export_res)
    report["sensor_count"] = config.sensor_count()
    try:   # for the viewer's ground-truth layer only (written after the mission has ended)
        report["object_reference"] = str(Path(obj).resolve().relative_to(ROOT))
    except ValueError:
        report["object_reference"] = None
    report["seed"] = seed
    client("finish", report={})
    proc.join(timeout=60)
    if err:
        report["error"] = err
    metrics = None
    if evaluate and export_res is not None:
        from evaluation.evaluate import evaluate as run_eval
        metrics = run_eval(obj, out, log=log)
        report["metrics_summary"] = {k: metrics[k] for k in (
            "coverage_3mm", "coverage_100mm_diagnostic", "rms_error_mm_points_within_100mm", "points_total",
            "simulated_mission_time_h", "collisions")}
    report["total_wall_time_s"] = round(time.time() - t0, 1)
    import resource
    div = 2**20 if sys.platform == "darwin" else 1024     # ru_maxrss: bytes on macOS, KiB on Linux
    report["peak_rss_mb"] = {
        "autonomy_and_evaluator_process": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / div),
        "simulator_process": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / div)}
    if not keep_work:
        # per-capture intermediate arrays (several GB on a large object); the export is complete
        import shutil
        shutil.rmtree(out / "work", ignore_errors=True)
    with open(out / "run_report.json", "w") as f:
        json.dump(report, f, indent=1, default=float)
    log(json.dumps(report.get("metrics_summary", {}), indent=1))
    return report, metrics


def main():
    import faulthandler
    import signal
    faulthandler.register(signal.SIGUSR1, all_threads=True)    # `kill -USR1 <pid>` dumps stacks
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hangar", default=str(ROOT / "data" / "Hangar_model.stl"))
    ap.add_argument("--object", required=True)
    ap.add_argument("--output", default=str(ROOT / "outputs" / "run"))
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--keep-work", action="store_true", help="keep per-capture intermediate arrays in <output>/work")
    a = ap.parse_args()
    report, _ = run(a.hangar, a.object, a.output, a.seed, not a.no_eval, keep_work=a.keep_work)
    sys.exit(0 if report.get("mission_state") == "COMPLETED" else 1)


if __name__ == "__main__":
    main()
