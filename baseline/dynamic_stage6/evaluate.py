"""Run the locked internal evaluation in new output directories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROTOCOL = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))

SOURCES = (
    "dynamic_stage6/protocol.json", "dynamic_stage6/evaluate.py",
    "dynamic_stage5/planner.py", "dynamic_stage5/run.py", "dynamic_stage5/traffic_geometry.py",
    "dynamic_stage5/traffic_scene.py", "dynamic_stage5/verify.py",
    "dynamic_stage4/controller.py", "dynamic_stage4/run.py", "dynamic_stage4/obstacle.py",
    "dynamic_stage3/cart_scene.py", "dynamic_stage3/cart_track.py",
    "dynamic_stage2/run.py", "dynamic_stage2/tray_control.py", "dynamic_stage2/tray_scene.py",
    "dynamic_stage1/control.py", "stage5_experiments/protocol.json", "stage5_experiments/trial.py",
    "stage4_control/controller.json", "stage4_control/experiment.py", "stage4_control/feedback.py",
    "stage3_vision/demo.py", "stage3_vision/vision.py",
    "stage2_design/scenario.json", "stage2_design/scene.xml", "stage2_design/validate_scene.py",
    "transfer_project/Carry-Lab/check_lift.py", "transfer_project/Carry-Lab/check_workspace.py",
    "transfer_project/Carry-Lab/run_transfer.py", "transfer_project/Carry-Lab/scene.xml",
)


def source_fingerprints():
    robot = ROOT / "transfer_project" / "ALOHA"
    members = [ROOT / path for path in SOURCES]
    members += sorted(robot.glob("*.xml"))
    members += sorted(path for path in (robot / "assets").rglob("*") if path.is_file())
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in members}


def lock_path():
    return HERE / "source_lock.json"


def verify_lock():
    expected = json.loads(lock_path().read_text(encoding="utf-8"))
    observed = source_fingerprints()
    if observed != expected:
        changed = sorted(path for path in expected.keys() | observed.keys() if expected.get(path) != observed.get(path))
        raise RuntimeError(f"Locked project sources changed: {', '.join(changed)}")


def plan_cases(batch):
    config = PROTOCOL["batches"][batch]
    for case in config["cases"]:
        for index in config.get("overrides", {}).get(case, PROTOCOL["indices"]):
            for strategy in config["strategies"]:
                yield case, index, strategy


def run_job(item):
    import numpy as np

    sys.path.insert(0, str(ROOT / "dynamic_stage5"))
    sys.path.insert(0, str(ROOT))
    from dynamic_stage5.run import run_case

    root, case, index, strategy = item
    seed = PROTOCOL["seed"]
    config = PROTOCOL["cases"][case]
    scene = config["scene"]
    sensor = config["sensor"]
    windows = ()
    if sensor == "transient":
        fault = PROTOCOL["transient_dropout"]
        rng = np.random.default_rng(np.random.SeedSequence([seed, index, fault["seed_stream"]]))
        start = float(rng.uniform(*fault["onset_s"]))
        duration = float(rng.uniform(*fault["duration_s"]))
        windows = ((fault["obstacle"], start, start + duration),)
    elif sensor == "persistent":
        windows = None

    # Use a condition-specific root so matched scenes with extra faults stay distinct.
    out = root / case
    snapshots = index == PROTOCOL["snapshots"][case]
    raw_path = out / scene / strategy / f"trial_{index:02d}"
    trial = run_case((out, seed, index, scene, strategy, snapshots),
                     sensor_windows=windows, impulse=config["impulse"], phase_snapshots=snapshots)
    output = {
        "case": case, "strategy": strategy, "trial": index, "seed": seed,
        "source_trial": f"{scene}/{strategy}/trial_{index:02d}/summary.json",
        "sensor_mode": sensor, "sensor_windows_s": windows, "impulse": config["impulse"],
        "success": trial["success"], "phase": trial["phase"], "time_s": trial["time_s"],
        "failure": trial["failure"], "cart_contact_steps": trial["cart_contact_steps"],
    }
    (raw_path / "evaluation.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create-lock", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch", choices=PROTOCOL["batches"])
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--case", choices=PROTOCOL["cases"])
    parser.add_argument("--index", type=int, default=1)
    parser.add_argument("--strategy", choices=("adaptive", "wait", "fixed"), default="adaptive")
    args = parser.parse_args()
    if args.create_lock:
        with lock_path().open("x", encoding="utf-8") as stream:
            json.dump(source_fingerprints(), stream, indent=2)
            stream.write("\n")
        return
    verify_lock()
    if args.output is None or (args.batch is None) == (args.case is None):
        parser.error("provide --output and exactly one of --batch or --case")
    if args.batch == "nominal" and args.jobs != 1:
        parser.error("the nominal 10-trial sequence must execute serially")
    items = list(plan_cases(args.batch)) if args.batch else [(args.case, args.index, args.strategy)]
    jobs = [(args.output, *item) for item in items]
    if args.jobs == 1:
        results = list(map(run_job, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(run_job, jobs))
    fname = f"{args.batch or args.case}_completed.json"
    (args.output / fname).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
