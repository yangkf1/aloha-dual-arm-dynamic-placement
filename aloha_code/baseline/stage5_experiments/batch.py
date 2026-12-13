"""Run the locked cells in parallel, preserving consecutive trials within each cell."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
PROTOCOL = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
SOURCE_FILES = (
    "stage5_experiments/protocol.json", "stage5_experiments/trial.py",
    "stage2_design/scenario.json", "stage2_design/scene.xml", "stage2_design/validate_scene.py",
    "stage3_vision/demo.py", "stage3_vision/vision.py",
    "stage4_control/controller.json", "stage4_control/experiment.py", "stage4_control/feedback.py",
    "transfer_project/Carry-Lab/check_lift.py", "transfer_project/Carry-Lab/check_workspace.py",
    "transfer_project/Carry-Lab/run_transfer.py",
)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def validate_summary(summary, condition, controller, index):
    setup = summary["setup"]
    return (
        summary["condition"] == condition and summary["controller"] == controller
        and setup["base_seed"] == PROTOCOL["base_seed"] and setup["trial"] == index
    )


def run_one(output, condition, controller, index):
    case = output / "runs" / condition / controller / f"trial_{index:02d}"
    result_path = case / "summary.json"
    if result_path.exists():
        summary = json.loads(result_path.read_text(encoding="utf-8"))
        if not validate_summary(summary, condition, controller, index):
            raise RuntimeError(f"Existing output has a different trial identity: {case}")
        return summary
    command = [
        sys.executable, "-B", str(HERE / "trial.py"), "--condition", condition, "--controller", controller,
        "--trial", str(index), "--output", str(case),
    ]
    for attempt in range(2):
        if case.exists():
            retry_dir = output / "interrupted" / condition / controller
            retry_dir.mkdir(parents=True, exist_ok=True)
            case.rename(retry_dir / f"trial_{index:02d}_{time.time_ns()}")
        completed = subprocess.run(command, text=True, capture_output=True, check=False)
        case.mkdir(parents=True, exist_ok=True)
        (case / "run.log").write_text(completed.stdout + completed.stderr, encoding="utf-8")
        if result_path.is_file():
            summary = json.loads(result_path.read_text(encoding="utf-8"))
            if validate_summary(summary, condition, controller, index) and (
                completed.returncode == (0 if summary["task_completed"] else 1)
            ):
                return summary
        print(f"Execution error at {condition}/{controller}/{index}, attempt {attempt + 1}", flush=True)
    raise RuntimeError(f"Repeated execution error; logs are in {case}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "verification")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    cells = [
        (cond, variant) for cond in ("combined", "push", "dropout", "nominal")
        for variant in PROTOCOL["cells"][cond]
    ]
    trial_indices = PROTOCOL["trial_indices"]
    provenance = {
        "sources": {name: hashlib.sha256((WORKSPACE / name).read_bytes()).hexdigest()
                    for name in SOURCE_FILES},
        "base_seed": PROTOCOL["base_seed"], "trial_indices": trial_indices,
        "planned_trials": len(trial_indices) * len(cells),
    }
    locked = output / "locked_run.json"
    if locked.exists() and json.loads(locked.read_text(encoding="utf-8")) != provenance:
        raise RuntimeError("Run inputs changed after the batch was locked")
    if not locked.exists():
        write_json(locked, provenance)
    print(f"Locked {provenance['planned_trials']} trials across {len(cells)} cells.", flush=True)

    def run_cell(cell):
        condition, controller = cell
        rows = []
        for index in trial_indices:
            rows.append(run_one(output, condition, controller, index))
            if index in (trial_indices[4], trial_indices[-1]):
                print(f"{condition}/{controller}: {len(rows)}/{len(trial_indices)} complete, "
                      f"{sum(row['task_completed'] for row in rows)} passed", flush=True)
        return rows

    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        results = [row for cell in workers.map(run_cell, cells) for row in cell]
    if len(results) != provenance["planned_trials"]:
        raise RuntimeError("Batch ended with missing trial results")
    write_json(output / "batch_complete.json", {
        "trials": len(results), "cells": len(cells),
        "completed_tasks": sum(result["task_completed"] for result in results),
    })
    print(f"Completed all {len(results)} simulations.", flush=True)


if __name__ == "__main__":
    main()
