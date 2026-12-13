"""Post-hoc mirrored-pulse check using the locked single-push experiment."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
LOCKED = HERE / "verification"
CONTROLLERS = ("full", "no_trim", "fixed_preload")


def run_mirror(job):
    output, controller, index, source_setup = job
    import cv2
    import trial

    cv2.setNumThreads(1)
    source_sample = trial.sample_trial

    def sample_mirrored(seed, trial_index):
        configuration = source_sample(seed, trial_index)
        if configuration != source_setup:
            raise RuntimeError(f"Source trial {trial_index} no longer matches the locked seed")
        configuration["push_direction_y"] *= -1
        return configuration

    trial.sample_trial = sample_mirrored
    target = output / "runs" / controller / f"trial_{index:02d}"
    target.mkdir(parents=True, exist_ok=False)
    try:
        result = trial.run_trial("push", controller, index, target, base_seed=source_setup["base_seed"])
    finally:
        trial.sample_trial = source_sample
    print(controller, index, "pass" if result["task_completed"] else result["exit_phase"], flush=True)
    return result


def original(controller, index):
    path = LOCKED / "runs" / "push" / controller / f"trial_{index:02d}" / "summary.json"
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    lock = json.loads((LOCKED / "locked_run.json").read_text(encoding="utf-8"))
    for path, expected in lock["sources"].items():
        if hashlib.sha256((HERE.parent / path).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Locked simulation input changed: {path}")
    args.output.mkdir(parents=True, exist_ok=False)
    sources = [original(name, index) for name in CONTROLLERS for index in lock["trial_indices"]]
    jobs = [(args.output, row["controller"], row["setup"]["trial"], row["setup"]) for row in sources]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        repeats = list(executor.map(run_mirror, jobs))
    paired_rows = []
    for before, mirror in zip(sources, repeats, strict=True):
        expected = dict(before["setup"])
        expected["push_direction_y"] *= -1
        if expected != mirror["setup"] or mirror["applied_pulse_n"] != -before["applied_pulse_n"]:
            raise RuntimeError("The mirrored case changed parameters other than the force direction")
        for source_name, row in (("locked", before), ("mirrored", mirror)):
            paired_rows.append({
                "controller": row["controller"], "trial": row["setup"]["trial"], "source": source_name,
                "force_n": row["applied_pulse_n"], "push_reached": row["push_reached"],
                "completed": row["task_completed"], "exit_phase": row["exit_phase"],
                "stop_reason": row["stop_reason"],
                "final_xy_error_mm": row["final_xy_error_mm"] if row["task_completed"] else None,
            })
    with (args.output / "paired_directions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=paired_rows[0].keys())
        writer.writeheader()
        writer.writerows(paired_rows)
    for name in CONTROLLERS:
        rows = [row for row in paired_rows if row["controller"] == name]
        for direction in (-1, 1):
            subset = [row for row in rows if row["force_n"] * direction > 0]
            if len(subset) != len(lock["trial_indices"]):
                raise RuntimeError(f"Incorrect number of cases for {name} in direction {direction}")
            print(name, direction, f"{sum(row['completed'] for row in subset)}/{len(subset)}", flush=True)


if __name__ == "__main__":
    main()
