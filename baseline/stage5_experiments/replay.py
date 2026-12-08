"""Record the preselected matched examples and check them against the fixed batch."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

from analyze import HERE, nominal_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "verification")
    output = parser.parse_args().output
    selected = json.loads((output / "case_selection.json").read_text(encoding="utf-8"))
    replay_plan = [(case, controller) for case in selected for controller in ("full", case["alternative"])]

    def record(item):
        case, controller = item
        condition, index = case["condition"], case["trial"]
        destination = output / "examples" / case["purpose"] / controller
        original = nominal_path(output, condition, controller, index)
        if not (destination / "summary.json").exists():
            command = [
                sys.executable, "-B", str(HERE / "trial.py"), "--condition", condition, "--controller",
                controller, "--trial", str(index), "--record", "--output", str(destination),
            ]
            completed = subprocess.run(command, capture_output=True, text=True, check=False)
            (destination / "replay.log").write_text(completed.stdout + completed.stderr, encoding="utf-8")
        summary = (destination / "summary.json").read_bytes()
        if summary != (original / "summary.json").read_bytes():
            raise RuntimeError(f"Replay outcome differs from batch: {destination}")
        shared_files = ("frames.csv", "control.csv")
        equal = all((destination / filename).read_bytes() == (original / filename).read_bytes()
                    for filename in shared_files)
        if not equal:
            raise RuntimeError(f"Replay trajectories differ from batch: {destination}")
        if (destination / "transfer.mp4").stat().st_size == 0:
            raise RuntimeError(f"Empty replay video: {destination}")
        print(case["purpose"], controller, "matches logged outcome and both trajectories", flush=True)
        return {"purpose": case["purpose"], "controller": controller,
                "source_run": str(original.relative_to(output)),
                "replay": str(destination.relative_to(output)), "all_logs_identical": equal}

    with ThreadPoolExecutor(max_workers=4) as pool:
        entries = list(pool.map(record, replay_plan))
    (output / "replay_matches.json").write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
