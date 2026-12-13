"""Run and audit the improved sensor protocol without recording video."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import json
from multiprocessing import get_context
import os
from pathlib import Path

from improvements.evaluation.report import check_pairs
from improvements.experiments.cases import experiments
from improvements.simulation.run_trial import simulate


def run_one(experiment, output, tracking, safety, planner):
    trial = output / "trials" / experiment.clip.key
    trial.mkdir(parents=True, exist_ok=False)
    return simulate(experiment, trial, tracking, safety, planner)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--tracking", choices=("kalman", "linear"), default="kalman")
    parser.add_argument("--safety", choices=("supervised", "baseline"), default="baseline")
    parser.add_argument("--planner", choices=("baseline", "rolling", "docking"), default="baseline")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--stages", type=int, nargs="+")
    selection.add_argument("--clips", nargs="+")
    args = parser.parse_args()
    cases = experiments()
    if args.clips:
        available = {item.clip.key: item for item in cases}
        missing = set(args.clips) - available.keys()
        if missing:
            parser.error(f"Unknown clips: {', '.join(sorted(missing))}")
        selected = [available[key] for key in dict.fromkeys(args.clips)]
    else:
        missing = set(args.stages) - {item.stage for item in cases}
        if missing:
            parser.error(f"Unknown stages: {sorted(missing)}")
        selected = [item for item in cases if item.stage in args.stages]
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.planner != "baseline" and args.safety != "supervised":
        parser.error("the selected planner requires --safety supervised")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    results = []
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
        for result in pool.map(run_one, selected, repeat(output), repeat(args.tracking), repeat(args.safety),
                               repeat(args.planner)):
            print(f"{result['clip']} | {result['phase']} | placement {result['success']} | "
                  f"contact steps {result['contact_steps']}", flush=True)
            results.append(result)
    checks = check_pairs(results)
    report = {"trials": results, "matched_comparisons": checks}
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Checked {len(results)} trials and {len(checks)} controlled comparisons. {output / 'report.json'}")


if __name__ == "__main__":
    main()
