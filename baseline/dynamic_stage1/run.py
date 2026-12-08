"""Run the revised or locked transfer using matched initial conditions and pushes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import cv2
import mujoco as mj

from control import RevisedDocking, SeatEstimator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage5_experiments"))
from trial import LoggedRobot, StudyController, StudyEvidence
from experiment import CONFIG, DemoStop, ForcePulse, TUNING, sample_trial, write_csv
from vision import HEIGHT, WIDTH, ImagePoseEstimator, visual_fixture


CASE_PLAN = (("nominal", 0), ("positive", 1), ("negative", -1))


def verify_locked_sources():
    verification = HERE.parent / "stage5_experiments" / "verification"
    locked = json.loads((verification / "locked_run.json").read_text(encoding="utf-8"))
    for name, expected in locked["sources"].items():
        if hashlib.sha256((HERE.parent / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Stage 5 source changed: {name}")


def run_case(job):
    directory, mode, seed, index, condition, direction = job
    cv2.setNumThreads(1)
    setup = sample_trial(seed, index)
    if direction:
        setup["push_direction_y"] = direction
    if condition == "overload":
        setup["push_force_n"] = 46.0
    model = visual_fixture(setup["payload_x_m"], 0, CONFIG["random_setup"]["restrained_payload"]["mass_kg"])
    robot = LoggedRobot(model, setup)
    pulse = ForcePulse(model, setup, bool(direction))
    evidence = StudyEvidence(robot, None, pulse)
    failure = None
    with mj.Renderer(model, width=WIDTH, height=HEIGHT) as renderer:
        if mode == "revised":
            estimator = SeatEstimator(renderer, model, robot.data)
            controller = RevisedDocking(robot, estimator, evidence, setup, pulse, condition == "combined")
        else:
            estimator = ImagePoseEstimator(renderer, model, robot.data)
            variant = {"transport": "adaptive", "trim": True, "vision_recovery": True}
            controller = StudyController(robot, estimator, evidence, setup, variant, pulse, condition == "combined")
        try:
            controller.run()
        except DemoStop as error:
            failure = str(error)
        finally:
            pulse.clear(robot.data)
    truth = evidence.final_result(controller.rack_yaw)
    gates = getattr(controller, "gates", [])
    result = {
        "controller": mode, "condition": condition, "seed": seed, "trial": index,
        "push_n": pulse.force, "completed": failure is None and truth["seated_against_truth"],
        "phase": controller.phase, "failure": failure, "time_s": round(controller.time, 6),
        "reseat_attempts": getattr(controller, "retry_count", 0),
        "setup": setup, "events": controller.events, "gates": gates, "tuning": TUNING, **truth,
    }
    destination = directory / condition / mode / f"trial_{index:02d}"
    destination.mkdir(parents=True, exist_ok=False)
    write_csv(destination / "frames.csv", evidence.rows)
    write_csv(destination / "control.csv", controller.steps)
    (destination / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(condition, mode, index, "pass" if result["completed"] else failure or "offline truth", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=5058)
    parser.add_argument("--trials", type=int, nargs="+", default=[2, 3, 5, 8])
    parser.add_argument("--conditions", nargs="+", choices=[c for c, _ in CASE_PLAN] + ["combined", "overload"],
                        default=[c for c, _ in CASE_PLAN])
    parser.add_argument("--modes", nargs="+", choices=("locked", "revised"), default=["locked", "revised"])
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    verify_locked_sources()
    args.output.mkdir(parents=True, exist_ok=False)
    directions = dict(CASE_PLAN, combined=1, overload=1)
    tasks = [(args.output, mode, args.seed, entry, condition, directions[condition])
             for condition in args.conditions for mode in args.modes for entry in args.trials]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run_case, tasks))
    write_csv(args.output / "trials.csv", [
        {field: row[field] for field in ("controller", "condition", "seed", "trial", "push_n", "completed", "phase",
                                         "failure", "time_s", "reseat_attempts", "final_xy_error_mm",
                                         "final_yaw_error_deg", "final_tilt_deg")}
        for row in results
    ])
    verify_locked_sources()


if __name__ == "__main__":
    main()
