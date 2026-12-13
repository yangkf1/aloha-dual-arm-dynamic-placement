"""Compare image-driven tray updates against a frozen initial docking target."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import sys

import cv2
import mujoco as mj
import numpy as np

from tray_control import MovingTrayController, TrayEstimator
from tray_scene import TrayDriver, make_model, planned_moves

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage5_experiments"))
from trial import LoggedRobot, StudyEvidence
from experiment import CONFIG, DemoStop, ForcePulse, sample_trial, write_csv
from vision import HEIGHT, WIDTH


ALL_CASES = ("stationary", "carry", "orient", "lower", "twice", "outside")


class TrayRobot(LoggedRobot):
    def __init__(self, model, setup):
        super().__init__(model, setup)
        self.advance_environment = None
        self.rack_id = model.body("rack").id
        self.arm_bodies = {body for body in range(model.nbody)
                           if model.body(body).name.startswith(("left/", "right/"))}
        self.arm_tray_penetration = 0.0

    def step(self):
        self.advance_environment()
        super().step()
        for contact in self.data.contact:
            if contact.dist >= 0:
                continue
            bodies = set(self.model.geom_bodyid[contact.geom])
            if self.rack_id in bodies and bodies & self.arm_bodies:
                self.arm_tray_penetration = max(self.arm_tray_penetration, -float(contact.dist))


class TrayEvidence(StudyEvidence):
    def __init__(self, robot, pulse, output, snapshots):
        super().__init__(robot, None, pulse)
        self.output = output
        self.snapshots = snapshots
        self.last_phase = None

    def record(self, *, rgb, **sample):
        super().record(rgb=rgb, **sample)
        row = self.rows[-1]
        rack = self.robot.data.body("rack")
        row["rack_truth_yaw_deg"] = float(np.rad2deg(np.arctan2(rack.xmat[3], rack.xmat[0])))
        pose = sample["current"].get("rack")
        row["rack_observed_yaw_deg"] = None if pose is None else float(np.rad2deg(pose.yaw))
        phase = sample["phase"]
        if self.snapshots and rgb is not None and phase != self.last_phase and phase in (
            "Carry above rack", "Orient above guides", "Lower inside guides", "Hold for tray stability",
            "Lift to clear moving tray", "Verify stable seat",
        ):
            image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            title = f"{phase}  |  {sample['time_s']:.2f} s"
            cv2.rectangle(image, (0, 0), (WIDTH, 60), (24, 31, 41), -1)
            cv2.putText(image, title, (20, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (245, 247, 249), 2, cv2.LINE_AA)
            filename = f"{sample['time_s']:06.2f}_{phase.lower().replace(' ', '_')}.png"
            if not cv2.imwrite(str(self.output / filename), image):
                raise RuntimeError(f"could not save snapshot: {filename}")
        self.last_phase = phase


def run_case(job):
    root, seed, index, scene, mode, snapshots = job
    cv2.setNumThreads(1)
    setup = sample_trial(seed, index)
    movement = planned_moves(scene, seed, index)
    model = make_model(setup["payload_x_m"], CONFIG["random_setup"]["restrained_payload"]["mass_kg"])
    robot = TrayRobot(model, setup)
    driver = TrayDriver(model, robot.data, movement)
    mj.mj_forward(model, robot.data)
    output = root / scene / mode / f"trial_{index:02d}"
    output.mkdir(parents=True, exist_ok=False)
    pulse = ForcePulse(model, setup, False)
    evidence = TrayEvidence(robot, pulse, output, snapshots)
    failure = None
    with mj.Renderer(model, width=WIDTH, height=HEIGHT) as renderer:
        estimator = TrayEstimator(renderer, model, robot.data)
        controller = MovingTrayController(robot, estimator, evidence, setup, pulse, adaptive=mode == "adaptive")
        robot.advance_environment = lambda: driver.step(robot.data, controller.phase)
        try:
            controller.run()
        except DemoStop as error:
            failure = str(error)
    truth = evidence.final_result(controller.rack_yaw)
    result = {
        "scene": scene, "controller": mode, "seed": seed, "trial": index,
        "completed": failure is None and truth["seated_against_truth"],
        "phase": controller.phase, "failure": failure, "time_s": round(controller.time, 6),
        "tray_moves_planned": len(movement), "tray_moves_reached": driver.completed,
        "replan_count": len([gate for gate in controller.gates if gate["gate"] == "tray_target_replanned"]),
        "clearance_lifts": controller.clearance_lifts, "reseat_attempts": controller.retry_count,
        "max_arm_tray_penetration_mm": 1000 * robot.arm_tray_penetration,
        "environment_schedule": [asdict(move) for move in movement], "environment_events": driver.events,
        "setup": setup, "gates": controller.gates, "events": controller.events, **truth,
    }
    write_csv(output / "frames.csv", evidence.rows)
    write_csv(output / "control.csv", controller.steps)
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(scene, mode, index, "pass" if result["completed"] else failure or "offline truth",
          "plans", result["replan_count"], "lifts", result["clearance_lifts"], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=5058)
    parser.add_argument("--trials", type=int, nargs="+", default=[1, 3, 8])
    parser.add_argument("--scenes", nargs="+", choices=ALL_CASES, default=list(ALL_CASES))
    parser.add_argument("--controllers", nargs="+", choices=("adaptive", "frozen"), default=["adaptive", "frozen"])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--snapshots", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = [(args.output, args.seed, index, kind, controller, args.snapshots)
            for kind in args.scenes for controller in args.controllers for index in args.trials]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        runs = list(pool.map(run_case, jobs))
    fields = ("scene", "controller", "seed", "trial", "completed", "phase", "failure", "time_s",
              "tray_moves_planned", "tray_moves_reached", "replan_count", "clearance_lifts",
              "reseat_attempts", "max_arm_tray_penetration_mm", "final_xy_error_mm", "final_yaw_error_deg")
    write_csv(args.output / "trials.csv", [{field: row[field] for field in fields} for row in runs])


if __name__ == "__main__":
    main()
