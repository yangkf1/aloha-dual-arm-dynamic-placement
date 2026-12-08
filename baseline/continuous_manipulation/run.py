"""Evaluate independent and simultaneous receiver and aerial obstacle motion."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import cv2
import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dynamic_stage5"))

from dynamic_stage5.run import TrafficEvidence, TrafficRobot
from dynamic_optimization.run import write_table
from experiment import CONFIG, DemoStop, ForcePulse, sample_trial
from demo import angle_difference
from vision import HEIGHT, WIDTH
from .controller import ContinuousDocking
from .perception import ColorDepthCamera
from .scene import FAST_CASE, LATERAL_CASE, MULTI_OBSTACLE_CASES, SceneMotion, model_for, obstacles_for
from .stress import FastReceiverDocking, LateralReceiverDocking


CASES = ("static", "moving_target", "moving_obstacle", "combined")


class Evidence(TrafficEvidence):
    def __init__(self, robot, pulse, output, trial, specs):
        self.states = {}
        self.obstacle_names = tuple(spec.name for spec in specs)
        self.last_sample = None
        self.previous_tray = None
        super().__init__(robot, pulse, output, trial == 1, self, specs, phase_snapshots=trial == 1)

    def record(self, *, rgb, **sample):
        data = self.robot.data
        positions = {name: data.body(name).xpos.copy() for name in self.obstacle_names}
        for name, position in positions.items():
            velocity = np.zeros(3)
            if self.last_sample is not None:
                t, last = self.last_sample
                velocity = (position - last[name]) / (sample["time_s"] - t)
            self.states[name] = position, velocity
        self.last_sample = sample["time_s"], positions
        super().record(rgb=rgb, **sample)
        tote, rack_target = data.body("tote"), data.site("rack_target")
        delta = tote.xpos - rack_target.xpos
        tote_yaw = np.arctan2(tote.xmat[3], tote.xmat[0])
        rack_yaw = np.arctan2(rack_target.xmat[3], rack_target.xmat[0])
        self.rows[-1].update(
            relative_xy_mm=1000 * np.linalg.norm(delta[:2]), relative_z_mm=1000 * abs(delta[2]),
            relative_yaw_deg=abs(np.rad2deg(angle_difference(tote_yaw, rack_yaw))),
            shelf_load_ratio=self.robot.shelf().normal_n / self.robot.tote_weight,
        )
        if len(self.obstacle_names) > 1:
            for name, position in positions.items():
                self.rows[-1][f"{name}_truth_z_m"] = float(position[2])
                obstacle = sample["current"].get(name)
                if obstacle is not None:
                    self.rows[-1][f"{name}_observed_z_m"] = float(obstacle.center[2])
            rack = data.body("rack").xpos[:2].copy()
            if self.previous_tray is not None:
                previous_t, previous_xy = self.previous_tray
                speed = 1000 * np.linalg.norm(rack - previous_xy) / (sample["time_s"] - previous_t)
                self.rows[-1]["rack_speed_mm_s"] = float(speed)
            self.previous_tray = sample["time_s"], rack


def run_trial(job):
    root, seed, trial, case, strategy = job
    cv2.setNumThreads(1)
    path = root / case / strategy / f"trial_{trial:02d}"
    path.mkdir(parents=True, exist_ok=False)
    setup = sample_trial(seed, trial)
    setup["pick_y_m"] -= .038
    specs = obstacles_for(case)
    names = tuple(spec.name for spec in specs)
    clear_view = case == LATERAL_CASE
    model = model_for(setup["payload_x_m"], CONFIG["random_setup"]["restrained_payload"]["mass_kg"], specs,
                      clear_view=clear_view)
    robot = TrafficRobot(model, setup, names)
    motion = SceneMotion(model, seed, trial, case)
    robot.advance_environment = lambda: motion.step(robot.data)
    motion.step(robot.data, initialize=True)
    mj.mj_forward(model, robot.data)
    pulse = ForcePulse(model, setup, False)
    evidence = Evidence(robot, pulse, path, trial, specs)
    failure = None
    with mj.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
        camera = ColorDepthCamera(renderer, model, robot.data, motion.moving_obstacle, specs)
        controller_type = {FAST_CASE: FastReceiverDocking, LATERAL_CASE: LateralReceiverDocking}.get(
            case, ContinuousDocking)
        controller = controller_type(robot, camera, evidence, setup, pulse, obstacle_active=motion.moving_obstacle,
                                     mode=strategy if motion.moving_obstacle else "wait", specs=specs,
                                     masked=lambda _: False)
        try:
            controller.run()
        except DemoStop as error:
            failure = str(error)

    seat = evidence.final_result(controller.rack_yaw)
    release = controller.release_s
    release_row = min(evidence.rows, key=lambda row: abs(row["time_s"] - release)) if release is not None else None
    withdrawal = [row for row in evidence.rows if release is not None and row["time_s"] >= release]
    seated = (release_row is not None and release_row["relative_xy_mm"] <= 10.
              and seat["final_xy_error_mm"] <= 12. and seat["final_yaw_error_deg"] <= 4.
              and seat["final_tilt_deg"] <= 5. and seat["final_shelf_contact"] and not any(seat["final_pad_contact"])
              and evidence.rows[-1]["relative_z_mm"] <= 4.)
    released_under_motion = None
    if release_row is not None:
        early = min(evidence.rows, key=lambda row: abs(row["time_s"] - release + .2))
        later = min(evidence.rows, key=lambda row: abs(row["time_s"] - release - .2))
        released_under_motion = float(1000 * np.linalg.norm(
            [later[f"rack_truth_{axis}_m"] - early[f"rack_truth_{axis}_m"] for axis in "xy"]) / .4)
    result = {
        "case": case, "strategy": strategy, "trial": trial, "seed": seed,
        "success": bool(failure is None and seated and not robot.contacts),
        "failure": failure, "phase": controller.phase, "sim_time_s": round(controller.time, 4),
        "time_of_release_s": release, "release_xy_mm": None if release_row is None else release_row["relative_xy_mm"],
        "release_yaw_deg": None if release_row is None else release_row["relative_yaw_deg"],
        "tray_speed_at_release_mm_s": released_under_motion,
        "max_withdrawal_xy_mm": max((row["relative_xy_mm"] for row in withdrawal), default=None),
        "obstacle_contact_steps": len({row["time_s"] for row in robot.contacts}),
        "min_obstacle_clearance_mm": min(row[f"{name}_truth_clearance_mm"]
                                        for row in evidence.rows for name in names),
        "max_arm_tray_penetration_mm": 1000 * robot.arm_tray_penetration,
        "routes": [g["route"] for g in controller.gates if g["gate"] == "traffic_route_finished"],
        "tray_phase_rad": motion.tray_phase, "obstacle_phase_rad": motion.obstacle_phase,
        "gates": controller.gates, **seat,
    }
    if case in MULTI_OBSTACLE_CASES:
        frames = evidence.rows
        receiver_x = np.array([row["rack_truth_x_m"] for row in frames])
        times = np.array([row["time_s"] for row in frames])
        result.update(
            obstacle_count=len(names),
            obstacle_clearance_by_name_mm={name: min(row[f"{name}_truth_clearance_mm"] for row in frames)
                                           for name in names},
            obstacle_vertical_travel_mm={name: 1000 * float(np.ptp([
                row[f"{name}_truth_z_m"] for row in frames])) for name in names},
            obstacle_measured_frames={name: sum(row.get(f"{name}_status") == "measured" for row in frames)
                                      for name in names},
            target_travel_x_mm=1000 * float(np.ptp(receiver_x)),
            target_peak_x_speed_mm_s=1000 * float(np.max(np.abs(np.diff(receiver_x) / np.diff(times)))),
            target_shift_after_release_mm=None if release_row is None else (
                1000 * abs(frames[-1]["rack_truth_x_m"] - release_row["rack_truth_x_m"])),
        )
        if result["success"] and (result["min_obstacle_clearance_mm"] <= 0. or robot.arm_tray_penetration > .001):
            result.update(success=False, failure="independent clearance or tray contact check failed")
        if clear_view:
            velocities = np.diff(receiver_x) / np.diff(times)
            released_positions = np.array([row["rack_truth_x_m"] for row in withdrawal])
            result.update(
                rack_y_travel_mm=1000 * float(np.ptp([row["rack_truth_y_m"] for row in frames])),
                rack_yaw_travel_deg=float(np.ptp([row["rack_truth_yaw_deg"] for row in frames])),
                target_travel_after_release_mm=1000 * float(np.abs(np.diff(released_positions)).sum()),
                longest_low_motion_s=max_low_motion_time(times, velocities),
                verified_external_frame_geoms=int(np.count_nonzero((model.geom_bodyid == 0) &
                                                                   (model.geom_group == 1))),
            )
    for name, rows in (("frames", evidence.rows), ("control", controller.steps), ("decisions", controller.decisions),
                       ("guards", controller.guards), ("contacts", robot.contacts)):
        write_table(path / f"{name}.csv", rows)
    (path / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(case, strategy, trial, result["success"], result["routes"], result["min_obstacle_clearance_mm"],
          result["release_xy_mm"], result["final_xy_error_mm"], failure, flush=True)
    return result


def max_low_motion_time(times, velocities):
    longest = start = 0.
    for index, velocity in enumerate(velocities):
        if abs(velocity) >= .003:
            start = times[index + 1]
        longest = max(longest, times[index + 1] - start)
    return float(longest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=(*CASES, *MULTI_OBSTACLE_CASES), default=list(CASES))
    parser.add_argument("--strategies", nargs="+", choices=("adaptive", "wait"), default=["adaptive"])
    parser.add_argument("--trials", nargs="+", type=int, default=[1])
    parser.add_argument("--seed", type=int, default=145058)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    jobs = [(args.output, args.seed, index, case, strategy)
            for case in args.cases for strategy in args.strategies for index in args.trials]
    if args.jobs == 1:
        results = list(map(run_trial, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(run_trial, jobs))
    write_table(args.output / "trials.csv", [{key: value for key, value in trial.items() if key != "gates"}
                                             for trial in results])


if __name__ == "__main__":
    main()
