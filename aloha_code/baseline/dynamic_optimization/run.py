"""Evaluate combined tray/traffic motion, a restricted-height passage, or actuator delay."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
import json
from pathlib import Path
import sys

import cv2
import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dynamic_stage5"))
from dynamic_stage5.run import TrafficEvidence, TrafficRobot
from traffic_scene import Segment, TrafficCamera, TrafficDriver, cart_specs, traffic_model, traffic_plans
from tray_scene import TrayDriver, planned_moves
from experiment import CONFIG, DemoStop, ForcePulse, RACK_TARGET, sample_trial
from vision import HEIGHT, WIDTH
from .control import CombinedController


CASES = ("nominal", "crossing", "combined_carry", "combined_lower", "side", "slow_left", "stalled_left")
MODES = ("adaptive", "frozen_target", "wait", "fixed")


class DelayedRobot(TrafficRobot):
    def __init__(self, *args, delay=0.):
        super().__init__(*args)
        self.delay = delay
        self.delay_begin = None
        self.controller = None

    def step(self):
        if self.delay and self.controller.phase == "Move to pregrasp":
            if self.delay_begin is None:
                self.delay_begin = float(self.data.time)
            if self.data.time - self.delay_begin < self.delay:
                arm = self.arms[0]
                original = self.target[arm.actuators].copy()
                self.target[arm.actuators] = self.data.qpos[arm.qpos]
                try:
                    return super().step()
                finally:
                    self.target[arm.actuators] = original
        super().step()


class TaskEvidence(TrafficEvidence):
    controller = None

    def record(self, *, rgb, **sample):
        super().record(rgb=rgb, **sample)
        row = self.rows[-1]
        poses = sample["current"]
        tote, rack = poses.get("tote"), poses.get("rack")
        if tote is not None:
            position, angle = self.controller.gripper_alignment(tote)
            for i, side in enumerate(("left", "right")):
                row[f"{side}_handle_error_mm"] = 1000 * position[i]
                row[f"{side}_handle_error_deg"] = angle[i]
        if tote is not None and rack is not None:
            goal = rack.center + rack.rotation @ RACK_TARGET
            delta = rack.rotation.T @ (tote.center - goal)
            row.update(task_rack_xy_mm=1000 * np.linalg.norm(delta[:2]), task_rack_height_mm=1000 * delta[2],
                       task_rack_yaw_deg=abs(np.rad2deg(np.arctan2(np.sin(tote.yaw - rack.yaw),
                                                                  np.cos(tote.yaw - rack.yaw)))))
        if self.controller.motion_goal is not None:
            left, right = self.controller.endpoint_errors()
            row.update(endpoint_left_mm=1000 * left, endpoint_right_mm=1000 * right)


def traffic_for(case, seed, trial):
    scene = {"combined_carry": "change", "combined_lower": "change", "crossing": "traffic"}.get(case, "dropout")
    specs = cart_specs(scene)
    schedules = traffic_plans(seed, trial, scene, specs)
    if case == "side":
        rng = np.random.default_rng(np.random.SeedSequence([seed, trial, 151]))
        x = -float(rng.uniform(.148, .158))
        lane = float(rng.uniform(-.008, .004))
        specs = (replace(specs[0], lane_y=lane), *specs[1:])
        position = (x, lane, 0.)
        schedules["cart"] = [Segment(0., 30., position, position, "parked_side_obstacle", 0.)]
    return specs, schedules


def write_table(path, rows):
    fields = dict.fromkeys(key for row in rows for key in row)
    with path.open("w", encoding="utf-8", newline="") as stream:
        if fields:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def run_trial(job):
    root, seed, trial, case, mode = job
    cv2.setNumThreads(1)
    output = root / case / mode / f"trial_{trial:02d}"
    output.mkdir(parents=True, exist_ok=False)
    setup = sample_trial(seed, trial)
    setup["pick_y_m"] -= .038
    specs, schedules = traffic_for(case, seed, trial)
    mass = CONFIG["random_setup"]["restrained_payload"]["mass_kg"]
    model = traffic_model(setup["payload_x_m"], mass, specs)
    robot = DelayedRobot(model, setup, tuple(schedules),
                         delay={"slow_left": 2.05, "stalled_left": 4.}.get(case, 0.))
    traffic = TrafficDriver(model, robot.data, schedules)
    movement = {"combined_carry": "carry", "combined_lower": "lower"}.get(case, "stationary")
    tray = TrayDriver(model, robot.data, planned_moves(movement, seed, trial))
    mj.mj_forward(model, robot.data)
    pulse = ForcePulse(model, setup, False)
    evidence = TaskEvidence(robot, pulse, output, trial == 1, traffic, specs, phase_snapshots=trial == 1)
    started = failure = None

    def advance():
        nonlocal started
        if started is None and controller.phase == "Carry above rack":
            started = controller.time
        traffic.apply(robot.data, -1. if started is None else controller.time - started)
        tray.step(robot.data, controller.phase)

    with mj.Renderer(model, width=WIDTH, height=HEIGHT) as renderer:
        controller = CombinedController(
            robot, TrafficCamera(renderer, model, robot.data, specs), evidence, setup, pulse,
            mode="adaptive" if mode == "frozen_target" else mode, specs=specs, masked=lambda _: False,
            follow_tray=mode != "frozen_target", carry_height_limit=.14 if case == "side" else None,
            docked_cart="cart" if case == "side" else None,
        )
        evidence.controller = robot.controller = controller
        robot.advance_environment = advance
        try:
            controller.run()
        except DemoStop as error:
            failure = str(error)
    seat = evidence.final_result(controller.rack_yaw)
    fixture_clearance = min(row["cart_fixture_clearance_mm"] for row in evidence.rows)
    cart_clearance = min(row["cart_cart_clearance_mm"] for row in evidence.rows)
    if failure is None:
        if not seat["seated_against_truth"]:
            failure = "independent seating check failed"
        elif robot.contacts:
            failure = "arm or tote contacted a cart"
        elif min(fixture_clearance, cart_clearance) <= 0.:
            failure = "cart layout violated environment clearance"
    carry_frames = [row for row in evidence.rows if row["phase"] == "Carry above rack"]
    clearances = [min(row[f"{name}_truth_clearance_mm"] for name in schedules) for row in carry_frames]
    routes = [gate["route"] for gate in controller.gates if gate["gate"] == "traffic_route_finished"]
    result = {
        "case": case, "mode": mode, "seed": seed, "trial": trial,
        "success": failure is None,
        "failure": failure, "phase": controller.phase, "time_s": round(controller.time, 6),
        "routes": routes, "tray_moves_completed": tray.completed, "tray_events": tray.events,
        "tray_replans": controller.replans, "clearance_lifts": controller.clearance_lifts,
        "contact_steps": len({row["time_s"] for row in robot.contacts}),
        "carry_clearance_mm": min(clearances, default=None),
        "cart_fixture_clearance_mm": fixture_clearance,
        "cart_cart_clearance_mm": cart_clearance,
        "arm_tray_penetration_mm": 1000 * robot.arm_tray_penetration,
        "gates": controller.gates, **seat,
    }
    for name, rows in (("frames", evidence.rows), ("control", controller.steps),
                       ("decisions", controller.decisions), ("guards", controller.guards),
                       ("contacts", robot.contacts)):
        write_table(output / f"{name}.csv", rows)
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(case, mode, trial, result["success"], routes, result["tray_replans"],
          result["carry_clearance_mm"], result["time_s"], failure, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cases", nargs="+", choices=CASES, required=True)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=["adaptive"])
    parser.add_argument("--trials", nargs="+", type=int, default=[1])
    parser.add_argument("--seed", type=int, default=125058)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    jobs = [(args.output, args.seed, trial, case, mode)
            for case in args.cases for mode in args.modes for trial in args.trials]
    if args.jobs == 1:
        for job in jobs:
            run_trial(job)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(run_trial, jobs))


if __name__ == "__main__":
    main()
