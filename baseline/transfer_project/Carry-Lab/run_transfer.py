"""Run the ALOHA tote transfer with physical grasping and online inverse kinematics."""

import argparse
import csv
import time
from contextlib import nullcontext
from pathlib import Path

import mujoco as mj
import numpy as np

from check_lift import finger_contacts
from check_workspace import ARMS, ROOT, Arm, set_tote, yaw_matrix

OPEN = 0.030
CLOSED = 0.005
LIFT = 0.115


def heading(rotation):
    return np.arctan2(rotation[1, 0], rotation[0, 0])


def angle_difference(target, current):
    return (target - current + np.pi) % (2 * np.pi) - np.pi


def smooth(progress):
    progress = np.clip(progress, 0, 1)
    return progress**2 * (3 - 2 * progress)


class Transfer:
    def __init__(self, model, rng):
        self.model = model
        self.data = mj.MjData(model)
        mj.mj_resetDataKeyframe(model, self.data, 0)
        set_tote(model, self.data,
                 [rng.uniform(-0.015, 0.015), rng.uniform(-0.125, -0.095), 0.004],
                 np.deg2rad(rng.uniform(-8, 8)))
        mj.mj_forward(model, self.data)
        self.arms = [Arm(model, self.data, side) for side in ARMS]
        self.ik = mj.MjData(model)
        self.ik.qpos[:] = self.data.qpos
        tote_center, tote_yaw = self.tote_pose()
        self.offsets = [
            yaw_matrix(tote_yaw).T @ (self.data.site(f"{side}_handle").xpos - tote_center)
            for side in ARMS
        ]
        rack = self.data.site("rack_target")
        self.rack_pos = rack.xpos.copy()
        self.rack_yaw = heading(rack.xmat.reshape(3, 3))
        self.shelf_pair = {model.geom("tote_floor").id, model.geom("shelf").id}
        self.target = self.data.ctrl.copy()
        self.grip = OPEN
        self.integral = np.zeros(model.nu)

    def tote_pose(self):
        tote = self.data.body("tote")
        return tote.xpos.copy(), heading(tote.xmat.reshape(3, 3))

    def solve(self, center, yaw, backoff=0):
        rotation = yaw_matrix(yaw)
        worst = 0
        for offset, arm in zip(self.offsets, self.arms):
            distance, _ = arm.solve(self.model, self.ik, center + rotation @ offset,
                                    yaw, backoff, arm.sign, 0.0002, np.deg2rad(0.2))
            self.target[arm.actuators] = self.ik.qpos[arm.qpos]
            worst = max(worst, distance)
        return worst

    def step(self):
        for arm in self.arms:
            gravity = self.data.qfrc_bias[arm.dof] / self.model.actuator_gainprm[arm.actuators, 0]
            error = self.target[arm.actuators] - self.data.qpos[arm.qpos]
            accumulated = self.integral[arm.actuators] + 2.0 * self.model.opt.timestep * error
            self.integral[arm.actuators] = np.clip(accumulated, -0.025, 0.025)
            self.data.ctrl[arm.actuators] = self.target[arm.actuators] + gravity + self.integral[arm.actuators]
            self.data.ctrl[arm.grip_actuator] = self.grip
        mj.mj_step(self.model, self.data)

    def grasped(self):
        return all(finger_contacts(self.model, self.data, arm, side)
                   for side, arm in zip(ARMS, self.arms))

    def supported(self):
        return any(set(contact.geom) == self.shelf_pair
                   for contact in self.data.contact if contact.dist <= 0.0005)


def run(transfer, viewer=None, speed=1.0, verbose=False, trace=None, disturbances=None):
    model = transfer.model
    data = transfer.data
    next_log = 0
    event = "none"
    tote_id = model.body("tote").id
    if disturbances is not None:
        blind_until = disturbances.uniform(0.95, 1.55)
        pulse_start = disturbances.uniform(0.8, 1.9)
        pulse_duration = disturbances.uniform(0.10, 0.20)
        pulse_force = disturbances.uniform(7, 14) * disturbances.choice([-1, 1])

    def stage(name, duration, update=None, guard=None, timeout=0, apply_push=False):
        nonlocal next_log
        if verbose:
            print(f"{data.time:5.2f}s  {name}", flush=True)
        started = data.time
        next_update = started
        while data.time - started < duration + timeout:
            elapsed = data.time - started
            if viewer is not None and not viewer.is_running():
                return False
            started_wall = time.perf_counter()
            with viewer.lock() if viewer is not None else nullcontext():
                if update is not None and data.time >= next_update - 1e-10:
                    update(smooth(elapsed / duration))
                    next_update += 0.02
                if apply_push:
                    active = pulse_start <= elapsed < pulse_start + pulse_duration
                    data.xfrc_applied[tote_id, 1] = pulse_force if active else 0
                transfer.step()
            if data.time >= next_log:
                center, yaw = transfer.tote_pose()
                if trace is not None:
                    points = [data.site_xpos[arm.site] for arm in transfer.arms]
                    trace.writerow([round(data.time, 4), name, *center, np.rad2deg(yaw),
                                    *points[0], *points[1], transfer.grasped(),
                                    "lateral_push" if data.xfrc_applied[tote_id, 1] else event])
                if viewer is not None:
                    status = "lateral push" if data.xfrc_applied[tote_id, 1] else event
                    viewer.set_texts((None, None, name,
                                      f"t = {data.time:.1f}s | {speed:g}x | event: {status}"))
                    viewer.sync()
                next_log += 0.02
            if guard is not None and data.time - started >= duration and guard():
                return True
            if viewer is not None:
                time.sleep(max(0, model.opt.timestep / speed - (time.perf_counter() - started_wall)))
        return guard is None or guard()

    def path(start, end, yaw_start, yaw_end, backoff_start=0, backoff_end=0):
        def update(progress):
            return transfer.solve(start + progress * (end - start),
                                  yaw_start + progress * angle_difference(yaw_end, yaw_start),
                                  backoff_start + progress * (backoff_end - backoff_start))
        return update

    def fail(phase):
        center, yaw = transfer.tote_pose()
        if verbose:
            print(f"Failed at {phase}: tote={center.round(4)}, "
                  f"yaw={np.rad2deg(yaw):.1f}, grasp={transfer.grasped()}, "
                  f"shelf_contact={transfer.supported()}", flush=True)
        return {"success": False, "phase": phase, "sim_seconds": round(data.time, 3)}

    if not stage("Settle and observe", 0.65):
        return fail("view_closed")
    if disturbances is not None:
        event = "pose dropout"
        if not stage("Wait for tote pose observation", 0.05,
                     guard=lambda: data.time >= blind_until, timeout=1.0):
            return fail("pose_timeout")
        event = "none"
    pick, pick_yaw = transfer.tote_pose()
    original = transfer.target.copy()
    high_pregrasp = pick + [0, 0, 0.085]
    transfer.solve(high_pregrasp, pick_yaw, 0.036)
    pregrasp = transfer.target.copy()

    def approach(progress):
        transfer.target[:] = original + progress * (pregrasp - original)

    if not stage("Move both arms to pregrasp", 2.0, approach):
        return fail("pregrasp")
    if not stage("Descend outside the tote", 1.3,
                 path(high_pregrasp, pick, pick_yaw, pick_yaw, 0.036, 0.036)):
        return fail("pregrasp")

    def align(progress):
        center, yaw = transfer.tote_pose()
        transfer.solve(center, yaw, 0.036 * (1 - progress))

    if not stage("Align jaws around the handles", 1.6, align):
        return fail("align")
    _, pick_yaw = transfer.tote_pose()
    for attempt in range(3):
        transfer.grip = CLOSED
        if stage("Close jaws and verify bilateral contact", 0.65,
                 guard=transfer.grasped, timeout=0.45):
            break
        if attempt == 2 or (viewer is not None and not viewer.is_running()):
            return fail("grasp")
        transfer.grip = OPEN
        if not stage("Reopen and track the displaced handles", 0.85,
                     lambda _: align(1)):
            return fail("view_closed")

    pick, pick_yaw = transfer.tote_pose()
    lifted = pick + [0, 0, LIFT]
    if not stage("Lift the tote clear of the table", 1.8, path(pick, lifted, pick_yaw, pick_yaw)):
        return fail("lift")
    if transfer.tote_pose()[0][2] < pick[2] + 0.075:
        return fail("lift")

    carry = np.array([*transfer.rack_pos[:2], lifted[2]])
    if not stage("Carry the tote above the shelf", 3.2,
                 path(lifted, carry, pick_yaw, pick_yaw), apply_push=disturbances is not None):
        return fail("carry")
    if np.linalg.norm(transfer.tote_pose()[0] - carry) > 0.055:
        return fail("carry")
    if not stage("Rotate to the shelf heading", 1.6,
                 path(carry, carry, pick_yaw, transfer.rack_yaw)):
        return fail("rotate")
    lowered = transfer.rack_pos - [0, 0, 0.002]
    if not stage("Lower and verify shelf support", 2.2,
                 path(carry, lowered, transfer.rack_yaw, transfer.rack_yaw),
                 guard=transfer.supported, timeout=0.5):
        return fail("place")

    transfer.grip = OPEN
    if not stage("Open both jaws", 1.0):
        return fail("release")
    placed, placed_yaw = transfer.tote_pose()
    if not stage("Withdraw both arms", 1.1,
                 path(placed, placed, placed_yaw, placed_yaw, 0, 0.036)):
        return fail("retreat")
    if not stage("Verify final placement", 0.6):
        return fail("view_closed")

    center, yaw = transfer.tote_pose()
    position_error = np.linalg.norm(center[:2] - transfer.rack_pos[:2])
    yaw_error = abs(np.rad2deg(angle_difference(transfer.rack_yaw, yaw)))
    upright = data.body("tote").xmat.reshape(3, 3)[2, 2] > 0.98
    stationary = np.linalg.norm(data.joint("tote_free").qvel) < 0.04
    success = (position_error < 0.025 and yaw_error < 8 and upright and stationary
               and transfer.supported() and not transfer.grasped()
               and all(warning.number == 0 for warning in data.warning))
    return {"success": bool(success), "phase": "done" if success else "final_check",
            "sim_seconds": round(data.time, 3), "position_error_mm": round(float(1000 * position_error), 2),
            "yaw_error_deg": round(float(yaw_error), 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", action="store_true")
    parser.add_argument("--speed", type=float, default=1.0, help="viewer playback multiplier")
    parser.add_argument("--seed", type=int, default=5058)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--trace", type=Path, help="write trajectory CSV for a single trial")
    parser.add_argument("--disturbances", action="store_true", help="inject pose dropout and a lateral push")
    parser.add_argument("--results", type=Path, help="write one row per trial")
    args = parser.parse_args()
    if args.trials < 1 or args.speed <= 0 or ((args.view or args.trace) and args.trials != 1):
        parser.error("Use a positive speed and trial count. Viewer and trace require one trial.")

    model = mj.MjModel.from_xml_path(str(ROOT / "scene.xml"))
    rng = np.random.default_rng(args.seed)
    disturbance_rng = np.random.default_rng(args.seed + 1) if args.disturbances else None
    successes = 0
    results = []
    with args.trace.open("w", encoding="utf-8", newline="") if args.trace else nullcontext() as file:
        trace = csv.writer(file) if file else None
        if trace:
            trace.writerow(["time_s", "phase", "tote_x", "tote_y", "tote_z", "tote_yaw_deg",
                            "left_x", "left_y", "left_z", "right_x", "right_y", "right_z",
                            "grasped", "event"])
        for number in range(1, args.trials + 1):
            transfer = Transfer(model, rng)
            if args.view:
                from mujoco.viewer import launch_passive

                session = launch_passive(model, transfer.data, show_left_ui=False, show_right_ui=False)
            else:
                session = nullcontext()
            with session as viewer:
                if viewer is not None:
                    with viewer.lock():
                        viewer.cam.lookat[:] = [0, 0.04, 0.21]
                        viewer.cam.distance = 1.45
                        viewer.cam.azimuth = 105
                        viewer.cam.elevation = -28
                result = run(transfer, viewer, args.speed, args.trials == 1, trace, disturbance_rng)
                successes += result["success"]
                results.append({"trial": number, "seed": args.seed,
                                "disturbances": args.disturbances, **result})
                print(f"Trial {number}: {result}", flush=True)
                if viewer is not None and viewer.is_running():
                    summary = "PASS - tote placed" if result["success"] else "FAIL - " + result["phase"]
                    viewer.set_texts((None, None, summary, "Close this window to exit"))
                    while viewer.is_running():
                        viewer.sync()
                        time.sleep(0.04)
    if args.results:
        fields = ["trial", "seed", "disturbances", "success", "phase", "sim_seconds",
                  "position_error_mm", "yaw_error_deg"]
        with args.results.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(results)
    print(f"Completed transfers: {successes}/{args.trials}")
    return 0 if successes == args.trials else 1


if __name__ == "__main__":
    raise SystemExit(main())






