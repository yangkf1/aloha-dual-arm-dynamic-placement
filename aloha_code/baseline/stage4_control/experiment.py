"""Validate dual-arm slip recovery, supported release, and retreat in MuJoCo."""

import argparse
from collections import deque
import csv
import json
from pathlib import Path
import sys

import cv2
import mujoco as mj
import numpy as np


HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / "stage3_vision"))
from demo import BACKOFF, CLOSED, COMMAND_INTERVAL, CONFIG, LIFT, OPEN, RACK_TARGET
from demo import Demo, DemoStop, Evidence, angle_difference, sample_trial, smooth
from feedback import GraspFeedback, InstrumentedRobot, yaw_matrix
from vision import HEIGHT, WIDTH, ImagePoseEstimator, visual_fixture


TUNING = json.loads((HERE / "controller.json").read_text(encoding="utf-8"))
GUARDS = CONFIG["geometry_and_guards"]


class ForcePulse:
    """Apply a scheduled wrench without exposing the schedule to the feedback law."""

    def __init__(self, model, setup, enabled):
        self.tote_id = model.body("tote").id
        self.onset = setup["push_onset_s"]
        self.end = self.onset + setup["push_duration_s"]
        self.force = setup["push_force_n"] * setup["push_direction_y"] if enabled else 0.0
        self.applied = 0.0

    def apply(self, data, elapsed):
        self.applied = self.force if self.onset <= elapsed < self.end else 0.0
        data.xfrc_applied[self.tote_id, 1] = self.applied

    def clear(self, data):
        self.applied = 0.0
        data.xfrc_applied[self.tote_id, 1] = 0


class ControlEvidence(Evidence):
    def __init__(self, robot, video, pulse):
        super().__init__(robot, video)
        self.pulse = pulse

    def record(self, *, rgb, **sample):
        super().record(rgb=None, **sample)
        if self.video is None or rgb is None:
            return
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cv2.rectangle(image, (0, 0), (WIDTH, 99), (22, 32, 39), -1)
        state = sample["state"].upper()
        left, right = ("grip" if value else "no pinch" for value in sample["pinching"])
        push = f"Push {self.pulse.applied:+.1f} N" if self.pulse.applied else "No push"
        if sample["blocked"]:
            push += "  /  camera frames withheld"
        heading_line = f"{sample['phase']}  /  {sample['time_s']:05.2f} s  /  1x simulation time"
        detail = f"{state}  |  {push}  |  left: {left}  /  right: {right}"
        color = (92, 187, 250) if self.pulse.applied or state in ("HOLD", "RECOVER") else (205, 231, 161)
        cv2.putText(image, heading_line, (25, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.72,
                    (237, 242, 247), 2, cv2.LINE_AA)
        cv2.putText(image, detail, (25, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
        if sample["phase"] == "Carry above rack":
            trim = 1000 * float(np.linalg.norm(self.robot.slip_correction))
            metric = f"Shared trim: {trim:.1f} mm"
        else:
            metric = f"Shelf load: {self.robot.shelf().normal_n:.1f} N"
        cv2.putText(image, metric, (950, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                    (237, 242, 247), 2, cv2.LINE_AA)
        self.video.write(image)


class CarryAndDock(Demo):
    def __init__(self, robot, estimator, evidence, setup, control, pulse, camera_dropout):
        super().__init__(robot, estimator, evidence, setup, "recover" if camera_dropout else "nominal")
        self.control, self.pulse = control, pulse
        self.pose_history = deque(maxlen=20)
        self.steps = []
        self.next_step_sample = 0.0
        self.feedback = None
        self.release_min_weight = None
        self.release_min_spread = None
        self.retreat_m = None
        self.pressure_threshold = GUARDS["minimum_supported_weight_fraction"] * robot.tote_weight
        self.pressure_height_m = None

    def observe(self, state="track", blocked=False):
        super().observe(state, blocked)
        pose = self.fresh()
        if pose is not None and (not self.pose_history or pose.time_s > self.pose_history[-1].time_s):
            self.pose_history.append(pose)

    def sample_step(self, state, wrists=None, progress=None):
        if self.time + 1e-10 < self.next_step_sample:
            return
        self.next_step_sample = self.time + 0.01
        wrists = self.robot.wrists() if wrists is None else wrists
        support = self.robot.shelf()
        feedback = self.feedback
        pose = self.fresh()
        self.steps.append({
            "time_s": round(self.time, 6), "phase": self.phase, "state": state,
            "push_world_y_n": self.pulse.applied, "active_path_s": progress,
            "left_pinch": wrists.pinching[0], "right_pinch": wrists.pinching[1],
            "left_pad_touch": wrists.touches[0], "right_pad_touch": wrists.touches[1],
            "left_opposed_load_n": min(wrists.loads[0]), "right_opposed_load_n": min(wrists.loads[1]),
            "jaw_load_up_n": wrists.vertical_load_n, "jaw_roll_deg": wrists.tool_roll_deg,
            "visual_slip_mm": None if feedback is None else 1000 * float(np.linalg.norm(feedback.residual)),
            "visual_yaw_slip_deg": None if feedback is None else float(np.rad2deg(feedback.residual_yaw)),
            "visual_pose_age_s": None if pose is None else self.time - pose.time_s,
            "correction_x_mm": 1000 * float(self.robot.slip_correction[0]),
            "correction_y_mm": 1000 * float(self.robot.slip_correction[1]),
            "correction_yaw_deg": float(np.rad2deg(self.robot.yaw_correction)),
            "gripper_target_m": self.robot.grip,
            "shelf_vertical_load_n": support.normal_n, "pressure_minor_spread_mm": 1000 * support.minor_spread_m,
            "shelf_contacts": support.contacts,
            "left_opening_m": wrists.openings[0], "right_opening_m": wrists.openings[1],
        })

    def settle_reference(self):
        self.phase = "Confirm in-air grasp"
        cutoff = self.time + 0.45
        samples = []
        while self.time < cutoff:
            self.observe()
            pose, wrists = self.fresh(), self.robot.wrists()
            if pose is not None and all(wrists.pinching) and (not samples or pose.time_s > samples[-1][0].time_s):
                samples.append((pose, wrists))
                if len(samples) >= TUNING["reference_frames"]:
                    self.feedback = GraspFeedback(TUNING, samples, self.robot.grip_limit)
                    return
            self.robot.step()
        raise DemoStop("stable grasp and fresh visual reference unavailable")

    def apply_shared_trim(self):
        self.robot.slip_correction[:] = self.feedback.current_xy
        self.robot.yaw_correction = self.feedback.current_yaw

    def carry(self, start, goal, yaw):
        self.phase = "Carry above rack"
        started = next_command = self.time
        active = 0.0
        duration = 3.2
        old_state, old_boost = "track", False
        force_was_applied = False
        try:
            while self.time - started < 5.1:
                self.pulse.apply(self.robot.data, self.time - started)
                applying = self.pulse.applied != 0
                if applying != force_was_applied:
                    self.event("push_begin" if applying else "push_end")
                    force_was_applied = applying
                self.observe(old_state)
                wrists, pose = self.robot.wrists(), self.fresh()
                if self.control == "adaptive":
                    self.feedback.step(self.time, self.dt, pose, wrists)
                    state = self.feedback.state
                    self.robot.grip = self.feedback.grip
                    self.apply_shared_trim()
                    if self.feedback.grip_boosted and not old_boost:
                        self.event("grip_boost_from_contact_or_visual_residual")
                        old_boost = True
                    if state != old_state:
                        if state == "abort":
                            self.sample_step(state, wrists, active)
                            self.event("carry_abort")
                            raise DemoStop("bilateral grasp could not be recovered")
                        if state == "recover":
                            self.event("pause_transport_for_contact_recovery")
                        if old_state == "recover":
                            self.event("resume_after_stable_pinch")
                        old_state = state
                else:
                    self.feedback.update_frame(pose, wrists)
                    if self.control == "clamp":
                        self.robot.grip = self.robot.grip_limit
                if self.time >= next_command - 1e-10:
                    fraction = float(smooth(active / duration))
                    self.robot.solve(start + fraction * (goal - start), yaw)
                    next_command += COMMAND_INTERVAL
                self.sample_step(old_state, wrists, active)
                if active >= duration and old_state != "recover":
                    if all(wrists.pinching) and pose is not None and np.linalg.norm(pose.center - goal) < 0.050:
                        if old_boost:
                            self.event("carry_completed_after_feedback")
                        return
                    if self.time - started > duration + 0.5 and self.control != "adaptive":
                        raise DemoStop("carry ended without a grasped tote near the rack")
                self.robot.step()
                if old_state != "recover":
                    active += self.dt
            self.event("carry_timeout")
            raise DemoStop("could not re-establish a stable carry")
        finally:
            self.pulse.clear(self.robot.data)

    def dock_geometry_ok(self, goal, require_height=True):
        pose = self.fresh()
        if pose is None:
            return False
        local = yaw_matrix(self.rack_yaw).T @ (pose.center - goal)
        yaw = abs(angle_difference(self.rack_yaw, pose.yaw))
        half_x, half_y = self.robot.model.geom("tote_floor").size[:2]
        clearance = TUNING["guide_half_gap_m"] - abs(local[1]) - (
            half_x * np.sin(yaw) + half_y * np.cos(yaw))
        tilt = float(np.rad2deg(np.arccos(np.clip(pose.rotation[2, 2], -1, 1))))
        return (
            yaw <= np.deg2rad(GUARDS["guard_dock_yaw_error_deg"])
            and clearance >= GUARDS["dock_min_planar_clearance_m"]
            and tilt <= GUARDS["guard_upright_error_deg"]
            and (not require_height or abs(local[2]) <= GUARDS["final_seated_height_error_m"] + 0.012)
        )

    def admitted_to_lower(self, goal):
        self.phase = "Verify dock clearance"
        cutoff = self.time + 0.55
        while self.time < cutoff:
            self.observe()
            self.sample_step("align")
            if self.dock_geometry_ok(goal, require_height=False):
                self.event("dock_clearance_confirmed")
                return
            self.robot.step()
        raise DemoStop("visual footprint did not clear both guides")

    def load_transfer(self, goal, seated_command):
        self.phase = "Transfer load to shelf"
        began = self.time
        compliant_opening = min(TUNING["partial_open_m"], OPEN)
        starting_opening = self.robot.grip
        stable_since, support_lost_since = None, None
        guard = None
        next_command = began
        height_offset = 0.0
        opening_progress = 0.0
        pressure_floor = GUARDS["minimum_supported_weight_fraction"]
        while self.time - began < TUNING["load_transfer_timeout_s"]:
            self.observe("load transfer")
            shelf, wrists = self.robot.shelf(), self.robot.wrists()
            self.sample_step("load transfer", wrists)
            carries_load = shelf.normal_n >= self.pressure_threshold
            if carries_load:
                support_lost_since = None
                opening_progress += self.dt
            elif support_lost_since is None:
                support_lost_since = self.time
            elif self.time - support_lost_since > TUNING["support_reseat_timeout_s"]:
                self.robot.grip = starting_opening
                raise DemoStop("shelf stopped carrying the load during transfer")
            if self.time >= next_command - 1e-10:
                ratio = shelf.normal_n / self.robot.tote_weight
                pressure_error = max(0, ratio - 1.58) + min(0, ratio - max(0.99, pressure_floor))
                height_step = float(np.clip(pressure_error * 0.00038, -0.00027, 0.00018))
                height_offset = float(np.clip(height_offset + height_step, -0.003, 0.008))
                self.robot.solve(seated_command + [0, 0, height_offset], self.rack_yaw)
                next_command += COMMAND_INTERVAL
            u = float(smooth(opening_progress / TUNING["load_transfer_duration_s"]))
            self.robot.grip = starting_opening + u * (compliant_opening - starting_opening)
            reliable = (
                carries_load and shelf.normal_n <= 2.1 * self.robot.tote_weight
                and shelf.minor_spread_m >= TUNING["shelf_pressure_minor_spread_m"]
                and self.dock_geometry_ok(goal) and wrists.tool_roll_deg < GUARDS["guard_upright_error_deg"]
            )
            if reliable:
                stable_since = self.time if stable_since is None else stable_since
                guard = shelf
            else:
                stable_since, guard = None, None
            if (u >= 1 and stable_since is not None
                    and self.time - stable_since >= TUNING["support_hold_s"]):
                self.release_min_weight = guard.normal_n / self.robot.tote_weight
                self.release_min_spread = guard.minor_spread_m
                self.pressure_height_m = height_offset
                self.event("distributed_shelf_support_confirmed")
                return
            self.robot.step()
        self.robot.grip = starting_opening
        raise DemoStop("distributed shelf support or seated attitude did not stabilize")

    def open_held_jaws(self):
        self.phase = "Release both jaws"
        self.pose_level_z = None
        hold_opening = self.robot.grip
        opening_progress = 0.0
        unstable_since = None
        start = self.time
        while self.time - start < 1.0:
            self.observe("release")
            wrists, shelf = self.robot.wrists(), self.robot.shelf()
            self.sample_step("release", wrists)
            if shelf.normal_n < self.pressure_threshold or shelf.minor_spread_m < TUNING["shelf_pressure_minor_spread_m"]:
                unstable_since = self.time if unstable_since is None else unstable_since
                if self.time - unstable_since > 0.12:
                    raise DemoStop("support became unstable during release")
            else:
                unstable_since = None
                opening_progress += self.dt
            self.robot.grip = hold_opening + float(smooth(opening_progress / 0.30)) * (OPEN - hold_opening)
            if (opening_progress >= 0.40 and unstable_since is None and not any(wrists.touches)
                    and min(wrists.openings) >= TUNING["release_opening_m"]):
                self.event("both_jaws_independently_released")
                return
            self.robot.step()
        raise DemoStop("both jaws did not independently clear their handles")

    def withdraw_and_verify(self, goal):
        self.pose_level_z = float(goal[2])
        self.move("Observe seated tote", 0.14)
        placed = self.require()
        self.robot.slip_correction[:] = 0
        self.robot.yaw_correction = 0
        basis = yaw_matrix(self.rack_yaw)[:, 0]

        def tool_x():
            return np.array([self.robot.data.site_xpos[arm.site] @ basis for arm in self.robot.arms])

        opened = tool_x()
        self.move("Withdraw", 1.25, self.line(placed.center, placed.center, placed.yaw, 0, BACKOFF))
        self.phase = "Verify stable seat"
        started = self.time
        stable_since = None
        while self.time - started < 0.9:
            self.observe("verify")
            wrists, shelf = self.robot.wrists(), self.robot.shelf()
            self.sample_step("verify", wrists)
            self.retreat_m = ((tool_x() - opened) * [-1, 1]).tolist()
            pose = self.fresh()
            reliable = (
                pose is not None and np.linalg.norm(pose.center[:2] - goal[:2]) <= GUARDS["final_horizontal_error_m"]
                and self.dock_geometry_ok(goal) and not any(wrists.touches)
                and min(wrists.openings) >= TUNING["release_opening_m"]
                and min(self.retreat_m) >= GUARDS["minimum_observed_withdrawal_m"]
                and shelf.normal_n >= self.pressure_threshold
                and shelf.minor_spread_m >= TUNING["shelf_pressure_minor_spread_m"]
            )
            if reliable:
                anchor = pose if stable_since is None else stable_since
                displacement = np.linalg.norm(anchor.center - pose.center)
                rotation = abs(angle_difference(anchor.yaw, pose.yaw))
                if (displacement > GUARDS["final_linear_speed_m_s"] * GUARDS["final_hold_s"]
                        or rotation > GUARDS["final_angular_speed_rad_s"] * GUARDS["final_hold_s"]):
                    stable_since = pose
                else:
                    stable_since = anchor
                    if pose.time_s - anchor.time_s >= GUARDS["final_hold_s"]:
                        self.event("independent_stable_seat_verified")
                        return
            else:
                stable_since = None
            self.robot.step()
        raise DemoStop("tote or arms did not meet final seat and retreat checks")

    def run(self):
        self.move("Observe", 0.65)
        pick, rack = self.require(), self.require("rack")
        self.rack_yaw = rack.yaw
        goal = rack.center + rack.rotation @ RACK_TARGET
        neutral = self.robot.target.copy()
        high = pick.center + [0, 0, 0.085]
        self.robot.solve(high, pick.yaw, BACKOFF)
        pregrasp = self.robot.target.copy()

        def approach(u):
            self.robot.target[:] = neutral + u * (pregrasp - neutral)

        def align(u):
            observed = self.require()
            self.robot.solve(observed.center, observed.yaw, BACKOFF * (1 - u))

        self.move("Move to pregrasp", 2.0, approach)
        self.move("Descend outside box", 1.3, self.line(high, pick.center, pick.yaw, BACKOFF, BACKOFF))
        self.move("Align to visual handles", 1.6, align)
        for attempt in range(3):
            self.robot.grip = CLOSED
            if self.move("Verify bilateral pinch", 0.65, guard=self.robot.grasped, timeout=0.45):
                break
            if attempt == 2:
                raise DemoStop("bilateral grasp was never established")
            self.robot.grip = OPEN
            self.move("Reopen and track handles", 0.85, lambda _: align(1.0))
        pick = self.require()
        lifted = pick.center + [0, 0, LIFT]
        self.pose_level_z = None
        self.move("Lift", 1.8, self.line(pick.center, lifted, pick.yaw))
        if not self.robot.grasped() or self.require().center[2] < pick.center[2] + 0.075:
            raise DemoStop("lift was not visually confirmed")
        self.settle_reference()
        carry = np.array([*goal[:2], lifted[2]])
        self.carry(lifted, carry, pick.yaw)
        self.orient(carry, pick.yaw)
        self.admitted_to_lower(goal)
        lowered = goal - [0, 0, 0.002]
        if not self.move("Lower inside guides", 2.2, self.line(carry, lowered, self.rack_yaw),
                         lambda: self.robot.shelf().normal_n >= self.pressure_threshold, timeout=0.5):
            raise DemoStop("shelf did not take the load")
        self.load_transfer(goal, lowered)
        self.open_held_jaws()
        self.withdraw_and_verify(goal)


def write_csv(path, rows):
    if rows:
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", choices=("baseline", "clamp", "adaptive"), default="adaptive")
    parser.add_argument("--trial", type=int, default=8)
    parser.add_argument("--force", type=float, help="replace the trial's push magnitude in newtons")
    parser.add_argument("--no-push", action="store_true")
    parser.add_argument("--dropout", action="store_true", help="also use the Stage 3 orientation-frame outage")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.force is not None and (not np.isfinite(args.force) or args.force < 0 or args.no_push):
        parser.error("--force must be finite, nonnegative, and used with a push")
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    setup = sample_trial(CONFIG["seed"]["development_base_seed"], args.trial)
    if args.force is not None:
        setup["push_force_n"] = args.force
    payload = CONFIG["random_setup"]["restrained_payload"]
    model = visual_fixture(setup["payload_x_m"], payload["y_m"], payload["mass_kg"])
    robot = InstrumentedRobot(model, setup)
    pulse = ForcePulse(model, setup, not args.no_push)
    video = None
    if args.record:
        video = cv2.VideoWriter(str(args.output / "transfer.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (WIDTH, HEIGHT))
        if not video.isOpened():
            raise RuntimeError("could not open MP4 encoder")
    evidence = ControlEvidence(robot, video, pulse)
    reason = None
    try:
        with mj.Renderer(model, width=WIDTH, height=HEIGHT) as renderer:
            estimator = ImagePoseEstimator(renderer, model, robot.data)
            trial = CarryAndDock(robot, estimator, evidence, setup, args.control, pulse, args.dropout)
            try:
                trial.run()
            except DemoStop as error:
                reason = str(error)
                print(f"Stopped at {trial.phase}: {reason}", flush=True)
    finally:
        pulse.clear(robot.data)
        if video is not None:
            video.release()
    write_csv(args.output / "frames.csv", evidence.rows)
    write_csv(args.output / "control.csv", trial.steps)
    truth_result = evidence.final_result(trial.rack_yaw)
    summary = {
        "control": args.control, "setup": setup, "push_world_y_n": pulse.force, "camera_dropout": args.dropout,
        "phase": trial.phase, "time_s": round(trial.time, 6), "stop_reason": reason, "events": trial.events,
        "task_completed": reason is None and truth_result["seated_against_truth"],
        "max_filtered_slip_mm": None if trial.feedback is None else 1000 * trial.feedback.max_slip,
        "max_filtered_yaw_slip_deg": None if trial.feedback is None else float(np.rad2deg(trial.feedback.max_yaw_slip)),
        "max_applied_translation_mm": max((np.hypot(r["correction_x_mm"], r["correction_y_mm"])
                                          for r in trial.steps), default=0),
        "shelf_weight_ratio_before_release": trial.release_min_weight,
        "pressure_spread_m_before_release": trial.release_min_spread,
        "load_transfer_height_offset_m": trial.pressure_height_m, "left_right_retreat_m": trial.retreat_m,
        "mujoco": mj.__version__, "numpy": np.__version__, "tuning": TUNING,
        **truth_result,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0 if summary["task_completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
