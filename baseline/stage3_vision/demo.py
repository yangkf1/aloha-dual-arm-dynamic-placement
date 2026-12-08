"""Run a camera-driven transfer and test loss of frames during orientation."""

import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import mujoco as mj
import numpy as np

from vision import HEIGHT, ROOT, WIDTH, ImagePoseEstimator, visual_fixture

sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
from stage2_design.validate_scene import CONFIG, sample_trial
from check_lift import finger_contacts
from check_workspace import ARMS, Arm, set_tote
from run_transfer import CLOSED, LIFT, OPEN, Transfer, angle_difference, heading, smooth


FRAME_INTERVAL = 1 / 30
COMMAND_INTERVAL = 0.02
MAX_AGE = CONFIG["uncertainties"]["camera_dropout"]["candidate_max_frame_age_s"]
TABLE_TOTE_Z = 0.0031
RACK_TARGET = np.array([0, 0, 0.034])
ORIENT_DURATION = 1.6
REACQUISITION_FRAMES = 2
BACKOFF = CONFIG["geometry_and_guards"]["withdraw_backoff_m"]


class DemoStop(Exception):
    """The current stage could not meet its observation or motion guard."""


class Robot(Transfer):
    """Use the baseline joint controller with surveyed tool offsets."""

    def __init__(self, model, setup):
        self.model, self.data = model, mj.MjData(model)
        mj.mj_resetDataKeyframe(model, self.data, 0)
        set_tote(model, self.data, [setup["pick_x_m"], setup["pick_y_m"], 0.004],
                 np.deg2rad(setup["pick_yaw_deg"]))
        mj.mj_forward(model, self.data)
        self.arms = [Arm(model, self.data, side) for side in ARMS]
        self.ik = mj.MjData(model)
        mj.mj_resetDataKeyframe(model, self.ik, 0)
        self.offsets = [np.array([dx, 0, 0.121]) for dx in (-0.147, 0.147)]
        self.target = self.data.ctrl.copy()
        self.grip, self.integral = OPEN, np.zeros(model.nu)
        self.shelf_pair = {model.geom("tote_floor").id, model.geom("shelf").id}

    def tote_pose(self):
        raise RuntimeError("Control requires a camera observation")

    def pinching(self):
        return tuple(finger_contacts(self.model, self.data, arm, side)
                     for side, arm in zip(ARMS, self.arms, strict=True))


class Evidence:
    """Record simulator truth for scoring without feeding it to the controller."""

    def __init__(self, robot, video):
        self.robot, self.video = robot, video
        self.rows = []

    def record(self, *, time_s, phase, state, blocked, current, last_tote, detection_ids, rgb, pinching):
        data = self.robot.data
        row = {
            "time_s": round(time_s, 6), "phase": phase, "motion_state": state,
            "scheduled_dropout": blocked, "left_pinching": pinching[0], "right_pinching": pinching[1],
            "rendered_tag_ids": " ".join(map(str, detection_ids)),
            "tote_frame_age_s": None if last_tote is None else time_s - last_tote.time_s,
        }
        for name in ("tote", "rack"):
            truth = data.body(name)
            measurement = current.get(name)
            true_yaw = heading(truth.xmat.reshape(3, 3))
            error = None if measurement is None else measurement.center - truth.xpos
            pose = (None, None, None) if measurement is None else measurement.center
            row.update({
                f"{name}_visible": measurement is not None,
                f"{name}_method": None if measurement is None else measurement.method,
                f"{name}_x_m": pose[0], f"{name}_y_m": pose[1], f"{name}_z_m": pose[2],
                f"{name}_truth_x_m": truth.xpos[0], f"{name}_truth_y_m": truth.xpos[1],
                f"{name}_truth_z_m": truth.xpos[2],
                f"{name}_xy_error_mm": None if error is None else 1000 * np.linalg.norm(error[:2]),
                f"{name}_position_error_mm": None if error is None else 1000 * np.linalg.norm(error),
                f"{name}_yaw_error_deg": None if measurement is None else abs(
                    np.rad2deg(angle_difference(measurement.yaw, true_yaw))),
                f"{name}_reprojection_px": None if measurement is None else measurement.reprojection_px,
            })
        self.rows.append(row)
        if self.video is not None and rgb is not None:
            image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            cv2.rectangle(image, (0, 0), (WIDTH, 91), (23, 29, 36), -1)
            color = (81, 184, 255) if blocked or state == "hold" else (190, 225, 112)
            cv2.putText(image, f"{phase}  /  {time_s:05.2f} s  /  1x simulation time",
                        (27, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.76, (239, 244, 248), 2, cv2.LINE_AA)
            sensor = "camera frames withheld" if blocked else ("pose valid" if "tote" in current else "pose unavailable")
            left, right = ("grip" if value else "open/no pinch" for value in pinching)
            cv2.putText(image, f"{state.upper()}  |  {sensor}  |  left: {left}  right: {right}",
                        (27, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.64, color, 2, cv2.LINE_AA)
            self.video.write(image)

    def final_result(self, rack_goal_yaw):
        data = self.robot.data
        tote = data.body("tote")
        truth_rack = data.site("rack_target")
        velocity = data.joint("tote_free").qvel
        contact_pads = [
            (self.robot.model.geom(f"{side}_handle_bar").id, set(arm.pad_ids))
            for side, arm in zip(ARMS, self.robot.arms, strict=True)
        ]
        touching = [
            any(c.dist <= 0 and handle in c.geom and bool(set(c.geom) & pads) for c in data.contact)
            for handle, pads in contact_pads
        ]
        xy_error = np.linalg.norm(tote.xpos[:2] - truth_rack.xpos[:2])
        yaw_error = abs(np.rad2deg(angle_difference(
            heading(truth_rack.xmat.reshape(3, 3)), heading(tote.xmat.reshape(3, 3)))))
        tilt = np.rad2deg(np.arccos(np.clip(tote.xmat[8], -1, 1)))
        guards = CONFIG["geometry_and_guards"]
        seated = (
            xy_error <= guards["final_horizontal_error_m"]
            and abs(tote.xpos[2] - truth_rack.xpos[2]) <= guards["final_seated_height_error_m"]
            and yaw_error <= guards["guard_dock_yaw_error_deg"]
            and tilt <= guards["guard_upright_error_deg"]
            and np.linalg.norm(velocity[:3]) <= guards["final_linear_speed_m_s"]
            and np.linalg.norm(velocity[3:]) <= guards["final_angular_speed_rad_s"]
            and self.robot.supported() and not any(touching)
            and all(warning.number == 0 for warning in data.warning)
        )
        return {
            "seated_against_truth": bool(seated), "final_xy_error_mm": float(1000 * xy_error),
            "final_yaw_error_deg": float(yaw_error), "final_tilt_deg": float(tilt),
            "final_shelf_contact": bool(self.robot.supported()), "final_pad_contact": touching,
            "visual_rack_goal_deg": None if rack_goal_yaw is None else float(np.rad2deg(rack_goal_yaw)),
        }


class Demo:
    def __init__(self, robot, estimator, evidence, setup, mode):
        self.robot, self.estimator, self.evidence = robot, estimator, evidence
        self.setup, self.mode, self.dt = setup, mode, robot.model.opt.timestep
        self.frame_at = 0.0
        self.latest, self.good_frames = {}, 0
        self.pose_level_z = TABLE_TOTE_Z
        self.phase = "Observe"
        self.events = []
        self.rack_yaw = None
        self.hold_pinching_ok = True
        self.hold_target_change = 0.0

    @property
    def time(self):
        return float(self.robot.data.time)

    def event(self, name):
        self.events.append({"event": name, "time_s": round(self.time, 6), "phase": self.phase})
        print(f"{self.time:6.3f}  {self.phase}: {name}", flush=True)

    def fresh(self, body="tote"):
        value = self.latest.get(body)
        return value if value is not None and self.time - value.time_s <= MAX_AGE + 1e-10 else None

    def require(self, body="tote"):
        pose = self.fresh(body)
        if pose is None:
            raise DemoStop(f"no fresh {body} pose")
        return pose

    def observe(self, state="track", blocked=False):
        t = self.time
        if t + 1e-10 < self.frame_at:
            return
        self.frame_at += FRAME_INTERVAL
        current, detections = {}, {}
        rgb = None
        if not blocked or self.evidence.video is not None:
            rgb = self.estimator.frame(self.robot.data)
        if not blocked:
            current, detections = self.estimator.estimate(rgb, t, self.pose_level_z)
            self.latest.update(current)
        self.good_frames = self.good_frames + 1 if "tote" in current else 0
        self.evidence.record(time_s=t, phase=self.phase, state=state, blocked=blocked, current=current,
                             last_tote=self.latest.get("tote"), detection_ids=detections, rgb=rgb,
                             pinching=self.robot.pinching())

    def move(self, name, duration, update=None, guard=None, timeout=0.0):
        self.phase = name
        start = next_command = self.time
        while self.time - start < duration + timeout - 1e-10:
            self.observe()
            if update is not None and self.time >= next_command - 1e-10:
                update(float(smooth((self.time - start) / duration)))
                next_command += COMMAND_INTERVAL
            self.robot.step()
            if guard is not None and self.time - start >= duration - 1e-10 and guard():
                return True
        return guard is None or guard()

    def line(self, start, end, yaw, backoff0=0, backoff1=0):
        return lambda u: self.robot.solve(start + u * (end - start), yaw,
                                          backoff0 + u * (backoff1 - backoff0))

    def orientation_dropout_enabled(self):
        return self.mode != "nominal"

    def orientation_recovery_enabled(self):
        return self.mode != "stop"

    def orient(self, center, initial_yaw):
        self.phase = "Orient above guides"
        start = self.time
        next_command = start
        remaining = ORIENT_DURATION
        progress = 0.0
        segment_yaw = initial_yaw
        hold_target = None
        outage_active = False
        onset = self.setup["occlusion_onset_s"]
        end = onset + self.setup["occlusion_duration_s"]
        while self.time - start < 3.6:
            elapsed = self.time - start
            blocked = self.orientation_dropout_enabled() and onset <= elapsed < end
            if blocked != outage_active:
                outage_active = blocked
                self.event("dropout_begin" if blocked else "dropout_end")
            self.observe("hold" if hold_target is not None else "track", blocked)
            fresh = self.fresh()
            if fresh is None and hold_target is None:
                if not self.orientation_recovery_enabled():
                    self.event("stop_on_stale_pose")
                    raise DemoStop("orientation stopped by stale camera pose")
                self.event("hold_begin")
                hold_target = self.robot.target.copy()
            if hold_target is not None:
                self.hold_pinching_ok &= all(self.robot.pinching())
                self.hold_target_change = max(
                    self.hold_target_change, float(np.max(np.abs(self.robot.target - hold_target))))
                if fresh is not None and self.good_frames >= REACQUISITION_FRAMES:
                    remaining = max(0.35, remaining - progress)
                    progress, segment_yaw, hold_target = 0.0, fresh.yaw, None
                    next_command = self.time
                    self.event("replan_from_reacquired_yaw")
                else:
                    self.robot.step()
                    continue
            if self.time >= next_command - 1e-10:
                fraction = float(smooth(progress / remaining))
                yaw = segment_yaw + fraction * angle_difference(self.rack_yaw, segment_yaw)
                self.robot.solve(center, yaw)
                next_command += COMMAND_INTERVAL
            if progress >= remaining and not blocked and fresh is not None:
                error = abs(np.rad2deg(angle_difference(self.rack_yaw, fresh.yaw)))
                if error <= CONFIG["geometry_and_guards"]["guard_dock_yaw_error_deg"]:
                    self.event("orientation_verified")
                    return
            self.robot.step()
            progress += self.dt
        raise DemoStop("orientation did not settle with a fresh pose")

    def run(self):
        self.move("Observe", 0.65)
        pick, rack = self.require(), self.require("rack")
        self.rack_yaw = rack.yaw
        rack_goal = rack.center + rack.rotation @ RACK_TARGET
        neutral = self.robot.target.copy()
        high = pick.center + [0, 0, 0.085]
        self.robot.solve(high, pick.yaw, BACKOFF)
        pregrasp = self.robot.target.copy()

        def approach(u):
            self.robot.target[:] = neutral + u * (pregrasp - neutral)

        self.move("Move to pregrasp", 2.0, approach)
        self.move("Descend outside box", 1.3, self.line(high, pick.center, pick.yaw, BACKOFF, BACKOFF))

        def align(u):
            observed = self.require()
            self.robot.solve(observed.center, observed.yaw, BACKOFF * (1 - u))

        self.move("Align to visual handles", 1.6, align)
        self.robot.grip = CLOSED
        if not self.move("Verify bilateral pinch", 0.65, guard=self.robot.grasped, timeout=0.45):
            raise DemoStop("bilateral grasp was never established")
        pick = self.require()
        lifted = pick.center + [0, 0, LIFT]
        self.pose_level_z = None
        self.move("Lift", 1.8, self.line(pick.center, lifted, pick.yaw))
        if not self.robot.grasped() or self.require().center[2] < pick.center[2] + 0.075:
            raise DemoStop("lift was not visually confirmed")
        carry = np.array([*rack_goal[:2], lifted[2]])
        self.move("Carry above rack", 3.2, self.line(lifted, carry, pick.yaw))
        self.orient(carry, pick.yaw)

        lowered = rack_goal - [0, 0, 0.002]
        if not self.move("Lower onto shelf", 2.2, self.line(carry, lowered, self.rack_yaw),
                         self.robot.supported, timeout=0.50):
            raise DemoStop("shelf contact not found")
        self.pose_level_z = rack_goal[2]
        self.robot.grip = OPEN
        self.move("Open jaws", 1.0)
        placed = self.require()
        self.move("Withdraw", 1.1, self.line(placed.center, placed.center, placed.yaw, 0, BACKOFF))
        self.move("Verify final position", 0.6)
        settled = self.require()
        if np.linalg.norm(settled.center[:2] - rack_goal[:2]) > CONFIG["geometry_and_guards"]["final_horizontal_error_m"]:
            raise DemoStop("visual final position outside docking tolerance")
        self.event("task_complete")


def evidence_metrics(rows):
    groups = {
        "table": ("Observe", "Move to pregrasp", "Descend outside box", "Align to visual handles"),
        "airborne": ("Lift", "Carry above rack", "Orient above guides"),
        "seated": ("Open jaws", "Withdraw", "Verify final position"),
    }
    report = {}
    for group, phases in groups.items():
        frames = [row for row in rows if row["phase"] in phases and not row["scheduled_dropout"]]
        report[group] = {}
        for body in ("tote", "rack"):
            valid = [row for row in frames if row[f"{body}_visible"]]
            stats = {"frames": len(frames), "valid": len(valid)}
            for field in ("xy_error_mm", "position_error_mm", "yaw_error_deg", "reprojection_px"):
                values = [row[f"{body}_{field}"] for row in valid]
                stats[f"median_{field}"] = float(np.median(values)) if values else None
                stats[f"p95_{field}"] = float(np.percentile(values, 95)) if values else None
            report[group][body] = stats
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("nominal", "recover", "stop"), required=True)
    parser.add_argument("--trial", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    setup = sample_trial(CONFIG["seed"]["development_base_seed"], args.trial)
    payload = CONFIG["random_setup"]["restrained_payload"]
    model = visual_fixture(setup["payload_x_m"], payload["y_m"], payload["mass_kg"])
    robot = Robot(model, setup)
    video = None
    if args.record:
        video = cv2.VideoWriter(str(args.output / "transfer.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                30, (WIDTH, HEIGHT))
        if not video.isOpened():
            raise RuntimeError("Could not open MP4 encoder")
    evidence = Evidence(robot, video)
    error = None
    try:
        with mj.Renderer(model, width=WIDTH, height=HEIGHT) as renderer:
            estimator = ImagePoseEstimator(renderer, model, robot.data)
            demo = Demo(robot, estimator, evidence, setup, args.mode)
            try:
                demo.run()
            except DemoStop as stop:
                error = str(stop)
                print(f"Stopped at {demo.phase}: {error}", flush=True)
    finally:
        if video is not None:
            video.release()
    with (args.output / "frames.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=evidence.rows[0].keys())
        writer.writeheader()
        writer.writerows(evidence.rows)
    summary = {
        "mode": args.mode, "sample": setup, "phase": demo.phase, "stop_reason": error,
        "events": demo.events, "hold_pinching_ok": demo.hold_pinching_ok,
        "max_target_change_during_hold_rad": demo.hold_target_change,
        "calibrated_intrinsics_px": estimator.intrinsics.tolist(),
        "image_metrics": evidence_metrics(evidence.rows), **evidence.final_result(demo.rack_yaw),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0 if error is None and summary["seated_against_truth"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
