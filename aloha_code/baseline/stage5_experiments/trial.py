"""Run one locked Stage 5 condition with reference and realized motion telemetry."""

import argparse
import json
from pathlib import Path
import sys

import cv2
import mujoco as mj
import numpy as np


HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / "stage4_control"))
from experiment import CarryAndDock, ControlEvidence, ForcePulse, InstrumentedRobot, TUNING, write_csv
from demo import CONFIG, DemoStop, angle_difference, heading, sample_trial
from vision import HEIGHT, WIDTH, ImagePoseEstimator, visual_fixture


PROTOCOL = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
CARGO_TRACK_PHASES = frozenset((
    "Lift", "Confirm in-air grasp", "Carry above rack", "Orient above guides", "Verify dock clearance",
    "Lower inside guides", "Transfer load to shelf", "Release both jaws",
))


class LoggedRobot(InstrumentedRobot):
    def __init__(self, model, setup):
        super().__init__(model, setup)
        self.reference_center = self.reference_yaw = None

    def solve(self, center, yaw, backoff=0):
        self.reference_center, self.reference_yaw = np.asarray(center).copy(), float(yaw)
        return super().solve(center, yaw, backoff)


class StudyController(CarryAndDock):
    def __init__(self, robot, estimator, evidence, setup, variant, pulse, dropout):
        super().__init__(robot, estimator, evidence, setup, variant["transport"], pulse, dropout)
        self.variant, self.dropout = variant, dropout

    def orientation_dropout_enabled(self):
        return self.dropout

    def orientation_recovery_enabled(self):
        return self.variant["vision_recovery"]

    def apply_shared_trim(self):
        if self.variant["trim"]:
            super().apply_shared_trim()


class StudyEvidence(ControlEvidence):
    def __init__(self, robot, video, pulse):
        super().__init__(robot, video, pulse)
        self.reference_data = mj.MjData(robot.model)

    def record(self, *, rgb, **sample):
        super().record(rgb=rgb, **sample)
        robot = self.robot
        row = self.rows[-1]
        self.reference_data.qpos[:] = robot.data.qpos
        for arm in robot.arms:
            self.reference_data.qpos[arm.qpos] = robot.target[arm.actuators]
        mj.mj_kinematics(robot.model, self.reference_data)
        for name, arm in zip(("left", "right"), robot.arms, strict=True):
            actual = robot.data.site_xpos[arm.site]
            reference = self.reference_data.site_xpos[arm.site]
            row.update({f"{name}_site_{axis}_m": float(value) for axis, value in zip("xyz", actual, strict=True)})
            row.update({f"{name}_target_{axis}_m": float(value) for axis, value in zip("xyz", reference, strict=True)})
            row[f"{name}_tracking_error_mm"] = float(1000 * np.linalg.norm(reference - actual))
        cargo_valid = sample["phase"] in CARGO_TRACK_PHASES and robot.reference_center is not None
        center = robot.reference_center if cargo_valid else (None, None, None)
        truth = robot.data.body("tote")
        row.update({f"cargo_target_{axis}_m": value for axis, value in zip("xyz", center, strict=True)})
        row["cargo_target_error_mm"] = (
            float(1000 * np.linalg.norm(truth.xpos - center)) if cargo_valid else None)
        row["cargo_target_yaw_error_deg"] = (
            abs(float(np.rad2deg(angle_difference(robot.reference_yaw, heading(truth.xmat.reshape(3, 3))))))
            if cargo_valid else None)
        row["tote_truth_tilt_deg"] = float(np.rad2deg(np.arccos(np.clip(truth.xmat[8], -1, 1))))


def duration(events, start_key, end_key):
    if start_key not in events or end_key not in events:
        return None
    return round(events[end_key] - events[start_key], 6)


def run_trial(condition, controller, index, output, *, base_seed, record=False):
    output.mkdir(parents=True, exist_ok=True)
    scenario = PROTOCOL["conditions"][condition]
    variant = PROTOCOL["controllers"][controller]
    setup = sample_trial(base_seed, index)
    payload = CONFIG["random_setup"]["restrained_payload"]
    model = visual_fixture(setup["payload_x_m"], payload["y_m"], payload["mass_kg"])
    if model.vis.quality.shadowsize != PROTOCOL["render"]["shadow_size"]:
        raise ValueError("Renderer no longer matches the locked protocol")
    robot = LoggedRobot(model, setup)
    pulse = ForcePulse(model, setup, scenario["push"])
    video = None
    if record:
        video = cv2.VideoWriter(
            str(output / "transfer.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), PROTOCOL["render"]["fps"], (WIDTH, HEIGHT))
        if not video.isOpened():
            raise RuntimeError("Could not encode experiment video")
    evidence = StudyEvidence(robot, video, pulse)
    reason = None
    try:
        with mj.Renderer(model, width=WIDTH, height=HEIGHT) as renderer:
            estimator = ImagePoseEstimator(renderer, model, robot.data)
            experiment = StudyController(robot, estimator, evidence, setup, variant, pulse, scenario["dropout"])
            try:
                experiment.run()
            except DemoStop as error:
                reason = str(error)
                print(f"Stopped at {experiment.phase}: {reason}", flush=True)
    finally:
        pulse.clear(robot.data)
        if video is not None:
            video.release()

    write_csv(output / "frames.csv", evidence.rows)
    write_csv(output / "control.csv", experiment.steps)
    truth = evidence.final_result(experiment.rack_yaw)
    events = {event["event"]: event["time_s"] for event in experiment.events}
    summary = {
        "condition": condition, "controller": controller, "setup": setup, "settings": variant,
        "scheduled_push": scenario["push"], "scheduled_dropout": scenario["dropout"],
        "push_reached": "push_begin" in events, "dropout_reached": "dropout_begin" in events,
        "applied_pulse_n": pulse.force, "task_completed": reason is None and truth["seated_against_truth"],
        "exit_phase": experiment.phase, "stop_reason": reason, "sim_time_s": round(experiment.time, 6),
        "recovery_pause_s": duration(events, "pause_transport_for_contact_recovery", "resume_after_stable_pinch"),
        "vision_hold_s": duration(events, "hold_begin", "replan_from_reacquired_yaw"),
        "max_translation_trim_mm": max((float(np.hypot(r["correction_x_mm"], r["correction_y_mm"]))
                                       for r in experiment.steps), default=0.0),
        "left_right_retreat_m": experiment.retreat_m, "events": experiment.events,
        "frames": len(evidence.rows), "mujoco": mj.__version__, "numpy": np.__version__,
        "opencv": cv2.__version__, "tuning": TUNING, **truth,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=PROTOCOL["conditions"], required=True)
    parser.add_argument("--controller", choices=PROTOCOL["controllers"], required=True)
    parser.add_argument("--trial", type=int, required=True)
    parser.add_argument("--base-seed", type=int, default=PROTOCOL["base_seed"])
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.output / "summary.json").exists():
        parser.error("output already contains a completed run")
    cv2.setNumThreads(1)
    result = run_trial(args.condition, args.controller, args.trial, args.output,
                       base_seed=args.base_seed, record=args.record)
    return 0 if result["task_completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
