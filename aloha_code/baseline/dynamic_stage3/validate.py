"""Validate independent cart motion and multi-object observations on rendered frames."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from cart_scene import (ACCEL_MAX, CART_TAGS, FAMILIES, POSITION_BOX, SPEED_MAX, CartDriver, CartEstimator,
                        cart_model, cart_state, plan_cart)
from cart_track import CartTracker
from check_workspace import set_tote
from experiment import CONFIG, DemoStop, ForcePulse, angle_difference, sample_trial, write_csv
from dynamic_stage2.run import TrayEvidence, TrayRobot
from tray_control import MovingTrayController
from tray_scene import TrayDriver, planned_moves
from vision import HEIGHT, TAG_LAYOUT, WIDTH


FRAME_HZ = 30
HERE = Path(__file__).resolve().parent


def make_setup(seed, index):
    setup = sample_trial(seed, index)
    payload = CONFIG["random_setup"]["restrained_payload"]
    return setup, cart_model(setup["payload_x_m"], payload["mass_kg"])


class CartEvidence:
    def __init__(self, data, driver, drops):
        self.data, self.driver, self.drops = data, driver, drops
        self.tracker = CartTracker()
        self.rows = []

    def observe(self, time_s, measurements, detections, phase, disturbance_time):
        pose = measurements.get("cart")
        suppressed = any(start <= disturbance_time < end for start, end in self.drops)
        tracked = self.tracker.update(time_s, None if suppressed else pose)
        world = self.data.body("cart")
        actual = world.xpos[:2]
        yaw = float(np.arctan2(world.xmat[3], world.xmat[0]))
        speed = self.driver.velocity[:2]
        pos = (None, None) if tracked.position_m is None else tracked.position_m
        vel = (None, None) if tracked.velocity_m_s is None else tracked.velocity_m_s
        ids_ok = all(set(value.tag_ids) <= set(TAG_LAYOUT[name]) for name, value in measurements.items())
        if not ids_ok:
            raise RuntimeError("Marker identities crossed object tracks")
        row = {
            "time_s": round(time_s, 6), "phase": phase, "disturbance_time_s": disturbance_time,
            "detected_ids": " ".join(map(str, sorted(detections))),
            "tote_observed": "tote" in measurements, "tray_observed": "rack" in measurements,
            "cart_raw_observed": pose is not None, "cart_measurement_withheld": suppressed,
            "cart_observed_ids": " ".join(map(str, () if suppressed or pose is None else pose.tag_ids)),
            "cart_status": tracked.status, "cart_source_time_s": tracked.observation_time_s,
            "cart_position_sigma_mm": None if tracked.position_sigma_m is None else 1000 * tracked.position_sigma_m,
            "cart_reprojection_px": tracked.reprojection_px, "cart_est_x_m": pos[0], "cart_est_y_m": pos[1],
            "cart_est_vx_m_s": vel[0], "cart_est_vy_m_s": vel[1],
            "cart_est_yaw_deg": None if tracked.yaw_rad is None else np.rad2deg(tracked.yaw_rad),
            "cart_true_x_m": actual[0], "cart_true_y_m": actual[1], "cart_true_yaw_deg": np.rad2deg(yaw),
            "cart_true_vx_m_s": speed[0], "cart_true_vy_m_s": speed[1],
            "cart_position_error_mm": None if tracked.position_m is None else 1000 * np.linalg.norm(actual - pos),
            "cart_velocity_error_mm_s": None if tracked.velocity_m_s is None else 1000 * np.linalg.norm(speed - vel),
            "cart_yaw_error_deg": None if tracked.yaw_rad is None else abs(
                np.rad2deg(angle_difference(yaw, tracked.yaw_rad))),
        }
        for body, name in (("tote", "tote"), ("rack", "tray")):
            measurement = measurements.get(body)
            center = (None, None, None) if measurement is None else measurement.center
            for axis, value in zip("xyz", center, strict=True):
                row[f"{name}_{axis}_m"] = value
            row[f"{name}_source_time_s"] = None if measurement is None else measurement.time_s
            row[f"{name}_yaw_deg"] = None if measurement is None else np.rad2deg(measurement.yaw)
            row[f"{name}_reprojection_px"] = None if measurement is None else measurement.reprojection_px
            row[f"{name}_marker_ids"] = "" if measurement is None else " ".join(map(str, measurement.tag_ids))
        self.rows.append(row)
        return row

    def summary(self):
        visible = [row for row in self.rows if not row["cart_measurement_withheld"]]
        measured = [row for row in visible if row["cart_status"] == "measured"]
        recovered = []
        for start, end in self.drops:
            during = [row for row in self.rows if start <= row["disturbance_time_s"] < end]
            after = next((row for row in self.rows if row["disturbance_time_s"] >= end
                          and row["cart_status"] == "measured"), None)
            recovered.append({
                "start_s": start, "end_s": end,
                "predicted_frames": sum(row["cart_status"] == "predicted" for row in during),
                "stale_frames": sum(row["cart_status"] == "stale" for row in during),
                "recovered_after_s": None if after is None else float(after["disturbance_time_s"] - end),
            })
        return {
            "frames": len(self.rows), "frames_not_withheld": len(visible), "measured_frames": len(measured),
            "all_three_detected_frames": sum(row["tote_observed"] and row["tray_observed"]
                                             and row["cart_raw_observed"] for row in visible),
            "rejected_cart_updates": self.tracker.rejected_count, "dropout_recovery": recovered,
            "velocity_p95_mm_s": float(np.percentile([row["cart_velocity_error_mm_s"] for row in measured], 95))
            if measured else None,
            "position_p95_mm": float(np.percentile([row["cart_position_error_mm"] for row in measured], 95))
            if measured else None,
            "yaw_p95_deg": float(np.percentile([row["cart_yaw_error_deg"] for row in measured], 95))
            if measured else None,
        }


def draw_snapshot(path, frame, detections, label):
    output = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    for marker, corners in detections.items():
        label_color = (92, 213, 255) if marker in CART_TAGS else (117, 212, 147)
        pixels = np.rint(corners).astype(np.int32)
        cv2.polylines(output, [pixels], True, label_color, 2, cv2.LINE_AA)
        cv2.putText(output, str(marker), tuple(pixels[0] + [0, -7]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, label_color, 2, cv2.LINE_AA)
    cv2.rectangle(output, (0, 0), (WIDTH, 56), (24, 31, 41), -1)
    cv2.putText(output, label, (22, 36), cv2.FONT_HERSHEY_SIMPLEX, .76, (244, 246, 248), 2, cv2.LINE_AA)
    if not cv2.imwrite(str(path), output):
        raise RuntimeError(f"Could not write image: {path}")


def save(output, evidence, plan, info):
    write_csv(output / "observations.csv", evidence.rows)
    summary = {**info, "simulation_plan": [asdict(part) for part in plan], **evidence.summary()}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def check_motion(plan):
    elapsed = np.arange(0, plan[-1].start_s + plan[-1].duration_s, 0.002)
    motion = np.array([cart_state(plan, time) for time in elapsed])
    assert np.all(motion[:, 0, :2] >= POSITION_BOX[:, 0] - 1e-9)
    assert np.all(motion[:, 0, :2] <= POSITION_BOX[:, 1] + 1e-9)
    speed = float(np.max(np.linalg.norm(motion[:, 1, :2], axis=1)))
    acceleration = float(np.max(np.linalg.norm(motion[:, 2, :2], axis=1)))
    assert speed <= SPEED_MAX and acceleration <= ACCEL_MAX
    return speed, acceleration


def isolated(job):
    root, seed, index, family, snapshots = job
    cv2.setNumThreads(1)
    out = root / family / f"trial_{index:02d}"
    out.mkdir(parents=True, exist_ok=False)
    setup, model = make_setup(seed, index)
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    set_tote(model, data, [setup["pick_x_m"], setup["pick_y_m"], .0031], np.deg2rad(setup["pick_yaw_deg"]))
    plan = plan_cart(seed, index, family)
    assert plan == plan_cart(seed, index, family)
    max_speed, max_accel = check_motion(plan)
    moves = [part for part in plan if part.kind == "travel"]
    starts = [part.start_s + part.duration_s * .39 for part in moves[:2]]
    drops = ((starts[0], starts[0] + .13), (starts[1], starts[1] + .52))
    cart = CartDriver(model, data, plan)
    tray = TrayDriver(model, data, planned_moves("carry", seed, index))
    evidence = CartEvidence(data, cart, drops)
    mj.mj_forward(model, data)
    finish = plan[-1].start_s + plan[-1].duration_s + 0.28
    snapshot_at = [round(x * FRAME_HZ) for x in (0.00, starts[0] + .07, starts[1] + .36, starts[1] + .65)]
    with mj.Renderer(model, width=WIDTH, height=HEIGHT) as renderer:
        estimator = CartEstimator(renderer, model, data)
        for index_frame in range(int(finish * FRAME_HZ) + 1):
            elapsed = index_frame / FRAME_HZ
            data.time = elapsed
            cart.apply(data, elapsed)
            tray.step(data, "Carry above rack")
            mj.mj_forward(model, data)
            frame = estimator.frame(data)
            poses, tags = estimator.estimate(frame, elapsed, .0031)
            row = evidence.observe(elapsed, poses, tags, "kinematic sensing check", elapsed)
            if snapshots and index_frame in snapshot_at:
                draw_snapshot(out / f"frame_{index_frame:04d}.png", frame, tags,
                              f"Cart {row['cart_status']} | {elapsed:.2f} s | marker IDs 10, 11")
    result = save(out, evidence, plan, {
        "kind": family, "seed": seed, "trial": index, "max_cart_speed_m_s": max_speed,
        "max_cart_accel_m_s2": max_accel, "tray_moves_finished": tray.completed,
    })
    print(family, index, result["measured_frames"], result["frames_not_withheld"],
          f"xy P95 {result['position_p95_mm']:.1f} mm", flush=True)
    return result


class CartTransferEvidence(TrayEvidence):
    def __init__(self, robot, pulse, output, cart, clock):
        super().__init__(robot, pulse, output, False)
        self.cart_evidence = CartEvidence(robot.data, cart, ())
        self.clock = clock
        self.carry_snapshot_saved = False

    def record(self, *, rgb, **sample):
        super().record(rgb=rgb, **sample)
        time_s = sample["time_s"]
        phase = sample["phase"]
        self.cart_evidence.observe(time_s, sample["current"], sample["detection_ids"], phase, self.clock(time_s))
        if (not self.carry_snapshot_saved and phase == "Carry above rack" and rgb is not None
                and np.linalg.norm(self.cart_evidence.driver.velocity[:2]) > .10):
            draw_snapshot(self.output / "integrated_cart.png", rgb, sample["detection_ids"],
                          f"Carry: tote, tray and moving cart | {time_s:.2f} s")
            self.carry_snapshot_saved = True


def integrated(output, index):
    cv2.setNumThreads(1)
    output.mkdir(parents=True, exist_ok=False)
    seed = 35058
    setup, model = make_setup(seed, index)
    robot = TrayRobot(model, setup)
    plan = plan_cart(seed, index, "lane")
    cart = CartDriver(model, robot.data, plan)
    tray = TrayDriver(model, robot.data, planned_moves("carry", seed, index))
    pulse = ForcePulse(model, setup, False)
    mj.mj_forward(model, robot.data)
    start = None
    cart_collisions = 0
    cart_id = model.body("cart").id
    observed_bodies = robot.arm_bodies | {model.body("tote").id, robot.rack_id}

    def clock(now):
        return -1.0 if start is None else now - start

    def environment():
        nonlocal start, cart_collisions
        if start is None and controller.phase == "Carry above rack":
            start = float(robot.data.time)
        cart.apply(robot.data, clock(robot.data.time))
        tray.step(robot.data, controller.phase)
        for contact in robot.data.contact:
            bodies = set(model.geom_bodyid[contact.geom])
            if contact.dist < -0.0005 and cart_id in bodies and bodies & observed_bodies:
                cart_collisions += 1

    evidence = CartTransferEvidence(robot, pulse, output, cart, clock)
    failure = None
    with mj.Renderer(model, width=WIDTH, height=HEIGHT) as renderer:
        estimator = CartEstimator(renderer, model, robot.data)
        controller = MovingTrayController(robot, estimator, evidence, setup, pulse, adaptive=True)
        robot.advance_environment = environment
        try:
            controller.run()
        except DemoStop as error:
            failure = str(error)
    write_csv(output / "transfer_frames.csv", evidence.rows)
    truth = evidence.final_result(controller.rack_yaw)
    return save(output, evidence.cart_evidence, plan, {
        "kind": "integration", "seed": seed, "trial": index, "events": controller.events, "failure": failure,
        "completed": failure is None and truth["seated_against_truth"], "cart_contact_samples": cart_collisions,
        "tray_moves_finished": tray.completed, **truth,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=45058)
    parser.add_argument("--trials", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--families", choices=FAMILIES, nargs="+", default=FAMILIES)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--integration", type=int, help="run one live transfer instead of isolated tracking")
    parser.add_argument("--snapshots", action="store_true")
    args = parser.parse_args()
    if args.integration is not None:
        result = integrated(args.output, args.integration)
        print(json.dumps(result, indent=2))
        return 0 if result["completed"] and not result["cart_contact_samples"] else 1
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = [(args.output, args.seed, i, family, args.snapshots)
            for family in args.families for i in args.trials]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(isolated, jobs))
    fields = ("kind", "seed", "trial", "max_cart_speed_m_s", "max_cart_accel_m_s2", "frames",
              "frames_not_withheld", "measured_frames", "all_three_detected_frames", "position_p95_mm",
              "velocity_p95_mm_s", "yaw_p95_deg", "rejected_cart_updates")
    write_csv(args.output / "trials.csv", [{field: row[field] for field in fields} for row in results])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
