"""Run paired single-cart MuJoCo trials and write camera, sweep and contact logs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import sys

import cv2
import mujoco as mj
import numpy as np

from controller import ObstacleController
from obstacle import SCENES, ObstacleEstimator, SweepGeometry, obstacle_model, obstacle_plan
from cart_scene import CartDriver

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dynamic_stage2.run import TrayEvidence, TrayRobot
from tray_scene import TrayDriver, planned_moves
from experiment import CONFIG, DemoStop, ForcePulse, sample_trial, write_csv
from vision import HEIGHT, WIDTH


MODES = ("ignore", "wait", "detour")
DEFAULT_SEED = 55058


class ContactRobot(TrayRobot):
    def __init__(self, model, setup):
        super().__init__(model, setup)
        self.cart_id = model.body("cart").id
        self.monitored_bodies = self.arm_bodies | {model.body("tote").id}
        self.contact_rows = []

    def step(self):
        super().step()
        for contact in self.data.contact:
            if contact.dist > 0. or min(contact.geom) < 0:
                continue
            g1, g2 = map(int, contact.geom)
            first, second = map(int, self.model.geom_bodyid[[g1, g2]])
            if second == self.cart_id:
                first, second, g1, g2 = second, first, g2, g1
            if first == self.cart_id and second in self.monitored_bodies:
                other = self.model.body(second).name
                self.contact_rows.append({
                    "time_s": round(float(self.data.time), 6), "group": other.split("/")[0],
                    "cart_geom": self.model.geom(g1).name, "other_geom": self.model.geom(g2).name,
                    "penetration_mm": -1000 * float(contact.dist),
                })


class ObstacleEvidence(TrayEvidence):
    def __init__(self, robot, pulse, output, snapshots, cart_driver):
        super().__init__(robot, pulse, output, False)
        self.geometry = SweepGeometry(robot)
        self.driver = cart_driver
        model = robot.model
        self.fixture_pairs = [(int(g), model.geom(name).id) for g in np.unique(self.geometry.cart_geoms)
                              for name in ("shelf", "front_guide", "back_guide")]
        self.save_snapshots = snapshots
        self.current_frame = (None, None)
        self.saved = set()

    def record(self, *, rgb, **sample):
        super().record(rgb=rgb, **sample)
        self.current_frame = ((sample["time_s"], sample["current"]), rgb)
        nearest = self.geometry.distance(self.robot.data)
        x, y, _ = self.driver.pose
        vx, vy, _ = self.driver.velocity
        clearance = min(mj.mj_geomDistance(self.robot.model, self.robot.data, first, second, .18, None)
                        for first, second in self.fixture_pairs)
        self.rows[-1].update(
            cart_fixture_clearance_mm=1000 * clearance, cart_truth_x_m=float(x), cart_truth_y_m=float(y), cart_truth_vx_m_s=float(vx),
            cart_truth_vy_m_s=float(vy), cart_truth_clearance_mm=1000 * nearest.distance_m,
            cart_nearest_truth=nearest.group, cart_contact_count=len(self.robot.contact_rows),
        )

    def snapshot(self, name, rgb, timestamp):
        if not self.save_snapshots or name in self.saved or rgb is None:
            return
        frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cv2.rectangle(frame, (0, 0), (WIDTH, 56), (24, 31, 41), -1)
        cv2.putText(frame, f"{name.replace('_', ' ')}  |  {timestamp:.2f} s", (20, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, .85, (245, 247, 249), 2, cv2.LINE_AA)
        if not cv2.imwrite(str(self.output / f"{name}.png"), frame):
            raise RuntimeError(f"Could not save snapshot {name}")
        self.saved.add(name)


def run_case(job):
    root, seed, index, scene, mode, snapshots = job
    cv2.setNumThreads(1)
    setup = sample_trial(seed, index)
    setup["pick_y_m"] -= .026
    cart_plan = obstacle_plan(seed, index, scene)
    tray_plan = planned_moves("carry" if scene == "mixed" else "stationary", seed, index)
    model = obstacle_model(setup["payload_x_m"], CONFIG["random_setup"]["restrained_payload"]["mass_kg"])
    robot = ContactRobot(model, setup)
    cart_driver = CartDriver(model, robot.data, cart_plan)
    tray_driver = TrayDriver(model, robot.data, tray_plan)
    mj.mj_forward(model, robot.data)
    output = root / scene / mode / f"trial_{index:02d}"
    output.mkdir(parents=True, exist_ok=False)
    pulse = ForcePulse(model, setup, False)
    evidence = ObstacleEvidence(robot, pulse, output, snapshots, cart_driver)
    onset = None
    failure = None

    def elapsed():
        return -1. if onset is None else controller.time - onset

    def advance():
        nonlocal onset
        if onset is None and controller.phase == "Carry above rack":
            onset = controller.time
        cart_driver.apply(robot.data, elapsed())
        tray_driver.step(robot.data, controller.phase)

    def mask_cart():
        return ((scene == "dropout" and .54 <= elapsed() < 1.19)
                or (scene == "blind" and elapsed() >= 0.))

    with mj.Renderer(model, width=WIDTH, height=HEIGHT) as renderer:
        estimator = ObstacleEstimator(renderer, model, robot.data)
        controller = ObstacleController(robot, estimator, evidence, setup, pulse, mode=mode, cart_mask=mask_cart)
        robot.advance_environment = advance
        try:
            controller.run()
        except DemoStop as error:
            failure = str(error)

    truth = evidence.final_result(controller.rack_yaw)
    contacts = robot.contact_rows
    holds = [g for g in controller.gates if g["gate"] in ("cart_hold_end", "cart_hold_interrupted")]
    result = {
        "scene": scene, "mode": mode, "seed": seed, "trial": index,
        "seated": failure is None and truth["seated_against_truth"],
        "collision_free": not contacts,
        "success": failure is None and truth["seated_against_truth"] and not contacts,
        "phase": controller.phase, "failure": failure, "time_s": round(controller.time, 6),
        "carry_start_s": onset, "hold_count": len(holds), "hold_s": sum(g["hold_s"] for g in holds),
        "detours_completed": [g["route"] for g in controller.gates if g["gate"] == "cart_detour_completed"],
        "cart_contact_steps": len({c["time_s"] for c in contacts}),
        "cart_contact_groups": sorted({c["group"] for c in contacts}),
        "max_cart_penetration_mm": max((c["penetration_mm"] for c in contacts), default=0.),
        "min_carry_clearance_mm": min((f["cart_truth_clearance_mm"] for f in evidence.rows
                                       if f["phase"] == "Carry above rack"), default=None),
        "min_cart_fixture_clearance_mm": min(f["cart_fixture_clearance_mm"] for f in evidence.rows),
        "side_camera_measurements": sum(f["cart_camera"] == "side" for f in evidence.rows),
        "tray_moves_reached": tray_driver.completed,
        "tray_replans": sum(g["gate"] == "tray_target_replanned" for g in controller.gates),
        "schedule_cart": [asdict(part) for part in cart_plan],
        "schedule_tray": [asdict(part) for part in tray_plan],
        "setup": setup, "gates": controller.gates, **truth,
    }
    write_csv(output / "frames.csv", evidence.rows)
    write_csv(output / "control.csv", controller.steps)
    write_csv(output / "sweeps.csv", controller.sweeps)
    write_csv(output / "contacts.csv", contacts)
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(scene, mode, index, "pass" if result["success"] else failure or "cart collision/offline seat",
          "hold", round(result["hold_s"], 2), "minimum mm", result["min_carry_clearance_mm"],
          "detours", result["detours_completed"], "contact steps", result["cart_contact_steps"], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--indices", nargs="+", type=int, default=[1])
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=SCENES)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--snapshots", action="store_true")
    args = parser.parse_args()
    jobs = [(args.output, args.seed, index, scene, mode, args.snapshots and index == args.indices[0])
            for scene in args.scenes for index in args.indices for mode in args.modes]
    if args.jobs == 1:
        results = [run_case(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(run_case, jobs))
    keys = ("scene", "mode", "seed", "trial", "success", "seated", "collision_free", "phase", "failure",
            "time_s", "hold_count", "hold_s", "detours_completed", "cart_contact_steps", "cart_contact_groups",
            "min_carry_clearance_mm", "max_cart_penetration_mm", "min_cart_fixture_clearance_mm",
            "side_camera_measurements", "tray_moves_reached", "tray_replans",
            "final_xy_error_mm", "final_yaw_error_deg", "final_tilt_deg")
    write_csv(args.output / "trials.csv", [{key: row[key] for key in keys} for row in results])


if __name__ == "__main__":
    main()
