"""Compare fixed and adaptive obstacle avoidance with two tracked carts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import combinations
import json
from pathlib import Path

import cv2
import mujoco as mj

from traffic_scene import SCENES, TrafficCamera, TrafficDriver, cart_specs, traffic_model, traffic_plans
from traffic_geometry import TrafficGeometry
from planner import TrafficController
from dynamic_stage2.run import TrayEvidence, TrayRobot
from dynamic_stage4.run import ObstacleEvidence
from tray_scene import TrayDriver
from experiment import CONFIG, DemoStop, ForcePulse, sample_trial, write_csv
from vision import HEIGHT, WIDTH


MODES = ("wait", "fixed", "adaptive")
DEFAULT_SEED = 85058


class TrafficRobot(TrayRobot):
    def __init__(self, model, setup, names):
        super().__init__(model, setup)
        self.obstacle_bodies = {model.body(name).id: name for name in names}
        self.monitored = self.arm_bodies | {model.body("tote").id}
        self.contacts = []

    def step(self):
        super().step()
        for contact in self.data.contact:
            if contact.dist > 0. or min(contact.geom) < 0:
                continue
            a, b = (int(self.model.geom_bodyid[geom]) for geom in contact.geom)
            if a not in self.obstacle_bodies:
                a, b = b, a
            if a in self.obstacle_bodies and b in self.monitored:
                member = self.model.body(b).name.split("/")[0]
                self.contacts.append({"time_s": round(float(self.data.time), 6),
                                      "obstacle": self.obstacle_bodies[a], "member": member,
                                      "penetration_mm": -1000 * float(contact.dist)})


class TrafficEvidence(TrayEvidence):
    snapshot = ObstacleEvidence.snapshot

    def __init__(self, robot, pulse, output, snapshots, traffic, specs, *, phase_snapshots=False):
        super().__init__(robot, pulse, output, False)
        self.driver = traffic
        self.save_snapshots = snapshots
        self.phase_snapshots = phase_snapshots
        self.saved = set()
        self.current_frame = (None, None)
        self.geometry = TrafficGeometry(robot, specs)
        fixtures = [robot.model.geom(name).id for name in ("front_guide", "back_guide", "shelf")]
        self.fixture_pairs = [(g, h) for groups in self.geometry.obstacles.values() for g in groups for h in fixtures]
        self.cart_pairs = [(g, h) for a, b in combinations(self.geometry.obstacles.values(), 2) for g in a for h in b]

    def record(self, *, rgb, **sample):
        super().record(rgb=rgb, **sample)
        model, data = self.robot.model, self.robot.data
        self.current_frame = ((sample["time_s"], sample["current"]), rgb)
        row = self.rows[-1]
        if self.phase_snapshots:
            phase = sample["phase"].lower().replace(" ", "_")
            self.snapshot(f"phase_{phase}", rgb, sample["time_s"])
        for name, (position, velocity) in self.driver.states.items():
            clearance, group = self.geometry.nearest(data, name)
            row.update({f"{name}_truth_{field}": float(value) for field, value in
                        zip(("x_m", "y_m", "vx_m_s", "vy_m_s", "clearance_mm"),
                            (*position[:2], *velocity[:2], 1000 * clearance), strict=True)})
            row[f"{name}_truth_nearest"] = group
        row["cart_fixture_clearance_mm"] = 1000 * min(
            mj.mj_geomDistance(model, data, a, b, .18, None) for a, b in self.fixture_pairs)
        row["cart_cart_clearance_mm"] = 1000 * min(
            (mj.mj_geomDistance(model, data, a, b, .18, None) for a, b in self.cart_pairs), default=.18)


def run_case(job, *, sensor_windows=None, impulse=False, phase_snapshots=False):
    output, seed, index, scene, mode, snapshots = job
    cv2.setNumThreads(1)
    path = output / scene / mode / f"trial_{index:02d}"
    path.mkdir(parents=True, exist_ok=False)
    setup = sample_trial(seed, index)
    setup["pick_y_m"] -= .038
    specs = cart_specs(scene)
    schedules = traffic_plans(seed, index, scene, specs)
    model = traffic_model(setup["payload_x_m"], CONFIG["random_setup"]["restrained_payload"]["mass_kg"], specs)
    robot = TrafficRobot(model, setup, tuple(schedules))
    traffic = TrafficDriver(model, robot.data, schedules)
    tray = TrayDriver(model, robot.data, [])
    mj.mj_forward(model, robot.data)
    pulse = ForcePulse(model, setup, impulse)
    evidence = TrafficEvidence(robot, pulse, path, snapshots, traffic, specs, phase_snapshots=phase_snapshots)
    carry_onset = failure = None

    def elapsed():
        return -1. if carry_onset is None else controller.time - carry_onset

    def advance():
        nonlocal carry_onset
        if carry_onset is None and controller.phase == "Carry above rack":
            carry_onset = controller.time
        traffic.apply(robot.data, elapsed())
        if impulse:
            pulse.apply(robot.data, elapsed())
        tray.step(robot.data, controller.phase)

    def masked(name):
        if sensor_windows is not None:
            return any(name == obstacle and begin <= elapsed() < end
                       for obstacle, begin, end in sensor_windows)
        return name == "cart_b" and ((scene == "dropout" and .52 <= elapsed() < 1.17)
                                     or (scene == "blind" and elapsed() >= 0.))

    with mj.Renderer(model, width=WIDTH, height=HEIGHT) as renderer:
        camera = TrafficCamera(renderer, model, robot.data, specs)
        controller = TrafficController(robot, camera, evidence, setup, pulse, mode=mode, specs=specs, masked=masked)
        robot.advance_environment = advance
        try:
            controller.run()
        except DemoStop as error:
            failure = str(error)
        finally:
            pulse.clear(robot.data)

    seat = evidence.final_result(controller.rack_yaw)
    frames = [row for row in evidence.rows if row["phase"] == "Carry above rack"]
    holds = [g["seconds"] for g in controller.gates if g["gate"] in ("traffic_hold_end", "traffic_hold_interrupted")]
    minimum = {name: min((r[f"{name}_truth_clearance_mm"] for r in frames), default=None) for name in schedules}
    geometry_clear = min(r["cart_cart_clearance_mm"] for r in evidence.rows) > 0
    geometry_clear &= min(r["cart_fixture_clearance_mm"] for r in evidence.rows) > 0
    result = {
        "scene": scene, "strategy": mode, "seed": seed, "trial": index,
        "success": failure is None and seat["seated_against_truth"] and not robot.contacts and geometry_clear,
        "seated": failure is None and seat["seated_against_truth"], "phase": controller.phase, "failure": failure,
        "time_s": round(controller.time, 6), "carry_start_s": carry_onset, "hold_s": sum(holds),
        "cart_contact_steps": len({r["time_s"] for r in robot.contacts}),
        "contact_obstacles": sorted({r["obstacle"] for r in robot.contacts}),
        "cart_cart_min_clearance_mm": min(row["cart_cart_clearance_mm"] for row in evidence.rows),
        "cart_fixture_min_clearance_mm": min(row["cart_fixture_clearance_mm"] for row in evidence.rows),
        "min_robot_clearance_mm": minimum,
        "switches": [g for g in controller.gates if g["gate"] == "traffic_route_switch"],
        "carried_routes": [g["route"] for g in controller.gates if g["gate"] == "traffic_route_finished"],
        "obstacle_schedules": {name: [asdict(part) for part in schedule] for name, schedule in schedules.items()},
        "obstacles": [asdict(spec) for spec in specs],
        "setup": setup, "gates": controller.gates, **seat,
    }
    for name, rows in (("frames", evidence.rows), ("control", controller.steps), ("contacts", robot.contacts),
                       ("decisions", controller.decisions), ("guards", controller.guards)):
        write_csv(path / f"{name}.csv", rows)
    (path / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(scene, mode, index, "pass" if result["success"] else failure or "contact/seat check",
          "hold", round(result["hold_s"], 3), "routes", result["carried_routes"],
          "switches", len(result["switches"]), "contacts", result["cart_contact_steps"],
          "environment mm", round(result["cart_cart_min_clearance_mm"], 2),
          round(result["cart_fixture_min_clearance_mm"], 2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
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
        results = list(map(run_case, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(run_case, jobs))
    keys = ("scene", "strategy", "seed", "trial", "success", "seated", "failure", "time_s", "hold_s",
            "cart_contact_steps", "cart_cart_min_clearance_mm", "cart_fixture_min_clearance_mm",
            "carried_routes", "final_xy_error_mm", "final_yaw_error_deg", "final_tilt_deg")
    write_csv(args.output / "trials.csv", [{key: trial[key] for key in keys} for trial in results])


if __name__ == "__main__":
    main()
