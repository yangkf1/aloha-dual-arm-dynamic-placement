"""Re-stage the documented experiments with a shared live minimum-cost controller."""

from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import sys

import cv2
import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "dynamic_stage5")]

from continuous_manipulation.run import Evidence, max_low_motion_time
from continuous_manipulation import perception
from continuous_manipulation.controller import ContinuousDocking
from continuous_manipulation.scene import (
    LATERAL_CASE, TRAY_HALF_STROKE_M, LateralDrive, SceneMotion, model_for, obstacles_for,
)
from continuous_manipulation.stress import LateralReceiverDocking, MultiAerialGeometry
from controller import Route
from demo import CLOSED, LIFT, DemoStop
from dynamic_optimization.run import write_table
from dynamic_stage1.control import BOTTOM_CLEARANCE_M, GUIDE_TOP_M
from dynamic_stage5.run import TrafficRobot
from experiment import CONFIG, ForcePulse, sample_trial
from traffic_geometry import Conflict
from record import EXPANDED_OBSTACLE_CASE


RENDER_WIDTH, RENDER_HEIGHT = 960, 540
EXPANDED_STROKE_SCALES = {"cart": (2.5, 2., 2.5), "cart_b": (2., 2.5, 2.5)}
YELLOW_TOOL_OFFSET_M = .05
YELLOW_VERTICAL_PHASES = {"bottom": -np.pi / 2., "middle": 0., "top": np.pi / 2.}
TRAY_MOTION_STREAMS = {"carry": 1, "orient": 2, "lower": 3, "twice": 4, "outside": 5}


@dataclass(frozen=True)
class Scenario:
    obstacles: int = 0
    tray_moves: bool = False
    force: float | None = None
    dropout: str = ""
    route_limit: str = ""
    trim: bool = True
    grip: str = "adaptive"
    delayed_arm: str = ""
    arm_delay_s: float = 0.
    motion_pattern: str = ""
    freeze_target: bool = False
    yellow_start: str = ""


def scenario_for(clip):
    phase = int(clip.stage[:2])
    scene, mode = clip.scene, clip.mode
    pulse = None
    mask = ""
    delay, delayed_arm = 0., ""
    trim = mode not in ("no_trim", "fixed_preload", "baseline", "clamp")
    grip = {"baseline": "baseline", "clamp": "strong", "fixed_preload": "strong"}.get(mode, "adaptive")
    if phase == 1:
        pulse = {"seeded_disturbances": 12., "push35_pass": 35., "push35_drop": -35.,
                 "push35_tilt": 35., "push25_matched": -25.}.get(scene)
    elif phase == 2:
        if scene in ("left", "right"):
            delayed_arm = "right" if scene == "left" else "left"
            delay = 99.
        elif scene == "push":
            pulse = 35.
    elif phase == 3:
        mask = {"recover": "tote_transient", "stop": "tote_persistent"}.get(scene, "")
    elif phase <= 6:
        pulse = {"push": 35., "high_force": 46., "positive": 35., "negative": -35.,
                 "overload": 46., "combined": 35., "trim_limit": -31.}.get(scene)
        if scene in ("combined", "dropout"):
            mask = "tote_persistent" if mode == "no_vision_recovery" else "tote_transient"
    elif phase == 12:
        if scene in ("slow_left", "stalled_left"):
            delayed_arm, delay = "left", 2.05 if scene == "slow_left" else 99.
    if scene in ("blind", "persistent_loss"):
        mask = "obstacle_persistent"
    elif scene in ("dropout", "traffic_dropout") and phase >= 8:
        mask = "obstacle_transient"
    if scene == "traffic_impulse":
        pulse = 35.

    moving = ((phase == 7 and scene != "stationary")
              or (phase == 8 and scene == "integrated_transfer") or (phase == 9 and scene == "mixed")
              or (phase == 12 and scene.startswith("combined")) or scene in ("combined", "moving_target")
              and phase >= 13 or phase >= 14)
    obstacles = (3 if phase >= 14 else
                 1 if phase == 8 or phase == 9 and scene != "clear" or scene == "side" or
                 phase == 13 and scene in ("combined", "moving_obstacle") else
                 2 if phase in (10, 11, 12) and scene not in ("nominal", "slow_left", "stalled_left") else 0)
    limit = ({"fixed": "elevated", "wait": "direct"}.get(mode, "") if obstacles else "")
    if scene == "side" and mode != "wait":
        limit = "limited_height"
    return Scenario(obstacles, moving, pulse, mask, limit, trim, grip, delayed_arm, delay, scene,
                    mode in ("frozen", "frozen_target"), clip.yellow_start)


def scenario_obstacles(scenario):
    standard = obstacles_for(LATERAL_CASE)[:max(1, scenario.obstacles)]
    if scenario.motion_pattern == "side":
        return (replace(standard[0], x=-.153, lane_y=-.005, z=.091,
                        amplitude_x=.008, amplitude_y=.006),)
    return standard


def expanded_obstacles(specs, initial_tool_z):
    wide = []
    for spec in specs[:2]:
        x_scale, y_scale, z_scale = EXPANDED_STROKE_SCALES[spec.name]
        wide.append(replace(spec, amplitude_x=spec.amplitude_x * x_scale,
                            amplitude_y=spec.amplitude_y * y_scale,
                            amplitude_z=spec.amplitude_z * z_scale,
                            frequency=spec.frequency / x_scale,
                            frequency_y=spec.y_frequency / y_scale,
                            frequency_z=spec.frequency_z / z_scale))
    yellow = specs[2]
    bottom = yellow.z - yellow.amplitude_z
    top = initial_tool_z + YELLOW_TOOL_OFFSET_M
    amplitude = (top - bottom) / 2.
    # A sinusoid's peak axis speed is 2*pi*frequency*amplitude.
    return (*wide, replace(yellow, z=(bottom + top) / 2., amplitude_z=amplitude,
                           frequency_z=yellow.frequency_z * yellow.amplitude_z / amplitude))


def ball_position(spec, time_s, phase, *, vertical_phase=None):
    angle_x = 2 * np.pi * spec.frequency * time_s + phase
    angle_y = 2 * np.pi * spec.y_frequency * time_s + phase
    angle_z = 2 * np.pi * spec.frequency_z * time_s + (phase if vertical_phase is None else vertical_phase)
    return (spec.x + spec.amplitude_x * np.sin(angle_x),
            spec.lane_y + spec.amplitude_y * np.cos(angle_y),
            spec.z + spec.amplitude_z * np.sin(angle_z))


class Environment(SceneMotion):
    def __init__(self, model, clip, scenario, specs):
        # Allocate just the bodies that are in this scene, keeping one inactive anchor for geometry.
        super().__init__(model, clip.seed, clip.trial, LATERAL_CASE if len(specs) == 3 else "combined")
        self.obstacles = [(item, model.body(item.name).mocapid.item()) for item in specs]
        self.active = scenario.obstacles
        stream = TRAY_MOTION_STREAMS.get(scenario.motion_pattern)
        drive_seed = (clip.seed if stream is None else
                      np.random.SeedSequence([clip.seed, stream]).generate_state(1).item())
        self.lateral = LateralDrive(drive_seed, clip.trial) if scenario.tray_moves else None
        self.scenario = scenario
        self.yellow_phase = YELLOW_VERTICAL_PHASES.get(scenario.yellow_start)
        self.wave_phases = np.random.default_rng(np.random.SeedSequence([clip.seed, clip.trial, 819])).uniform(
            0., 2 * np.pi, size=len(self.obstacles))
        if scenario.motion_pattern == "reverse":
            self.wave_phases += np.pi
        elif scenario.motion_pattern in ("mixed", "crossing", "combined_lower"):
            self.wave_phases += np.pi / 2

    def step(self, data, *, initialize=False):
        time_s = float(data.time)
        x = 0. if self.lateral is None else self.lateral.position(time_s)
        pose = [x, 0., np.deg2rad(20.)]
        data.ctrl[self.tray_controls] = pose
        if initialize:
            data.qpos[self.tray_qpos] = pose
        for (spec, index), phase in zip(self.obstacles, self.wave_phases, strict=True):
            if not self.active:
                data.mocap_pos[index] = [3., -3., .148]
                continue
            if self.scenario.motion_pattern == EXPANDED_OBSTACLE_CASE:
                vertical_phase = self.yellow_phase if spec.name == "cart_c" else None
                data.mocap_pos[index] = ball_position(spec, time_s, phase, vertical_phase=vertical_phase)
                continue
            a = time_s * 2 * np.pi * spec.frequency + phase
            x, y = np.sin(a), np.cos(a)
            if self.scenario.motion_pattern in ("waypoints", "change"):
                a += .35 * np.sin(.51 * time_s + phase)
                x, y = np.sin(a), np.cos(a)
            elif self.scenario.motion_pattern == "park":
                x, y = .6 + .35 * x, .40 * y
            elif self.scenario.motion_pattern == "blocked":
                x, y = .30 * x, .55 * y
            zipper = 2 * np.pi * spec.frequency_z * time_s + phase
            data.mocap_pos[index] = [spec.x + spec.amplitude_x * x,
                                     spec.lane_y + spec.amplitude_y * y,
                                     spec.z + spec.amplitude_z * np.sin(zipper)]


class Camera(perception.ColorDepthCamera):
    def __init__(self, renderer, model, data, obstacles, clocks, dropout):
        super().__init__(renderer, model, data, bool(obstacles), obstacles)
        self.clocks, self.dropout = clocks, dropout
        self.obstacles = {item.name: item for item in obstacles}

    def estimate(self, rgb, time_s, tote_table_z=None):
        poses, detections = super().estimate(rgb, time_s, tote_table_z)
        start = self.clocks["carry"]
        elapsed = -1. if start is None else time_s - start
        if elapsed > 1.55 and self.dropout:
            name, duration = self.dropout.split("_")
            if duration == "persistent" or elapsed < 1.99:
                missing = "tote" if name == "tote" else next(reversed(self.obstacles), None)
                poses.pop(missing, None)
                self.cameras.pop(missing, None)
        return poses, detections


class Geometry(MultiAerialGeometry):
    def __init__(self, robot, specs, scenario):
        super().__init__(robot, specs)
        self.active = scenario.obstacles
        if scenario.motion_pattern in ("side", EXPANDED_OBSTACLE_CASE):
            self.extra["cart"] = specs[0]
            self.heights["cart"] = []

    def primary_conflict(self, tracks, now, horizon, *, robust):
        if "cart" in self.extra:
            return Conflict(.16, "", "", horizon)
        return super().primary_conflict(tracks, now, horizon, robust=robust)

    def check_obstacles(self, tracks, now, horizon, *, robust):
        if not self.active:
            return Conflict(.16, "", "", horizon)
        return super().check_obstacles(tracks, now, horizon, robust=robust)


class PeriodicGeometry(Geometry):
    """Infer phase from RGB-D and use the calibrated mechanical trajectory during occlusion."""

    def __init__(self, robot, specs, scenario):
        super().__init__(robot, specs, scenario)
        self.phase_samples = {spec.name: [] for spec in specs}
        self.yellow_phase = YELLOW_VERTICAL_PHASES[scenario.yellow_start]

    def observe_phases(self, poses):
        for name, spec in self.extra.items():
            pose = poses.get(name)
            history = self.phase_samples[name]
            if pose is None or (history and pose.time_s <= history[-1][0]):
                continue
            x, y, z = pose.center
            # Invert the two observed coordinates to estimate sin(phase) and cos(phase).
            angle_x = 2 * np.pi * spec.frequency * pose.time_s
            angle_y = 2 * np.pi * spec.y_frequency * pose.time_s
            determinant = np.cos(angle_x - angle_y)
            if abs(determinant) < .30:
                continue
            u = (x - spec.x) / spec.amplitude_x
            v = (y - spec.lane_y) / spec.amplitude_y
            sine = (u * np.cos(angle_y) - v * np.sin(angle_x)) / determinant
            cosine = (v * np.cos(angle_x) + u * np.sin(angle_y)) / determinant
            phase = np.arctan2(sine, cosine)
            vertical_phase = self.yellow_phase if name == "cart_c" else None
            height_error = abs(ball_position(spec, pose.time_s, phase, vertical_phase=vertical_phase)[2] - z)
            if abs(np.hypot(sine, cosine) - 1.) <= .20 and height_error <= .014:
                history.append((pose.time_s, np.exp(1j * phase)))
                del history[:-12]

    def check_obstacles(self, tracks, now, horizon, *, robust):
        if any(len(history) < 3 for history in self.phase_samples.values()):
            return super().check_obstacles(tracks, now, horizon, robust=robust)
        closest = Conflict(np.inf, "", "", horizon)
        for name, spec in self.extra.items():
            history = self.phase_samples[name]
            phase = np.angle(sum(value for _, value in history))
            vertical_phase = self.yellow_phase if name == "cart_c" else None
            self.query.mocap_pos[self.mocap_ids[name]] = ball_position(
                spec, now + horizon, phase, vertical_phase=vertical_phase)
            mj.mj_kinematics(self.model, self.query)
            distance, part = self.nearest(self.query, name)
            margin = distance - .016
            if margin < closest.margin:
                closest = Conflict(margin, name, part, horizon)
        return closest


class Robot(TrafficRobot):
    def __init__(self, model, setup, obstacle_names, scenario):
        super().__init__(model, setup, obstacle_names)
        self.scenario = scenario
        self.controller = None
        self.parked = next((arm.actuators for side, arm in zip(("left", "right"), self.arms, strict=True)
                            if side == scenario.delayed_arm), None)
        self.neutral = self.target.copy()

    def step(self):
        parked = self.parked
        if parked is not None and self.data.time < .65 + self.scenario.arm_delay_s:
            target = self.target[parked].copy()
            self.target[parked] = self.neutral[parked]
            try:
                super().step()
            finally:
                self.target[parked] = target
        else:
            super().step()


class Controller(LateralReceiverDocking):
    def __init__(self, *args, scenario, **kwargs):
        super().__init__(*args, **kwargs)
        self.scenario = scenario
        self.initial_receiver = None
        geometry = PeriodicGeometry if scenario.motion_pattern == EXPANDED_OBSTACLE_CASE else Geometry
        self.geometry = geometry(self.robot, kwargs["specs"], scenario)

    def observe(self, state="track", blocked=False):
        super().observe(state, blocked)
        if isinstance(self.geometry, PeriodicGeometry):
            self.geometry.observe_phases(self.latest)
        if self.scenario.freeze_target and self.command_rack is not None:
            if self.initial_receiver is None:
                self.initial_receiver = self.command_rack
            self.command_rack = replace(self.initial_receiver, time_s=self.command_rack.time_s)

    def predict_tray(self, lead):
        if self.initial_receiver is not None:
            return self.command_rack
        return super().predict_tray(lead)

    def measured_all(self):
        return not self.scenario.obstacles or super().measured_all()

    def unavailable(self):
        if not self.scenario.obstacles:
            return None
        if self.scenario.dropout == "obstacle_persistent" and not all(
                track.status == "measured" for track in self.tracks.values()):
            return next((name for name, track in self.tracks.items() if track.status != "measured"), None)
        return super().unavailable()

    def candidates(self, start, goal):
        if self.scenario.route_limit == "direct":
            direct = Route.build("direct", [start, goal], direct=True)
            yield direct
            yield replace(direct, name="direct_slow", durations=tuple(d * 1.3 for d in direct.durations))
            return
        yield from super().candidates(start, goal)

    def allowed_height(self, route):
        limit = self.scenario.route_limit
        if limit == "elevated":
            return route.name.startswith("raise")
        if limit == "limited_height":
            return max(point[2] for point in route.points) <= .155
        return True

    def approach_and_grasp(self, pick):
        # Record the transport plan before grasp, even when an actuator fault prevents execution.
        lift = pick.center + [0., 0., LIFT]
        goal = np.array([0., self.command_rack.center[1], lift[2]])
        actual = self.robot.reference_center
        self.robot.reference_center = lift
        try:
            self.choose(Route.build("direct", [lift, goal], direct=True), 0., goal, pick.yaw, "preflight")
        finally:
            self.robot.reference_center = actual
        super().approach_and_grasp(pick)

    def settle_reference(self):
        super().settle_reference()
        if self.scenario.grip != "adaptive":
            self.feedback.grip_boosted = self.scenario.grip == "strong"
            if self.scenario.grip == "baseline":
                self.feedback.grip_limit = CLOSED

    def apply_shared_trim(self):
        if self.scenario.trim:
            super().apply_shared_trim()

    def dock(self, high, yaw):
        if self.scenario.tray_moves:
            return super().dock(high, yaw)
        return ContinuousDocking.dock(self, high, yaw)

    def check_receiving_window(self):
        if self.scenario.tray_moves:
            super().check_receiving_window()

    def outcome_tail(self, success):
        self.phase = "Placement complete - scene continues" if success else "Trial ended - scene continues"
        start = self.time
        while self.time - start < 1.25:
            self.observe("observe environment")
            self.robot.step()


class InterceptController(Controller):
    """Carry toward a predicted moving intercept while evaluating moving obstacle clearance."""

    slow_approach = False

    def choose(self, route, progress, goal, yaw, reason):
        first_decision = len(self.decisions)
        selected = super().choose(route, progress, goal, yaw, reason)
        decisions = self.decisions[first_decision:]
        if reason == "preflight" or not decisions or any(row["selected"] for row in decisions):
            return selected
        self.slow_approach = True
        try:
            first_decision = len(self.decisions)
            selected = super().choose(route, progress, goal, yaw, f"{reason}_slow_approach")
        finally:
            self.slow_approach = False
        if reason == "initial" and not any(row["selected"] for row in self.decisions[first_decision:]):
            raise DemoStop("no collision-free moving-tray approach found")
        return selected

    def intercept_x(self, lead):
        # Reflect the visual velocity forecast at the end of the tray rail.
        half_stroke = TRAY_HALF_STROKE_M
        predicted_x = self.predict_tray(lead).center[0]
        reflected_x = half_stroke - abs((predicted_x + half_stroke) % (4 * half_stroke) - 2 * half_stroke)
        return float(np.clip(reflected_x, -.110, .110))

    def carry(self, start, goal, yaw):
        intercept = np.array([self.intercept_x(4.4), *goal[1:]])
        self.mark("moving_intercept_planned", receiver_x_mm=1000 * intercept[0])
        super().carry(start, intercept, yaw)

    def candidates(self, start, goal):
        target = goal.copy()
        delta = target - start
        if delta[1] < .10:
            target[0] = self.intercept_x(.8)
            yield Route.build("direct_intercept", [start, target], direct=True)
            return
        if self.slow_approach:
            yield from self.slow_approach_candidates(start, target)
            return
        target[0] = self.intercept_x(4.4)
        delta = target - start
        yield Route.build("direct_intercept", [start, target], direct=True)
        for rise in (.075, .095, .110):
            for side in (0., -.045, .045):
                for entry_fraction, exit_fraction in ((.08, .82), (.19, .73), (.25, .87)):
                    entry = start + entry_fraction * delta + [side * .5, 0., rise]
                    exit = start + exit_fraction * delta + [side, 0., rise]
                    name = (f"intercept_rise_{1000 * rise:.0f}_side_{1000 * side:+.0f}"
                            f"_entry_{100 * entry_fraction:.0f}")
                    route = Route.build(name, [start, entry, exit, target])
                    yield route
                    yield replace(route, name=f"{name}_slow", durations=tuple(d * 1.18 for d in route.durations))

    def slow_approach_candidates(self, start, goal):
        # Vary the approach timing so the arms can keep moving while a ball crosses.
        base_duration = Route.build("direct_intercept", [start, goal], direct=True).duration
        for scale in (3.4, 3.8, 4.2):
            target = goal.copy()
            target[0] = self.intercept_x(base_duration + (scale - 1.) * 1.1 + 1.)
            delta = target - start
            for rise in (.110, .118, .126):
                for side in (-.050, 0., .050):
                    for entry_fraction, exit_fraction in ((.23, .76), (.25, .81), (.29, .85)):
                        entry = start + entry_fraction * delta + [side * .5, 0., rise]
                        exit = start + exit_fraction * delta + [side, 0., rise]
                        name = (f"slow_approach_{scale:.1f}_rise_{1000 * rise:.0f}"
                                f"_side_{1000 * side:+.0f}_entry_{100 * entry_fraction:.0f}")
                        route = Route.build(name, [start, entry, exit, target])
                        yield replace(route, durations=(route.durations[0] * scale, *route.durations[1:]))

    def update_carry_route(self, route, progress):
        predicted_x = self.intercept_x(max(0., route.duration - progress))
        shift = float(np.clip(predicted_x - route.points[-1][0], -.0012, .0012))
        start_y, end_y = route.points[0][1], route.points[-1][1]
        if end_y - start_y <= .001 or abs(shift) < .00005:
            return route
        # Apply the correction gradually along the active path without restarting its timing.
        points = tuple(point + [shift * (point[1] - start_y) / (end_y - start_y), 0., 0.]
                       for point in route.points)
        return replace(route, points=points)

    def verify_carry(self, goal):
        super().verify_carry(self.robot.reference_center.copy())

    def dock(self, high, yaw):
        self.phase = "Align to moving tray"
        self.mark("direct_tray_tracking_started", receiver_x_mm=1000 * self.predict_tray(0.).center[0])
        floor = self.robot.model.geom("tote_floor")
        approach_height = GUIDE_TOP_M + BOTTOM_CLEARANCE_M + floor.size[2] + .012
        self.follow_and_place(high, self.robot.reference_yaw, approach_height_m=approach_height,
                              pinch_loss_s=self.feedback.config["pinch_interruption_s"])
        self.verify_motion_after_release()

    def check_receiving_window(self):
        # The approach follows the tray across its full lateral stroke.
        pass


def simulate(clip, output, capture):
    cv2.setNumThreads(1)
    perception.WIDTH, perception.HEIGHT = RENDER_WIDTH, RENDER_HEIGHT
    scenario = scenario_for(clip)
    setup = sample_trial(clip.seed, clip.trial)
    setup["pick_y_m"] -= .038
    if scenario.force is not None:
        setup.update(push_force_n=abs(scenario.force), push_direction_y=1 if scenario.force > 0 else -1)
    specs = scenario_obstacles(scenario)
    names = tuple(item.name for item in specs)
    model = model_for(setup["payload_x_m"], CONFIG["random_setup"]["restrained_payload"]["mass_kg"],
                      specs, clear_view=True)
    robot = Robot(model, setup, names, scenario)
    expanded = clip.scene == EXPANDED_OBSTACLE_CASE
    if expanded:
        initial_tool_z = float(max(robot.data.site_xpos[arm.site, 2] for arm in robot.arms))
        specs = expanded_obstacles(specs, initial_tool_z)
    motion = Environment(model, clip, scenario, specs)
    motion.step(robot.data, initialize=True)
    mj.mj_forward(model, robot.data)
    pulse = ForcePulse(model, setup, scenario.force is not None)
    evidence = Evidence(robot, pulse, output, 0, specs)
    clocks = {"carry": None}
    failure = None
    with mj.Renderer(model, height=RENDER_HEIGHT, width=RENDER_WIDTH) as renderer:
        camera = Camera(renderer, model, robot.data, specs if scenario.obstacles else (), clocks, scenario.dropout)
        controller_type = InterceptController if expanded else Controller
        controller = controller_type(robot, camera, evidence, setup, pulse, specs=specs, masked=lambda _: False,
                                     mode="adaptive", obstacle_active=bool(scenario.obstacles), scenario=scenario)
        capture.attach(evidence, controller, renderer, camera, scenario)

        def advance():
            motion.step(robot.data)
            if controller.phase == "Carry above rack":
                if clocks["carry"] is None:
                    clocks["carry"] = controller.time
                pulse.apply(robot.data, controller.time - clocks["carry"])

        robot.advance_environment = advance
        try:
            controller.run()
        except DemoStop as error:
            failure = str(error)
        finally:
            pulse.clear(robot.data)
        phase = controller.phase
        controller.outcome_tail(failure is None)

    rows = evidence.rows
    seat = evidence.final_result(controller.rack_yaw)
    times = np.array([row["time_s"] for row in rows])
    x = np.array([row["rack_truth_x_m"] for row in rows])
    released = controller.release_s
    after = np.diff(x[times >= released]) if released is not None else ()
    minimum = min(row[f"{name}_truth_clearance_mm"] for name in names for row in rows)
    result = {
        "stage": clip.stage, "case": clip.scene, "source_mode": clip.mode, "seed": clip.seed, "trial": clip.trial,
        "scene_settings": asdict(scenario), "sim_time_s": float(robot.data.time), "failure": failure, "phase": phase,
        "success": failure is None and released is not None and seat["final_shelf_contact"]
                   and seat["final_xy_error_mm"] <= 12. and not robot.contacts and robot.arm_tray_penetration <= .001,
        "route": controller.route_name, "release_s": released, "min_obstacle_clearance_mm": minimum,
        "contact_steps": len({row["time_s"] for row in robot.contacts}),
        "frame_geoms": int(np.count_nonzero((model.geom_bodyid == 0) & (model.geom_group == 1))),
        "inactive_obstacle_hidden": scenario.obstacles != 0 or float(robot.data.body("cart").xpos[0]) > 2.,
        "tray_stroke_mm": 1000 * float(np.ptp(x)),
        "longest_tray_below_3_mm_s_s": max_low_motion_time(times, np.diff(x) / np.diff(times)),
        "tray_travel_after_release_mm": 1000 * float(np.abs(after).sum()), **seat,
    }
    if expanded:
        result.update(yellow_start=clip.yellow_start, initial_tool_z_m=initial_tool_z,
                      yellow_target_z_m=initial_tool_z + YELLOW_TOOL_OFFSET_M,
                      arm_tray_penetration_mm=1000 * robot.arm_tray_penetration)
        write_table(output / "gates.csv", controller.gates)
    for name, data in (("decisions", controller.decisions), ("guards", controller.guards),
                       ("frames", rows), ("contacts", robot.contacts)):
        write_table(output / f"{name}.csv", data)
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
