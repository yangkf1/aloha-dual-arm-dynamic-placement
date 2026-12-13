"""Simulate and score a controller with isolated camera and motor inputs."""

from dataclasses import asdict
import json
from statistics import median

import cv2
import mujoco as mj
import numpy as np

from renewed import (
    CONFIG, Environment, TrafficRobot, expanded_obstacles, model_for, sample_trial, scenario_for, scenario_obstacles,
    write_table,
)
from tray_scene import planned_moves
from traffic_geometry import TrafficGeometry
from visual_control import Controller, Motors, Policy
from visual_validation_scene import FastReceiverEnvironment, ValidationEnvironment
from record import EXPANDED_OBSTACLE_CASE, UNSEEN_MOTION_CASE
from visual_perception import Observer, angle_delta

PROTOCOL = "rgbd_motor_v1"
CAMERAS = ("markerless_camera", "markerless_oblique")
WIDTH, HEIGHT = 640, 360
CART_NAMES = {"cart": "purple", "cart_b": "red", "cart_c": "yellow"}


class TrayPerturbation:
    """Apply the stage-seven environmental events without exposing their schedule."""

    def __init__(self, clip, environment):
        stage = int(clip.stage[:2])
        case = clip.scene
        if stage == 12 and case.startswith("combined_"):
            case = case.split("_", 1)[1]
        self.moves = planned_moves(case, clip.seed, clip.trial) if stage == 7 or (
            stage == 12 and case in ("carry", "lower")
        ) else ()
        self.controls = environment.tray_controls
        self.pose = np.array([0., 0., np.deg2rad(20.)])
        self.initial = self.pose.copy()
        self.began = None
        self.events = []
        self.index = 0

    def step(self, data, phase, elapsed):
        if not self.moves:
            return
        if self.index < len(self.moves):
            move = self.moves[self.index]
            phase_matches = phase == ("Carry and avoid" if move.phase == "Carry above rack" else "Align and lower")
            onset = .10 if move.phase == "Orient above guides" else move.onset_s
            if self.began is None and phase_matches and elapsed >= onset:
                self.began = float(data.time)
                self.initial = self.pose.copy()
                self.events.append({"time_s": self.began, "phase": phase, "target_shift_mm": 1000 * move.end_x_m})
            if self.began is not None:
                progress = min(1., (data.time - self.began) / move.duration_s)
                blend = progress**2 * (3. - 2. * progress)
                end = np.array([move.end_x_m, 0., np.deg2rad(move.end_yaw_deg)])
                self.pose = self.initial + (end - self.initial) * blend
                if progress >= 1.:
                    self.index += 1
                    self.began = None
        data.ctrl[self.controls] = self.pose


def sensors(robot):
    data = robot.data
    return Motors(
        np.concatenate([data.qpos[arm.qpos] for arm in robot.arms]),
        np.concatenate([data.qvel[arm.dof] for arm in robot.arms]),
        np.concatenate([data.qpos[arm.fingers] for arm in robot.arms]),
        np.array([data.actuator_force[arm.grip_actuator] for arm in robot.arms]),
    )


def calibrate(renderer, model, data, options, cameras=CAMERAS):
    calibrations = []
    for name in cameras:
        renderer.update_scene(data, camera=name, scene_option=options)
        optic = renderer.scene.camera[0]
        focal = HEIGHT * optic.frustum_near / (optic.frustum_top - optic.frustum_bottom)
        index = model.camera(name).id
        x = (np.arange(WIDTH) - (WIDTH - 1) / 2) / focal
        y = (np.arange(HEIGHT) - (HEIGHT - 1) / 2) / focal
        calibrations.append((x, y, data.cam_xpos[index].copy(), data.cam_xmat[index].reshape(3, 3).copy()))
    return calibrations


def render_views(renderer, data, options, cameras=CAMERAS):
    result = []
    for camera in cameras:
        renderer.update_scene(data, camera=camera, scene_option=options)
        rgb = renderer.render()
        renderer.enable_depth_rendering()
        try:
            depth = renderer.render()
        finally:
            renderer.disable_depth_rendering()
        result.append((rgb, depth))
    return result


def row_at(robot, geometry, names, observed, controller, now):
    data = robot.data
    tote, rack = data.body("tote"), data.body("rack")
    target = data.site("rack_target").xpos
    delta = tote.xpos - target
    yaw = np.arctan2(tote.xmat[3], tote.xmat[0])
    target_yaw = np.arctan2(rack.xmat[3], rack.xmat[0])
    result = {
        "time_s": round(now, 6), "phase": controller.phase,
        "motion_state": controller.route_name,
        "relative_xy_mm": 1000 * np.linalg.norm(delta[:2]),
        "relative_z_mm": 1000 * abs(delta[2]),
        "relative_yaw_deg": abs(np.rad2deg(angle_delta(yaw, target_yaw))),
        "rack_truth_x_m": float(rack.xpos[0]),
        "tote_truth_x_m": float(tote.xpos[0]),
        "tote_truth_y_m": float(tote.xpos[1]),
        "tote_truth_z_m": float(tote.xpos[2]),
    }
    for key, position in (("box", tote.xpos), ("tray", rack.xpos)):
        item = observed.get(key)
        result[f"{key}_visible"] = item is not None
        if item is not None:
            result[f"{key}_xy_error_mm"] = 1000 * np.linalg.norm(position[:2] - item.center[:2])
    for name in names:
        position = data.body(name).xpos
        item = observed.get(CART_NAMES[name])
        result.update({f"{name}_truth_{axis}_m": float(p) for axis, p in zip("xyz", position, strict=True)})
        result[f"{name}_truth_clearance_mm"] = 1000 * geometry.nearest(data, name)[0]
        result[f"{name}_visible"] = item is not None
        if item is not None:
            result[f"{name}_error_mm"] = 1000 * np.linalg.norm(position - item.center)
    return result


def simulate(clip, output, encoder=None):
    cv2.setNumThreads(1)
    scenario = scenario_for(clip)
    stage = int(clip.stage[:2])
    config = sample_trial(clip.seed, clip.trial)
    config["pick_y_m"] -= .038
    specs = scenario_obstacles(scenario)
    names = tuple(item.name for item in specs[:scenario.obstacles])
    model = model_for(config["payload_x_m"], CONFIG["random_setup"]["restrained_payload"]["mass_kg"],
                      specs, clear_view=True)
    for side in ("left", "right"):
        model.geom(f"{side}_handle_bar").rgba[:] = [.98, .22, .025, 1.]
    if "cart_c" in names:
        for name in ("front_guide", "back_guide"):
            geom = model.geom(name)
            geom.matid[:] = -1
            geom.rgba[:] = [.025, .80, .78, 1.]
    robot = TrafficRobot(model, config, names)
    if clip.scene in (EXPANDED_OBSTACLE_CASE, UNSEEN_MOTION_CASE):
        tool_height = float(max(robot.data.site_xpos[arm.site, 2] for arm in robot.arms))
        specs = expanded_obstacles(specs, tool_height)
    environment_class = {
        "fast_target_multi_obstacle": FastReceiverEnvironment,
        UNSEEN_MOTION_CASE: ValidationEnvironment,
    }.get(clip.scene, Environment)
    environment = environment_class(model, clip, scenario, specs)
    tray_disturbance = TrayPerturbation(clip, environment)
    if tray_disturbance.moves:
        environment.lateral = None
    environment.step(robot.data, initialize=True)
    mj.mj_forward(model, robot.data)
    robot.advance_environment = lambda: None
    options = mj.MjvOption()
    options.sitegroup[:] = 0
    initial_motors = sensors(robot)
    controller = Controller(initial_motors, Policy(
        trim=scenario.trim, grip=scenario.grip, freeze_target=scenario.freeze_target,
        recover_vision=clip.mode != "no_vision_recovery", detour=scenario.route_limit != "direct",
        fixed_approach=clip.mode == "locked", elevated_carry=scenario.route_limit == "elevated",
        low_clearance=scenario.route_limit == "limited_height", flight_guard=stage >= 13,
    ))
    truth_query = TrafficGeometry(robot, specs)
    rows = []
    next_frame = next_command = 0.
    end = None
    actuator_indices = np.concatenate([arm.actuators for arm in robot.arms])
    contact_steps = 0
    with mj.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
        extra = ("markerless_opposite",) if stage >= 16 else ()
        observer = Observer(calibrate(renderer, model, robot.data, options, (*CAMERAS, *extra)))
        while float(robot.data.time) < (38. if stage >= 13 else 32.):
            now = float(robot.data.time)
            if now >= next_frame - 1e-9:
                next_frame += 1 / 30
                views = render_views(renderer, robot.data, options)
                observed = observer.measure(views)
                if extra and (len(observed) < 5 or not all(name in observed for name in controller.tracks)):
                    additional = render_views(renderer, robot.data, options, extra)
                    observed.update(observer.measure([*views, *additional]))
                since = (now - controller.carry_started) if controller.carry_started is not None else -1.
                if scenario.dropout and since >= .86:
                    name, duration = scenario.dropout.split("_")
                    if duration == "persistent" or since < 1.31:
                        observed.pop("box" if name == "tote" else CART_NAMES[names[-1]], None)
                controller.observe(now, observed)
                rows.append(row_at(robot, truth_query, names, observed, controller, now))
                if encoder is not None and len(rows) % 2 == 1:
                    renderer.update_scene(robot.data, camera="lateral_demo", scene_option=options)
                    side = renderer.render()
                    renderer.update_scene(robot.data, camera="lateral_end", scene_option=options)
                    end_view = renderer.render()
                    detail = f"RGB-D | {controller.route_name} | box {'seen' if 'box' in observed else 'unseen'}"
                    yellow = observed.get("yellow")
                    yellow_mm = None if yellow is None else 1000 * yellow.center[2]
                    encoder.frame(side, now, controller.phase, detail, views[0][0], yellow_mm, end_view)
            if now >= next_command - 1e-9:
                next_command += .012
                target, robot.grip = controller.command(now, sensors(robot))
                if scenario.delayed_arm and now < .36 + scenario.arm_delay_s:
                    selected = 0 if scenario.delayed_arm == "left" else 1
                    target = target.copy()
                    arm_slice = slice(6 * selected, 6 * (selected + 1))
                    target[arm_slice] = initial_motors.position[arm_slice]
                robot.target[actuator_indices] = target
            if controller.phase in ("Complete", "Protected stop") and end is None:
                end = now + (3.0 if stage >= 14 and controller.phase == "Complete" else 1.35)
            if end is not None and now >= end:
                break
            environment.step(robot.data)
            tray_disturbance.step(robot.data, controller.phase, now - controller.phase_start)
            since = (now - controller.carry_started) if controller.carry_started is not None else -1.
            body = model.body("tote").id
            robot.data.xfrc_applied[body, 1] = scenario.force if scenario.force is not None and .92 <= since < 1.05 else 0.
            before = len(robot.contacts)
            robot.step()
            contact_steps += len(robot.contacts) > before
    controller.close()
    failure = controller.failure
    if controller.phase not in ("Complete", "Protected stop"):
        failure = "simulation execution budget reached"
    phase = controller.phase
    seat = rows[-1]
    body = robot.data.body("tote")
    shelf_contact = robot.shelf().normal_n > .5
    pad_contact = list(robot.wrists().touches)
    failure = failure or ("obstacle contact" if contact_steps else None)
    placement = seat["relative_xy_mm"] <= 12. and seat["relative_z_mm"] <= 6. and seat["relative_yaw_deg"] <= 5.
    success = phase == "Complete" and placement and shelf_contact and not any(pad_contact) and failure is None
    if not success and failure is None:
        failure = "independent placement check failed"
    if controller.hold_start is not None:
        controller.end_hold(now)
    min_clearance = min((r[f"{name}_truth_clearance_mm"] for r in rows for name in names), default=None)
    position = np.array([r["rack_truth_x_m"] for r in rows])
    after = [r["rack_truth_x_m"] for r in rows if controller.release_s is not None
             and r["time_s"] >= controller.release_s]
    valid_box = [r["box_xy_error_mm"] for r in rows if "box_xy_error_mm" in r]
    valid_tray = [r["tray_xy_error_mm"] for r in rows if "tray_xy_error_mm" in r]
    result = {
        "protocol": PROTOCOL, "stage": clip.stage, "case": clip.scene, "source_mode": clip.mode,
        "seed": clip.seed, "trial": clip.trial, "scene_settings": asdict(scenario),
        "sim_time_s": now, "success": bool(success), "failure": failure, "phase": phase,
        "release_s": controller.release_s, "route": controller.route_name, "contact_steps": contact_steps,
        "min_obstacle_clearance_mm": min_clearance, "final_shelf_contact": shelf_contact,
        "final_pad_contact": pad_contact, "final_xy_error_mm": seat["relative_xy_mm"],
        "final_yaw_error_deg": seat["relative_yaw_deg"],
        "final_tilt_deg": float(np.rad2deg(np.arccos(np.clip(body.xmat[8], -1., 1.)))),
        "tray_stroke_mm": float(1000 * np.ptp(position)),
        "tray_travel_after_release_mm": float(1000 * np.abs(np.diff(after)).sum()),
        "box_xy_measurement_median_mm": median(valid_box) if valid_box else None,
        "tray_xy_measurement_median_mm": median(valid_tray) if valid_tray else None,
        "carry_holds": len(controller.holds),
        "carry_hold_s": sum(item["duration_s"] for item in controller.holds),
        "planning_deadline_misses": controller.deadline_misses,
        "fixture_move_events": len(tray_disturbance.events),
        "obstacle_visual_coverage": {name: sum(row[f"{name}_visible"] for row in rows) / len(rows) for name in names},
        "planning_p95_ms": float(np.quantile(controller.planning_ms, .95)) if controller.planning_ms else None,
        "controller_inputs": ["RGB-D", "joint_position", "joint_velocity", "jaw_encoder", "grip_motor_effort"],
        "truth_source": "independent simulation scorer",
    }
    if clip.scene in (EXPANDED_OBSTACLE_CASE, UNSEEN_MOTION_CASE):
        heights = np.array([row["cart_c_truth_z_m"] for row in rows])
        result.update(yellow_start=clip.yellow_start, initial_tool_z_m=tool_height,
                      yellow_initial_z_mm=1000 * float(heights[0]),
                      yellow_max_z_mm=1000 * float(heights.max()),
                      yellow_vertical_travel_mm=1000 * float(np.ptp(heights)))
    for name, data in (("decisions", controller.decisions), ("guards", controller.holds),
                       ("frames", rows), ("contacts", robot.contacts), ("gates", controller.events),
                       ("tray_events", tray_disturbance.events)):
        write_table(output / f"{name}.csv", data)
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
