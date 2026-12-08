"""Keep scene setup, visual fault injection, and truth outside the controller."""

from hashlib import sha256

import cv2
import mujoco as mj
import numpy as np

from improvements.controller.live import LiveController
from improvements.controller.sensor_input import MotorFrame, RGBDFrame
from improvements.evaluation.report import write_trial
from improvements.simulation.reference import EXPANDED_OBSTACLE_CASE, UNSEEN_MOTION_CASE, replay

FORECAST_HORIZON_S = .20


def simulate(experiment, output, tracking="kalman", safety="baseline", planner="baseline"):
    cv2.setNumThreads(1)
    clip, scene = experiment.clip, experiment.scene
    stage = experiment.stage
    setup = replay.sample_trial(clip.seed, clip.trial)
    setup["pick_y_m"] -= .038
    specs = replay.scenario_obstacles(scene)
    names = tuple(item.name for item in specs[:scene.obstacles])
    model = replay.model_for(setup["payload_x_m"], replay.CONFIG["random_setup"]["restrained_payload"]["mass_kg"],
                             specs, clear_view=True)
    for side in ("left", "right"):
        model.geom(f"{side}_handle_bar").rgba[:] = [.98, .22, .025, 1.]
    if "cart_c" in names:
        for name in ("front_guide", "back_guide"):
            model.geom(name).matid[:] = -1
            model.geom(name).rgba[:] = [.025, .80, .78, 1.]
    robot = replay.TrafficRobot(model, setup, names)
    tool_height = float(max(robot.data.site_xpos[arm.site, 2] for arm in robot.arms))
    if clip.scene in (EXPANDED_OBSTACLE_CASE, UNSEEN_MOTION_CASE):
        specs = replay.expanded_obstacles(specs, tool_height)
    environment_type = {"fast_target_multi_obstacle": replay.FastReceiverEnvironment,
                        UNSEEN_MOTION_CASE: replay.ValidationEnvironment}.get(clip.scene, replay.Environment)
    environment = environment_type(model, clip, scene, specs)
    tray_disturbance = replay.TrayPerturbation(clip, environment)
    if tray_disturbance.moves:
        environment.lateral = None
    data = robot.data
    environment.step(data, initialize=True)
    mj.mj_forward(model, data)
    robot.advance_environment = lambda: None
    initial_digest = sha256(data.qpos.tobytes() + data.mocap_pos.tobytes()).hexdigest()
    geometry = replay.TrafficGeometry(robot, specs)
    options = mj.MjvOption()
    options.sitegroup[:] = 0
    occluded_body = "tote" if scene.dropout.startswith("tote_") else names[-1] if scene.dropout else None
    hidden_group = 5
    if occluded_body is not None:
        if hidden_group in model.geom_group:
            raise ValueError("Camera fault geometry group is already in use")
        model.geom_group[model.geom_bodyid == model.body(occluded_body).id] = hidden_group
    cameras = (*replay.CAMERAS, "markerless_opposite") if stage >= 16 else replay.CAMERAS
    actuator_indices = np.concatenate([arm.actuators for arm in robot.arms])
    tote = model.body("tote").id
    arm_start = replay.sensors(robot)
    arm_slice = slice(0, 6) if scene.delayed_arm == "left" else slice(6, 12)
    initial = MotorFrame(0., arm_start.position, arm_start.velocity, arm_start.fingers, arm_start.grip_effort)
    rows, hidden_frames = [], []
    next_frame = next_command = 0.
    end = None
    with mj.Renderer(model, height=replay.HEIGHT, width=replay.WIDTH) as renderer:
        calibration = replay.calibrate(renderer, model, data, options, cameras)
        live = LiveController(initial, calibration, experiment.policy,
                              use_obstacles=experiment.use_obstacles, tracking=tracking, safety=safety, planner=planner)
        controller = live.controller
        try:
            while float(data.time) < (38. if stage >= 13 else 32.):
                now = float(data.time)
                since = now - controller.carry_started if controller.carry_started is not None else -1.
                if now >= next_frame - 1e-9:
                    next_frame += 1 / 30
                    hidden = bool(scene.dropout and since >= .86 and (scene.dropout.endswith("persistent") or since < 1.31))
                    options.geomgroup[hidden_group] = not hidden
                    views = replay.render_views(renderer, data, options, cameras)
                    observed = live.observe(RGBDFrame(now, tuple(views)))
                    row = replay.row_at(robot, geometry, names, observed, controller, now)
                    row["camera_fault_active"] = hidden
                    row["rack_truth_y_m"] = float(data.body("rack").xpos[1])
                    forecasts = live.forecasts(now, FORECAST_HORIZON_S)
                    if "tray" in forecasts:
                        center, _, _, spread = forecasts["tray"]
                        row.update(rack_forecast_x_m=center[0], rack_forecast_y_m=center[1],
                                   rack_forecast_spread_mm=1000 * spread)
                    for name in names:
                        forecast = forecasts.get(replay.CART_NAMES[name])
                        if forecast is not None:
                            center, _, _, spread = forecast
                            row.update({f"{name}_forecast_{axis}_m": float(value)
                                        for axis, value in zip("xyz", center, strict=True)})
                            row[f"{name}_forecast_spread_mm"] = 1000 * spread
                    rows.append(row)
                    if hidden:
                        hidden_frames.append(round(now, 6))
                if now >= next_command - 1e-9:
                    next_command += .012
                    sensed = replay.sensors(robot)
                    frame = MotorFrame(now, sensed.position, sensed.velocity, sensed.fingers, sensed.grip_effort)
                    target, robot.grip = live.command(frame)
                    if scene.delayed_arm and now < .36 + scene.arm_delay_s:
                        target = target.copy()
                        target[arm_slice] = initial.position[arm_slice]
                    robot.target[actuator_indices] = target
                if controller.phase in ("Complete", "Protected stop") and end is None:
                    end = now + (3. if stage >= 14 and controller.phase == "Complete" else 1.35)
                if end is not None and now >= end:
                    break
                environment.step(data)
                tray_disturbance.step(data, controller.phase, now - controller.phase_start)
                data.xfrc_applied[tote, 1] = scene.force if scene.force is not None and .92 <= since < 1.05 else 0.
                robot.step()
        finally:
            live.close()
    controller.end_hold(float(data.time))
    return write_trial(output, experiment, robot, live, rows, initial_digest, hidden_frames, tool_height,
                       FORECAST_HORIZON_S, safety, planner)
