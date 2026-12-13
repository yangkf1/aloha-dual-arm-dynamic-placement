"""Score replay results from simulation truth and verify controlled comparisons."""

from dataclasses import asdict
import json
from math import dist

import numpy as np

from improvements.simulation.reference import EXPANDED_OBSTACLE_CASE, UNSEEN_MOTION_CASE, replay
from remake import audit_visual


def tracking_metrics(rows, names, horizon_s):
    times = np.array([row["time_s"] for row in rows])
    shifted = np.searchsorted(times, times + horizon_s - .008)
    result = {}
    for name in ("rack", *names):
        axes = "xy" if name == "rack" else "xyz"
        measurement_key = "tray_xy_error_mm" if name == "rack" else f"{name}_error_mm"
        measurement = [row[measurement_key] for row in rows if measurement_key in row]
        forecast = [1000 * dist([row[f"{name}_forecast_{axis}_m"] for axis in axes],
                                [rows[index][f"{name}_truth_{axis}_m"] for axis in axes])
                    for row, index in zip(rows, shifted, strict=True)
                    if index < len(rows) and f"{name}_forecast_x_m" in row]
        result[name] = {
            "measurements": len(measurement), "measurement_over_50_mm": sum(value > 50. for value in map(float, measurement)),
            "measurement_p95_mm": float(np.quantile(measurement, .95)) if measurement else None,
            "forecasts": len(forecast), "forecast_p95_mm": float(np.quantile(forecast, .95)) if forecast else None,
        }
    return result


def write_trial(output, experiment, robot, live, rows, initial_state_digest, hidden_frames, tool_height, horizon_s,
                safety, planner):
    clip = experiment.clip
    controller = live.controller
    final = rows[-1]
    shelf_contact = robot.shelf().normal_n > .5
    pad_contact = list(robot.wrists().touches)
    contact_steps = len({contact["time_s"] for contact in robot.contacts})
    seated = (final["relative_xy_mm"] <= 12. and final["relative_z_mm"] <= 6.
              and final["relative_yaw_deg"] <= 5. and shelf_contact and not any(pad_contact))
    failure = controller.failure
    if controller.phase not in ("Complete", "Protected stop"):
        failure = "simulation execution budget reached"
    if failure is None and contact_steps:
        failure = "obstacle contact"
    if failure is None and (not seated or controller.phase != "Complete"):
        failure = "independent placement check failed"

    result = {
        "protocol": "rgbd_motor_v2", "clip": clip.key, "stage": clip.stage, "case": clip.scene,
        "source_mode": clip.mode, "seed": clip.seed, "trial": clip.trial,
        "initial_state_sha256": initial_state_digest, "scene_settings": asdict(experiment.scene),
        "controller_settings": {**asdict(experiment.policy), "use_obstacles": experiment.use_obstacles},
        "controller_inputs": ["RGB-D", "joint_position", "joint_velocity", "jaw_encoder", "grip_motor_effort"],
        "sim_time_s": float(robot.data.time), "phase": controller.phase, "release_s": controller.release_s,
        "success": failure is None, "failure": failure, "contact_steps": contact_steps,
        "final_shelf_contact": shelf_contact, "final_pad_contact": pad_contact,
        "final_xy_error_mm": final["relative_xy_mm"], "final_z_error_mm": final["relative_z_mm"],
        "final_yaw_error_deg": final["relative_yaw_deg"],
        "obstacles_detected": sum(any(row.get(f"{name}_visible", False) for row in rows)
                                  for name in robot.obstacle_bodies.values()),
        "obstacles_used": sum(bool(controller.tracks[name].samples) for name in replay.CART_NAMES.values()),
        "detour_candidates": sum(item["reason"] == "Carry and avoid" and item["candidate"] != "direct"
                                 for item in controller.decisions),
        "dropout_frames": len(hidden_frames), "dropout_first_s": hidden_frames[0] if hidden_frames else None,
        "dropout_last_s": hidden_frames[-1] if hidden_frames else None,
        "box_seen_during_fault_frames": sum(row["camera_fault_active"] and row["box_visible"] for row in rows),
        "planning_deadline_misses": controller.deadline_misses,
        "tracking_profile": live.tracking, "forecast_horizon_s": horizon_s,
        "safety_profile": safety,
        "planner_profile": planner,
        "planning_switches": sum(item["event"] == "replanned after low progress"
                                 for item in getattr(controller, "planner_events", [])),
        "planning_p95_ms": float(np.quantile(controller.planning_ms, .95)) if controller.planning_ms else None,
        "safety_checks_by_phase": getattr(controller, "guard_checks", {}),
        "safety_interventions": sum(item["action"] != "veto" for item in getattr(controller, "guard_events", [])),
        "tracking_metrics": tracking_metrics(rows, robot.obstacle_bodies.values(), horizon_s),
        "tracking_rejected_candidates": {name: track.rejected for name, track in live.tracks.items()
                                         if live.tracking == "kalman"},
    }
    if clip.scene in (EXPANDED_OBSTACLE_CASE, UNSEEN_MOTION_CASE):
        heights = [row["cart_c_truth_z_m"] for row in rows]
        result.update(yellow_start=clip.yellow_start, initial_tool_z_m=tool_height,
                      yellow_initial_z_mm=1000 * heights[0], yellow_max_z_mm=1000 * max(heights),
                      yellow_vertical_travel_mm=1000 * (max(heights) - min(heights)))

    for name, data in (("frames", rows), ("contacts", robot.contacts), ("gates", controller.events),
                       ("guards", controller.holds), ("decisions", controller.decisions),
                       ("safety", getattr(controller, "guard_events", [])),
                       ("planning_events", getattr(controller, "planner_events", []))):
        replay.write_table(output / f"{name}.csv", data)
    if planner == "docking":
        replay.write_table(output / "docking.csv", controller.dock_events)
    result.update(audit_visual(output, result))
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def check_pairs(results):
    by_case = {(int(row["stage"][:2]), row["case"], row["source_mode"]): row for row in results}
    pairs = [(5, scene, "full", "no_vision_recovery", "recover_vision") for scene in ("dropout", "combined")]
    pairs += [(9, scene, a, b, setting) for scene in ("cross", "park") for a, b, setting in (
        ("ignore", "wait", "use_obstacles"), ("wait", "detour", "detour"))]
    checks = []
    for stage, scene, first, second, setting in pairs:
        left, right = (by_case.get((stage, scene, mode)) for mode in (first, second))
        if left is None or right is None:
            continue
        for key in ("seed", "trial", "initial_state_sha256", "scene_settings"):
            if left[key] != right[key]:
                raise ValueError(f"{scene} changes the paired environment at {key}")
        delta = {key for key, value in left["controller_settings"].items() if right["controller_settings"][key] != value}
        if delta != {setting}:
            raise ValueError(f"{scene} changes {delta} instead of {setting}")
        if stage == 5:
            if (not left["dropout_frames"] or left["box_seen_during_fault_frames"] or right["box_seen_during_fault_frames"] or (
                left["dropout_frames"], left["dropout_first_s"], left["dropout_last_s"]
            ) != (right["dropout_frames"], right["dropout_first_s"], right["dropout_last_s"])):
                raise ValueError(f"{scene} did not present both controllers with the same transient loss")
        elif setting == "use_obstacles" and (
            left["obstacles_detected"] == 0 or left["obstacles_used"] != 0 or right["obstacles_used"] == 0
        ):
            raise ValueError(f"{scene} did not exercise the obstacle input control")
        elif setting == "detour" and (left["detour_candidates"] or not right["detour_candidates"]):
            raise ValueError(f"{scene} did not exercise the detour control")
        checks.append({"stage": stage, "case": scene, "modes": [first, second], "changed_setting": setting})
    return checks
