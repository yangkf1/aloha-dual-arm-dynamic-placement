"""Record and audit the unified re-staging of the video catalog."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from record import (
    EXPANDED_OBSTACLE_CASE, HEIGHT, MOTION_CAPTION_HEIGHT, ROOT, THREE_VIEW_INSET_WIDTH, WIDTH,
    Recorder, manifest, probe_video,
)


FPS = 15
THREE_VIEW_SIZE = f"{WIDTH + THREE_VIEW_INSET_WIDTH}x{HEIGHT + MOTION_CAPTION_HEIGHT}"


class Capture:
    def __init__(self, encoder):
        self.encoder = encoder
        self.frame_count = 0

    def attach(self, evidence, controller, renderer, camera, scenario):
        record = evidence.record

        def frame(*, rgb, **sample):
            record(rgb=rgb, **sample)
            self.frame_count += 1
            if rgb is None or self.frame_count % 2 == 0:
                return
            row = evidence.rows[-1]
            renderer.update_scene(evidence.robot.data, camera="lateral_demo", scene_option=camera.options)
            side = renderer.render()
            renderer.update_scene(evidence.robot.data, camera="lateral_end", scene_option=camera.options)
            end = renderer.render()
            details = [sample["state"].replace("_", " "), f"route {controller.route_name}"]
            if scenario.tray_moves and "rack_speed_mm_s" in row:
                details.append(f"tray {row['rack_speed_mm_s']:.0f} mm/s")
            if evidence.pulse.applied:
                details.append(f"push {evidence.pulse.applied:+.0f} N")
            if scenario.dropout:
                details.append(f"RGB-D {'tote seen' if 'tote' in sample['current'] else 'tote unseen'}")
            height = row.get("cart_c_truth_z_m")
            self.encoder.frame(side, sample["time_s"], sample["phase"], " | ".join(details), rgb,
                               None if height is None else height * 1000, end)

        evidence.record = frame


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def audit_expanded_motion(frames, result):
    import numpy as np

    from renewed import EXPANDED_STROKE_SCALES, LATERAL_CASE, obstacles_for

    times = np.array([float(row["time_s"]) for row in frames])
    intervals = np.diff(times)
    metrics = {}
    for spec in obstacles_for(LATERAL_CASE):
        positions = np.array([[float(row[f"{spec.name}_truth_{axis}_m"]) for axis in "xyz"]
                              for row in frames])
        stroke_mm = 1000 * np.ptp(positions, axis=0)
        velocities_mm_s = 1000 * np.diff(positions, axis=0) / intervals[:, None]
        speed_mm_s = np.max(np.abs(velocities_mm_s), axis=0)
        prior_speed_mm_s = 2000 * np.pi * np.array([
            spec.amplitude_x * spec.frequency, spec.amplitude_y * spec.y_frequency,
            spec.amplitude_z * spec.frequency_z,
        ])
        np.testing.assert_allclose(speed_mm_s, prior_speed_mm_s, rtol=.015, atol=.2)
        assert np.all(np.linalg.norm(velocities_mm_s, axis=1) > .001), spec.name
        if spec.name == "cart_c":
            top_mm = 1000 * positions[:, 2].max()
            target_mm = 1000 * result["initial_tool_z_m"] + 50.
            np.testing.assert_allclose(top_mm, target_mm, atol=.2, rtol=0.)
            np.testing.assert_allclose(positions[:, 2].min(), spec.z - spec.amplitude_z, atol=.0002, rtol=0.)
            after_release = positions[times >= result["release_s"], 2]
            assert np.ptp(after_release) >= .030
            expected_start_mm = {
                "bottom": 1000 * (spec.z - spec.amplitude_z),
                "middle": (1000 * (spec.z - spec.amplitude_z) + target_mm) / 2.,
                "top": target_mm,
            }[result["yellow_start"]]
            start_mm = 1000 * positions[0, 2]
            np.testing.assert_allclose(start_mm, expected_start_mm, atol=.2, rtol=0.)
            metrics["yellow_initial_z_mm"] = float(start_mm)
            metrics["yellow_max_z_mm"] = float(top_mm)
            metrics["yellow_vertical_travel_after_release_mm"] = float(1000 * np.ptp(after_release))
        else:
            prior_stroke_mm = 2000 * np.array([spec.amplitude_x, spec.amplitude_y, spec.amplitude_z])
            expected_stroke_mm = prior_stroke_mm * EXPANDED_STROKE_SCALES[spec.name]
            np.testing.assert_allclose(stroke_mm, expected_stroke_mm, atol=.2, rtol=0.)
            for axis, span in zip("xyz", stroke_mm, strict=True):
                metrics[f"{spec.name}_stroke_{axis}_mm"] = float(span)
    return metrics



def audit_visual(logs, result):
    from math import dist, isfinite

    groups = defaultdict(list)
    for row in read_csv(logs / "decisions.csv"):
        groups[row["time_s"], row["reason"]].append(row)
    checked = 0
    for rows in groups.values():
        feasible = [row for row in rows if row["feasible"] == "True"]
        chosen = [row for row in rows if row["selected"] == "True"]
        if feasible:
            assert all(isfinite(float(row["cost_s"])) and float(row["min_margin_mm"]) >= 6 for row in feasible)
            assert chosen == [min(feasible, key=lambda row: (float(row["cost_s"]), row["candidate"]))]
            checked += 1
        else:
            assert not chosen
    frames = read_csv(logs / "frames.csv")
    assert len(frames) > 30 and frames[0]["time_s"] == "0.0"
    assert float(frames[-1]["time_s"]) > result["sim_time_s"] - .04
    if result["success"]:
        assert result["release_s"] is not None and not result["contact_steps"]
        assert result["final_shelf_contact"] and not any(result["final_pad_contact"])
        assert float(frames[-1]["relative_xy_mm"]) <= 12. and float(frames[-1]["relative_z_mm"]) <= 6.
        assert checked > 0
    if result["case"] in ("stop", "blind", "persistent_loss"):
        assert not result["success"] and result["phase"] == "Protected stop"
    carry = [row for row in frames if row["phase"] == "Carry and avoid"]
    paused_s = low_s = 0.
    pauses = 0
    for first, second in zip(carry, carry[1:]):
        dt = float(second["time_s"]) - float(first["time_s"])
        speed = dist([float(first[f"tote_truth_{axis}_m"]) for axis in "xyz"],
                     [float(second[f"tote_truth_{axis}_m"]) for axis in "xyz"]) / dt
        if speed < .005:
            low_s += dt
        else:
            if low_s >= .15:
                pauses += 1
                paused_s += low_s
            low_s = 0.
    if low_s >= .15:
        pauses += 1
        paused_s += low_s
    metrics = {"planning_attempts": len(groups), "ranked_decisions_audited": checked,
               "measured_carry_pauses": pauses, "measured_carry_pause_s": paused_s}
    if result["scene_settings"]["obstacles"]:
        metrics["cart_final_window_travel_mm"] = 1000 * sum(
            abs(float(b["cart_truth_x_m"]) - float(a["cart_truth_x_m"]))
            for a, b in zip(frames[-23:], frames[-22:]))
    if result["scene_settings"]["tray_moves"]:
        metrics["tray_final_window_travel_mm"] = 1000 * sum(
            abs(float(b["rack_truth_x_m"]) - float(a["rack_truth_x_m"]))
            for a, b in zip(frames[-23:], frames[-22:]))
        metrics["tray_peak_lateral_speed_mm_s"] = max(
            1000 * abs(float(b["rack_truth_x_m"]) - float(a["rack_truth_x_m"]))
            / (float(b["time_s"]) - float(a["time_s"]))
            for a, b in zip(frames, frames[1:]))
    if result["case"] == EXPANDED_OBSTACLE_CASE:
        low, high = 25., 1000 * result["initial_tool_z_m"] + 50.
        expected = {"bottom": low, "middle": (low + high) / 2., "top": high}
        assert abs(result["yellow_initial_z_mm"] - expected[result["yellow_start"]]) < .2, logs
        assert abs(result["yellow_max_z_mm"] - high) < .25, logs
        assert abs(result["yellow_vertical_travel_mm"] - (high - low)) < .25, logs
        for name, spans in (("cart", (250., 72., 0.)), ("cart_b", (104., 60., 0.))):
            for axis, expected_span in zip("xyz", spans, strict=True):
                samples = [float(row[f"{name}_truth_{axis}_m"]) for row in frames]
                travel = 1000 * (max(samples) - min(samples))
                assert abs(travel - expected_span) < .25, logs
                metrics[f"{name}_stroke_{axis}_mm"] = travel
    return metrics


def audit(logs, result):
    if result.get("protocol") == "rgbd_motor_v1":
        return audit_visual(logs, result)
    import numpy as np

    decisions = read_csv(logs / "decisions.csv")
    groups = defaultdict(list)
    for row in decisions:
        groups[row["time_s"], row["reason"]].append(row)
    checked = 0
    for rows in groups.values():
        selected = [row for row in rows if row["selected"] == "True"]
        feasible = [row for row in rows if row["feasible"] == "True"]
        for row in feasible:
            cost = (float(row["remaining_s"]) + 2.5 * float(row["remaining_mm"]) / 1000.
                    + .18 * max(0., 1. - float(row["min_margin_mm"]) / 20.)**2)
            assert abs(cost - float(row["cost_s"])) < 1e-9, row
        if feasible:
            assert selected == [min(feasible, key=lambda row: (float(row["cost_s"]), float(row["remaining_s"]),
                                                               float(row["remaining_mm"]), -float(row["min_margin_mm"]),
                                                               row["candidate"]))], (logs, rows)
            checked += 1
        else:
            assert not selected, logs
    assert decisions, logs
    assert result["frame_geoms"] == 0
    if not result["scene_settings"]["obstacles"]:
        assert result["inactive_obstacle_hidden"], logs
    if result["scene_settings"]["tray_moves"]:
        assert result["longest_tray_below_3_mm_s_s"] < .45, (logs, result)
        assert result["tray_stroke_mm"] >= 20., logs
        if result["success"]:
            assert result["tray_travel_after_release_mm"] >= 80., logs
    frames = read_csv(logs / "frames.csv")
    final_window = frames[-min(22, len(frames)):]
    metrics = {"ranked_decisions_audited": checked, "planning_attempts": len(groups)}
    if result["release_s"] is not None:
        released = min(frames, key=lambda row: abs(float(row["time_s"]) - result["release_s"]))
        metrics.update(release_xy_mm=float(released["relative_xy_mm"]),
                       final_relative_z_mm=float(frames[-1]["relative_z_mm"]))
        if result["success"] and not (metrics["release_xy_mm"] <= 10. and result["final_xy_error_mm"] <= 12.
                                      and result["final_yaw_error_deg"] <= 4. and result["final_tilt_deg"] <= 5.
                                      and metrics["final_relative_z_mm"] <= 4. and result["final_shelf_contact"]
                                      and not any(result["final_pad_contact"])):
            metrics.update(success=False, failure="independent relative placement criteria failed")
    if result["scene_settings"]["tray_moves"]:
        travel = 1000 * np.abs(np.diff([float(row["rack_truth_x_m"]) for row in final_window])).sum()
        assert travel >= 8., (logs, travel)
        metrics["tray_final_window_travel_mm"] = float(travel)
    for name in ("cart", "cart_b", "cart_c")[:result["scene_settings"]["obstacles"]]:
        n = max(10, min(22, len(frames) // 10))
        for window in (frames[:n], frames[-n:]):
            span = max(np.ptp([float(row[f"{name}_truth_{axis}_m"]) for row in window]) for axis in "xy")
            assert span >= .002, (logs, name)
        metrics[f"{name}_final_window_travel_mm"] = float(1000 * span)
    if result["scene_settings"]["obstacles"] == 3:
        heights = [float(row["cart_c_truth_z_m"]) for row in frames]
        stroke = 1000 * np.ptp(heights)
        assert stroke >= 125., (logs, stroke)
        metrics["yellow_vertical_travel_mm"] = float(stroke)
    if result["case"] == EXPANDED_OBSTACLE_CASE:
        assert metrics.get("success", result["success"]) and not result["contact_steps"], (logs, result)
        metrics.update(audit_expanded_motion(frames, result))
        gates = {row["gate"]: float(row["time_s"]) for row in read_csv(logs / "gates.csv")}
        tracking_delay = gates["direct_tray_tracking_started"] - gates["traffic_route_finished"]
        assert 0. <= tracking_delay <= .05, (logs, tracking_delay)
        assert "lateral_interception_started" not in gates, logs
        guards = read_csv(logs / "guards.csv")
        intercepts = [float(row["goal_x_m"]) for row in guards if row["state"] == "advance"]
        intercept_update_mm = 1000 * float(np.ptp(intercepts))
        assert gates["moving_intercept_planned"] < gates["traffic_route_finished"]
        assert intercept_update_mm >= 5., (logs, intercept_update_mm)
        metrics.update(carry_to_tray_tracking_s=tracking_delay,
                       carry_to_release_s=result["release_s"] - gates["traffic_route_finished"],
                       carry_intercept_update_mm=intercept_update_mm)
    return metrics


def record_clip(output, clip):
    from renewed import simulate

    media = output / clip.stage
    media.mkdir(parents=True, exist_ok=True)
    video = media / f"{clip.name}.mp4"
    metadata = video.with_suffix(".json")
    if video.is_file() and metadata.is_file():
        return
    logs = output / "trials" / clip.key
    logs.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=media, prefix=".remake-") as temp:
        pending = Path(temp) / "video.mp4"
        with Recorder(pending, clip, fps=FPS, three_views=True) as encoder:
            if 3 <= int(clip.stage[:2]) <= 17:
                from visual_replay import simulate as simulate_visual
                result = simulate_visual(clip, logs, encoder)
            else:
                result = simulate(clip, logs, Capture(encoder))
        duration = probe_video(pending, expected_size=THREE_VIEW_SIZE)
        assert abs(duration - result["sim_time_s"]) < .15, (clip, duration, result["sim_time_s"])
        metrics = audit(logs, result)
        pending.replace(video)
    row = {**result, "name": clip.name, "video": f"{clip.key}.mp4", "duration_s": duration,
           **metrics, "decision_log": f"trials/{clip.key}/decisions.csv",
           "three_views": True, "original_kind": clip.kind}
    metadata.write_text(json.dumps(row, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def catalogue(output, clips):
    rows = []
    for clip in clips:
        file = output / f"{clip.key}.json"
        if file.is_file():
            row = json.loads(file.read_text(encoding="utf-8"))
            rows.append({key: value for key, value in row.items() if key != "scene_settings"})
    if not rows:
        return rows
    with (output / "index.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# 项目录像与验收记录", "",
             "按历史任务编号组织的新仿真。所有视频以侧视为主，并显示同步俯视与端视。", ""]
    previous = ""
    for row in rows:
        if row["stage"] != previous:
            previous = row["stage"]
            if len(lines) > 4:
                lines.append("")
            lines += [f"## {previous}", "", "| 录像 | 结果 | 核对的最小代价决策 |",
                      "|---|---|---:|"]
        result = "放置成功" if row["success"] else "退出或未通过"
        title = row["name"].replace("__", " · ")
        lines.append(f"| [{title}]({row['video']}) | {result} | "
                     f"[{row['ranked_decisions_audited']}]({row['decision_log']}) |")
    (output / "catalog.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


def verify_clip(output, clip):
    video = output / f"{clip.key}.mp4"
    metadata = video.with_suffix(".json")
    result = json.loads(metadata.read_text(encoding="utf-8"))
    assert result["video"] == f"{clip.key}.mp4" and result["three_views"], clip.key
    duration = probe_video(video, expected_size=THREE_VIEW_SIZE)
    assert abs(duration - result["sim_time_s"]) < .15, clip.key
    metrics = audit(output / "trials" / clip.key, result)
    assert metrics["ranked_decisions_audited"] == result["ranked_decisions_audited"], clip.key
    result.update(metrics)
    if "seated_against_truth" in result:
        result["legacy_static_seat_check"] = result.pop("seated_against_truth")
    metadata.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"VERIFIED {clip.key}", flush=True)


def write_audit_result(output, rows):
    by_stage = {}
    failures = Counter()
    for row in rows:
        stage = by_stage.setdefault(row["stage"], {"videos": 0, "successful_placements": 0})
        stage["videos"] += 1
        stage["successful_placements"] += int(row["success"])
        if not row["success"]:
            failures[row["failure"] or "independent placement or contact criteria failed"] += 1
    report = {
        "audited_videos": len(rows),
        "successful_placements": sum(int(row["success"]) for row in rows),
        "planning_attempts": sum(row["planning_attempts"] for row in rows),
        "minimum_cost_selections": sum(row["ranked_decisions_audited"] for row in rows),
        "videos_with_active_obstacles": sum("cart_final_window_travel_mm" in row for row in rows),
        "videos_with_moving_tray": sum("tray_final_window_travel_mm" in row for row in rows),
        "videos_with_three_obstacles": sum("yellow_vertical_travel_mm" in row for row in rows),
        "videos_with_recorded_obstacle_contact": sum(row["contact_steps"] > 0 for row in rows),
        "stage_results": by_stage,
        "nonpass_reasons": dict(failures),
    }
    (output / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main(*, default_output=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=default_output, required=default_output is None)
    parser.add_argument("--clip")
    parser.add_argument("--stages", nargs="+")
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    clips = manifest()
    output = args.output.resolve()
    if args.clip:
        action = verify_clip if args.audit_only else record_clip
        action(output, next(clip for clip in clips if clip.key == args.clip))
        return
    log_dir = output / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")

    def worker(clip):
        log = log_dir / f"{'audit__' if args.audit_only else ''}{clip.stage[:2]}__{clip.name}.log"
        if not args.audit_only and (output / f"{clip.key}.json").is_file() and (output / f"{clip.key}.mp4").is_file():
            return 0
        flags = ["--audit-only"] if args.audit_only else []
        with log.open("w", encoding="utf-8") as stream:
            run = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--output", str(output),
                                  "--clip", clip.key, *flags], cwd=ROOT, env=environment, stdout=stream,
                                  stderr=subprocess.STDOUT)
        print(f"{'OK' if run.returncode == 0 else 'ERROR'} {clip.key}", flush=True)
        return run.returncode

    selected = [clip for clip in clips if not args.stages or clip.stage[:2] in args.stages]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        failures = sum(code != 0 for code in pool.map(worker, selected))
    rows = catalogue(output, clips)
    print(f"{len(rows)} of {len(clips)} audited videos; {failures} failures.")
    if failures:
        raise SystemExit(1)
    if args.audit_only and not args.stages:
        write_audit_result(output, rows)


if __name__ == "__main__":
    main()
