"""Capture and independently check new videos of the frozen acceptance controller."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from shutil import copy2, copytree

import mujoco as mj
import numpy as np

from improvements.evaluation.formal_acceptance import metrics, read_json, verify_frozen, write_json
from improvements.experiments.cases import experiment_for, experiments
from improvements.simulation.reference import Clip, replay
from improvements.simulation.run_trial import simulate
from record import HEIGHT, THREE_VIEW_INSET_WIDTH, WIDTH, Recorder, probe_video


WORKSPACE = Path(__file__).resolve().parents[2]
RUNS = WORKSPACE / "improvements/runs"
ACCEPTANCE = RUNS / "step_06_formal_standby"
FIXED_REGRESSION = RUNS / "step_05_closed_loop/report.json"
FPS = 30
STATE = mj.mjtState.mjSTATE_INTEGRATION
EVIDENCE = ("summary.json", "frames.csv", "contacts.csv", "gates.csv", "decisions.csv",
            "guards.csv", "safety.csv", "planning_events.csv", "docking.csv")


def release_cases(protocol, report):
    holdout = {case["clip"]["name"]: case["clip"] for case in protocol["holdout"]}
    trials = [pair["docking"] for pair in report["holdout_pairs"]]
    cases = [(Clip(**holdout[row["clip"].split("/")[-1]]), "formal", row)
             for row in trials if row["success"]]
    clips = {case.clip.key: case.clip for case in experiments()}
    for row in read_json(FIXED_REGRESSION)["trials"]:
        if row["success"] and int(row["stage"][:2]) in (15, 16, 17):
            cases.append((clips[row["clip"]], "fixed", row))
    return sorted(cases, key=lambda case: (case[0].stage, case[1] == "formal", case[0].name))


class Capture:
    def __init__(self):
        self.states = []
        self.model = None

    def sample(self, robot, geometry, names, observed, controller, now):
        if self.model is None:
            self.model = robot.model
        state = np.empty(mj.mj_stateSize(self.model, STATE))
        mj.mj_getState(self.model, robot.data, state, STATE)
        self.states.append(state)

    def encode(self, clip, path, rows):
        if len(self.states) != len(rows):
            raise ValueError(f"Frame and state counts differ for {clip.key}")
        data = mj.MjData(self.model)
        options = mj.MjvOption()
        options.sitegroup[:] = 0
        with (mj.Renderer(self.model, height=replay.HEIGHT, width=replay.WIDTH) as renderer,
              Recorder(path, clip, fps=FPS, three_views=True) as encoder):
            for state, row in zip(self.states, rows, strict=True):
                mj.mj_setState(self.model, data, state, STATE)
                mj.mj_forward(self.model, data)
                now = float(row["time_s"])
                if abs(float(data.time) - now) > .000001:
                    raise ValueError(f"Video and scored timestamps differ for {clip.key}")
                images = []
                for camera in ("lateral_demo", replay.CAMERAS[0], "lateral_end"):
                    renderer.update_scene(data, camera=camera, scene_option=options)
                    images.append(renderer.render())
                side, overhead, end = images
                visible = "seen" if row["box_visible"] == "True" else "occluded"
                detail = f"RGB-D + motor feedback | {row['motion_state']} | box {visible}"
                height = row.get("cart_c_truth_z_m")
                encoder.frame(side, now, row["phase"], detail, overhead, 1000 * float(height) if height else None, end)
            return encoder.frames


def verify_trial(clip, folder, result, source, protocol):
    expected_profiles = ("kalman", "supervised", "docking")
    if tuple(result[key] for key in ("tracking_profile", "safety_profile", "planner_profile")) != expected_profiles:
        raise ValueError(f"Unexpected recording profile for {clip.key}")
    for key in ("seed", "trial", "initial_state_sha256", "scene_settings", "controller_settings", "controller_inputs"):
        if result[key] != source[key]:
            raise ValueError(f"{clip.key} differs from its reference at {key}")
    if not all((folder / name).is_file() for name in EVIDENCE):
        raise ValueError(f"Incomplete evidence for {clip.key}")
    with (folder / "contacts.csv").open(newline="", encoding="utf-8") as stream:
        contacts = {row["time_s"] for row in csv.DictReader(stream)}
    if len(contacts) != result["contact_steps"]:
        raise ValueError(f"Contact count differs from the recording logs for {clip.key}")
    with (folder / "frames.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    with (folder / "docking.csv").open(newline="", encoding="utf-8") as stream:
        events = {row["event"] for row in csv.DictReader(stream)}
    limits = protocol["criteria"]
    measured = metrics(folder, result.copy())
    movement = measured.get("tray_travel_while_opening_mm", 0.)
    accepted = (result["success"] and result["phase"] == "Complete" and not contacts
                and result["final_shelf_contact"] and not any(result["final_pad_contact"])
                and result["final_xy_error_mm"] <= limits["placement_xy_mm_max"]
                and result["final_z_error_mm"] <= limits["placement_z_mm_max"]
                and result["final_yaw_error_deg"] <= limits["placement_yaw_deg_max"]
                and {"release verified", "placement verified after withdrawal"} <= events
                and movement > 0.)
    return rows, bool(accepted), measured


def record(work):
    output, clip, source_kind, source, protocol = work
    folder = output / "cases" / clip.key
    folder.mkdir(parents=True, exist_ok=False)
    capture = Capture()
    original = replay.row_at

    def capture_row(robot, geometry, names, observed, controller, now):
        capture.sample(robot, geometry, names, observed, controller, now)
        return original(robot, geometry, names, observed, controller, now)

    replay.row_at = capture_row
    try:
        result = simulate(experiment_for(clip), folder, "kalman", "supervised", "docking")
    finally:
        replay.row_at = original
    rows, accepted, measured = verify_trial(clip, folder, result, source, protocol)
    filename = "placement.mp4" if accepted else "failed_attempt.mp4"
    path = folder / filename
    frames = capture.encode(clip, path, rows)
    duration = probe_video(path, expected_size=f"{WIDTH + THREE_VIEW_INSET_WIDTH}x{HEIGHT + 100}")
    if abs(duration - frames / FPS) > .05 or abs(duration - result["sim_time_s"]) > .08:
        raise ValueError(f"Video duration does not match the same recorded trial for {clip.key}")
    meta = {
        "clip": asdict(clip), "reference": source_kind, "accepted_for_release": accepted,
        "video": str(path.relative_to(output)), "video_sha256": sha256(path.read_bytes()).hexdigest(),
        "evidence_directory": str(folder.relative_to(output)), "frame_count": frames, "fps": FPS,
        "decoded_duration_s": duration, "initial_state_sha256": result["initial_state_sha256"],
        "source_sha256": protocol["runtime"]["source_sha256"], "contact_steps": result["contact_steps"],
        "final_xy_error_mm": result["final_xy_error_mm"], "final_z_error_mm": result["final_z_error_mm"],
        "final_yaw_error_deg": result["final_yaw_error_deg"], "release_s": result["release_s"],
        "tray_travel_while_opening_mm": measured.get("tray_travel_while_opening_mm", 0.),
        "failure": result["failure"],
    }
    write_json(folder / "video.json", meta)
    print(f"{clip.key} | accepted={accepted} | contact steps={result['contact_steps']} | {duration:.2f}s", flush=True)
    return meta


def publish(output, runs, protocol, report, candidates):
    catalog = {}
    attempts = []
    failed_attempts = []
    for run in runs:
        batch = read_json(run / "recordings.json")
        if batch["source_sha256"] != report["source_sha256"]:
            raise ValueError(f"Recording batch {run} uses a different controller")
        for row in batch["recordings"]:
            case = Clip(**row["clip"])
            if case.key not in candidates:
                raise ValueError(f"Unexpected recording in {run}: {case.key}")
            folder = run / row["evidence_directory"]
            media = run / row["video"]
            if sha256(media.read_bytes()).hexdigest() != row["video_sha256"]:
                raise ValueError(f"Recording checksum mismatch for {case.key}")
            summary = read_json(folder / "summary.json")
            _, accepted, measured = verify_trial(case, folder, summary, candidates[case.key], protocol)
            if accepted != row["accepted_for_release"]:
                raise ValueError(f"Recording score mismatch for {case.key}")
            attempt = {"case": case.key, "batch": run.name, "accepted": accepted,
                       "failure": summary["failure"], "contact_steps": summary["contact_steps"]}
            attempts.append(attempt)
            if accepted:
                catalog.setdefault(case.key, (folder, {**row,
                    **{name: measured[name] for name in ("carry_longest_pause_s", "docking_longest_pause_s",
                                                         "tray_travel_while_opening_mm")}}))
            else:
                attempt["evidence_directory"] = f"recording_failures/{run.name}/{case.key}"
                failed_attempts.append((folder, attempt))
    if not catalog:
        raise ValueError("No independently accepted recordings to package")
    output.mkdir(parents=True, exist_ok=False)
    for key, (folder, _) in catalog.items():
        copytree(folder, output / "cases" / key)
    for folder, attempt in failed_attempts:
        destination = output / attempt["evidence_directory"]
        destination.mkdir(parents=True)
        for name in EVIDENCE:
            copy2(folder / name, destination / name)
    evidence = output / "acceptance"
    evidence.mkdir()
    for name in ("protocol.json", "report.json", "failure_analysis.json"):
        copy2(ACCEPTANCE / name, evidence / name)
    write_json(output / "catalog.json", {
        "source_sha256": report["source_sha256"], "recorded_candidates": len(candidates),
        "recordings": [row for _, row in catalog.values()], "recording_attempts": attempts,
        "omitted": sorted(set(candidates) - catalog.keys()),
        "formal_failures": [pair["docking"]["clip"] for pair in report["holdout_pairs"] if not pair["docking"]["success"]],
    })
    lines = [
        "# 第七步录像与验收", "",
        f"冻结版正式盲测通过 11/12。此次从 {len(candidates)} 个录像候选中收录 {len(catalog)} 段重新评分通过的仿真。",
        "同一目录保存 MP4、逐帧数据、碰撞记录、选路决策和放置评分。视频按仿真时间 30 帧每秒播放。",
        "逐轮仿真使用相同工况的种子和初态。控制器在线读取 RGB-D 和电机反馈来估计目标、预测障碍并滚动规划。",
        "", "## 各组进展", "",
        "- 第 15 组让托盘持续横移，并在搬运中同时朝托盘推进和避让三颗移动小球。",
        "- 第 16 组扩大障碍运动范围，覆盖黄球从底部、中部和顶部起步。评分文件记录黄球峰值及各球实际行程。",
        "- 第 17 组按随机种子改变障碍和托盘运动，覆盖固定回归与独立盲测。控制器从相机和电机在线获得信息。",
        "", "## 录像索引", "",
        "| 工况 | 来源 | 录像 | 同轮评分 | 最终平面误差 | 开爪期托盘移动 |",
        "|---|---|---|---|---:|---:|",
    ]
    for key, (_, row) in sorted(catalog.items()):
        label = "正式盲测" if row["reference"] == "formal" else "固定回归"
        lines.append(f"| {key} | {label} | [播放]({row['video']}) | "
                     f"[结果]({row['evidence_directory']}/summary.json) | {row['final_xy_error_mm']:.2f} mm "
                     f"| {row['tray_travel_while_opening_mm']:.2f} mm |")
    lines += ["", "## 未收录的工况", ""]
    for key in sorted(set(candidates) - catalog.keys()):
        rejected = [row for row in attempts if row["case"] == key]
        label = f"{rejected[-1]['failure']}，接触步数 {rejected[-1]['contact_steps']}" if rejected else "尚未录制"
        lines.append(f"- {key}，{label}。")
    for pair in report["holdout_pairs"]:
        row = pair["docking"]
        if not row["success"]:
            lines.append(f"- {row['clip']} 正式盲测未通过，{row['failure']}，接触步数 {row['contact_steps']}。")
    if failed_attempts:
        lines += ["", "## 录制复跑失败日志", ""]
        for _, attempt in failed_attempts:
            lines.append(f"- {attempt['case']} · {attempt['batch']} · 接触步数 {attempt['contact_steps']}。 "
                         f"[同轮评分]({attempt['evidence_directory']}/summary.json) "
                         f"· [保护日志]({attempt['evidence_directory']}/safety.csv)")
    lines += ["", "## 证据", "", "录像清单记录搬运和对位阶段中持续至少 0.15 秒、箱体速度低于 5 mm/s 的最长时段。",
              "[正式验收报告](acceptance/report.json) · [失败阶段](acceptance/failure_analysis.json) "
              "· [冻结协议](acceptance/protocol.json) · [录像和复跑清单](catalog.json)", ""]
    (output / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--clips", nargs="+")
    parser.add_argument("--publish-from", nargs="+", type=Path)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    protocol = read_json(ACCEPTANCE / "protocol.json")
    report = read_json(ACCEPTANCE / "report.json")
    verify_frozen(protocol)
    if not report["passed"] or report["source_sha256"] != protocol["runtime"]["source_sha256"]:
        raise ValueError("Expected a passing formal report for the frozen controller")
    cases = release_cases(protocol, report)
    output = args.output.resolve()
    if args.publish_from:
        if args.clips:
            parser.error("--publish-from packages all eligible cases")
        publish(output, args.publish_from, protocol, report, {clip.key: row for clip, _, row in cases})
        return
    if args.clips:
        keys = set(args.clips)
        cases = [case for case in cases if case[0].key in keys]
        if {case[0].key for case in cases} != keys:
            parser.error("--clips must select video candidates from the accepted source runs")
    output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(record, [(output, *case, protocol) for case in cases]))
    verify_frozen(protocol)
    write_json(output / "recordings.json", {"source_sha256": report["source_sha256"], "recordings": rows})


if __name__ == "__main__":
    main()
