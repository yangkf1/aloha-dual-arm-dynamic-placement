"""Score the image observations on known fixtures and check loss of visibility."""

import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import mujoco as mj
import numpy as np

from vision import HEIGHT, ROOT, WIDTH, ImagePoseEstimator, visual_fixture

sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
from stage2_design.validate_scene import CONFIG, load_scene, sample_trial
from check_workspace import set_tote
from run_transfer import angle_difference, heading


def fixture_cases(setup):
    x, y, yaw = (setup[name] for name in ("pick_x_m", "pick_y_m", "pick_yaw_deg"))
    return (
        ("table", [x, y, 0.0031], yaw, 0.0, 0.0031),
        ("lifted", [x, y, 0.1181], yaw, 0.0, None),
        ("seated", [x * 0.2, 0.21 + (y + 0.110) * 0.2, 0.034], 20 + yaw * 0.2, 0.0, 0.034),
    )


def measure(model, data, estimator, trial, label, center, yaw, tilt, level_z):
    set_tote(model, data, center, np.deg2rad(yaw))
    if tilt:
        index = model.joint("tote_free").qposadr.item() + 3
        angle = np.deg2rad(tilt) / 2
        roll = np.array([np.cos(angle), np.sin(angle), 0, 0])
        result = np.empty(4)
        mj.mju_mulQuat(result, data.qpos[index:index + 4], roll)
        data.qpos[index:index + 4] = result
    mj.mj_forward(model, data)
    estimator.previous.clear()
    measurements, detections = estimator.estimate(estimator.frame(data), 0, level_z)
    rows = []
    for name in ("tote", "rack"):
        truth = data.body(name)
        pose = measurements.get(name)
        error = None if pose is None else pose.center - truth.xpos
        rows.append({
            "trial": trial, "view": label, "body": name, "tote_fixture_tilt_deg": tilt,
            "detected_ids": " ".join(map(str, sorted(detections))), "pose_valid": pose is not None,
            "method": None if pose is None else pose.method,
            "xy_error_mm": None if error is None else float(1000 * np.linalg.norm(error[:2])),
            "position_error_mm": None if error is None else float(1000 * np.linalg.norm(error)),
            "yaw_error_deg": None if error is None else abs(float(np.rad2deg(
                angle_difference(pose.yaw, heading(truth.xmat.reshape(3, 3)))))),
            "reprojection_px": None if error is None else pose.reprojection_px,
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    mass = CONFIG["random_setup"]["restrained_payload"]["mass_kg"]
    model = visual_fixture(0, 0, mass)
    baseline = load_scene(0)
    same_physics = all(np.array_equal(getattr(baseline, key), getattr(model, key))
                       for key in ("body_mass", "body_inertia", "body_ipos", "jnt_range"))
    collision_free_markers = all(
        model.geom(f"fiducial_{tag}").contype == model.geom(f"fiducial_{tag}").conaffinity == 0
        for tag in range(4)
    )
    if not same_physics or not collision_free_markers:
        raise RuntimeError("Visual markers modified fixture physics")
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    mj.mj_forward(model, data)
    rows = []
    with mj.Renderer(model, width=WIDTH, height=HEIGHT) as renderer:
        estimator = ImagePoseEstimator(renderer, model, data)
        for trial in range(1, 11):
            for label, center, yaw, tilt, level_z in fixture_cases(sample_trial(5058, trial)):
                rows += measure(model, data, estimator, trial, label, center, yaw, tilt, level_z)
        for tilt in (8, 16, 24):
            rows += measure(model, data, estimator, 0, "tilted", [0, 0.02, 0.115], 15, tilt, None)
        blank, _ = estimator.estimate(np.zeros((HEIGHT, WIDTH, 3), np.uint8), 1.0)
        if blank:
            raise RuntimeError("Empty image unexpectedly yielded a pose")
    with (args.output / "fixtures.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    stats = {}
    for view in ("table", "lifted", "seated", "tilted"):
        stats[view] = {}
        for body in ("tote", "rack"):
            selected = [row for row in rows if row["view"] == view and row["body"] == body]
            observed = [row for row in selected if row["pose_valid"]]
            body_stats = {"samples": len(selected), "valid": len(observed),
                          "methods": sorted({row["method"] for row in observed})}
            for key in ("xy_error_mm", "position_error_mm", "yaw_error_deg"):
                values = [row[key] for row in observed]
                body_stats[f"p95_{key}"] = float(np.percentile(values, 95)) if values else None
            stats[view][body] = body_stats
    summary = {"unchanged_mass_inertia": same_physics, "visual_markers_excluded_from_collision": collision_free_markers,
               "empty_image_has_no_pose": not blank, "fixtures": stats}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
