"""Render known tilt poses and verify the on-line seated attitude gate."""

import argparse
import json
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from control import SeatEstimator, tilt_deg
from check_workspace import set_tote
from experiment import GUARDS, write_csv
from vision import HEIGHT, WIDTH, visual_fixture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    model = visual_fixture(0, 0, 0.10)
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    mj.mj_forward(model, data)
    goal = data.site("rack_target").xpos.copy()
    yaw = np.deg2rad(20)
    start = model.joint("tote_free").qposadr.item() + 3
    rows = []
    with mj.Renderer(model, width=WIDTH, height=HEIGHT) as renderer:
        estimator = SeatEstimator(renderer, model, data)
        estimator.seated_height = float(goal[2])
        for offset in ((0, 0), (-0.007, 0.004), (0.006, -0.003)):
            for axis in (0, 1):
                for degrees in (-17.5, -9, 0, 9, 17.5):
                    angle = np.deg2rad(degrees)
                    half = model.geom("tote_floor").size[1 - axis]
                    z = goal[2] + half * abs(np.sin(angle))
                    set_tote(model, data, [*(goal[:2] + offset), z], yaw)
                    rotation = np.array([np.cos(angle / 2), 0, 0, 0])
                    rotation[axis + 1] = np.sin(angle / 2)
                    product = np.empty(4)
                    mj.mju_mulQuat(product, data.qpos[start:start + 4], rotation)
                    data.qpos[start:start + 4] = product
                    mj.mj_forward(model, data)
                    measured, _ = estimator.estimate(estimator.frame(data), 0)
                    pose = measured.get("tote")
                    tilt = None if pose is None else tilt_deg(pose)
                    rows.append({"offset_x_m": offset[0], "offset_y_m": offset[1],
                                 "axis": "roll" if axis == 0 else "pitch", "actual_tilt_deg": degrees,
                                 "estimated_tilt_deg": tilt, "observed": pose is not None,
                                 "accepted": tilt is not None and tilt <= GUARDS["guard_upright_error_deg"]})
    write_csv(args.output / "tilt_checks.csv", rows)
    normal = [row for row in rows if row["actual_tilt_deg"] == 0]
    tilted = [row for row in rows if row["actual_tilt_deg"] != 0]
    summary = {"flat_accepted": sum(row["accepted"] for row in normal), "flat_trials": len(normal),
               "tilted_rejected": sum(not row["accepted"] for row in tilted), "tilted_trials": len(tilted),
               "max_flat_estimated_tilt_deg": max(row["estimated_tilt_deg"] for row in normal if row["observed"])}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(summary)
    if summary["flat_accepted"] != len(normal) or summary["tilted_rejected"] != len(tilted):
        raise RuntimeError("One or more fixed-scene tilt fixtures did not pass")


if __name__ == "__main__":
    main()
