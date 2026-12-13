"""Kinematic and contact checks for the ALOHA tote scene."""

import argparse
import csv
from pathlib import Path

import mujoco as mj
import numpy as np


ROOT = Path(__file__).resolve().parent
ARMS = ("left", "right")
HINGES = ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate")
PADS = ("left_g0", "left_g1", "right_g0", "right_g1")
POSITION_LIMIT = 0.002
ANGLE_LIMIT = np.deg2rad(2)


def yaw_matrix(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def set_tote(model, data, center, yaw):
    index = model.jnt_qposadr[model.joint("tote_free").id]
    data.qpos[index:index + 7] = [*center, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]


class Arm:
    def __init__(self, model, data, side):
        joints = np.array([model.joint(f"{side}/{joint}").id for joint in HINGES])
        self.qpos = model.jnt_qposadr[joints]
        self.dof = model.jnt_dofadr[joints]
        self.lower, self.upper = model.jnt_range[joints].T
        self.site = model.site(f"{side}/gripper").id
        self.fingers = [model.joint(f"{side}/{name}_finger").qposadr.item() for name in ARMS]
        self.actuators = [model.actuator(f"{side}/{joint}").id for joint in HINGES]
        self.grip_actuator = model.actuator(f"{side}/gripper").id
        self.pad_ids = [model.geom(f"{side}/{name}").id for name in PADS]
        self.offset = (
            data.site_xmat[self.site].reshape(3, 3).T
            @ (data.geom_xpos[self.pad_ids].mean(axis=0) - data.site_xpos[self.site])
        )
        self.sign = 1 if side == "left" else -1

    def solve(self, model, data, handle, yaw, backoff, roll, position_tolerance=POSITION_LIMIT,
              angle_tolerance=ANGLE_LIMIT, *, max_iterations=150):
        forward = yaw_matrix(yaw)[:, 0] * self.sign
        closing = np.array([0, 0, roll], dtype=float)
        rotation = np.column_stack((forward, closing, np.cross(forward, closing)))
        target = handle - rotation @ self.offset - forward * backoff
        target_quat = np.empty(4)
        current_quat = np.empty(4)
        mj.mju_mat2Quat(target_quat, rotation.ravel())
        jac_pos = np.empty((3, model.nv))
        jac_rot = np.empty((3, model.nv))
        angle_error = np.empty(3)
        for _ in range(max_iterations):
            mj.mj_fwdPosition(model, data)
            pos_error = target - data.site_xpos[self.site]
            mj.mju_mat2Quat(current_quat, data.site_xmat[self.site])
            mj.mju_subQuat(angle_error, target_quat, current_quat)
            distance = np.linalg.norm(pos_error)
            angle = np.linalg.norm(angle_error)
            if distance < position_tolerance and angle < angle_tolerance:
                break
            mj.mj_jacSite(model, data, jac_pos, jac_rot, self.site)
            jac = np.vstack((jac_pos[:, self.dof], 0.15 * jac_rot[:, self.dof]))
            error_world = data.site_xmat[self.site].reshape(3, 3) @ angle_error
            error = np.r_[pos_error, 0.15 * error_world]
            delta = jac.T @ np.linalg.solve(jac @ jac.T + 0.002**2 * np.eye(6), error)
            update = data.qpos[self.qpos] + np.clip(delta, -0.15, 0.15)
            data.qpos[self.qpos] = np.clip(update, self.lower, self.upper)
        return distance, angle


def robot_penetrations(model, data):
    """Report contacts that penetrate >0.5 mm and involve a robot body."""
    pairs = set()
    for contact in data.contact:
        if contact.dist >= -0.0005 or min(contact.geom) < 0:
            continue
        bodies = [model.body(model.geom_bodyid[g]).name for g in contact.geom]
        if any(body.startswith(("left/", "right/")) for body in bodies):
            pairs.add(" / ".join(sorted(body or "world" for body in bodies)))
    return sorted(pairs)


def report(model, seed, csv_path):
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    mj.mj_forward(model, data)
    arms = [Arm(model, data, side) for side in ARMS]
    neutral = data.qpos.copy()
    rng = np.random.default_rng(seed)
    target = data.site("rack_target").xpos.copy()
    rows = []
    rack_rotation = data.site("rack_target").xmat.reshape(3, 3)
    rack_yaw = np.arctan2(rack_rotation[1, 0], rack_rotation[0, 0])

    for trial in range(1, 11):
        pick = np.array([rng.uniform(-0.015, 0.015), rng.uniform(-0.16, -0.12), 0.004])
        yaw = np.deg2rad(rng.uniform(-8, 8))
        stages = (
            ("pregrasp", pick, yaw, 0.035),
            ("grasp", pick, yaw, 0),
            ("lift", pick + [0, 0, 0.115], yaw, 0),
            ("above_shelf", target + [0, 0, 0.115], rack_yaw, 0),
            ("place", target, rack_yaw, 0),
        )
        data.qpos[:] = neutral
        for arm in arms:
            data.qpos[arm.fingers] = 0.025
        for phase, center, heading, backoff in stages:
            set_tote(model, data, center, heading)
            mj.mj_fwdPosition(model, data)
            handles = [data.site(f"{side}_handle").xpos.copy() for side in ARMS]
            results = [arm.solve(model, data, handle, heading, backoff, arm.sign)
                       for arm, handle in zip(arms, handles)]
            mj.mj_fwdPosition(model, data)
            collisions = robot_penetrations(model, data)
            reachable = all(pos < POSITION_LIMIT and ang < ANGLE_LIMIT for pos, ang in results)
            rows.append({
                "trial": trial, "phase": phase, "pick_x_m": pick[0], "pick_y_m": pick[1],
                "pick_yaw_deg": np.rad2deg(yaw),
                "left_pos_mm": 1000 * results[0][0], "right_pos_mm": 1000 * results[1][0],
                "left_angle_deg": np.rad2deg(results[0][1]),
                "right_angle_deg": np.rad2deg(results[1][1]),
                "reachable": reachable, "robot_penetrations": " | ".join(collisions),
                "passed": reachable and not collisions,
            })

    with csv_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    for phase, *_ in stages:
        stage_rows = [row for row in rows if row["phase"] == phase]
        print(f"{phase:12}: {sum(row['passed'] for row in stage_rows):2}/10 "
              f"reachable and clear; max position error = "
              f"{max(max(row['left_pos_mm'], row['right_pos_mm']) for row in stage_rows):.2f} mm")
    complete = sum(all(row["passed"] for row in rows if row["trial"] == t) for t in range(1, 11))
    print(f"All static checkpoints passed: {complete}/10 samples")
    print(f"CSV: {csv_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=5058)
    parser.add_argument("--csv", type=Path, default=ROOT / "reachability.csv")
    args = parser.parse_args()
    model = mj.MjModel.from_xml_path(str(ROOT / "scene.xml"))
    report(model, args.seed, args.csv)


if __name__ == "__main__":
    main()


