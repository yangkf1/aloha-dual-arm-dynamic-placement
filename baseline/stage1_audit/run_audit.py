"""Reproduce and inspect the original transfer controller for the internal review."""

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import mujoco as mj
import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "transfer_project"
LAB = SOURCE / "Carry-Lab"
ARCHIVE = HERE.parent / "ALOHA-Transfer(1).zip"
sys.dont_write_bytecode = True
sys.path.insert(0, str(LAB))

from check_lift import finger_contacts
from run_transfer import ARMS, Transfer, angle_difference, run


FORCES_N = (14, 25, 35, 45)
SEEDS = (5058, 5059, 5060)
DIRECTIONS = (-1, 1)
OBSERVATION_AVAILABLE_S = 1.20
CARRY_PULSE_START_S = 1.30
PULSE_DURATION_S = 0.18

# Keys are (unsigned force, pose seed, world-Y direction).
CASES = {
    (35, 5058, 1): "success",
    (35, 5059, -1): "dropped",
    (35, 5060, 1): "tilted",
    (25, 5059, -1): "dropped_pair_25n",
}

TRACE_FIELDS = (
    "time_s", "phase", "tote_x_m", "tote_y_m", "tote_z_m", "tote_yaw_deg",
    "left_x_m", "left_y_m", "left_z_m", "right_x_m", "right_y_m", "right_z_m",
    "both_arms_pinching", "event",
    "force_world_y_n", "tote_tilt_deg", "left_pinching", "right_pinching",
    "rack_position_error_mm", "rack_yaw_error_deg", "shelf_contact",
    "shelf_contact_normal_n", "left_handle_pad_contact", "right_handle_pad_contact",
    "linear_speed_m_s", "angular_speed_rad_s", "gripper_target_m",
)


class FixedDisturbance:
    """Pass fixed draws through the original run() disturbance interface."""

    def __init__(self, force, direction):
        self.draws = iter((
            ((0.95, 1.55), OBSERVATION_AVAILABLE_S),
            ((0.8, 1.9), CARRY_PULSE_START_S),
            ((0.10, 0.20), PULSE_DURATION_S),
            ((7, 14), force),
        ))
        self.direction = direction

    def uniform(self, low, high):
        bounds, value = next(self.draws)
        if bounds != (low, high):
            raise RuntimeError(f"Original disturbance draw changed: {(low, high)}")
        return value

    def choice(self, choices):
        if list(choices) != [-1, 1] or next(self.draws, None) is not None:
            raise RuntimeError("Original disturbance direction draw changed")
        return self.direction


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def verify_source():
    with ZipFile(ARCHIVE) as archive:
        members = [entry for entry in archive.infolist() if not entry.is_dir()]
        manifest = {}
        for entry in members:
            submitted = archive.read(entry)
            if submitted != (SOURCE / entry.filename).read_bytes():
                raise RuntimeError(f"Extracted baseline differs from archive: {entry.filename}")
            manifest[entry.filename] = hashlib.sha256(submitted).hexdigest()
    return manifest


def run_original_cli(output, disturbances):
    name = "original_disturbed" if disturbances else "original_nominal"
    reference = "disturbances.csv" if disturbances else "baseline.csv"
    command = [
        sys.executable, "-B", str(LAB / "run_transfer.py"),
        "--trials", "10", "--seed", "5058", "--results", str(output / f"{name}.csv"),
    ]
    if disturbances:
        command.append("--disturbances")
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    (output / f"{name}.log").write_text(completed.stdout + completed.stderr, encoding="utf-8")
    if completed.returncode not in (0, 1) or not (output / f"{name}.csv").is_file():
        raise RuntimeError(f"Original CLI failed; see {name}.log")
    rows = read_csv(output / f"{name}.csv")
    if [int(row["trial"]) for row in rows] != list(range(1, 11)):
        raise RuntimeError(f"{name} did not record 10 consecutive trials")
    numeric = ("sim_seconds", "position_error_mm", "yaw_error_deg")
    reference_differences = []
    for saved, rerun in zip(read_csv(LAB / reference), rows, strict=True):
        for field, before in saved.items():
            after = rerun[field]
            if field in numeric and before and after:
                before, after = float(before), float(after)
            if before != after:
                reference_differences.append({
                    "trial": int(rerun["trial"]), "field": field,
                    "archive": before, "rerun": after,
                })
    info = {
        "command": command, "exit_code": completed.returncode, "trials": len(rows),
        "successes": sum(row["success"] == "True" for row in rows),
        "reference": reference, "reference_differences": reference_differences,
    }
    for field in numeric:
        values = [float(row[field]) for row in rows if row[field]]
        info[f"mean_{field}"] = mean(values) if values else None
    print(f"{name}: {info['successes']}/{info['trials']}", flush=True)
    return info


class CaseTrace:
    """Read the state sampled by the original trace callback."""

    def __init__(self, transfer, stream=None):
        self.transfer = transfer
        self.model = transfer.model
        self.data = transfer.data
        self.tote = self.data.body("tote")
        self.tote_joint = self.data.joint("tote_free")
        self.rack_id = self.model.body("rack").id
        self.handle_ids = [self.model.geom(f"{side}_handle_bar").id for side in ARMS]
        self.pad_ids = [set(arm.pad_ids) for arm in transfer.arms]
        self.writer = csv.writer(stream) if stream is not None else None
        if self.writer is not None:
            self.writer.writerow(TRACE_FIELDS)
        self.pulse_start = None
        self.first_contact_loss = None
        self.first_both_unpinched = None
        self.first_below_table_plane = None
        self.table_z = float(self.data.geom("table").xpos[2] + self.model.geom("table").size[2])

    def snapshot(self):
        data, model, transfer = self.data, self.model, self.transfer
        position, yaw = transfer.tote_pose()
        vertical = float(self.tote.xmat[8])
        velocity = self.tote_joint.qvel
        rack_contacts = []
        any_pad_contact = [False, False]
        shelf_normal = 0.0
        wrench = np.zeros(6)
        for index, contact in enumerate(data.contact):
            pair = set(map(int, contact.geom))
            if contact.dist <= 0:
                for side, (handle, pads) in enumerate(zip(self.handle_ids, self.pad_ids, strict=True)):
                    any_pad_contact[side] |= handle in pair and bool(pair & pads)
            if pair == transfer.shelf_pair and contact.dist <= 0.0005:
                mj.mj_contactForce(model, data, index, wrench)
                shelf_normal += float(wrench[0])
            bodies = {int(model.geom_bodyid[geom]) for geom in pair}
            if bodies == {self.tote.id, self.rack_id}:
                mj.mj_contactForce(model, data, index, wrench)
                rack_contacts.append({
                    "geoms": [
                        {"id": geom, "name": model.geom(geom).name,
                         "local_position_m": model.geom(geom).pos.tolist()}
                        for geom in sorted(pair)
                    ],
                    "distance_mm": float(contact.dist) * 1000,
                    "normal_n": float(wrench[0]),
                })
        pinching = tuple(
            finger_contacts(model, data, arm, side)
            for arm, side in zip(transfer.arms, ARMS, strict=True)
        )
        return {
            "tote_position_m": position.tolist(),
            "tote_yaw_deg": float(np.rad2deg(yaw)),
            "force_world_y_n": float(data.xfrc_applied[self.tote.id, 1]),
            "tote_up_z": vertical,
            "tote_tilt_deg": float(np.rad2deg(np.arccos(np.clip(vertical, -1, 1)))),
            "left_pinching": pinching[0], "right_pinching": pinching[1],
            "rack_position_error_mm": float(1000 * np.linalg.norm(position[:2] - transfer.rack_pos[:2])),
            "rack_yaw_error_deg": abs(float(np.rad2deg(angle_difference(transfer.rack_yaw, yaw)))),
            "shelf_contact": transfer.supported(), "shelf_contact_normal_n": shelf_normal,
            "left_handle_pad_contact": any_pad_contact[0], "right_handle_pad_contact": any_pad_contact[1],
            "linear_speed_m_s": float(np.linalg.norm(velocity[:3])),
            "angular_speed_rad_s": float(np.linalg.norm(velocity[3:])),
            "gripper_target_m": transfer.grip,
            "original_velocity_norm": float(np.linalg.norm(velocity)),
            "warning_counts": [int(warning.number) for warning in data.warning],
            "rack_contacts": rack_contacts,
        }

    def writerow(self, row):
        time, phase, *_ = row
        state = self.snapshot()
        left, right = state["left_pinching"], state["right_pinching"]
        if bool(row[12]) != (left and right):
            raise RuntimeError("Audit contact readings disagree with original trace")
        if self.writer is not None:
            self.writer.writerow([*row, *(state[key] for key in TRACE_FIELDS[14:])])
        if phase != "Carry the tote above the shelf":
            return
        if state["force_world_y_n"] and self.pulse_start is None:
            self.pulse_start = time
        if self.pulse_start is None:
            return
        if not (left and right) and self.first_contact_loss is None:
            self.first_contact_loss = time
        if not (left or right) and self.first_both_unpinched is None:
            self.first_both_unpinched = time
        if state["tote_position_m"][2] < self.table_z and self.first_below_table_plane is None:
            self.first_below_table_plane = time

    def final_checks(self, state):
        return {
            "position_under_25_mm": state["rack_position_error_mm"] < 25,
            "yaw_under_8_deg": state["rack_yaw_error_deg"] < 8,
            "upright_up_z_above_0_98": state["tote_up_z"] > 0.98,
            "original_velocity_norm_under_0_04": state["original_velocity_norm"] < 0.04,
            "shelf_contact": state["shelf_contact"],
            "not_both_arms_pinching": not (state["left_pinching"] and state["right_pinching"]),
            "no_simulator_warnings": not any(state["warning_counts"]),
        }


def stress_trial(model, output, case):
    force, seed, direction = case
    label = CASES.get(case)
    transfer = Transfer(model, np.random.default_rng(seed))
    initial, yaw = transfer.tote_pose()
    disturbance = FixedDisturbance(force, direction)
    if label is None:
        trace = CaseTrace(transfer)
        result = run(transfer, disturbances=disturbance, trace=trace)
    else:
        with (output / f"{label}_trace.csv").open("w", encoding="utf-8", newline="") as stream:
            trace = CaseTrace(transfer, stream)
            result = run(transfer, disturbances=disturbance, trace=trace)
    final = trace.snapshot()
    summary = {
        "force_n": force, "world_y_direction": direction, "pose_seed": seed, "case": label or "",
        "initial_x_m": initial[0], "initial_y_m": initial[1], "initial_yaw_deg": np.rad2deg(yaw),
        "success": result["success"], "phase": result["phase"], "sim_seconds": result["sim_seconds"],
        "pulse_observed_s": trace.pulse_start,
        "first_carry_pinch_loss_s": trace.first_contact_loss,
        "first_carry_both_unpinched_s": trace.first_both_unpinched,
        "first_carry_tote_origin_below_table_s": trace.first_below_table_plane,
        "final_tote_z_m": final["tote_position_m"][2],
        "final_tilt_deg": final["tote_tilt_deg"],
        "final_shelf_contact": final["shelf_contact"],
        "final_position_error_mm": final["rack_position_error_mm"],
        "final_yaw_error_deg": final["rack_yaw_error_deg"],
    }
    final_checks = trace.final_checks(final) if result["phase"] in ("done", "final_check") else None
    if final_checks is not None and all(final_checks.values()) != result["success"]:
        raise RuntimeError("Reconstructed predicates disagree with original final result")
    if label:
        write_json(output / f"{label}_details.json", {
            "trial": summary, "original_result": result,
            "reached_final_check": final_checks is not None,
            "original_final_checks": final_checks, "last_state": final,
            "table_top_z_m": trace.table_z,
        })
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results", help="new output directory")
    args = parser.parse_args()
    output = args.output.resolve()

    manifest = verify_source()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "source_sha256.json", {
        "archive": ARCHIVE.name,
        "archive_sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
        "verified_member_count": len(manifest),
        "members": manifest,
    })
    nominal = run_original_cli(output, disturbances=False)
    disturbed = run_original_cli(output, disturbances=True)
    model = mj.MjModel.from_xml_path(str(LAB / "scene.xml"))
    sweep = []
    for case in product(FORCES_N, SEEDS, DIRECTIONS):
        sweep.append(stress_trial(model, output, case))
        result = sweep[-1]
        print(f"{case}: {result['phase']}", flush=True)
    write_csv(output / "stress_sweep.csv", sweep)
    by_force = {}
    for force in FORCES_N:
        rows = [row for row in sweep if row["force_n"] == force]
        by_force[force] = {
            "trials": len(rows),
            "successes": sum(row["success"] for row in rows),
            "phase_counts": dict(Counter(row["phase"] for row in rows)),
        }
    if verify_source() != manifest:
        raise RuntimeError("Baseline sources changed during the audit")
    write_json(output / "summary.json", {
        "python": platform.python_version(), "platform": platform.platform(),
        "mujoco": mj.__version__, "numpy": np.__version__,
        "simulation_step_s": model.opt.timestep, "trace_requested_interval_s": 0.02,
        "verified_archive_members": len(manifest), "original_cli": [nominal, disturbed],
        "stress_controls": {
            "observation_available_s": OBSERVATION_AVAILABLE_S,
            "carry_pulse_start_s": CARRY_PULSE_START_S,
            "pulse_duration_s": PULSE_DURATION_S,
            "seeds": SEEDS, "world_y_directions": DIRECTIONS,
        },
        "stress_by_force_n": by_force,
    })
    print(f"Audit results: {output}", flush=True)


if __name__ == "__main__":
    main()
