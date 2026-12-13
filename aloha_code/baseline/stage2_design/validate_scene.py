"""Check the fixture and randomization with the original transfer controller."""

import argparse
import csv
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np


HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / "transfer_project" / "Carry-Lab"))
from check_lift import finger_contacts
from check_workspace import ARMS, set_tote, yaw_matrix
from run_transfer import Transfer, angle_difference, heading, run


CONFIG = json.loads((HERE / "scenario.json").read_text(encoding="utf-8"))
GUARDS = CONFIG["geometry_and_guards"]
GUIDES = ("front_guide", "back_guide")
PHASES = (
    "Settle and observe", "Close jaws and verify bilateral contact",
    "Lift the tote clear of the table", "Carry the tote above the shelf",
    "Rotate to the shelf heading", "Lower and verify shelf support",
    "Withdraw both arms", "Verify final placement",
)


def rng_for(base_seed, trial, name):
    stream = CONFIG["seed"]["stream_ids"][name]
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([base_seed, trial, stream])))


def sample_trial(base_seed, trial):
    setup, uncertainty = CONFIG["random_setup"], CONFIG["uncertainties"]
    pose, payload = setup["initial_tote_pose"], setup["restrained_payload"]
    occlusion, push = uncertainty["camera_dropout"], uncertainty["lateral_push"]
    a, b, c, d = (rng_for(base_seed, trial, n) for n in ("initial_pose", "payload_offset", "occlusion", "push"))
    record = {
        "base_seed": base_seed, "trial": trial,
        "pick_x_m": float(a.uniform(*pose["x_m"])), "pick_y_m": float(a.uniform(*pose["y_m"])),
        "pick_yaw_deg": float(a.uniform(*pose["yaw_deg"])),
        "payload_x_m": float(b.uniform(*payload["x_m"])),
        "occlusion_onset_s": float(c.uniform(*occlusion["onset_relative_phase_s"])),
        "occlusion_duration_s": float(c.uniform(*occlusion["duration_s"])),
        "push_onset_s": float(d.uniform(*push["onset_relative_phase_s"])),
        "push_duration_s": float(d.uniform(*push["duration_s"])),
        "push_force_n": float(d.uniform(*push["force_n"])),
        "push_direction_y": int(d.choice(push["direction_world_y"])),
    }
    gate, fps = occlusion["timing_probe_gate_s"], occlusion["timing_probe_frame_rate_hz"]
    frames = np.arange(int(gate * fps) + 1) / fps
    onset, end = record["occlusion_onset_s"], record["occlusion_onset_s"] + record["occlusion_duration_s"]
    latest = frames[(frames < onset) | (frames >= end)][-1]
    record["frame_age_at_nominal_gate_s"] = float(gate - latest)
    record["stale_at_nominal_gate"] = bool(gate - latest > occlusion["candidate_max_frame_age_s"])
    return record


class FixedSamples:
    """Pass explicit test draws through an existing controller RNG interface."""

    def __init__(self, values, sign=None):
        self.values = iter(values)
        self.sign = sign

    def uniform(self, _low, _high):
        return next(self.values)

    def choice(self, _choices):
        return self.sign


class SingleArmTransfer(Transfer):
    """Allow one side to attempt the lift while the other stays parked."""

    def __init__(self, model, position_draws, active):
        super().__init__(model, position_draws)
        self.active = ARMS.index(active)
        self.parked = self.arms[1 - self.active].actuators
        self.rest = self.target[self.parked].copy()

    def step(self):
        self.target[self.parked] = self.rest
        super().step()

    def grasped(self):
        return finger_contacts(self.model, self.data, self.arms[self.active], ARMS[self.active])


def load_scene(payload_x):
    spec = mj.MjSpec.from_file(str(HERE / "scene.xml"))
    payload = spec.geom("restrained_payload")
    payload_settings = CONFIG["random_setup"]["restrained_payload"]
    payload.pos[:2] = [payload_x, payload_settings["y_m"]]
    payload.mass = payload_settings["mass_kg"]
    return spec.compile()


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def guide_vertices(model, data, name, rack):
    geom = model.geom(name).id
    mesh = model.geom_dataid[geom]
    begin = model.mesh_vertadr[mesh]
    points = model.mesh_vert[begin:begin + model.mesh_vertnum[mesh]]
    world = points @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
    return (world - rack.xpos) @ rack.xmat.reshape(3, 3)


def check_fixture(model):
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    mj.mj_forward(model, data)
    rack = data.body("rack")
    rack_yaw = heading(rack.xmat.reshape(3, 3))
    rack_target = data.site("rack_target").xpos.copy()
    rotation = yaw_matrix(rack_yaw)
    guides = {model.geom(name).id for name in GUIDES}
    front, back = (guide_vertices(model, data, name, rack) for name in GUIDES)
    gap = float(min(-front[:, 1].max(), back[:, 1].min()))
    top = float(max(front[:, 2].max(), back[:, 2].max()) + rack.xpos[2])
    half_x, half_y = model.geom("tote_floor").size[:2]
    tote_id = model.body("tote").id
    pick_headings = np.linspace(*CONFIG["random_setup"]["initial_tote_pose"]["yaw_deg"], 17)
    dock_yaw = GUARDS["guard_dock_yaw_error_deg"]
    rows = []
    for category, headings, y_offsets, z_offset in (
        ("original_yaw_at_seated_height", pick_headings, (-0.008, 0, 0.008), 0),
        ("aligned_at_seated_height", np.rad2deg(rack_yaw) + np.array([-dock_yaw, 0, dock_yaw]),
         (-0.004, 0, 0.004), 0),
        ("original_yaw_above_guides", pick_headings, (0,), 0.08),
    ):
        for yaw in headings:
            for x in (-0.008, 0, 0.008):
                for y in y_offsets:
                    set_tote(model, data, rack_target + rotation @ [x, y, z_offset], np.deg2rad(yaw))
                    mj.mj_fwdPosition(model, data)
                    depth = max(
                        (-float(c.dist) for c in data.contact if set(c.geom) & guides
                         and tote_id in model.geom_bodyid[c.geom]),
                        default=0.0,
                    )
                    delta = np.deg2rad(yaw) - rack_yaw
                    extent = abs(half_x * np.sin(delta)) + abs(half_y * np.cos(delta))
                    rows.append({
                        "case": category, "world_yaw_deg": yaw, "rack_x_m": x, "rack_y_m": y,
                        "z_above_goal_m": z_offset,
                        "planar_clearance_mm": 1000 * (gap - abs(y) - extent),
                        "max_tote_guide_penetration_mm": 1000 * max(depth, 0),
                        "guide_blocks_at_0_5mm": depth > 0.0005,
                    })
    facts = {
        "rack_yaw_deg": float(np.rad2deg(rack_yaw)),
        "guide_gap_mm": 2000 * gap, "guide_top_z_mm": 1000 * top,
        "shelf_top_z_mm": 1000 * (
            float(data.geom("shelf").xpos[2]) + float(model.geom("shelf").size[2])),
        "tote_footprint_mm": [2000 * float(half_x), 2000 * float(half_y)],
    }
    return facts, rows


class TrialProbe:
    def __init__(self, transfer, save_frames=False):
        self.transfer = transfer
        self.save_frames = save_frames
        model = transfer.model
        self.tote_id = model.body("tote").id
        self.rack_id = model.body("rack").id
        self.guide_ids = {model.geom(name).id for name in GUIDES}
        self.handle_pads = [
            (model.geom(f"{side}_handle_bar").id, set(arm.pad_ids))
            for side, arm in zip(ARMS, transfer.arms, strict=True)
        ]
        self.pose_at_start = transfer.tote_pose()[0]
        self.lift_end_rise_m = None
        self.max_robot_rack_penetration_m = 0.0
        self.max_tote_guide_penetration_m = 0.0
        self.final_stable_since_s = None
        self.final_sample_s = None
        self.frames = {}
        self.rack_rotation = yaw_matrix(transfer.rack_yaw)
        rack = transfer.data.body("rack")
        front, back = (guide_vertices(model, transfer.data, name, rack) for name in GUIDES)
        self.half_gap_m = min(-front[:, 1].max(), back[:, 1].min())
        self.half_tote_xy_m = model.geom("tote_floor").size[:2]
        self.oriented_clearance_m = None
        self.carry_yaw_error_deg = None
        self.oriented_yaw_error_deg = None
        self.release_x_m = None
        self.withdrawal_m = [None, None]

    def snapshot(self):
        t = self.transfer
        model, data = t.model, t.data
        force = np.zeros(6)
        any_pad = [False, False]
        shelf_normal = 0.0
        for idx, contact in enumerate(data.contact):
            geom_ids = set(map(int, contact.geom))
            body_ids = {int(model.geom_bodyid[g]) for g in geom_ids}
            if contact.dist < 0 and self.rack_id in body_ids:
                if any(model.body(body).name.startswith(("left/", "right/")) for body in body_ids):
                    self.max_robot_rack_penetration_m = max(
                        self.max_robot_rack_penetration_m, -float(contact.dist))
                if self.tote_id in body_ids and geom_ids & self.guide_ids:
                    self.max_tote_guide_penetration_m = max(
                        self.max_tote_guide_penetration_m, -float(contact.dist))
            if contact.dist <= 0:
                for index, (handle, pads) in enumerate(self.handle_pads):
                    any_pad[index] |= handle in geom_ids and bool(pads & geom_ids)
            if geom_ids == t.shelf_pair and contact.dist <= 0.0005:
                mj.mj_contactForce(model, data, idx, force)
                shelf_normal += float(force[0] * abs(contact.frame[2]))
        position, yaw = t.tote_pose()
        offset = position - t.rack_pos
        qvel = data.joint("tote_free").qvel
        return {
            "position_error_m": float(np.linalg.norm(offset[:2])),
            "seating_height_error_m": abs(float(offset[2])),
            "yaw_error_deg": abs(float(np.rad2deg(angle_difference(t.rack_yaw, yaw)))),
            "tilt_deg": float(np.rad2deg(np.arccos(np.clip(data.body("tote").xmat[8], -1, 1)))),
            "linear_speed_m_s": float(np.linalg.norm(qvel[:3])),
            "angular_speed_rad_s": float(np.linalg.norm(qvel[3:])),
            "left_pad_touching": any_pad[0], "right_pad_touching": any_pad[1],
            "shelf_normal_weight_fraction": shelf_normal / (
                model.body_mass[self.tote_id] * abs(model.opt.gravity[2])),
            "warnings": sum(int(w.number) for w in data.warning),
        }

    def seated(self, state):
        return (
            state["position_error_m"] <= GUARDS["final_horizontal_error_m"]
            and state["seating_height_error_m"] <= GUARDS["final_seated_height_error_m"]
            and state["yaw_error_deg"] <= GUARDS["guard_dock_yaw_error_deg"]
            and state["tilt_deg"] <= GUARDS["guard_upright_error_deg"]
            and state["linear_speed_m_s"] <= GUARDS["final_linear_speed_m_s"]
            and state["angular_speed_rad_s"] <= GUARDS["final_angular_speed_rad_s"]
            and state["shelf_normal_weight_fraction"] >= GUARDS["minimum_supported_weight_fraction"]
            and not (state["left_pad_touching"] or state["right_pad_touching"] or state["warnings"])
        )

    def writerow(self, row):
        timestamp, phase = row[:2]
        state = self.snapshot()
        if phase == PHASES[2]:
            self.lift_end_rise_m = float(row[4] - self.pose_at_start[2])
        if self.save_frames and phase in PHASES:
            self.frames[phase] = self.transfer.data.qpos.copy()
        if phase == PHASES[3]:
            self.carry_yaw_error_deg = state["yaw_error_deg"]
        if phase == PHASES[4]:
            self.oriented_yaw_error_deg = state["yaw_error_deg"]
            delta = np.deg2rad(self.oriented_yaw_error_deg)
            y_error = ((np.asarray(row[2:5]) - self.transfer.rack_pos) @ self.rack_rotation)[1]
            half_extent = self.half_tote_xy_m @ np.abs([np.sin(delta), np.cos(delta)])
            self.oriented_clearance_m = float(self.half_gap_m - abs(y_error) - half_extent)
        if phase in ("Open both jaws", PHASES[-2]):
            grippers = (np.asarray(row[6:12]).reshape(2, 3) - self.transfer.rack_pos) @ self.rack_rotation
            if phase == "Open both jaws":
                self.release_x_m = grippers[:, 0]
            elif self.release_x_m is not None:
                self.withdrawal_m = ((grippers[:, 0] - self.release_x_m) * [-1, 1]).tolist()
        if phase == PHASES[-1]:
            self.final_sample_s = timestamp
            if self.seated(state):
                if self.final_stable_since_s is None:
                    self.final_stable_since_s = timestamp
            else:
                self.final_stable_since_s = None

    def report(self):
        final = self.snapshot()
        duration = 0.0 if self.final_stable_since_s is None else (
            self.final_sample_s - self.final_stable_since_s)
        withdraw_ok = all(x is not None and x >= GUARDS["minimum_observed_withdrawal_m"]
                          for x in self.withdrawal_m)
        orient_ok = (
            self.oriented_yaw_error_deg is not None
            and self.oriented_yaw_error_deg <= GUARDS["guard_dock_yaw_error_deg"]
            and self.oriented_clearance_m >= GUARDS["dock_min_planar_clearance_m"]
        )
        return {
            "lift_end_rise_mm": None if self.lift_end_rise_m is None else 1000 * self.lift_end_rise_m,
            "max_robot_rack_penetration_mm": 1000 * self.max_robot_rack_penetration_m,
            "max_tote_guide_penetration_mm": 1000 * self.max_tote_guide_penetration_m,
            "carry_yaw_error_deg": self.carry_yaw_error_deg,
            "oriented_yaw_error_deg": self.oriented_yaw_error_deg,
            "oriented_planar_clearance_mm": (
                None if self.oriented_clearance_m is None else 1000 * self.oriented_clearance_m),
            "orientation_geometry_pass": bool(orient_ok),
            "left_withdrawal_mm": None if self.withdrawal_m[0] is None else 1000 * self.withdrawal_m[0],
            "right_withdrawal_mm": None if self.withdrawal_m[1] is None else 1000 * self.withdrawal_m[1],
            "withdrawal_distance_pass": withdraw_ok,
            "stable_hold_s": duration,
            "physical_seating_pass": bool(self.seated(final) and duration >= GUARDS["final_hold_s"]),
            **final,
        }


def run_trial(record, mode, save_frames=False):
    model = load_scene(record["payload_x_m"])
    position = FixedSamples((record["pick_x_m"], record["pick_y_m"], record["pick_yaw_deg"]))
    transfer = SingleArmTransfer(model, position, mode) if mode in ARMS else Transfer(model, position)
    # All conditions share the baseline's shortest start-up wait.
    force = record["push_force_n"] if mode == "push" else 0.0
    impulse = FixedSamples((0.0, record["push_onset_s"], record["push_duration_s"], force),
                           record["push_direction_y"])
    probe = TrialProbe(transfer, save_frames)
    result = run(transfer, disturbances=impulse, trace=probe)
    return ({
        "trial": record["trial"], "mode": mode, "original_success": result["success"],
        "original_exit_phase": result["phase"], "sim_seconds": result["sim_seconds"],
        **probe.report(),
    }, probe)


def render_preview(probe, output):
    model = probe.transfer.model
    camera = mj.MjvCamera()
    camera.type = mj.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [0, 0.035, 0.145]
    camera.distance = 1.05
    camera.azimuth = 128
    camera.elevation = -43
    data = mj.MjData(model)
    panels = {}
    with mj.Renderer(model, height=420, width=640) as renderer:
        for key, phase in (("staging", PHASES[0]), ("lift", PHASES[2]),
                           ("orientation", PHASES[4]), ("seated", PHASES[-1])):
            data.qpos[:] = probe.frames[phase]
            mj.mj_forward(model, data)
            renderer.update_scene(data, camera=camera)
            panels[key] = renderer.render().copy()
    with mj.Renderer(model, height=360, width=640) as renderer:
        renderer.update_scene(data, camera="overhead_cam")
        panels["overhead"] = renderer.render().copy()
    np.savez_compressed(output / "preview_frames.npz", **panels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "validation")
    parser.add_argument("--render", action="store_true", help="save actual rendered frames")
    args = parser.parse_args()
    if CONFIG["random_setup"]["initial_tote_pose"]["z_m"] != 0.004:
        raise ValueError("Baseline test adapter expects a 4 mm initial tote origin")
    args.output.mkdir(parents=True, exist_ok=False)
    base = CONFIG["seed"]["development_base_seed"]
    records = [sample_trial(base, trial) for trial in range(1, 11)]
    write_csv(args.output / "sampled_trials.csv", records)
    model = load_scene(0)
    facts, geometry_rows = check_fixture(model)
    write_csv(args.output / "guide_sweep.csv", geometry_rows)
    stats = {}
    for category in dict.fromkeys(row["case"] for row in geometry_rows):
        rows = [row for row in geometry_rows if row["case"] == category]
        stats[category] = {
            "trials": len(rows), "blocked": sum(bool(row["guide_blocks_at_0_5mm"]) for row in rows),
            "minimum_planar_clearance_mm": float(min(row["planar_clearance_mm"] for row in rows)),
        }
    summaries = []
    for mode, inputs in (("nominal", records), ("left", records[:3]), ("right", records[:3]), ("push", records)):
        for record in inputs:
            should_render = args.render and mode == "nominal" and record["trial"] == 1
            result, probe = run_trial(record, mode, save_frames=should_render)
            summaries.append(result)
            print(mode, record["trial"], result["original_exit_phase"], result["physical_seating_pass"], flush=True)
            if should_render and result["physical_seating_pass"]:
                render_preview(probe, args.output)
    write_csv(args.output / "motion_trials.csv", summaries)
    report = {
        "mujoco": mj.__version__, "numpy": np.__version__,
        "physics_timestep_s": float(model.opt.timestep), "trace_interval_s": 0.02,
        "tote_mass_with_payload_kg": float(model.body("tote").mass.item()),
        "physical_geometry": facts, "geometry_sweep": stats,
        "camera_timing_probe": {
            "trials": len(records), "stale_frames_at_nominal_gate": sum(r["stale_at_nominal_gate"] for r in records),
        },
        "motion": {
            mode: {
                "trials": len(items),
                "baseline_controller_successes": sum(bool(r["original_success"]) for r in items),
                "physical_seating_passes": sum(bool(r["physical_seating_pass"]) for r in items),
                "orientation_geometry_passes": sum(r["orientation_geometry_pass"] for r in items),
                "withdrawal_distance_passes": sum(r["withdrawal_distance_pass"] for r in items),
                "max_robot_rack_penetration_mm": max(r["max_robot_rack_penetration_mm"] for r in items),
            }
            for mode in ("nominal", "left", "right", "push")
            for items in [[r for r in summaries if r["mode"] == mode]]
        },
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
