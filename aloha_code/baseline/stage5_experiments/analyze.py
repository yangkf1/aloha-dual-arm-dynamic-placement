"""Audit the locked batch and tabulate matched outcomes and trajectory errors."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from math import sqrt
from pathlib import Path
from statistics import median

import numpy as np


HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
STEPS = (
    ("0 Observe", ("Observe",)),
    ("1 Approach", ("Move to pregrasp", "Descend outside box", "Align to visual handles")),
    ("2 Grasp", ("Verify bilateral pinch", "Reopen and track handles")),
    ("3 Lift", ("Lift", "Confirm in-air grasp")),
    ("4 Carry", ("Carry above rack",)),
    ("5 Orient", ("Orient above guides", "Verify dock clearance")),
    ("6 Seat", ("Lower inside guides", "Transfer load to shelf")),
    ("7 Release", ("Release both jaws", "Observe seated tote", "Withdraw", "Verify stable seat")),
)
STEP_BY_PHASE = {phase: step for step, phases in STEPS for phase in phases}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def nominal_path(output, condition, controller, trial):
    return output / "runs" / condition / controller / f"trial_{trial:02d}"


def load_locked(output):
    block = json.loads((output / "batch_complete.json").read_text(encoding="utf-8"))
    rows, configs = {}, {}
    for condition, controllers in PROTOCOL["cells"].items():
        for controller in controllers:
            for trial in PROTOCOL["trial_indices"]:
                directory = nominal_path(output, condition, controller, trial)
                row = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
                setup, variant = row["setup"], PROTOCOL["controllers"][controller]
                scenario = PROTOCOL["conditions"][condition]
                if (row["condition"], row["controller"], setup["trial"]) != (condition, controller, trial):
                    raise ValueError(f"Unexpected run identity at {directory}")
                if (setup["base_seed"] != PROTOCOL["base_seed"] or configs.setdefault(trial, setup) != setup
                        or variant != row["settings"] or row["scheduled_push"] != scenario["push"]
                        or row["scheduled_dropout"] != scenario["dropout"]):
                    raise ValueError(f"Run settings differ from matched protocol: {directory}")
                if (not variant["trim"] and row["max_translation_trim_mm"] != 0
                        or not scenario["push"] and row["push_reached"]
                        or not scenario["dropout"] and row["dropout_reached"]
                        or not variant["vision_recovery"] and row["vision_hold_s"] is not None):
                    raise ValueError(f"Unexpected active intervention at {directory}")
                if row["task_completed"] != (row["stop_reason"] is None and row["seated_against_truth"]):
                    raise ValueError(f"Outcome does not match the fixed criterion: {directory}")
                frame_path = directory / "frames.csv"
                if not frame_path.is_file() or not (directory / "control.csv").is_file():
                    raise ValueError(f"Missing raw logs at {directory}")
                rows[condition, controller, trial] = row
    if len(rows) != block["trials"] or len(rows) != 140:
        raise ValueError("The predeclared matrix is incomplete")
    return rows


def wilson_bounds(successes, total):
    z = 1.95996398454005
    p = successes / total
    scale = 1 + z * z / total
    center = (p + z * z / (2 * total)) / scale
    radius = z * sqrt((p * (1 - p) + z * z / (4 * total)) / total) / scale
    return max(0, center - radius), min(1, center + radius)


def median_or_blank(values):
    return median(values) if values else None


def one_trial_rows(runs):
    rows = []
    for (condition, controller, index), trial in runs.items():
        rows.append({
            "condition": condition, "controller": controller, "trial": index,
            "completed": trial["task_completed"], "phase": trial["exit_phase"],
            "failure": (trial["stop_reason"] or "offline final placement check")
            if not trial["task_completed"] else "",
            "pulse_reached": trial["push_reached"], "dropout_reached": trial["dropout_reached"],
            "force_world_y_n": trial["applied_pulse_n"], "sim_time_s": trial["sim_time_s"],
            "final_xy_error_mm": trial["final_xy_error_mm"] if trial["task_completed"] else None,
            "final_yaw_error_deg": trial["final_yaw_error_deg"] if trial["task_completed"] else None,
            "final_tilt_deg": trial["final_tilt_deg"] if trial["task_completed"] else None,
            "carry_pause_s": trial["recovery_pause_s"], "vision_hold_s": trial["vision_hold_s"],
            "maximum_trim_mm": trial["max_translation_trim_mm"], "logged_frames": trial["frames"],
        })
    return rows


def cells_and_failures(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["condition"], row["controller"]].append(row)
    summaries, failures = [], []
    for (condition, controller), trials in grouped.items():
        passing = [row for row in trials if row["completed"]]
        lower, upper = wilson_bounds(len(passing), len(trials))
        info = {
            "condition": condition, "controller": controller, "n": len(trials), "successful": len(passing),
            "rate_percent": 100 * len(passing) / len(trials),
            "wilson_low_percent": 100 * lower, "wilson_high_percent": 100 * upper,
            "push_reached": sum(r["pulse_reached"] for r in trials),
            "dropout_reached": sum(r["dropout_reached"] for r in trials),
            "carry_recoveries": sum(r["carry_pause_s"] is not None for r in trials),
            "vision_recoveries": sum(r["vision_hold_s"] is not None for r in trials),
        }
        for key in ("final_xy_error_mm", "final_yaw_error_deg", "final_tilt_deg", "sim_time_s"):
            info[f"median_success_{key}"] = median_or_blank([r[key] for r in passing])
        for key in ("carry_pause_s", "vision_hold_s"):
            info[f"median_{key}"] = median_or_blank([r[key] for r in trials if r[key] is not None])
        summaries.append(info)
        counts = Counter((r["phase"], r["failure"]) for r in trials if not r["completed"])
        failures += [{"condition": condition, "controller": controller, "phase": phase,
                      "reason": reason, "count": count}
                     for (phase, reason), count in sorted(counts.items())]
    return summaries, failures


def matched_contrasts(runs):
    triplets = [(condition, "full", alternative) for condition in PROTOCOL["conditions"]
                for alternative in ("no_trim", "no_vision_recovery")]
    triplets += [("push", "fixed_preload", "baseline"), ("push", "full", "fixed_preload")]
    rows = []
    for condition, a, b in triplets:
        pairs = [(runs[condition, a, idx], runs[condition, b, idx]) for idx in PROTOCOL["trial_indices"]]
        wins = [one["setup"]["trial"] for one, other in pairs if one["task_completed"] and not other["task_completed"]]
        losses = [one["setup"]["trial"] for one, other in pairs if not one["task_completed"] and other["task_completed"]]
        both = [(one, other) for one, other in pairs if one["task_completed"] and other["task_completed"]]
        rows.append({
            "condition": condition, "first": a, "second": b, "matched_trials": len(pairs),
            "both_pass": len(both), "first_only": len(wins), "second_only": len(losses),
            "both_fail": len(pairs) - len(both) - len(wins) - len(losses),
            "difference_percentage_points": 100 * (len(wins) - len(losses)) / len(pairs),
            "first_only_trials": " ".join(map(str, wins)), "second_only_trials": " ".join(map(str, losses)),
            "median_xy_difference_on_joint_success_mm": median_or_blank(
                [one["final_xy_error_mm"] - other["final_xy_error_mm"] for one, other in both]),
            "median_sim_time_difference_on_joint_success_s": median_or_blank(
                [one["sim_time_s"] - other["sim_time_s"] for one, other in both]),
        })
    return rows


def phase_tracking(output, runs):
    groups = {}
    for (condition, controller, index), run in runs.items():
        frame_rows = read_csv(nominal_path(output, condition, controller, index) / "frames.csv")
        times = [float(row["time_s"]) for row in frame_rows]
        if len(times) != run["frames"] or times != sorted(set(times)):
            raise ValueError("Trial frames are missing or are out of order")
        for row in frame_rows:
            group = STEP_BY_PHASE[row["phase"]]
            value = groups.setdefault((condition, controller, group), {
                "trials": set(), "left": [], "right": [], "cargo": [], "yaw": [], "span_error": [],
            })
            value["trials"].add(index)
            value["left"].append(float(row["left_tracking_error_mm"]))
            value["right"].append(float(row["right_tracking_error_mm"]))
            span_error_m = [
                (float(row[f"right_site_{axis}_m"]) - float(row[f"left_site_{axis}_m"]))
                - (float(row[f"right_target_{axis}_m"]) - float(row[f"left_target_{axis}_m"]))
                for axis in "xyz"
            ]
            value["span_error"].append(1000 * sqrt(sum(x * x for x in span_error_m)))
            if row["cargo_target_error_mm"]:
                value["cargo"].append(float(row["cargo_target_error_mm"]))
                value["yaw"].append(float(row["cargo_target_yaw_error_deg"]))
    rows = []
    for (condition, controller, group), values in groups.items():
        rows.append({
            "condition": condition, "controller": controller, "step": group,
            "trials_reaching_step": len(values["trials"]), "frames": len(values["left"]),
            "left_tracking_p95_mm": float(np.percentile(values["left"], 95)),
            "right_tracking_p95_mm": float(np.percentile(values["right"], 95)),
            "inter_gripper_displacement_p95_mm": float(np.percentile(values["span_error"], 95)),
            "cargo_target_p95_mm": float(np.percentile(values["cargo"], 95)) if values["cargo"] else None,
            "cargo_yaw_p95_deg": float(np.percentile(values["yaw"], 95)) if values["yaw"] else None,
        })
    return rows


def select_cases(runs):
    selected = []
    strategies = (
        ("vision_recovery", "no_vision_recovery", ("combined", "dropout")),
        ("shared_trim", "no_trim", ("push", "combined")),
    )
    for name, alternative, conditions in strategies:
        pairs = [(condition, trial, runs[condition, "full", trial], runs[condition, alternative, trial])
                 for condition in conditions for trial in PROTOCOL["trial_indices"]]
        favorable = [pair for pair in pairs if pair[2]["task_completed"] and not pair[3]["task_completed"]]
        differing = [pair for pair in pairs if pair[2]["task_completed"] != pair[3]["task_completed"]]
        joint_success = [pair for pair in pairs if pair[2]["task_completed"] and pair[3]["task_completed"]]
        condition, index, full, ablated = (favorable or differing or joint_success or pairs)[0]
        selected.append({
            "purpose": name, "condition": condition, "trial": index, "alternative": alternative,
            "selection": ("lowest predeclared full-pass/ablation-fail pair" if favorable else
                          "lowest discordant pair" if differing else "matched illustration"),
            "full_pass": full["task_completed"], "alternative_pass": ablated["task_completed"],
            "full_exit_phase": full["exit_phase"], "alternative_exit_phase": ablated["exit_phase"],
            "alternative_stop_reason": ablated["stop_reason"], "setup": full["setup"],
        })
    reverse = next((index for index in PROTOCOL["trial_indices"]
                    if not runs["push", "full", index]["task_completed"]
                    and runs["push", "no_trim", index]["task_completed"]), None)
    if reverse is not None and not any(
            case["condition"] == "push" and case["trial"] == reverse
            and case["alternative"] == "no_trim" for case in selected):
        full, ablated = runs["push", "full", reverse], runs["push", "no_trim", reverse]
        selected.append({
            "purpose": "trim_limit", "condition": "push", "trial": reverse, "alternative": "no_trim",
            "selection": "supplemental reverse pair selected after the fixed outcomes",
            "full_pass": False, "alternative_pass": True, "full_exit_phase": full["exit_phase"],
            "full_stop_reason": full["stop_reason"], "alternative_exit_phase": ablated["exit_phase"],
            "alternative_stop_reason": ablated["stop_reason"], "setup": full["setup"],
        })
    return selected


def reverse_load_evidence(output, cases, runs):
    case = next((case for case in cases if case["purpose"] == "trim_limit"), None)
    if case is None:
        return
    model = json.loads((HERE.parent / "stage2_design" / "verification" / "summary.json").read_text(encoding="utf-8"))
    scenario = json.loads((HERE.parent / "stage2_design" / "scenario.json").read_text(encoding="utf-8"))
    weight = model["tote_mass_with_payload_kg"] * 9.81
    threshold = scenario["geometry_and_guards"]["minimum_supported_weight_fraction"] * weight
    condition, index = case["condition"], case["trial"]
    report = {"condition": condition, "trial": index, "minimum_support_n": threshold, "versions": {}}
    for controller in ("full", case["alternative"]):
        run = runs[condition, controller, index]
        raw = read_csv(nominal_path(output, condition, controller, index) / "control.csv")
        load = [row for row in raw if row["phase"] == "Transfer load to shelf"]
        last_below = []
        for row in reversed(load):
            if float(row["shelf_vertical_load_n"]) >= threshold:
                break
            last_below.append(row)
        report["versions"][controller] = {
            "task_completed": run["task_completed"], "stop_reason": run["stop_reason"],
            "max_shared_trim_mm": run["max_translation_trim_mm"],
            "start_support_n": float(load[0]["shelf_vertical_load_n"]) if load else None,
            "end_support_n": float(load[-1]["shelf_vertical_load_n"]) if load else None,
            "sampled_final_continuous_support_gap_s": (
                float(last_below[0]["time_s"]) - float(last_below[-1]["time_s"]) if last_below else 0.0),
            "observed_placement_xy_error_mm": run["final_xy_error_mm"] if run["task_completed"] else None,
        }
    (output / "trim_limit_support.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "verification")
    output = parser.parse_args().output
    runs = load_locked(output)
    trials = one_trial_rows(runs)
    cells, failures = cells_and_failures(trials)
    contrasts = matched_contrasts(runs)
    cases = select_cases(runs)
    write_csv(output / "trials.csv", trials)
    write_csv(output / "cell_results.csv", cells)
    write_csv(output / "failure_breakdown.csv", failures)
    write_csv(output / "paired_effects.csv", contrasts)
    write_csv(output / "phase_tracking.csv", phase_tracking(output, runs))
    (output / "case_selection.json").write_text(json.dumps(cases, indent=2) + "\n", encoding="utf-8")
    reverse_load_evidence(output, cases, runs)
    for cell in cells:
        print(f"{cell['condition']:9} {cell['controller']:19} {cell['successful']}/{cell['n']}")
    for case in cases:
        print(f"Example {case['purpose']}: {case['condition']} trial {case['trial']}")


if __name__ == "__main__":
    main()
