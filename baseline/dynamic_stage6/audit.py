"""Verify plan coverage, provenance and independently measured trial outcomes."""

import argparse
import csv
from math import sqrt
import json
from pathlib import Path
from statistics import median
import sys

from evaluate import HERE, PROTOCOL, ROOT, plan_cases, verify_lock

sys.path.insert(0, str(ROOT))
from dynamic_stage5.verify import load_trial, read_table


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def first_visible_after(frames, zone_end):
    return next((float(f["time_s"]) - zone_end for f in frames
                 if float(f["time_s"]) >= zone_end and f["cart_b_status"] == "measured"), None)


def collect(root):
    expected = {(case, index, strategy) for group in PROTOCOL["batches"] for case, index, strategy in plan_cases(group)}
    rows, seen, faults = [], set(), []
    matched_rows = {}
    for path in sorted(root.glob("*/*/*/trial_*/evaluation.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        raw = load_trial(path.with_name("summary.json"))
        key = meta["case"], meta["trial"], meta["strategy"]
        assert key in expected and key not in seen, key
        seen.add(key)
        case = meta["case"]
        config = PROTOCOL["cases"][case]
        assert raw["scene"] == config["scene"] and raw["strategy"] == meta["strategy"], path
        assert raw["trial"] == meta["trial"] and raw["seed"] == meta["seed"] == PROTOCOL["seed"], path
        assert raw["success"] == meta["success"] and raw["failure"] == meta["failure"], path
        assert meta["sensor_mode"] == config["sensor"] and meta["impulse"] == config["impulse"], path
        reference = matched_rows.setdefault((raw["scene"], raw["trial"]), raw)
        assert all(raw[field] == reference[field] for field in ("setup", "obstacle_schedules", "obstacles")), path

        assert raw["cart_cart_min_clearance_mm"] > 0, path
        assert raw["cart_fixture_min_clearance_mm"] > 0, path
        frames = read_table(path.with_name("frames.csv"))
        servo = read_table(path.with_name("control.csv"))
        mask_frames = [f for f in frames if f["cart_b_masked"] == "True"]
        impulse_frames = [f for f in servo if float(f["push_world_y_n"]) != 0]
        planned = meta["sensor_windows_s"]
        mode = meta["sensor_mode"]
        recovery = None
        onset = None
        length = None
        if mode == "transient":
            [[name, onset, end]] = planned
            assert name == "cart_b", path
            length = end - onset
            start_sim = raw["carry_start_s"] + onset
            end_sim = raw["carry_start_s"] + end
            for f in mask_frames:
                assert start_sim - 1e-6 <= float(f["time_s"]) < end_sim + 1e-6, path
            recovery = first_visible_after(frames, end_sim)
        elif mode == "none":
            assert not mask_frames, path
        if case == "nominal":
            assert raw["strategy"] == "adaptive" and raw["carried_routes"] == ["direct"], path
        if not meta["impulse"]:
            assert not impulse_frames, path
        if impulse_frames:
            expected_force = raw["setup"]["push_force_n"] * raw["setup"]["push_direction_y"]
            assert all(abs(float(f["push_world_y_n"]) - expected_force) < 1e-8 for f in impulse_frames)

        guard_stop = any(g["gate"] == "traffic_hold_timeout" for g in raw["gates"]) and not raw["cart_contact_steps"]
        certified_stop = guard_stop and not raw["success"] and bool(mask_frames)
        clearance = [v for v in raw["min_robot_clearance_mm"].values() if v is not None]
        rows.append({
            "case": case, "strategy": meta["strategy"], "trial": meta["trial"], "seed": meta["seed"],
            "task_success": raw["success"], "safe_stop_expected": case == "persistent_loss",
            "safe_stop_observed": certified_stop, "seated": raw["seated"], "failure": raw["failure"],
            "last_phase": raw["phase"], "time_s": raw["time_s"], "hold_s": raw["hold_s"],
            "cart_contact_steps": raw["cart_contact_steps"],
            "min_carry_clearance_mm": min(clearance) if clearance else None,
            "min_cart_cart_clearance_mm": raw["cart_cart_min_clearance_mm"],
            "min_cart_fixture_clearance_mm": raw["cart_fixture_min_clearance_mm"],
            "post_start_replans": sum(g["reason"] != "initial" for g in raw["switches"]),
            "min_cost_decisions": raw["feasible_decisions"], "decision_count": raw["planning_decisions"],
            "final_route": " | ".join(raw["carried_routes"]),
            "final_xy_error_mm": raw["final_xy_error_mm"], "final_yaw_error_deg": raw["final_yaw_error_deg"],
            "final_tilt_deg": raw["final_tilt_deg"],
            "data_path": str(path.parent.relative_to(root)),
        })
        if mode != "none" or meta["impulse"]:
            faults.append({
                "case": case, "trial": meta["trial"], "task_success": raw["success"],
                "sensor_onset_relative_s": onset, "sensor_duration_s": length, "masked_frames": len(mask_frames),
                "expired_while_masked_frames": sum(f["cart_b_status"] == "stale" for f in mask_frames),
                "reacquisition_after_mask_s": recovery, "sampled_impulse_onset_s": raw["setup"]["push_onset_s"]
                                                                    if meta["impulse"] else None,
                "sampled_impulse_duration_s": raw["setup"]["push_duration_s"] if meta["impulse"] else None,
                "observed_impulse_n": float(impulse_frames[0]["push_world_y_n"]) if impulse_frames else None,
                "impulse_samples": len(impulse_frames), "contact_steps": raw["cart_contact_steps"],
                "hold_s": raw["hold_s"], "failure": raw["failure"],
            })
    assert seen == expected, f"Incomplete trial matrix. Missing {sorted(expected - seen)}"
    nominal = json.loads((root / "nominal_completed.json").read_text(encoding="utf-8"))
    assert [(x["trial"], x["strategy"]) for x in nominal] == [(i, "adaptive") for i in PROTOCOL["indices"]]
    order = ("case", "strategy", "trial")
    rows.sort(key=lambda row: tuple(row[k] for k in order))
    faults.sort(key=lambda row: (row["case"], row["trial"]))
    return rows, faults


def wilson(successes, n):
    z = 1.959963984540054
    p = successes / n
    center = p + z*z/(2*n)
    width = z * sqrt(p*(1-p)/n + z*z/(4*n*n))
    denominator = 1 + z*z/n
    return max(0., (center - width)/denominator), min(1., (center + width)/denominator)


def summarize(rows):
    metrics = []
    for case, strategy in sorted({(r["case"], r["strategy"]) for r in rows}):
        group = [r for r in rows if r["case"] == case and r["strategy"] == strategy]
        passed = [r for r in group if r["task_success"]]
        lower, upper = wilson(len(passed), len(group))
        metrics.append({
            "case": case, "strategy": strategy, "trials": len(group), "task_successes": len(passed),
            "safe_stops": sum(r["safe_stop_observed"] for r in group),
            "wilson_low_95": round(lower, 4), "wilson_high_95": round(upper, 4),
            "contact_trials": sum(r["cart_contact_steps"] > 0 for r in group),
            "median_hold_s": round(median(r["hold_s"] for r in group), 3),
            "median_success_duration_s": round(median(r["time_s"] for r in passed), 3) if passed else None,
            "median_final_xy_success_mm": round(median(r["final_xy_error_mm"] for r in passed), 3) if passed else None,
            "min_carry_clearance_success_mm": round(min(r["min_carry_clearance_mm"] for r in passed), 3)
                                              if passed else None,
            "min_cost_decisions": sum(r["min_cost_decisions"] for r in group),
            "non_initial_replans": sum(r["post_start_replans"] for r in group),
        })
    return metrics


def paired_comparisons(rows):
    comparisons = []
    for case in ("traffic", "park", "change"):
        adaptive = {r["trial"]: r for r in rows if r["case"] == case and r["strategy"] == "adaptive"}
        for strategy in ("fixed", "wait"):
            baseline = {r["trial"]: r for r in rows if r["case"] == case and r["strategy"] == strategy}
            paired = [(a, baseline[i]) for i, a in adaptive.items()]
            complete = [(a, b) for a, b in paired if a["task_success"] and b["task_success"]]
            comparisons.append({
                "case": case, "baseline": strategy, "matched_pairs": len(paired),
                "both_passed": len(complete),
                "adaptive_only_passed": sum(a["task_success"] and not b["task_success"] for a, b in paired),
                "baseline_only_passed": sum(b["task_success"] and not a["task_success"] for a, b in paired),
                "median_time_saved_paired_success_s": round(median(b["time_s"] - a["time_s"] for a, b in complete), 3)
                                                     if complete else None,
                "median_hold_reduction_s": round(median(b["hold_s"] - a["hold_s"] for a, b in paired), 3),
            })
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=HERE / "verification")
    args = parser.parse_args()
    verify_lock()
    rows, faults = collect(args.root)
    write_table(args.root / "all_trials.csv", rows)
    write_table(args.root / "condition_summary.csv", summarize(rows))
    write_table(args.root / "paired_comparison.csv", paired_comparisons(rows))
    write_table(args.root / "fault_recovery.csv", faults)
    failures = [row for row in rows if not row["task_success"]]
    if failures:
        write_table(args.root / "failures.csv", failures)
    print(f"Audited all {len(rows)} planned trials, including {len(faults)} fault injections.")


if __name__ == "__main__":
    main()
