"""Check run evidence and summarize the paired experiments."""

import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
from statistics import median


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def audit_trial(path):
    result = json.loads(path.read_text(encoding="utf-8"))
    frames = rows(path.with_name("frames.csv"))
    contacts = rows(path.with_name("contacts.csv"))
    assert len({row["time_s"] for row in contacts}) == result["contact_steps"], path
    decisions = defaultdict(list)
    for item in rows(path.with_name("decisions.csv")):
        decisions[item["time_s"]].append(item)
    for group in decisions.values():
        eligible = [item for item in group if item["feasible"] == "True"]
        chosen = [item for item in group if item["selected"] == "True"]
        expected = [min(eligible, key=lambda item: (float(item["cost_s"]), item["candidate"]))] if eligible else []
        assert chosen == expected, path

    def gates(name):
        return [event for event in result["gates"] if event["gate"] == name]

    if result["success"]:
        assert result["seated_against_truth"] and result["contact_steps"] == 0, path
        assert all(float(row["cart_cart_clearance_mm"]) > 0 for row in frames), path
        assert all(float(row["cart_fixture_clearance_mm"]) > 0 for row in frames), path
        assert result["carry_clearance_mm"] > 0, path
    if result["mode"] == "frozen_target":
        assert not gates("tray_target_replanned"), path

    detected, replans = gates("tray_change_detected"), gates("tray_target_replanned")
    movement = next((event for event in result["tray_events"] if event["event"] == "tray_move_begin"), None)
    gate = next((event for event in gates("motion_feedback_confirmed") + gates("motion_feedback_timeout")
                 if event["motion"] == "Move to pregrasp"), None)
    if result["case"] == "stalled_left":
        assert gate and gate["gate"] == "motion_feedback_timeout", path
        assert not any(row["phase"] == "Descend outside box" for row in frames), path
    if result["case"] == "slow_left" and result["success"]:
        assert gate["elapsed_s"] > 2.05 and max(gate["left_error_mm"], gate["right_error_mm"]) <= 5., path
    if result["case"] == "combined_lower" and result["mode"] == "adaptive" and result["success"]:
        assert (gates("moving_tray_vertical_clearance_confirmed") and gates("guarded_tray_reposition")), path
    side_routes = [route for route in result["routes"] if route.startswith("side_")]
    for route in side_routes:
        assert any(item["candidate"] == route and item["selected"] == "True"
                   for group in decisions.values() for item in group), path
    return {
        **{k: result[k] for k in (
            "case", "mode", "seed", "trial", "success", "failure", "time_s", "contact_steps",
            "carry_clearance_mm", "final_xy_error_mm", "final_yaw_error_deg", "tray_moves_completed",
            "tray_replans", "clearance_lifts", "arm_tray_penetration_mm",
        )},
        "completed_route": " | ".join(result["routes"]),
        "side_route_used": bool(side_routes),
        "first_detection_delay_s": round(detected[0]["time_s"] - movement["time_s"], 3)
                                   if movement and detected else None,
        "first_target_update_s": replans[0]["time_s"] if replans else None,
        "pregrasp_elapsed_s": round(gate["elapsed_s"], 3) if gate else None,
        "log": str(path),
    }


def write(path, data):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    trials = [audit_trial(path) for path in sorted(args.root.glob("*/*/trial_*/summary.json"))]
    groups = defaultdict(list)
    for trial in trials:
        groups[trial["case"], trial["mode"]].append(trial)
    summary = []
    for (case, mode), group in sorted(groups.items()):
        passed = [row for row in group if row["success"]]
        passes = len(passed)
        summary.append({
            "case": case, "mode": mode, "trials": len(group), "passed": passes,
            "side_route_successes": sum(row["side_route_used"] for row in passed),
            "cart_contact_trials": sum(row["contact_steps"] > 0 for row in group),
            "median_success_time_s": round(median(row["time_s"] for row in passed), 3) if passes else None,
            "min_success_carry_clearance_mm": round(min(row["carry_clearance_mm"] for row in passed), 3)
                                              if passes else None,
            "median_success_final_xy_mm": round(median(row["final_xy_error_mm"] for row in passed), 3)
                                          if passes else None,
        })
    write(args.root / "trials.csv", trials)
    write(args.root / "summary.csv", summary)
    print(f"Audited {len(trials)} trials across {len(summary)} conditions.")


if __name__ == "__main__":
    main()
