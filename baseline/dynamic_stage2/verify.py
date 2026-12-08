"""Audit the paired tray experiments and the replan/clearance traces."""

from collections import Counter
import csv
import json
from math import dist
from pathlib import Path
from statistics import median

from run import HERE, write_csv


DYNAMIC_CASES = ("stationary", "carry", "orient", "lower", "twice")


def load_run(path):
    return json.loads((path / "summary.json").read_text(encoding="utf-8"))


def check_trace(path, run):
    with (path / "frames.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    measurements = []
    gates = run["gates"]
    for plan in (gate for gate in gates if gate["gate"] == "tray_target_replanned"):
        assert plan["observed_frame_s"] <= plan["time_s"] + 1e-8
        assert plan["time_s"] - plan["observed_frame_s"] <= 0.12 + 1e-8
        truth = min(rows, key=lambda row: abs(float(row["time_s"]) - plan["time_s"]))
        observed = plan["new_position_m"][:2]
        actual = [float(truth[f"rack_truth_{axis}_m"]) for axis in "xy"]
        measurements.append({
            "scene": run["scene"], "trial": run["trial"], "time_s": plan["time_s"],
            "hold_time_s": plan["hold_time_s"],
            "old_tray_x_mm": 1000 * plan["old_position_m"][0],
            "new_tray_x_mm": 1000 * observed[0], "actual_tray_x_mm": 1000 * actual[0],
            "replan_xy_error_mm": 1000 * dist(observed, actual),
            "new_yaw_deg": plan["new_yaw_deg"], "actual_yaw_deg": float(truth["rack_truth_yaw_deg"]),
        })
    assert len(measurements) == run["replan_count"]
    if run["completed"]:
        completed_events = [entry["event"] for entry in run["events"]]
        assert "independent_stable_seat_verified" in completed_events
        assert "seated_visual_tilt_confirmed" in completed_events
        assert not any(run["final_pad_contact"])
        assert run["final_xy_error_mm"] <= 12 and run["final_tilt_deg"] <= 5
    if run["controller"] == "frozen":
        assert not measurements and run["clearance_lifts"] == 0
    if run["controller"] == "adaptive" and run["completed"] and run["scene"] in ("lower", "twice"):
        interruptions = [entry["time_s"] for entry in gates
                         if entry["gate"] == "lowering_interrupted_for_tray_motion"]
        clearances = [entry for entry in gates if entry["gate"] == "moving_tray_vertical_clearance_confirmed"]
        assert interruptions and len(interruptions) == len(clearances)
        for interruption, clearance in zip(interruptions, clearances, strict=True):
            assert interruption < clearance["time_s"] and clearance["measured_bottom_z_m"] >= 0.074
        assert any(replan["time_s"] > clearances[-1]["time_s"] for replan in measurements)
    return measurements


def main():
    root = HERE / "verification"
    batch = root / "paired"
    cases, summaries, all_plans = [], [], []
    for scene in DYNAMIC_CASES:
        runs = {}
        for controller in ("adaptive", "frozen"):
            paths = sorted((batch / scene / controller).glob("trial_*/summary.json"))
            assert len(paths) == 6
            runs[controller] = [load_run(path.parent) for path in paths]
            for path, run in zip(paths, runs[controller], strict=True):
                all_plans.extend(check_trace(path.parent, run))
            selected = runs[controller]
            passing = [row for row in selected if row["completed"]]
            summaries.append({
                "scene": scene, "controller": controller, "successes": len(passing), "trials": len(selected),
                "replans": sum(row["replan_count"] for row in selected),
                "clearance_lifts": sum(row["clearance_lifts"] for row in selected),
                "max_arm_tray_penetration_mm": max(row["max_arm_tray_penetration_mm"] for row in selected),
                "median_success_time_s": median(row["time_s"] for row in passing) if passing else None,
                "median_success_xy_error_mm": median(row["final_xy_error_mm"] for row in passing) if passing else None,
                "failure_phases": json.dumps(Counter(row["phase"] for row in selected if not row["completed"])),
            })
        for index, (adaptive, frozen) in enumerate(zip(runs["adaptive"], runs["frozen"], strict=True), 1):
            assert adaptive["setup"] == frozen["setup"]
            assert adaptive["environment_schedule"] == frozen["environment_schedule"]
            assert adaptive["trial"] == frozen["trial"] == index
            assert adaptive["seed"] == frozen["seed"] == 35058
            cases.append({"scene": scene, "trial": index, "adaptive_pass": adaptive["completed"],
                          "frozen_pass": frozen["completed"], "adaptive_reason": adaptive["failure"],
                          "frozen_reason": frozen["failure"]})
    outside = sorted((root / "outside" / "outside" / "adaptive").glob("trial_*/summary.json"))
    assert len(outside) == 3
    for path in outside:
        record = load_run(path.parent)
        assert not record["completed"] and record["tray_moves_reached"] == 1
        assert any(gate["gate"] == "tray_outside_certified_region" for gate in record["gates"])
        assert not any(event["event"] == "both_jaws_independently_released" for event in record["events"])
    write_csv(root / "comparison.csv", summaries)
    write_csv(root / "paired_outcomes.csv", cases)
    write_csv(root / "replan_measurements.csv", all_plans)
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
