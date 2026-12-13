"""Audit stage-one gates and compare both force directions with locked controllers."""

from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median

from control import ALIGN_ANGLE_DEG, ALIGN_POSITION_M, CARRY_HORIZONTAL_M, PINCH_HOLD_S
from experiment import GUARDS, TUNING, write_csv
from run import HERE, verify_locked_sources


EXPECTED = {
    "nominal": 0,
    "positive": 1,
    "negative": -1,
}


def cases(directory, condition, version):
    return [json.loads(path.read_text(encoding="utf-8"))
            for path in sorted((directory / condition / version).glob("trial_*/summary.json"))]


def check_run(run, directory):
    assert run["reseat_attempts"] <= 1
    if run["controller"] != "revised" or not run["completed"]:
        return
    by_gate = {row["gate"]: row for row in reversed(run["gates"])}
    align = by_gate["bilateral_handle_alignment"]
    assert max(align["position_error_m"]) <= ALIGN_POSITION_M
    assert max(align["orientation_error_deg"]) <= ALIGN_ANGLE_DEG
    assert by_gate["continuous_bilateral_pinch"]["window_s"] >= PINCH_HOLD_S - 1e-9
    assert by_gate["high_carry_arrival_confirmed"]["horizontal_error_m"] <= CARRY_HORIZONTAL_M
    assert by_gate["seated_visual_tilt_confirmed"]["tilt_deg"] <= GUARDS["guard_upright_error_deg"]
    assert by_gate["seated_visual_tilt_confirmed"]["method"] == "seated_full_rotation"
    events = {row["event"]: row["time_s"] for row in run["events"]}
    assert events["distributed_shelf_support_confirmed"] < events["both_jaws_independently_released"]
    assert events["both_jaws_independently_released"] < events["independent_stable_seat_verified"]
    assert not any(run["final_pad_contact"])
    sample_path = directory / run["condition"] / "revised" / f"trial_{run['trial']:02d}" / "control.csv"
    with sample_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    support_end = events["distributed_shelf_support_confirmed"]
    window = [r for r in rows if support_end - 0.14 <= float(r["time_s"]) <= support_end
              and r["phase"] == "Transfer load to shelf"]
    assert len(window) >= 12
    assert min(float(r["shelf_vertical_load_n"]) for r in window) >= 0.3977464 * 9.81 * (
        GUARDS["minimum_supported_weight_fraction"])
    assert min(float(r["pressure_minor_spread_mm"]) for r in window) >= (
        1000 * TUNING["shelf_pressure_minor_spread_m"])
    if run["reseat_attempts"]:
        assert events["reseat_requested"] < events["reseat_entrance_reached"] < support_end


def summarize(label, condition, versions, rows, contrasts):
    for name, runs in versions:
        successful = [run for run in runs if run["completed"]]
        rows.append({
            "batch": label, "condition": condition, "controller": name, "successful": len(successful),
            "trials": len(runs), "successful_reseats": sum(run["reseat_attempts"] for run in successful),
            "median_xy_mm": median(run["final_xy_error_mm"] for run in successful) if successful else None,
            "median_time_s": median(run["time_s"] for run in successful) if successful else None,
            "failure_phases": json.dumps(Counter(run["phase"] for run in runs if not run["completed"])),
        })
    locked, revised = (runs for _, runs in versions)
    pairs = list(zip(locked, revised, strict=True))
    contrasts.append({
        "batch": label, "condition": condition,
        "revised_only": sum(new["completed"] and not old["completed"] for old, new in pairs),
        "locked_only": sum(old["completed"] and not new["completed"] for old, new in pairs),
        "both_pass": sum(old["completed"] and new["completed"] for old, new in pairs),
        "both_fail": sum(not old["completed"] and not new["completed"] for old, new in pairs),
    })


def main():
    verify_locked_sources()
    root = HERE / "verification"
    rows, contrasts = [], []
    for condition, direction in EXPECTED.items():
        directory = root / "paired"
        versions = [(name, cases(directory, condition, name)) for name in ("locked", "revised")]
        locked, revised = (runs for _, runs in versions)
        assert len(locked) == len(revised) == 10
        for index, (a, b) in enumerate(zip(locked, revised, strict=True), 1):
            assert a["setup"] == b["setup"] and a["seed"] == b["seed"] == 25058 and a["trial"] == b["trial"] == index
            assert a["push_n"] == b["push_n"]
            assert (a["push_n"] > 0) - (a["push_n"] < 0) == direction
            check_run(b, directory)
        summarize("new_seed_25058", condition, versions, rows, contrasts)

    stage5 = HERE.parent / "stage5_experiments"
    for condition in ("positive", "negative"):
        directory = root / "regression"
        revised = cases(directory, condition, "revised")
        assert len(revised) == 10 and all(run["seed"] == 15058 for run in revised)
        previous = []
        for run in revised:
            trial = f"trial_{run['trial']:02d}"
            original_path = stage5 / "verification" / "runs" / "push" / "full" / trial / "summary.json"
            old = json.loads(original_path.read_text(encoding="utf-8"))
            if old["applied_pulse_n"] != run["push_n"]:
                mirrored_path = stage5 / "direction_check" / "runs" / "full" / trial / "summary.json"
                old = json.loads(mirrored_path.read_text(encoding="utf-8"))
            assert old["setup"] == run["setup"] and old["applied_pulse_n"] == run["push_n"]
            previous.append({"completed": old["task_completed"], "reseat_attempts": 0,
                             "phase": old["exit_phase"], "time_s": old["sim_time_s"],
                             "final_xy_error_mm": old["final_xy_error_mm"]})
            check_run(run, directory)
        summarize("previous_seed_15058", condition, [("locked", previous), ("revised", revised)], rows, contrasts)
    write_csv(root / "comparison.csv", rows)
    write_csv(root / "paired_outcomes.csv", contrasts)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
