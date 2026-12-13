"""Check cart-tracking tolerances, identity, and stale/reacquisition transitions."""

import csv
import json
from math import hypot
from pathlib import Path

import numpy as np

from cart_scene import FAMILIES, plan_cart
from cart_track import MAX_PREDICTION_AGE_S, CartTracker
from experiment import write_csv
from vision import Pose


HERE = Path(__file__).resolve().parent


def check_tracker():
    tracker = CartTracker()

    def pose(t, x=0.08):
        return Pose(np.array([x, -.28, 0]), np.eye(3), t, .5, (10, 11), "level")

    assert tracker.update(0, pose(0)).status == "reacquiring"
    assert tracker.update(.03, pose(.03)).status == "measured"
    suspect = tracker.update(.06, pose(.06, .23))
    assert suspect.status == "predicted" and tracker.rejected_count == 1
    assert abs(suspect.position_m[0] - .08) < .002
    short = tracker.update(.18, None)
    assert short.status == "predicted" and short.position_sigma_m > suspect.position_sigma_m
    expired = tracker.update(.24, None)
    assert expired.status == "stale" and expired.position_m is None and expired.velocity_m_s is None
    assert tracker.update(.33, pose(.33)).status == "reacquiring"
    assert tracker.update(.36, pose(.36)).status == "measured"


def load(path):
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    with (path / "observations.csv").open(newline="", encoding="utf-8") as stream:
        frames = list(csv.DictReader(stream))
    assert len(frames) == summary["frames"]
    times = [float(row["time_s"]) for row in frames]
    assert times == sorted(set(times))
    return summary, frames


def validate_frames(frames):
    for row in frames:
        if row["tote_observed"] == "True":
            assert set(map(int, row["tote_marker_ids"].split())) <= {0, 1}
        if row["tray_observed"] == "True":
            assert set(map(int, row["tray_marker_ids"].split())) <= {2, 3, 4, 5}
        assert set(map(int, row["cart_observed_ids"].split())) <= {10, 11}
        state = row["cart_status"]
        if row["cart_measurement_withheld"] == "True":
            assert state != "measured" and not row["cart_observed_ids"]
        if state in ("stale", "reacquiring"):
            assert not row["cart_est_x_m"] and not row["cart_est_vx_m_s"]
        if state == "predicted":
            assert float(row["time_s"]) - float(row["cart_source_time_s"]) <= MAX_PREDICTION_AGE_S + 1e-6


def main():
    check_tracker()
    root = HERE / "verification"
    sensing, outcomes, all_rows, recoveries = [], [], [], []
    for family in FAMILIES:
        for index in range(1, 5):
            case = root / "tracking" / family / f"trial_{index:02d}"
            result, frames = load(case)
            validate_frames(frames)
            assert result["seed"] == 45058 and result["kind"] == family
            seed = result["seed"]
            assert plan_cart(seed, index, family) == plan_cart(seed, index, family)
            assert plan_cart(seed, index, family) != plan_cart(seed + 1, index, family)
            assert result["tray_moves_finished"] == 1
            short, long = result["dropout_recovery"]
            assert short["predicted_frames"] > 0
            assert long["stale_frames"] > 0
            for event in (short, long):
                assert event["recovered_after_s"] is not None and event["recovered_after_s"] < .14
            for name, event in (("short", short), ("long", long)):
                recoveries.append({"family": family, "trial": index, "dropout": name, **event})
            sensing.append(result)
            all_rows.extend(frames)
    for index in (1, 3, 6):
        case = root / "integration" / f"trial_{index:02d}"
        result, frames = load(case)
        validate_frames(frames)
        assert result["completed"] and not result["cart_contact_samples"] and result["tray_moves_finished"] == 1
        assert any(row["phase"] == "Carry above rack" and row["cart_status"] == "measured"
                   and row["tote_observed"] == row["tray_observed"] == "True"
                   and hypot(float(row["cart_true_vx_m_s"]), float(row["cart_true_vy_m_s"])) > .10
                   for row in frames)
        outcomes.append({
            "trial": index, "completed": result["completed"], "frames": result["frames"],
            "all_three_detected_frames": result["all_three_detected_frames"],
            "cart_contact_samples": result["cart_contact_samples"], "final_xy_error_mm": result["final_xy_error_mm"],
        })

    observed = [row for row in all_rows if row["cart_status"] == "measured"]
    velocity = [row for row in observed if hypot(
        float(row["cart_true_vx_m_s"]), float(row["cart_true_vy_m_s"])) > .07]
    short_max = max(row["recovered_after_s"] for row in recoveries if row["dropout"] == "short")
    long_max = max(row["recovered_after_s"] for row in recoveries if row["dropout"] == "long")
    stats = {
        "independent_routes": len(sensing), "dropout_events": len(recoveries),
        "frames": len(all_rows), "cart_measurements": len(observed), "moving_measured_frames": len(velocity),
        "max_cart_speed_m_s": max(row["max_cart_speed_m_s"] for row in sensing),
        "max_cart_accel_m_s2": max(row["max_cart_accel_m_s2"] for row in sensing),
        "max_short_timeout_recovery_s": short_max, "max_long_timeout_recovery_s": long_max,
        "all_three_observed_frames": sum(result["all_three_detected_frames"] for result in sensing),
        "frames_not_withheld": sum(result["frames_not_withheld"] for result in sensing),
        "moving_velocity_direction_correct": sum(float(row["cart_true_vx_m_s"]) * float(row["cart_est_vx_m_s"])
                                                 + float(row["cart_true_vy_m_s"]) * float(row["cart_est_vy_m_s"]) > 0
                                                 for row in velocity),
        "integrations": outcomes,
    }
    for key in ("cart_position_error_mm", "cart_velocity_error_mm_s", "cart_yaw_error_deg"):
        stats[f"p95_{key}"] = float(np.percentile([float(row[key]) for row in observed], 95))
    stats["p95_moving_cart_velocity_error_mm_s"] = float(np.percentile(
        [float(row["cart_velocity_error_mm_s"]) for row in velocity], 95))
    write_csv(root / "dropout_recovery.csv", recoveries)
    write_csv(root / "integrated_results.csv", outcomes)
    (root / "summary.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
