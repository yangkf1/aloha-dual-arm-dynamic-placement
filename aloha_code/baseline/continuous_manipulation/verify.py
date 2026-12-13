"""Summarize perception error and verify moving docking against simulation truth."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np


def load(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def series(rows, name):
    return np.array([float(row[name]) if row.get(name) else np.nan for row in rows])


def report(path):
    result = json.loads(path.read_text(encoding="utf-8"))
    rows = load(path.with_name("frames.csv"))
    assert all(not row["rendered_tag_ids"] for row in rows), path
    t = series(rows, "time_s")
    tray = series(rows, "rack_truth_x_m")
    ball = series(rows, "cart_truth_x_m")
    lateral = result["case"] == "continuous_lateral_tray"
    multi = result["case"] == "fast_target_multi_obstacle" or lateral
    if result["case"] in ("moving_target", "combined") or multi:
        assert np.ptp(tray) > .025, path
    if result["case"] in ("moving_obstacle", "combined"):
        assert np.ptp(ball) > .070, path
    if multi:
        assert result["obstacle_count"] == 3, path
        assert result["target_travel_x_mm"] >= 220., path
        if lateral:
            speed = 1000 * np.abs(np.diff(tray) / np.diff(t))
            assert 25. <= np.percentile(speed, 95) <= 33., path
            assert result["target_peak_x_speed_mm_s"] <= 40., path
            assert result["longest_low_motion_s"] <= .35, path
            assert result["verified_external_frame_geoms"] == 0, path
            assert result["rack_y_travel_mm"] < 1. and result["rack_yaw_travel_deg"] < 1., path
        else:
            assert result["target_peak_x_speed_mm_s"] >= 300., path
        assert result["obstacle_vertical_travel_mm"]["cart_c"] >= 120., path
        for name in ("cart", "cart_b", "cart_c"):
            assert np.ptp(series(rows, f"{name}_truth_x_m")) >= .040, (path, name)
            assert result["obstacle_measured_frames"][name] > 100, (path, name)
        if result["strategy"] == "adaptive":
            cycles = defaultdict(list)
            for candidate in load(path.with_name("decisions.csv")):
                cycles[candidate["time_s"], candidate["reason"]].append(candidate)
            for group in cycles.values():
                chosen = [row for row in group if row["selected"] == "True"]
                permitted = [row for row in group if row["feasible"] == "True"]
                if permitted:
                    for row in permitted:
                        duration = float(row["remaining_s"])
                        distance = float(row["remaining_mm"]) / 1000
                        margin = float(row["min_margin_mm"]) / 1000
                        expected = duration + 2.5 * distance + .18 * max(0., 1. - margin / .020)**2
                        assert abs(float(row["cost_s"]) - expected) < 1e-9, (path, row)
                    best = min(permitted, key=lambda row: (
                        float(row["cost_s"]), float(row["remaining_s"]), float(row["remaining_mm"]),
                        -float(row["min_margin_mm"]), row["candidate"],
                    ))
                    assert chosen == [best], (path, best)
                else:
                    assert not chosen, path
    if result["success"]:
        assert result["release_xy_mm"] <= 10. and result["final_xy_error_mm"] <= 12., path
        assert not result["obstacle_contact_steps"] and result["min_obstacle_clearance_mm"] > 0., path
        assert result["final_shelf_contact"] and not any(result["final_pad_contact"]), path
        if result["case"] in ("moving_target", "combined"):
            assert result["tray_speed_at_release_mm_s"] > 2., path
        if multi:
            event = "lateral_interception_started" if lateral else "fast_receiver_capture_window_confirmed"
            assert result["target_shift_after_release_mm"] > 3., path
            assert any(gate["gate"] == event for gate in result["gates"]), path
            assert np.min(series(rows, "cart_fixture_clearance_mm")) > 0., path
            assert np.min(series(rows, "cart_cart_clearance_mm")) > 0., path
        if lateral:
            assert result["tray_speed_at_release_mm_s"] >= 20., path
            assert result["target_travel_after_release_mm"] >= 85., path
    frame_no = len(rows)
    stats = {k: result[k] for k in ("case", "strategy", "seed", "trial", "success", "release_xy_mm", "release_yaw_deg",
                                     "final_xy_error_mm", "final_yaw_error_deg", "failure", "obstacle_contact_steps",
                                     "min_obstacle_clearance_mm", "tray_speed_at_release_mm_s")}
    stats["route"] = " | ".join(result["routes"])
    if multi:
        for key in ("obstacle_count", "target_travel_x_mm", "target_peak_x_speed_mm_s", "target_shift_after_release_mm"):
            stats[key] = result[key]
        for name, minimum in result["obstacle_clearance_by_name_mm"].items():
            stats[f"{name}_min_clearance_mm"] = minimum
            stats[f"{name}_measured_frames"] = result["obstacle_measured_frames"][name]
            stats[f"{name}_vertical_travel_mm"] = result["obstacle_vertical_travel_mm"][name]
        if result["strategy"] == "adaptive":
            first = next((row for group in cycles.values() for row in group if row["selected"] == "True"), None)
            stats["decisions_with_alternatives"] = sum(
                sum(row["feasible"] == "True" for row in group) > 1 for group in cycles.values()
            )
            stats["route_switches"] = sum(gate["gate"] == "traffic_route_switch" for gate in result["gates"])
            if result["success"]:
                assert first is not None and stats["decisions_with_alternatives"] > 0, path
            if first:
                stats["first_route_duration_s"] = first["remaining_s"]
                stats["first_route_length_mm"] = first["remaining_mm"]
                stats["first_route_cost_s"] = first["cost_s"]
                stats["first_selected_route"] = first["candidate"]
    if lateral:
        cruise = 1000 * np.abs(np.diff(tray) / np.diff(t))
        cruise = cruise[cruise >= 22.]
        stats.update({
            "post_release_travel_mm": result["target_travel_after_release_mm"],
            "longest_below_3_mm_s_s": result["longest_low_motion_s"],
            "lateral_cruise_p05_mm_s": float(np.percentile(cruise, 5)),
            "lateral_cruise_p95_mm_s": float(np.percentile(cruise, 95)),
            "max_withdrawal_xy_mm": result["max_withdrawal_xy_mm"],
        })
    stats["tote_frame_availability"] = round(np.isfinite(series(rows, "tote_x_m")).sum() / frame_no, 4)
    stats["tray_frame_availability"] = round(np.isfinite(series(rows, "rack_x_m")).sum() / frame_no, 4)
    stats["tote_position_p95_mm"] = round(np.nanpercentile(series(rows, "tote_position_error_mm"), 95), 3)
    stats["tray_xy_p95_mm"] = round(np.nanpercentile(series(rows, "rack_xy_error_mm"), 95), 3)
    if result["case"] in ("moving_obstacle", "combined"):
        measured = [row for row in rows if row["cart_status"] == "measured"]
        stats["obstacle_frame_availability"] = round(len(measured) / frame_no, 4)
        if measured:
            error = np.hypot(*(series(measured, f"cart_estimate_{axis}_m") -
                               series(measured, f"cart_truth_{axis}_m") for axis in "xy"))
            stats["obstacle_xy_p95_mm"] = round(1000 * np.percentile(error, 95), 3)
    stats["t_s"] = t[-1]
    return stats


def plot(path, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = json.loads(path.read_text(encoding="utf-8"))
    rows = load(path.with_name("frames.csv"))
    t = series(rows, "time_s")
    carry = np.array([row["phase"] == "Carry above rack" for row in rows])
    series_relative = series(rows, "relative_xy_mm")
    multi = d.get("obstacle_count") == 3
    fig, axes = plt.subplots(4 if multi else 3, 1, figsize=(10, 8 if multi else 7),
                             sharex=True, layout="constrained")
    panels = axes[:3]
    panels[0].plot(t, 1000 * series(rows, "rack_truth_x_m"), label="Tray x")
    names = ("cart", "cart_b", "cart_c") if d.get("obstacle_count") == 3 else ("cart",)
    for number, name in enumerate(names, 1):
        panels[0].plot(t, 1000 * series(rows, f"{name}_truth_x_m"), label=f"Obstacle {number} x")
    panels[0].set_ylabel("World x (mm)")
    panels[0].legend()
    for number, name in enumerate(names, 1):
        panels[1].plot(t[carry], series(rows, f"{name}_truth_clearance_mm")[carry], label=f"Obstacle {number}")
    if len(names) > 1:
        panels[1].legend()
    panels[1].axhline(0., linestyle=":", color="#555555")
    panels[1].set_ylabel("Obstacle clearance (mm)")
    panels[2].plot(t, series_relative, color="#945237")
    panels[2].set(yscale="symlog", ylabel="Tote–tray XY error (mm)", xlabel="Simulation time (s)")
    if multi:
        panels[2].set_xlabel("")
        axes[3].plot(t, 1000 * series(rows, "cart_c_truth_z_m"), label="Physical height", color="#967321")
        axes[3].plot(t, 1000 * series(rows, "cart_c_observed_z_m"), label="RGB-D estimate", linewidth=.8)
        axes[3].set(ylabel="Obstacle 3 height (mm)", xlabel="Simulation time (s)")
        axes[3].legend()
    if d["time_of_release_s"] is not None:
        for panel in axes:
            panel.axvline(d["time_of_release_s"], color="#4A5288", linestyle="--")
        panels[2].annotate("Release", (d["time_of_release_s"], 1), xycoords=("data", "axes fraction"),
                           xytext=(-4, -7), textcoords="offset points", ha="right", va="top", color="#4A5288")
    for panel in axes:
        panel.grid(alpha=.25)
    fig.savefig(output, dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    paths = sorted(args.root.glob("*/*/trial_*/summary.json"))
    rows = [report(path) for path in paths]
    if not rows:
        parser.error("no trial logs found")
    with (args.root / "verification.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    for group in sorted({(row["case"], row["strategy"]) for row in rows}):
        samples = [row for row in rows if (row["case"], row["strategy"]) == group]
        completed = [row for row in samples if row["success"]]
        print(*group, f"{len(completed)}/{len(samples)}",
              None if not completed else round(median(row["release_xy_mm"] for row in completed), 3))
    combined = next((p for p, row in zip(paths, rows, strict=True)
                     if row["case"] in ("combined", "fast_target_multi_obstacle", "continuous_lateral_tray")
                     and row["success"] and row["strategy"] == "adaptive"), None)
    if combined is not None:
        plot(combined, args.root / "moving_target_and_obstacle.png")


if __name__ == "__main__":
    main()
