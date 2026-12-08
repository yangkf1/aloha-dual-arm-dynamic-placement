"""Plot task geometry from observations and label the events that changed the target."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_trial(path):
    with (path / "frames.csv").open(newline="", encoding="utf-8") as stream:
        frames = list(csv.DictReader(stream))
    return frames, json.loads((path / "summary.json").read_text(encoding="utf-8"))


def field(rows, name):
    return np.array([float(row[name]) if row.get(name) else np.nan for row in rows])


def trial_plot(path, output):
    frames, result = load_trial(path)
    fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True, layout="constrained")
    time = field(frames, "time_s")
    labels = ("Left gripper", "Right gripper")
    for side, label in zip(("left", "right"), labels, strict=True):
        axes[0].plot(time, field(frames, f"{side}_handle_error_mm"), label=label)
    axes[1].plot(time, field(frames, "task_rack_xy_mm"), color="#276959")
    axes[2].plot(time, field(frames, "task_rack_yaw_deg"), color="#93532B")
    axes[3].plot(time, 1000 * field(frames, "rack_x_m"), label="Observed tray")
    axes[3].step(time, 1000 * field(frames, "approved_rack_x_m"), where="post", label="Approved target")
    axes[0].set_ylabel("Gripper to handle (mm)")
    axes[1].set_ylabel("Tote to tray target (mm)")
    axes[2].set_ylabel("Relative yaw (degrees)")
    axes[3].set_ylabel("Tray x (mm)")
    axes[3].set_xlabel("Simulation time (s)")
    for panel in axes:
        panel.grid(alpha=.2)
    axes[0].legend(loc="upper right")
    axes[3].legend(loc="lower left")

    annotations = {
        "tray_change_detected": ("Motion detected", "#A65525", 29, "right"),
        "tray_hold_started": ("Hold", "#8B653D", 13, "right"),
        "tray_target_replanned": ("Target updated", "#3B507B", 32, "left"),
        "recover_carry_started": ("Transport restarted", "#5A5F98", 14, "left"),
        "guarded_tray_reposition": ("Guarded alignment", "#5A5F98", 14, "left"),
    }
    alignment_times = {gate["time_s"] for gate in result["gates"] if gate["gate"] == "guarded_tray_reposition"}
    for event in result["tray_events"]:
        if event["event"] == "tray_move_begin":
            axes[3].axvline(event["time_s"], color="#667070", linewidth=1)
            axes[3].annotate("Tray begins moving", (event["time_s"], 1), xycoords=("data", "axes fraction"),
                             xytext=(-5, 11), textcoords="offset points", ha="right", fontsize=8)
    for gate in result["gates"]:
        if gate["gate"] == "recover_carry_started" and gate["time_s"] in alignment_times:
            continue
        if gate["gate"] in annotations:
            label, color, offset, align = annotations[gate["gate"]]
            for panel in axes[1:]:
                panel.axvline(gate["time_s"], color=color, linestyle="--", alpha=.65, linewidth=1)
            axes[1].annotate(label, (gate["time_s"], 1), xycoords=("data", "axes fraction"),
                             xytext=(-4 if align == "right" else 4, offset), ha=align, va="bottom",
                             textcoords="offset points", color=color, fontsize=8)
        if gate["gate"] == "seated_visual_tilt_confirmed":
            axes[2].axvline(gate["time_s"], color="#276959", linestyle=":", linewidth=1.5)
            axes[2].annotate("Seat verified", (gate["time_s"], .8), xycoords=("data", "axes fraction"),
                             xytext=(-5, 0), textcoords="offset points", ha="right", fontsize=8)
    fig.suptitle("Task error during tray relocation and two-cart avoidance")
    fig.savefig(output, dpi=165)
    plt.close(fig)


def side_plot(path, output):
    frames, result = load_trial(path)
    carry = [row for row in frames if row["phase"] == "Carry above rack"]
    fig, (plan, distance) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for name, label in (("tote", "Tote"), ("cart", "Blocking cart"), ("cart_b", "Second cart")):
        plan.plot(1000 * field(carry, f"{name}_truth_x_m"), 1000 * field(carry, f"{name}_truth_y_m"),
                  label=label, linewidth=2, marker="o" if name != "tote" else None, markevery=[0])
    plan.set(xlabel="World x (mm)", ylabel="World y (mm)", title="Top-down path during transport", aspect="equal")
    plan.legend(loc="upper left", fontsize=8)
    clearance = np.minimum(field(carry, "cart_truth_clearance_mm"), field(carry, "cart_b_truth_clearance_mm"))
    distance.plot(field(carry, "time_s"), clearance, color="#346750")
    distance.axhline(0, color="#434343", linestyle=":")
    distance.set(xlabel="Simulation time (s)", ylabel="Sampled nearest distance (mm)",
                 title=f"Physical clearance · {result['routes'][-1]}")
    for panel in (plan, distance):
        panel.grid(alpha=.2)
    fig.savefig(output, dpi=165)
    plt.close(fig)


def action_plot(path, output):
    frames, _ = load_trial(path)
    with (path / "control.csv").open(newline="", encoding="utf-8") as stream:
        control = list(csv.DictReader(stream))
    steps = (
        (frames, ("Align to visual handles",), "1. Align", "Gripper to handle (mm)",
         (("left_handle_error_mm", "Left"), ("right_handle_error_mm", "Right"))),
        (control, ("Verify continuous pinch",), "2. Establish pinch", "Opposed load (N)",
         (("left_opposed_load_n", "Left"), ("right_opposed_load_n", "Right"))),
        (frames, ("Lift",), "3. Lift to clearance", "Endpoint error (mm)",
         (("endpoint_left_mm", "Left"), ("endpoint_right_mm", "Right"))),
        (frames, ("Carry above rack",), "4. Transport and avoid", "Position error (mm)",
         (("cargo_target_error_mm", "Tote to planned waypoint"), ("task_rack_xy_mm", "Tote to final target"))),
        (frames, ("Orient above guides", "Recenter over guides"), "5. Orient and center", "Relative yaw (deg)",
         (("task_rack_yaw_deg", "Tote to tray"),)),
        (frames, ("Lower inside guides", "Transfer load to shelf"), "6. Lower and seat",
         "Error in tray frame (mm)", (("task_rack_height_mm", "Height"), ("task_rack_xy_mm", "Horizontal"))),
        (frames, ("Withdraw", "Verify stable seat"), "7. Withdraw and verify", "Position error (mm)",
         (("endpoint_left_mm", "Left endpoint"), ("endpoint_right_mm", "Right endpoint"),
          ("task_rack_xy_mm", "Tote to tray target"))),
    )
    fig, axes = plt.subplots(4, 2, figsize=(11, 10), layout="constrained")
    for panel, (rows, phases, title, y_label, signals) in zip(axes.flat, steps):
        data = [row for row in rows if row["phase"] in phases]
        time = field(data, "time_s")
        for column, label in signals:
            panel.plot(time - time[0], field(data, column), label=label)
        panel.set(title=title, ylabel=y_label, xlabel="Time from action start (s)")
        panel.grid(alpha=.20)
        panel.legend(fontsize=8)
    axes.flat[-1].axis("off")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    figure_dir = args.root / "figures"
    figure_dir.mkdir(exist_ok=True)
    for case in ("combined_carry", "combined_lower"):
        trial_plot(args.root / case / "adaptive" / "trial_01", figure_dir / f"{case}_task_error.png")
    action_plot(args.root / "combined_carry" / "adaptive" / "trial_01", figure_dir / "seven_actions.png")
    side_plot(args.root / "side" / "adaptive" / "trial_01", figure_dir / "side_clearance.png")


if __name__ == "__main__":
    main()
