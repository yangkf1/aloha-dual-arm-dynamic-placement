"""Create audit figures from a locked matched run and a witnessed failure."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np

from audit import read_table


ARMS = (("left", "#255F91"), ("right", "#BB5B3D"))
ACTIONS = (
    ("Approach and align", ("Move to pregrasp", "Descend outside box", "Align to visual handles")),
    ("Close and confirm pinch", ("Verify continuous pinch",)),
    ("Lift clear", ("Lift", "Confirm in-air grasp")),
    ("Transport and avoid", ("Carry above rack", "Verify high carry arrival")),
    ("Orient and center", ("Orient above guides", "Recenter over guides")),
    ("Lower and transfer load", ("Lower inside guides", "Transfer load to shelf")),
    ("Release and withdraw", ("Release both jaws", "Observe seated tote", "Withdraw", "Verify stable seat")),
)


def values(rows, column):
    return np.asarray([float(row[column]) if row[column] else np.nan for row in rows])


def trajectory(frames, output):
    fig = plt.figure(figsize=(10.1, 6.4), layout="constrained")
    ax = fig.add_subplot(projection="3d")
    moving = [row for row in frames if row["phase"] != "Observe"]
    for arm, color in ARMS:
        for mode, line, label in (("site", "-", "measured"), ("target", ":", "reference")):
            xyz = [1000 * values(moving, f"{arm}_{mode}_{axis}_m") for axis in "xyz"]
            ax.plot(*xyz, color=color, linestyle=line, linewidth=2, label=f"{arm.capitalize()} {label}")
            if mode == "site":
                ax.scatter(*(series[0] for series in xyz), color=color, marker="o", s=25)
                ax.scatter(*(series[-1] for series in xyz), color=color, marker="s", s=27)
    carried = [f for f in frames if f["phase"] == "Carry above rack"]
    ax.plot(*(1000 * values(carried, f"tote_truth_{axis}_m") for axis in "xyz"),
            color="#207551", linewidth=2.2, label="Tote center during carry")
    ax.set(xlabel="World x (mm)", ylabel="World y (mm)", zlabel="World z (mm)",
           title="End-effector trajectories and carried tote • late-entering second cart")
    ax.set_box_aspect((1.28, 1.12, .83))
    ax.view_init(elev=26, azim=-55)
    ax.legend(loc="upper left", fontsize=9)
    fig.savefig(output / "robot_trajectories_3d.png", dpi=175)
    plt.close(fig)


def arm_errors(frames, output):
    fig, axes = plt.subplots(3, 3, figsize=(13.4, 8.2), layout="constrained", sharey=True)
    summary = []
    for panel, (heading, phases) in zip(axes.flat, ACTIONS):
        selected = [row for row in frames if row["phase"] in phases]
        t = values(selected, "time_s")
        for arm, color in ARMS:
            error = values(selected, f"{arm}_tracking_error_mm")
            panel.plot(t - t[0], error, color=color, linewidth=1.5, label=arm.capitalize())
            summary.append({"action": heading, "side": arm, "frames": len(error), "median_mm": np.median(error),
                            "p95_mm": np.quantile(error, .95), "max_mm": np.max(error)})
        panel.set(title=heading, xlabel="Time in action (s)")
        panel.grid(alpha=.23)
    axes.flat[0].set_ylabel("Tool-to-command error (mm)")
    axes.flat[3].set_ylabel("Tool-to-command error (mm)")
    axes.flat[6].set_ylabel("Tool-to-command error (mm)")
    axes.flat[7].axis("off")
    axes.flat[8].axis("off")
    axes.flat[0].legend()
    fig.savefig(output / "per_action_tracking_error.png", dpi=175)
    plt.close(fig)
    from audit import write_table
    write_table(output / "per_action_tracking_error.csv", summary)


def snapshots(run, output):
    states = (
        ("Align both grippers", "phase_align_to_visual_handles.png"),
        ("Confirm bilateral pinch", "phase_verify_continuous_pinch.png"),
        ("Verify lift clearance", "phase_confirm_in-air_grasp.png"),
        ("Replan above both carts", "raise_95mm_over_traffic.png"),
        ("Orient for the guides", "phase_recenter_over_guides.png"),
        ("Transfer load to the shelf", "phase_transfer_load_to_shelf.png"),
        ("Release and withdraw", "phase_withdraw.png"),
        ("Verify final seating", "phase_verify_stable_seat.png"),
    )
    fig, axes = plt.subplots(2, 4, figsize=(15.2, 5.4), layout="constrained")
    for ax, (label, filename) in zip(axes.flat, states, strict=True):
        ax.imshow(mpimg.imread(run / filename))
        ax.set_title(label, fontsize=11)
        ax.axis("off")
    fig.savefig(output / "autonomy_snapshots.png", dpi=160)
    plt.close(fig)


def failure_pair(failure_dir, recovery_dir, output):
    fig, grids = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained")
    inputs = (
        (failure_dir, "Persistent loss · controller stops", "direct_traffic_hold.png"),
        (recovery_dir, "Transient loss with moving carts · controller resumes", "raise_75mm_traffic_hold.png"),
    )
    for col, (run, title, picture) in enumerate(inputs):
        case = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        frames = [row for row in read_table(run / "frames.csv") if row["phase"] == "Carry above rack"]
        initial = case["carry_start_s"]
        stamp = values(frames, "time_s")
        t = stamp - initial
        clearance = np.minimum(values(frames, "cart_truth_clearance_mm"), values(frames, "cart_b_truth_clearance_mm"))
        plot = grids[0, col]
        faded = np.asarray([row["cart_b_masked"] == "True" for row in frames])
        plot.fill_between(t, 0, 1, where=faded, color="#E2AD67", alpha=.26,
                          transform=plot.get_xaxis_transform(), label="Second-cart observation withheld")
        plot.plot(t, clearance, color="#255F91", linewidth=1.8, label="Nearest physical cart clearance")
        plot.axhline(0., linestyle=":", color="#333D48")
        for event in case["gates"]:
            label = {"traffic_hold_begin": "Hold", "traffic_hold_end": "Resume",
                     "traffic_hold_timeout": "Stop"}.get(event["gate"])
            if label:
                step = event["time_s"] - initial
                plot.axvline(step, linestyle="--", color="#236543", linewidth=.8)
                plot.text(step, .97, label, ha="right", va="top", rotation=90, fontsize=8,
                          transform=plot.get_xaxis_transform())
        plot.set(title=title, xlabel="Time since carry began (s)", ylabel="Clearance (mm)")
        plot.legend(loc="lower right", fontsize=8)
        plot.grid(alpha=.22)
        grids[1, col].imshow(mpimg.imread(run / picture))
        grids[1, col].axis("off")
    fig.savefig(output / "failure_and_recovery.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parent / "verification")
    root = parser.parse_args().root
    output = root / "figures"
    output.mkdir(exist_ok=True)
    demo = root / "change/change/adaptive/trial_01"
    frames = read_table(demo / "frames.csv")
    trajectory(frames, output)
    arm_errors(frames, output)
    snapshots(demo, output)
    failure_pair(root / "persistent_loss/blind/adaptive/trial_01",
                 root / "traffic_dropout/traffic/adaptive/trial_01", output)
    print(output)


if __name__ == "__main__":
    main()
