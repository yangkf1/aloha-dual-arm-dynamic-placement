"""Generate the required experimental figures from the locked run logs."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze import HERE, STEP_BY_PHASE, nominal_path, read_csv


NAMES = {
    "full": "Full", "no_trim": "No shared trim", "no_vision_recovery": "No vision recovery",
    "fixed_preload": "Fixed preload", "baseline": "Baseline grip",
}
COLORS = {
    "full": "#1f7987", "no_trim": "#527ba3", "no_vision_recovery": "#c08b35",
    "fixed_preload": "#827599", "baseline": "#bd6452",
}
CONDITION_NAMES = {
    "nominal": "No scheduled disturbance", "dropout": "Camera dropout",
    "push": "Lateral push", "combined": "Camera dropout + lateral push",
}
LIMB_COLORS = {"left": "#4675a6", "right": "#d28547", "tote": "#268477"}
STEP_COLORS = ("#edf0f3", "#e3edf5", "#e3f0ef", "#f3ede2", "#e3edf5", "#eae4f3", "#e3f0ef", "#f3ede2")


def get_series(rows, field):
    return np.array([float(r[field]) if r[field] else np.nan for r in rows])


def rates(output):
    rows = read_csv(output / "cell_results.csv")
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.4), layout="constrained")
    fig.suptitle("Matched transfer results", x=0.035, ha="left", fontsize=20, fontweight="bold")
    for ax, (condition, label) in zip(axes.flat, CONDITION_NAMES.items(), strict=True):
        selected = [row for row in rows if row["condition"] == condition]
        y = np.arange(len(selected))
        values = get_series(selected, "rate_percent")
        lows, highs = get_series(selected, "wilson_low_percent"), get_series(selected, "wilson_high_percent")
        controllers = [row["controller"] for row in selected]
        ax.barh(y, values, height=.53, color=[COLORS[key] for key in controllers], alpha=.93)
        ax.errorbar(values, y, xerr=[np.maximum(values - lows, 0), np.maximum(highs - values, 0)],
                    fmt="none", ecolor="#273b4b", capsize=3, linewidth=1)
        for idx, row in enumerate(selected):
            ax.text(104, idx, f"{row['successful']}/{row['n']}", va="center", ha="left", color="#253747")
        ax.set_yticks(y, [NAMES[key] for key in controllers])
        ax.invert_yaxis()
        ax.set(xlim=(0, 116), xlabel="Success rate (%)")
        ax.set_title(label, loc="left", fontweight="bold", fontsize=12)
        ax.grid(axis="x", linewidth=.75)
        ax.set_axisbelow(True)
    fig.supxlabel("Ten trials per cell · error bars are 95% Wilson intervals", fontsize=10, color="#526679")
    fig.savefig(output / "success_rates.png", dpi=170, facecolor="white")
    plt.close(fig)


def read_example(output, case, variant):
    path = nominal_path(output, case["condition"], variant, case["trial"])
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    return read_csv(path / "frames.csv"), summary


def xyz(rows, stem):
    return np.column_stack([get_series(rows, f"{stem}_{axis}_m") for axis in "xyz"])


def geometry_paths(output, cases):
    fig, axes = plt.subplots(len(cases), 2, figsize=(12, len(cases) * 4.0), layout="constrained",
                             subplot_kw={"projection": "3d"}, squeeze=False)
    fig.suptitle("Matched 3D paths of both grippers and the tote", x=.035, ha="left",
                 fontsize=20, fontweight="bold")
    handles = {}
    for idx, case in enumerate(cases):
        variants = ("full", case["alternative"])
        panels = []
        for variant in variants:
            frames, summary = read_example(output, case, variant)
            panels.append((summary, {body: xyz(frames, stem) for body, stem in
                                     (("left", "left_site"), ("right", "right_site"), ("tote", "tote_truth"))}))
        points = np.vstack([p for _, tracks in panels for p in tracks.values()])
        low, high = points.min(axis=0), points.max(axis=0)
        span = np.maximum(high - low, .09)
        center = (low + high) / 2
        low, high = center - span * .54, center + span * .54
        for j, ((summary, tracks), variant) in enumerate(zip(panels, variants, strict=True)):
            ax = axes[idx][j]
            status = "placed" if summary["task_completed"] else "stopped"
            for body, points in tracks.items():
                line, = ax.plot(*points.T, color=LIMB_COLORS[body], linewidth=1.8, label=body)
                ax.scatter(*points[-1], color=LIMB_COLORS[body], s=20, depthshade=False)
                handles[body] = line
            ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(low[2], high[2]),
                   xlabel="World x (m)", ylabel="World y (m)", zlabel="World z (m)")
            ax.set_box_aspect(high - low)
            ax.view_init(elev=28, azim=-58)
            caption = f"{CONDITION_NAMES[case['condition']]} · trial {case['trial']}\n{NAMES[variant]} · {status}"
            ax.set_title(caption, loc="left", fontsize=10, fontweight="bold", pad=7)
    fig.legend(handles.values(), ("Left gripper", "Right gripper", "Tote origin"),
               loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(output / "representative_3d_trajectories.png", dpi=170, facecolor="white")
    plt.close(fig)


def step_spans(frames, final_time):
    points = []
    for row in frames:
        group = STEP_BY_PHASE[row["phase"]]
        if not points or points[-1][0] != group:
            points.append((group, float(row["time_s"])))
    for idx, (group, start) in enumerate(points):
        end = points[idx + 1][1] if idx + 1 < len(points) else final_time
        yield int(group[0]), start, end


def errors(output, cases):
    fig, axes = plt.subplots(len(cases), 2, figsize=(13, len(cases) * 3.2), layout="constrained", squeeze=False)
    fig.suptitle("Robot–target error by motion step", x=.035, ha="left", fontsize=20, fontweight="bold")
    handles = {}
    metrics = (("left_tracking_error_mm", "left"), ("right_tracking_error_mm", "right"),
               ("cargo_target_error_mm", "tote"))
    for i, case in enumerate(cases):
        variants = ("full", case["alternative"])
        panels = [read_example(output, case, variant) for variant in variants]
        end = max(summary["sim_time_s"] for _, summary in panels)
        sample_errors = np.concatenate([get_series(rows, field) for rows, _ in panels for field, _ in metrics])
        max_error = float(np.nanmax(sample_errors))
        for j, ((frames, summary), variant) in enumerate(zip(panels, variants, strict=True)):
            ax = axes[i][j]
            time = get_series(frames, "time_s")
            for group, start, finish in step_spans(frames, summary["sim_time_s"]):
                ax.axvspan(start, finish, color=STEP_COLORS[group], alpha=.7, zorder=0)
                if finish - start > .18:
                    ax.text((start + finish) / 2, .95, str(group), transform=ax.get_xaxis_transform(),
                            ha="center", va="top", color="#506374", fontsize=9)
            for field, body in metrics:
                line, = ax.plot(time, get_series(frames, field), color=LIMB_COLORS[body],
                                linewidth=1.5, alpha=.94)
                handles[body] = line
            if max_error > 100:
                ax.set_yscale("symlog", linthresh=6)
            ax.set(xlim=(0, end + .15), ylim=(0, max_error * 1.3 + 1), xlabel="Simulation time (s)",
                   ylabel="Position error (mm)")
            ax.set_title(f"{CONDITION_NAMES[case['condition']]} · trial {case['trial']} · {NAMES[variant]}",
                         loc="left", fontsize=10, fontweight="bold")
            ax.grid(axis="y", linewidth=.75)
    fig.legend(handles.values(), ("Left gripper vs. command", "Right gripper vs. command", "Tote vs. planned center"),
               loc="outside upper right", ncols=3, frameon=False, fontsize=9)
    fig.supxlabel("0 Observe   1 Approach   2 Grasp   3 Lift   4 Carry   5 Orient   6 Seat   7 Release",
                  fontsize=10, color="#526679")
    fig.savefig(output / "motion_step_errors.png", dpi=170, facecolor="white")
    plt.close(fig)


def snapshot_times(summary, focus):
    events = {event["event"]: event["time_s"] for event in summary["events"]}
    fault = events.get("dropout_begin" if focus == "vision_recovery" else "push_begin")
    end = summary["sim_time_s"]
    fault = end * .58 if fault is None else fault
    third_key = "replan_from_reacquired_yaw" if focus == "vision_recovery" else "resume_after_stable_pinch"
    if focus == "trim_limit":
        third_key = "distributed_shelf_support_confirmed"
        if third_key not in events:
            return (max(0, fault - .22), min(end, fault + .07), max(0, end - .28), end - .03)
    third = events.get(third_key)
    if third is None:
        third = fault + (end - fault) / 2
    return (max(0, fault - .22), min(end, fault + .07), min(end, third + .04), end - .03)


def trim_support(output, cases):
    info_path = output / "trim_limit_support.json"
    if not info_path.exists():
        return
    limits = json.loads(info_path.read_text(encoding="utf-8"))
    case = next(case for case in cases if case["purpose"] == "trim_limit")
    figure, axis = plt.subplots(figsize=(9.5, 4.4), layout="constrained")
    figure.suptitle(f"Load transfer in push trial {case['trial']}", x=.045, ha="left", fontsize=18, fontweight="bold")
    for name, color in (("full", "#bd6452"), (case["alternative"], "#28867c")):
        path = nominal_path(output, case["condition"], name, case["trial"])
        selected = [row for row in read_csv(path / "control.csv") if row["phase"] == "Transfer load to shelf"]
        if selected:
            time = get_series(selected, "time_s")
            result = limits["versions"][name]
            verdict = "passed" if result["task_completed"] else "stopped"
            axis.plot(time - time[0], get_series(selected, "shelf_vertical_load_n"),
                      color=color, label=f"{NAMES[name]} · {verdict}", linewidth=2)
    axis.axhline(limits["minimum_support_n"], linestyle="--", color="#526679", label="Minimum bearing load")
    axis.set(xlabel="Time since load transfer began (s)", ylabel="Shelf normal force (N)")
    axis.legend(frameon=False)
    axis.grid(axis="y", linewidth=.75)
    figure.savefig(output / "trim_limit_support.png", dpi=170, facecolor="white")
    plt.close(figure)


def snapshots(output, cases):
    import cv2

    for case in cases:
        focus = case["purpose"]
        fig, axes = plt.subplots(2, 4, figsize=(13, 4.8), layout="constrained")
        fig.suptitle(f"{CONDITION_NAMES[case['condition']]} · trial {case['trial']}", x=.035, ha="left",
                     fontsize=19, fontweight="bold")
        for i, name in enumerate(("full", case["alternative"])):
            example = output / "examples" / focus / name
            summary = json.loads((example / "summary.json").read_text(encoding="utf-8"))
            rows = read_csv(example / "frames.csv")
            times = get_series(rows, "time_s")
            video = cv2.VideoCapture(str(example / "transfer.mp4"))
            if not video.isOpened() or int(video.get(cv2.CAP_PROP_FRAME_COUNT)) != len(rows):
                raise ValueError(f"Could not match video frames to the log: {example}")
            for j, desired in enumerate(snapshot_times(summary, focus)):
                frame = int(np.argmin(np.abs(times - desired)))
                video.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, picture = video.read()
                if not ok:
                    raise ValueError(f"Could not read video at frame {frame}")
                ax = axes[i][j]
                ax.imshow(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB))
                ax.set_title(f"{NAMES[name]} · {times[frame]:.2f} s", loc="left", fontsize=10)
                ax.axis("off")
            video.release()
        fig.savefig(output / f"{focus}_snapshots.png", dpi=170, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "verification")
    parser.add_argument("--snapshots", action="store_true")
    args = parser.parse_args()
    plt.rcParams.update({
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": "#304557", "grid.color": "#d8e1e8",
    })
    cases = json.loads((args.output / "case_selection.json").read_text(encoding="utf-8"))
    rates(args.output)
    geometry_paths(args.output, cases)
    errors(args.output, cases)
    trim_support(args.output, cases)
    if args.snapshots:
        snapshots(args.output, cases)


if __name__ == "__main__":
    main()
