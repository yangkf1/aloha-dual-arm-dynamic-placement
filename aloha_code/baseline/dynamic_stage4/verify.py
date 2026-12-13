"""Audit single-cart evidence and compare modes on identical trial setups."""

import argparse
import csv
import json
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import median


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def status_gate(trial, name):
    return [gate for gate in trial["gates"] if gate["gate"] == name]


def audit_trial(path):
    trial = json.loads(path.read_text(encoding="utf-8"))
    frames = read_rows(path.with_name("frames.csv"))
    times = [float(row["time_s"]) for row in frames]
    assert times == sorted(set(times)), path
    contacts_path = path.with_name("contacts.csv")
    contacts = read_rows(contacts_path) if contacts_path.exists() else []
    assert trial["cart_contact_steps"] == len({r["time_s"] for r in contacts}), path
    assert trial["collision_free"] == (not contacts), path
    assert trial["success"] == (trial["seated"] and not contacts), path
    assert isclose(trial["min_cart_fixture_clearance_mm"], min(float(f["cart_fixture_clearance_mm"])
                                                                for f in frames)), path

    for row in frames:
        age = row["cart_source_time_s"]
        if row["cart_status"] in ("stale", "reacquiring"):
            assert not row["cart_est_x_m"] and not row["cart_est_vx_m_s"], path
        if row["cart_masked"] == "True":
            assert not row["cart_camera"] and not row["cart_marker_ids"], path
        if row["cart_status"] == "predicted":
            assert float(row["time_s"]) - float(age) <= .200001, path

    sweeps_path = path.with_name("sweeps.csv")
    if sweeps_path.exists():
        sweeps = read_rows(sweeps_path)
        for gate in status_gate(trial, "cart_hold_end") + status_gate(trial, "cart_hold_interrupted"):
            start, end = gate["time_s"] - gate["hold_s"], gate["time_s"]
            held = [float(r["path_s"]) for r in sweeps if start + 1e-6 < float(r["time_s"]) < end - 1e-6]
            # A chosen alternate initializes its own clock while the joints stay frozen.
            assert all(a >= b - 1e-8 for a, b in zip(held, held[1:])), (path, gate)
    return trial


def group_trials(trials):
    pairs, groups = defaultdict(list), defaultdict(list)
    for trial in trials:
        pairs[trial["scene"], trial["trial"]].append(trial)
        groups[trial["scene"], trial["mode"]].append(trial)

    for (scene, index), runs in pairs.items():
        fields = ("setup", "schedule_cart", "schedule_tray")
        reference = runs[0]
        assert len({entry["mode"] for entry in runs}) == len(runs), (scene, index)
        assert all(entry[k] == reference[k] for k in fields for entry in runs), (scene, index)

    return [{
        "scene": scene, "mode": mode, "trials": len(runs),
        "successes": sum(trial["success"] for trial in runs),
        "seated": sum(trial["seated"] for trial in runs),
        "collision_trials": sum(not trial["collision_free"] for trial in runs),
        "hold_time_median_s": round(median(trial["hold_s"] for trial in runs), 3),
        "elapsed_median_s": round(median(trial["time_s"] for trial in runs), 3),
        "min_carry_clearance_mm": round(min(trial["min_carry_clearance_mm"] for trial in runs), 3),
        "min_cart_fixture_clearance_mm": round(min(trial["min_cart_fixture_clearance_mm"] for trial in runs), 3),
        "seat_error_median_mm": round(median(t["final_xy_error_mm"] for t in runs if t["seated"]), 3)
                               if any(t["seated"] for t in runs) else None,
        "detour_selected_trials": sum(bool(status_gate(t, "cart_detour_selected")) for t in runs),
        "detour_completed_trials": sum(bool(t["detours_completed"]) for t in runs),
        "tray_replanned_trials": sum(trial["tray_replans"] > 0 for trial in runs),
        "side_camera_measurements": sum(trial["side_camera_measurements"] for trial in runs),
        "hold_timeouts": sum(bool(status_gate(t, "cart_hold_timeout")) for t in runs),
    } for (scene, mode), runs in sorted(groups.items())]


def plot(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    modes = {"ignore": ("#AE403B", "Ignore cart"), "wait": ("#2663A2", "Pause and resume"),
             "detour": ("#207656", "Allow detour")}
    fig, axes = plt.subplots(2, 2, figsize=(12.1, 7.1), constrained_layout=True)
    for column, scene in enumerate(("cross", "park")):
        ax, profile = axes[:, column]
        for mode, (color, label) in modes.items():
            trial_path = root / "paired" / scene / mode / "trial_01"
            trial = json.loads((trial_path / "summary.json").read_text(encoding="utf-8"))
            onset = trial["carry_start_s"]
            frames = [r for r in read_rows(trial_path / "frames.csv") if r["phase"] == "Carry above rack"]
            relative = [float(r["time_s"]) - onset for r in frames]
            ax.plot(relative, [float(r["cart_truth_clearance_mm"]) for r in frames], color=color,
                    label=label, linewidth=1.8, linestyle="--" if mode == "detour" else "-")
            for gate in status_gate(trial, "cart_hold_end"):
                end = gate["time_s"] - onset
                if mode != "wait" or column != 0:
                    continue
                ax.axvspan(end - gate["hold_s"], end, color=color, alpha=.12, linewidth=0)
            requested = [r for r in frames if r["cargo_target_y_m"] and r["cargo_target_z_m"]]
            profile.plot([1000 * float(r["cargo_target_y_m"]) for r in requested],
                         [1000 * float(r["cargo_target_z_m"]) for r in requested],
                         color=color, linewidth=2.1, linestyle="--" if mode == "detour" else "-")
        ax.axhline(0, color="#333D48", linewidth=.8, linestyle=":")
        ax.set_title("Moving cart crosses the lane" if column == 0 else "Cart stops in the lane")
        ax.set(xlabel="Time since carry began (s)", ylabel="Cart clearance (mm)")
        profile.set(xlabel="Commanded tote y (mm)", ylabel="Commanded tote height (mm)")
        for panel in (ax, profile):
            panel.grid(alpha=.2)
            panel.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(loc="best", fontsize=9)
    fig.savefig(root / "single_cart_comparison.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parent / "verification")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    paths = sorted(args.root.glob("*/*/*/trial_*/summary.json"))
    assert paths, args.root
    trials = [audit_trial(path) for path in paths]
    summaries = group_trials(trials)
    path = args.root / "comparison.csv"
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    if args.plot:
        plot(args.root)
    print(f"Audited {len(trials)} trials. Mode comparisons saved to {path}.")


if __name__ == "__main__":
    main()
