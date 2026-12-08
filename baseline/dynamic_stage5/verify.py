"""Audit comparison runs and the minimum-cost selection at each decision."""

import argparse
from collections import defaultdict
import csv
import json
from math import isclose
from pathlib import Path
from statistics import median


def read_table(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def load_trial(path):
    case = json.loads(path.read_text(encoding="utf-8"))
    frames = read_table(path.with_name("frames.csv"))
    timestamps = [float(f["time_s"]) for f in frames]
    assert timestamps == sorted(set(timestamps)), path
    names = set(case["obstacle_schedules"])
    for spec in case["obstacles"]:
        name, tags = spec["name"], set(map(int, spec["tags"]))
        for f in frames:
            assert set(map(int, f[f"{name}_tags"].split())) <= tags, path
            status = f[f"{name}_status"]
            if status in ("stale", "reacquiring"):
                assert not f[f"{name}_estimate_x_m"] and not f[f"{name}_estimate_vx_m_s"], path
            if status == "predicted":
                assert float(f["time_s"]) - float(f[f"{name}_seen_s"]) <= .200001, path
            if f[f"{name}_masked"] == "True":
                assert not f[f"{name}_camera"] and not f[f"{name}_tags"], path

    contacts_path = path.with_name("contacts.csv")
    contacts = read_table(contacts_path) if contacts_path.exists() else []
    assert case["cart_contact_steps"] == len({r["time_s"] for r in contacts}), path
    assert {r["obstacle"] for r in contacts} <= names, path
    for label in ("cart_cart", "cart_fixture"):
        assert isclose(case[f"{label}_min_clearance_mm"], min(float(f[f"{label}_clearance_mm"])
                                                              for f in frames)), path
    success = (case["seated"] and not contacts and case["cart_cart_min_clearance_mm"] > 0.
               and case["cart_fixture_min_clearance_mm"] > 0.)
    assert success == case["success"], path

    decisions = defaultdict(list)
    decision_path = path.with_name("decisions.csv")
    if decision_path.exists():
        for row in read_table(decision_path):
            decisions[row["time_s"]].append(row)
    for options in decisions.values():
        found = [row for row in options if row["selected"] == "True"]
        feasible = [row for row in options if row["feasible"] == "True"]
        if not feasible:
            assert not found, path
            continue
        chosen = min(feasible, key=lambda row: (float(row["cost_s"]), row["candidate"]))
        assert found == [chosen], path
    for event in case["switches"]:
        match = [row for row in decisions[str(event["time_s"])] if row["selected"] == "True"]
        assert len(match) == 1 and match[0]["candidate"] == event["route"], path
    case["planning_decisions"] = len(decisions)
    case["feasible_decisions"] = sum(any(row["feasible"] == "True" for row in rows)
                                     for rows in decisions.values())
    case["max_concurrent_moving"] = max(sum(
        float(f[f"{name}_truth_vx_m_s"])**2 + float(f[f"{name}_truth_vy_m_s"])**2 > .02**2
        for name in names) for f in frames)
    case["fallback_camera_samples"] = sum(f[f"{name}_camera"] in ("side", "oblique")
                                          for name in names for f in frames)
    return case


def group_trials(trials):
    pairs, groups = defaultdict(list), defaultdict(list)
    for trial in trials:
        pairs[trial["scene"], trial["seed"], trial["trial"]].append(trial)
        groups[trial["scene"], trial["strategy"]].append(trial)

    for key, runs in pairs.items():
        assert len(runs) == len({trial["strategy"] for trial in runs}), key
        matched_fields = ("obstacle_schedules", "setup", "obstacles")
        assert all(case[f] == runs[0][f] for case in runs for f in matched_fields), key

    table = []
    for (scene, strategy), runs in sorted(groups.items()):
        passed = [r for r in runs if r["success"]]
        table.append({
            "scene": scene, "strategy": strategy, "trials": len(runs), "successes": len(passed),
            "contact_trials": sum(r["cart_contact_steps"] > 0 for r in runs),
            "passed_time_median_s": round(median(r["time_s"] for r in passed), 3) if passed else None,
            "hold_median_all_s": round(median(r["hold_s"] for r in runs), 3),
            "min_clearance_passing_mm": round(min(v for r in passed for v in r["min_robot_clearance_mm"].values()), 3)
                                        if passed else None,
            "max_concurrent_moving_carts": max(r["max_concurrent_moving"] for r in runs),
            "dynamic_route_switches": sum(g["reason"] != "initial" for r in runs for g in r["switches"]),
            "routes_finished": " | ".join(sorted({route for r in runs for route in r["carried_routes"]})),
            "decisions_certified": sum(r["feasible_decisions"] for r in runs),
            "decisions_total": sum(r["planning_decisions"] for r in runs),
            "camera_fallback_samples": sum(r["fallback_camera_samples"] for r in runs),
        })
    return table


def plot(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paired = root / "paired"
    scenarios = ("traffic", "park", "change")
    colors = {"wait": "#47699F", "fixed": "#A65E37", "adaptive": "#167155"}
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 6.9), constrained_layout=True)
    titles = ("Opposing cart traffic", "Two stopped carts", "Second cart enters later")
    for col, (scene, title) in enumerate(zip(scenarios, titles, strict=True)):
        path_plot, clearance_plot = axes[:, col]
        directories = sorted((paired / scene / "adaptive").glob("trial_*"))
        trial = next((d.name for d in directories if json.loads((d / "summary.json").read_text())["success"]),
                     directories[0].name)
        for mode, color in colors.items():
            folder = paired / scene / mode / trial
            run = json.loads((folder / "summary.json").read_text())
            t0 = run["carry_start_s"]
            carry = [f for f in read_table(folder / "frames.csv")
                     if f["phase"] == "Carry above rack" and float(f["time_s"]) >= t0]
            x = [float(f["time_s"]) - t0 for f in carry]
            clearance = [min(float(f[f"{name}_truth_clearance_mm"])
                             for name in run["obstacle_schedules"]) for f in carry]
            path_plot.plot(x, [1000 * float(f["tote_truth_z_m"]) for f in carry], color=color,
                           label=mode.capitalize(), linewidth=1.85)
            clearance_plot.plot(x, clearance, color=color, linewidth=1.85)
            if mode == "adaptive":
                for gate in run["switches"]:
                    if gate["reason"] != "initial":
                        path_plot.axvline(gate["time_s"] - t0, color=color, linestyle=":", alpha=.62)
        path_plot.set(title=title, ylabel="Measured-in-simulation tote height (mm)")
        clearance_plot.axhline(0., color="#394247", linestyle=":", linewidth=.8)
        clearance_plot.set(xlabel="Time since carry began (s)", ylabel="Nearest cart clearance (mm)")
        for panel in (path_plot, clearance_plot):
            panel.spines[["top", "right"]].set_visible(False)
            panel.grid(alpha=.22)
    axes[0, 0].legend(fontsize=9, loc="best")
    fig.savefig(root / "multi_cart_comparison.png", dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parent / "verification")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    paths = sorted(args.root.glob("*/*/*/trial_*/summary.json"))
    assert paths, args.root
    trials = [load_trial(path) for path in paths]
    comparison = group_trials(trials)
    with (args.root / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparison[0]))
        writer.writeheader()
        writer.writerows(comparison)
    if args.plot:
        plot(args.root)
    print(f"Audited {len(paths)} trials and {sum(t['planning_decisions'] for t in trials)} route decisions.")


if __name__ == "__main__":
    main()
