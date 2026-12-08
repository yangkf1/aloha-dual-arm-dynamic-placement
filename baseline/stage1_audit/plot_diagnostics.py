"""Plot the paired drop case and the end-of-placement comparison."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
PLACED = "#16788a"
FAILURE = "#d05541"
REFERENCE = "#748396"


def series(results, case):
    with (results / f"{case}_trace.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    fields = ("time_s", "tote_z_m", "force_world_y_n", "tote_tilt_deg", "shelf_contact_normal_n")
    data = {field: np.array([float(row[field]) for row in rows]) for field in fields}
    data["arms_pinching"] = [
        (row["left_pinching"] == "True") + (row["right_pinching"] == "True") for row in rows
    ]
    data["phase"] = [row["phase"] for row in rows]
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results_py313")
    parser.add_argument("--output", type=Path, default=HERE / "failure_diagnostics.png")
    args = parser.parse_args()
    plt.rcParams.update({
        "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": "#253346", "grid.color": "#dbe3ec",
    })
    figure, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained", sharex="col")
    height, tilt = axes[0]
    grips, load = axes[1]
    figure.suptitle("ALOHA transfer | Baseline failure diagnostics",
                    x=0.035, ha="left", color="#182635", fontsize=19, fontweight="bold")

    kept = series(args.results, "dropped_pair_25n")
    dropped = series(args.results, "dropped")
    details = json.loads((args.results / "dropped_details.json").read_text(encoding="utf-8"))
    summary = json.loads((args.results / "summary.json").read_text(encoding="utf-8"))
    push_start = dropped["time_s"][np.flatnonzero(dropped["force_world_y_n"])[0]]
    push_end = push_start + summary["stress_controls"]["pulse_duration_s"]
    for data, color, label in ((kept, PLACED, "25 N · placed"), (dropped, FAILURE, "35 N · dropped")):
        time = data["time_s"]
        height.plot(time, 1000 * data["tote_z_m"], color=color, label=label, linewidth=2.1)
        grips.step(time, data["arms_pinching"], where="post", color=color, linewidth=1.8)
    for axis in (height, grips):
        axis.axvspan(push_start, push_end, color="#ede3b8", alpha=0.48, zorder=0)
    height.set_title("Same starting pose and push direction · seed 5059",
                     loc="left", fontsize=11, fontweight="bold")
    surface = 1000 * details["table_top_z_m"]
    height.axhline(surface, color=REFERENCE, linestyle="--", linewidth=1)
    height.text(push_start + 0.64, surface + 12, "Table surface", fontsize=9, color="#516276")
    height.set_ylabel("Tote origin height (mm)")
    height.legend(loc="lower left", frameon=False)
    grips.text((push_start + push_end) / 2, 2.12, "Push", color="#6b5934", fontsize=9, ha="center")
    grips.set(yticks=[0, 1, 2], ylim=(-0.15, 2.25), ylabel="Arms pinching",
              xlim=(push_start - 0.16, push_start + 1.02))

    placed = series(args.results, "success")
    tilted = series(args.results, "tilted")
    for data, color, label in (
        (placed, PLACED, "Seed 5058 · placed"), (tilted, FAILURE, "Seed 5060 · tilted"),
    ):
        time = data["time_s"]
        tilt.plot(time, data["tote_tilt_deg"], color=color, label=label, linewidth=2.1)
        load.plot(time, data["shelf_contact_normal_n"], color=color, linewidth=1.8)
    tilt.set_title("End of placement · 35 N pulse in both trials", loc="left", fontsize=11,
                   fontweight="bold")
    limit = np.rad2deg(np.arccos(0.98))
    withdrawal = tilted["time_s"][tilted["phase"].index("Withdraw both arms")]
    tilt.axhline(limit, color=REFERENCE, linestyle="--", linewidth=1)
    tilt.text(withdrawal - 0.79, limit + 0.75, "Final tilt limit", fontsize=9, color="#516276")
    tilt.set(ylim=(-0.5, 25), ylabel="Tote tilt (°)")
    tilt.legend(loc="upper left", frameon=False)
    for axis in (tilt, load):
        axis.axvline(withdrawal, color=REFERENCE, linestyle=":", linewidth=1)
    load.text(withdrawal + 0.05, 0.92, "Arm withdrawal", transform=load.get_xaxis_transform(),
              fontsize=9, color="#516276")
    load.set(xlim=(withdrawal - 1.38, tilted["time_s"][-1] + 0.01),
             ylabel="Shelf contact normal sum (N)")

    for axis in (grips, load):
        axis.set_xlabel("Simulation time (s)")
    for axis in axes.flat:
        axis.grid(axis="y", linewidth=0.8)
        axis.set_axisbelow(True)
    figure.savefig(args.output, dpi=180, facecolor="white")


if __name__ == "__main__":
    main()
