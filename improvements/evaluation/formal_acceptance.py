"""Freeze, execute, and score the independent moving-placement acceptance suite."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, replace
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from math import dist
from multiprocessing import get_context
import os
from pathlib import Path
import resource
import secrets
from statistics import median
import subprocess
import sys
from time import perf_counter

import cv2

from improvements.experiments.cases import experiment_for, experiments
from improvements.run import run_one
from improvements.simulation.reference import Clip


ROOT = Path(__file__).resolve().parents[2]
PROFILES = ("rolling", "docking")
STARTS = ("bottom", "middle", "top")
EXPECTED_INPUTS = ["RGB-D", "joint_position", "joint_velocity", "jaw_encoder", "grip_motor_effort"]
PAIRED_FIELDS = ("seed", "trial", "initial_state_sha256", "scene_settings", "controller_settings",
                 "tracking_profile", "safety_profile", "controller_inputs")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def fingerprint():
    extensions = {".py", ".xml", ".yaml", ".yml", ".stl", ".obj", ".msh", ".png", ".jpg"}
    sources = [ROOT / "requirements.txt", ROOT / "improvements/reference.py", ROOT / "improvements/run.py"]
    for name in ("improvements/controller", "improvements/simulation", "improvements/experiments",
                 "improvements/evaluation", "baseline"):
        for parent, dirs, files in os.walk(ROOT / name):
            dirs[:] = [item for item in dirs if item not in {"__pycache__", "verification", "trials", "results",
                                                            "results_py313", "runs", ".git"}]
            sources.extend(Path(parent) / item for item in files if Path(item).suffix.lower() in extensions)
    files = {str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest() for path in sorted(set(sources))}
    digest = sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {"source_sha256": digest, "files": files, "python": sys.version.split()[0],
            "packages": {**{name: version(name) for name in ("mujoco", "numpy", "ruckig")}, "opencv": cv2.__version__},
            "rendering": {name: os.environ.get(name) for name in ("MUJOCO_GL", "OPENBLAS_NUM_THREADS",
                                                                 "OMP_NUM_THREADS")}}


def freeze(output):
    cases = experiments()
    prototype = next(case.clip for case in cases if case.stage == 17)
    middle = next(case.clip for case in cases if case.stage == 16 and case.clip.yellow_start == "middle")
    seen = {case.clip.seed for case in cases}
    for previous in (ROOT / "improvements/runs").glob("*/protocol.json"):
        seen.update(item["clip"]["seed"] for item in read_json(previous).get("holdout", ()))
    for report in (ROOT / "improvements/runs").glob("*/report.json"):
        meta = read_json(report)
        for entry in meta.get("trials", ()) if isinstance(meta, dict) else ():
            row = entry.get("result", entry)
            if "seed" in row:
                seen.add(row["seed"])
    # Select seeds once, with no trajectory or outcome inspection.
    random = secrets.SystemRandom()
    seeds = []
    while len(seeds) < 12:
        seed = random.randrange(10_000_000, 2_000_000_000)
        if seed not in seen:
            seen.add(seed)
            seeds.append(seed)
    paired = []
    for number, seed in enumerate(seeds, 1):
        clip = replace(prototype, name=f"formal__trial_{number:02d}", trial=number, seed=seed,
                       yellow_start=STARTS[(number - 1) % len(STARTS)])
        order = PROFILES if number % 2 else PROFILES[::-1]
        paired.append({"clip": asdict(clip), "profiles": order})
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < 8:
        raise ValueError("At least eight allowed logical CPUs are needed for separate acceptance suites")
    stress = [{"replicate": number, "conditions": ("nominal", "contended") if number % 2
               else ("contended", "nominal"), "cpus": cpus[-2 * number:len(cpus) - 2 * (number - 1)]}
              for number in range(1, 4)]
    definition = {
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "runtime": fingerprint(),
        "profiles": {"tracking": "kalman", "safety": "supervised", "control": "rolling", "candidate": "docking"},
        "criteria": {"holdout_passes": 10, "passes_per_yellow_start": 3, "candidate_contact_trials_max": 0,
                     "candidate_passes_at_least_control": True, "middle_all_load_repeats_pass": True,
                     "placement_xy_mm_max": 12, "placement_z_mm_max": 6, "placement_yaw_deg_max": 5},
        "holdout": paired,
        "load": {"clip": asdict(middle), "replicates": stress, "contending_workers": 1},
        "holdout_cpus": cpus[:min(12, len(cpus) - 6)],
    }
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", definition)
    print(f"Frozen {len(paired)} unseen pairs and {len(stress)} paired load repetitions", flush=True)


def verify_frozen(protocol):
    if fingerprint() != protocol["runtime"]:
        raise RuntimeError("Source or runtime fingerprint differs from the frozen protocol")


def metrics(folder, row):
    with (folder / "frames.csv").open(newline="", encoding="utf-8") as stream:
        frames = list(csv.DictReader(stream))
    with (folder / "gates.csv").open(newline="", encoding="utf-8") as stream:
        gates = {event["phase"]: float(event["time_s"]) for event in csv.DictReader(stream)}
    for phase, key in (("Carry and avoid", "carry_longest_pause_s"),
                       ("Align and lower", "docking_longest_pause_s")):
        interval = longest = 0.
        for first, second in zip(frames, frames[1:]):
            dt = float(second["time_s"]) - float(first["time_s"])
            if dt > 0 and first["phase"] == second["phase"] == phase:
                a, b = ([float(item[f"tote_truth_{axis}_m"]) for axis in "xyz"] for item in (first, second))
                interval = interval + dt if dist(a, b) / dt < .005 else 0.
                longest = max(longest, interval)
            else:
                interval = 0.
        row[key] = round(longest, 6) if longest >= .15 else 0.
    row["carry_to_align_s"] = (gates["Align and lower"] - gates["Carry and avoid"]
                               if {"Carry and avoid", "Align and lower"} <= gates.keys() else None)
    row["align_to_release_s"] = (row["release_s"] - gates["Align and lower"]
                                 if row["release_s"] is not None and "Align and lower" in gates else None)
    row["first_contact"] = None
    if row["contact_steps"]:
        with (folder / "contacts.csv").open(newline="", encoding="utf-8") as stream:
            row["first_contact"] = next(csv.DictReader(stream))
    if row["release_s"] is not None:
        opening = [item for item in frames if item["phase"] == "Open grippers"
                   and float(item["time_s"]) <= row["release_s"]]
        row["tray_travel_while_opening_mm"] = 1000 * sum(
            dist([float(first[f"rack_truth_{axis}_m"]) for axis in "xy"],
                 [float(second[f"rack_truth_{axis}_m"]) for axis in "xy"])
            for first, second in zip(opening, opening[1:])
            if float(second["time_s"]) - float(first["time_s"]) < .05)
    return row


def run_trial(case, directory, profile):
    if (directory / "result.json").exists():
        return read_json(directory / "result.json")
    started = perf_counter()
    row = run_one(case, directory, "kalman", "supervised", profile)
    row["wall_time_s"] = round(perf_counter() - started, 3)
    metrics(directory / "trials" / case.clip.key, row)
    write_json(directory / "result.json", row)
    print(f"{directory.name} {case.clip.name} {profile} | pass={row['success']} "
          f"contact_steps={row['contact_steps']} deadlines={row['planning_deadline_misses']}", flush=True)
    return row


def holdout_pair(work):
    output, definition = work
    case = experiment_for(Clip(**definition["clip"]))
    return {profile: run_trial(case, output / "holdout" / case.clip.name / profile, profile)
            for profile in definition["profiles"]}


def run_holdout(output, protocol):
    os.sched_setaffinity(0, protocol["holdout_cpus"])
    with ProcessPoolExecutor(max_workers=6, mp_context=get_context("spawn")) as pool:
        pairs = list(pool.map(holdout_pair, [(output, item) for item in protocol["holdout"]]))
    write_json(output / "holdout.json", pairs)


def child_cpu_seconds():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def load_pair(work):
    output, clip, item = work
    os.sched_setaffinity(0, item["cpus"])
    case = experiment_for(Clip(**clip))
    pair = {}
    for condition in item["conditions"]:
        directory = output / "load" / f"repeat_{item['replicate']}" / condition
        if (directory / "measurement.json").exists():
            pair[condition] = read_json(directory / "measurement.json")
            continue
        before_cpu = child_cpu_seconds()
        background = None
        if condition == "contended":
            background = subprocess.Popen([sys.executable, "-c",
                "import os, sys\nos.sched_setaffinity(0, {int(sys.argv[1])})\nwhile True: pass",
                str(item["cpus"][0])])
        try:
            row = run_trial(case, directory, "docking")
        finally:
            if background is not None:
                background.terminate()
                background.wait()
        row["background_cpu_seconds"] = round(child_cpu_seconds() - before_cpu, 3)
        write_json(directory / "measurement.json", row)
        print(f"load repeat {item['replicate']} {condition} | background_cpu_s="
              f"{row['background_cpu_seconds']}", flush=True)
        pair[condition] = row
    return pair


def run_load(output, protocol):
    config = protocol["load"]
    with ProcessPoolExecutor(max_workers=len(config["replicates"]), mp_context=get_context("spawn"),
                             max_tasks_per_child=1) as pool:
        pairs = list(pool.map(load_pair, [(output, config["clip"], item) for item in config["replicates"]]))
    write_json(output / "load.json", pairs)


def verify_pair(a, b):
    for key in PAIRED_FIELDS:
        if a[key] != b[key]:
            raise ValueError(f"{a['clip']} failed pairing at {key}")
    if a["controller_inputs"] != EXPECTED_INPUTS:
        raise ValueError(f"{a['clip']} used unexpected controller inputs")


def summarize(rows):
    passed = [row for row in rows if row["success"]]
    timing = [row["planning_p95_ms"] for row in rows if row["planning_p95_ms"] is not None]
    return {
        "trials": len(rows), "passes": len(passed), "contact_trials": sum(row["contact_steps"] > 0 for row in rows),
        "contact_steps": sum(row["contact_steps"] for row in rows),
        "failure_reasons": dict(Counter(row["failure"] for row in rows if not row["success"])),
        "median_passed_xy_mm": median(row["final_xy_error_mm"] for row in passed) if passed else None,
        "max_passed_xy_mm": max((row["final_xy_error_mm"] for row in passed), default=None),
        "max_carry_pause_s": max(row["carry_longest_pause_s"] for row in rows),
        "max_docking_pause_s": max(row["docking_longest_pause_s"] for row in rows),
        "deadline_misses": sum(row["planning_deadline_misses"] for row in rows),
        "median_trial_planning_p95_ms": median(timing) if timing else None,
    }


def score(output, protocol):
    holdout, load = (read_json(output / name) for name in ("holdout.json", "load.json"))
    for pair, definition in zip(holdout, protocol["holdout"], strict=True):
        verify_pair(pair["rolling"], pair["docking"])
        for profile in PROFILES:
            row, clip = pair[profile], definition["clip"]
            if row["planner_profile"] != profile or any(row.get(key) != clip[key] for key in ("seed", "trial", "yellow_start")):
                raise ValueError(f"{row['clip']} differs from its frozen definition")
    for pair in load:
        verify_pair(pair["nominal"], pair["contended"])
        if pair["contended"]["background_cpu_seconds"] < max(1., .25 * pair["contended"]["wall_time_s"]):
            raise ValueError("The measured background work did not reach the intended load")
    if len(load) != len(protocol["load"]["replicates"]):
        raise ValueError("Missing load repetitions")
    groups = {profile: [p[profile] for p in holdout] for profile in PROFILES}
    cohorts = {start: {profile: summarize([r for r in rows if r["yellow_start"] == start])
                       for profile, rows in groups.items()} for start in STARTS}
    summary = {name: summarize(rows) for name, rows in groups.items()}
    load_summary = {condition: summarize([p[condition] for p in load]) for condition in ("nominal", "contended")}
    limits = protocol["criteria"]
    candidate = summary["docking"]
    gates = {
        "unseen_success_count": candidate["passes"] >= limits["holdout_passes"],
        "each_yellow_start": all(group["docking"]["passes"] >= limits["passes_per_yellow_start"] for group in cohorts.values()),
        "unseen_zero_contact": candidate["contact_trials"] <= limits["candidate_contact_trials_max"],
        "no_fewer_successes_than_control": candidate["passes"] >= summary["rolling"]["passes"],
        "middle_under_both_loads": all(s["passes"] == s["trials"] and s["contact_trials"] == 0
                                      for s in load_summary.values()),
    }
    for row in groups["docking"] + [row for pair in load for row in pair.values()]:
        if row["success"]:
            assert row["final_shelf_contact"] and not any(row["final_pad_contact"])
            assert row["contact_steps"] == 0 and row["phase"] == "Complete"
            assert row["final_xy_error_mm"] <= limits["placement_xy_mm_max"]
            assert row["final_z_error_mm"] <= limits["placement_z_mm_max"]
            assert row["final_yaw_error_deg"] <= limits["placement_yaw_deg_max"]
            assert row["tray_travel_while_opening_mm"] > 0
    write_json(output / "report.json", {
        "passed": all(gates.values()), "gates": gates, "source_sha256": protocol["runtime"]["source_sha256"],
        "holdout_summary": summary, "holdout_by_yellow_start": cohorts, "load_summary": load_summary,
        "docking_only_passes": sum(p["docking"]["success"] and not p["rolling"]["success"] for p in holdout),
        "rolling_only_passes": sum(p["rolling"]["success"] and not p["docking"]["success"] for p in holdout),
        "holdout_pairs": holdout, "load_pairs": load,
    })
    print(json.dumps({"gates": gates, "holdout": summary, "load": load_summary}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "holdout", "load", "score"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.output)
        return
    protocol = read_json(args.output / "protocol.json")
    verify_frozen(protocol)
    action = {"holdout": run_holdout, "load": run_load, "score": score}[args.action]
    action(args.output, protocol)


if __name__ == "__main__":
    main()
