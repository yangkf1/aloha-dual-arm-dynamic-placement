"""Run a reference trial from the extracted project and verify its outcome."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("combined_carry", "combined_lower", "side"), default="combined_carry")
    parser.add_argument("--output", type=Path, default=Path("reproduction"))
    parser.add_argument("--backend", choices=("glfw", "egl", "osmesa"))
    args = parser.parse_args()
    output = args.output.resolve()
    summary = output / args.case / "adaptive" / "trial_01" / "summary.json"
    if summary.parent.exists():
        parser.error(f"trial output already exists at {summary.parent}. Use a new --output directory.")

    environment = os.environ.copy()
    if args.backend is not None:
        environment["MUJOCO_GL"] = args.backend
    elif not environment.get("MUJOCO_GL"):
        linux_headless = sys.platform.startswith("linux") and not environment.get("DISPLAY")
        environment["MUJOCO_GL"] = "egl" if linux_headless else "glfw"
    environment.setdefault("OPENBLAS_NUM_THREADS", "1")
    print(f"Rendering backend: {environment['MUJOCO_GL']}", flush=True)
    subprocess.run(
        [sys.executable, "-B", "-m", "dynamic_optimization.run", "--output", str(output),
         "--seed", "135058", "--cases", args.case],
        cwd=ROOT, env=environment, check=True,
    )

    result = json.loads(summary.read_text(encoding="utf-8"))
    if not result["success"]:
        raise SystemExit(f"Reproduction failed: {result['failure']}. See {summary}")
    if args.case == "side":
        reproduced = any(route.startswith("side_") for route in result["routes"])
    else:
        reproduced = result["tray_moves_completed"] == 1 and result["tray_replans"] >= 1
    if not reproduced or result["contact_steps"]:
        raise SystemExit(f"Reference behavior was not reproduced. See {summary}")
    print(f"PASS | {result['time_s']:.3f} simulated seconds | "
          f"{result['final_xy_error_mm']:.3f} mm final XY error | {summary}")


if __name__ == "__main__":
    main()
