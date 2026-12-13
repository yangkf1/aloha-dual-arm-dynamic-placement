"""Ten consecutive runs. The same seeds as Lite, each used once."""
import argparse
from datetime import datetime
from pathlib import Path
import time

from scene import ROOT, model, simulate
from lab.metrics import save_csv

SEEDS = range(620101, 620111)


def run(folder):
    folder.mkdir(exist_ok=False, parents=True)
    print(f"Saving trials in {folder}", flush=True)
    m, table = model(), []
    start = time.monotonic()
    for seed in SEEDS:
        table.append(simulate(m, seed, "plan", folder/"plan"/str(seed)))
        save_csv(folder/"runs.csv", table)
    print(f"{sum(row['success'] for row in table)}/{len(SEEDS)}   wall {time.monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    run(args.out or ROOT/"runs"/datetime.now().strftime("batch-%Y%m%d-%H%M%S"))
