# AIR 5058 · Dual-arm packing and obstacle avoidance

Two ViperX 300S arms pack a tote, carry it past three moving probes and lower it onto a moving rack in MuJoCo. The controller uses RGB-D images and joint encoders. A separate evaluator checks contact at every physics step.

[运行说明与代码索引](AIR5058_Dynamic/README.md) · [Full run](AIR5058_Dynamic/results/demo.mp4) · [English slides](AIR5058_Slides.pptx) · [中文幻灯片](AIR5058_Slides_Final_CN.pptx)

## Run a trial

On Linux with Python 3.13 and EGL, run these commands from the repository root.

```bash
cd AIR5058_Dynamic
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
MUJOCO_GL=egl .venv/bin/python -B scene.py --headless --seed 620101
```

Each run creates a directory under `runs/`. Seed `620101` completes all seven steps. In the [half-speed replay of seed 620104](AIR5058_Dynamic/results/failure/620104_failure_0.5x.mp4), the yellow probe hits the right gripper at 40.708 s of simulation time. The tote still reaches the rack. This explains why the docking and pass counts differ.

## Results

The [original ten runs](AIR5058_Dynamic/results/runs.csv) had a median horizontal docking error of 1.60 mm. During the carry, the tote moved through a median lateral range of 81.5 mm, compared with 31.8 mm in [Lite](AIR5058_Dynamic/results/comparison.csv).

The v5 experiments used the same ten seeds (620101–620110) for each of seven conditions. These 70 trials used the v4 simulator. The full controller's median docking error in this batch was 1.51 mm. The [per-seed comparison](experiments/统计/baseline_vs_archive.csv) keeps the two batches separate.

| Condition | Passed all steps | Hit a probe | Docked |
| --- | ---: | ---: | ---: |
| Full controller | 9/10 | 1/10 | 10/10 |
| Emergency retreat disabled | 7/10 | 3/10 | 8/10 |
| Straight or wait | 0/10 | 0/10 | 0/10 |
| Straight only | 0/10 | 10/10 | 6/10 |
| Follow predicted rack motion during occlusion | 9/10 | 1/10 | 10/10 |
| Hold still during occlusion | 9/10 | 1/10 | 10/10 |
| 23 N push for 0.13 s | 9/10 | 1/10 | 10/10 |

- **Emergency retreat.** Compare seed 620102 at 39.20 s [with retreat](experiments/回放/plan_620102/demo.mp4) and [without retreat](experiments/回放/no_clear_620102/demo.mp4). Disabling retreat led to two more collisions across the ten seeds.
- **Occlusion.** After a [0.40 s interruption](experiments/回放/mask_620101/demo.mp4), median horizontal error at the first valid observation was 6.73 mm with prediction and 10.73 mm with a zero-speed command. In both groups, seed 620104 failed before the interruption.
- **External force.** The [push trial](experiments/回放/push_620101/demo.mp4) applies 23 N along the positive Y axis during the carry. The results cover this timing and force only.

[Experiment report](experiments/实验记录.pdf) · [Reproduction guide](experiments/复现说明.txt) · [Summary](experiments/统计/summary.csv) · [All 70 trials](experiments/统计/trials.csv) · [Matched comparisons](experiments/统计/pairs.csv)

## Verify the recordings

From the repository root, use the environment created above. The first command checks the archived files. The analysis script rebuilds the CSV tables in `experiments/统计/` from the recorded states, trajectories and scores.

```bash
cd experiments
sha256sum -c SHA256SUMS.txt --quiet
../AIR5058_Dynamic/.venv/bin/python -B 复现/analyze.py --out .
```

## Source

This snapshot is based on [yangkf1/aloha-dual-arm-dynamic-placement, v5](https://github.com/yangkf1/aloha-dual-arm-dynamic-placement/tree/77e9b610fc76fc5122730b9fb8264040448639f2). The robot assets retain the [Trossen Robotics BSD license](AIR5058_Dynamic/assets/LICENSE).
