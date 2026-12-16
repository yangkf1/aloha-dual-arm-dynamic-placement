# AIR 5058 v5 · Dual-arm packing and obstacle avoidance

Two ViperX 300S arms pack a tote, carry it past three moving probes and set it down on a moving rack. The simulation runs in MuJoCo. Start with seed `620101` to replay the successful run or try `620104` to see the yellow probe hit the right gripper during the carry. [Setup and commands](AIR5058_Dynamic/README.md)

The rack received the tote in all ten archived trials. Nine trials passed all seven steps. The median horizontal docking error was 1.60 mm, and the tote's median side-to-side range during the carry was 81.5 mm. [Trial results](AIR5058_Dynamic/results/runs.csv) · [Lite comparison](AIR5058_Dynamic/results/comparison.csv)

[Updated English defense slides](AIR5058_Slides.pptx) · [Half-speed collision replay, seed 620104](AIR5058_Dynamic/results/failure/620104_failure_0.5x.mp4) · [Original Chinese slides](AIR5058_Slides_Final_CN.pptx)

## V5 experiments

We reran seeds 620101–620110 under seven conditions using the v4 simulation. The 70 new trials are separate from the ten archived runs above. The full controller docked in all ten reruns and passed all seven steps in nine. Its median horizontal docking error was 1.51 mm.

| Condition | Passed all steps | Hit a probe | Docked |
| --- | ---: | ---: | ---: |
| Full controller | 9/10 | 1/10 | 10/10 |
| Emergency retreat disabled | 7/10 | 3/10 | 8/10 |
| Straight or wait | 0/10 | 0/10 | 0/10 |
| Straight only | 0/10 | 10/10 | 6/10 |
| Follow predicted rack motion during occlusion | 9/10 | 1/10 | 10/10 |
| Hold still during occlusion | 9/10 | 1/10 | 10/10 |
| 23 N push for 0.13 s | 9/10 | 1/10 | 10/10 |

In the two 0.40 s occlusion tests, the median horizontal error when vision returned was 6.73 mm with prediction and 10.73 mm with a zero-speed command. Both conditions had the same failure on seed 620104. The gripper hit a probe before the occlusion began. The results describe these ten scenes and the tested disturbances.

[Experiment report (PDF)](experiments/实验记录.pdf) · [Reproduction guide](experiments/复现说明.txt) · [Summary](experiments/统计/summary.csv) · [All 70 trials](experiments/统计/trials.csv) · [Matched comparisons](experiments/统计/pairs.csv)

Compare seed 620102 at 39.20 s [with emergency retreat](experiments/回放/plan_620102/demo.mp4) and [without it](experiments/回放/no_clear_620102/demo.mp4). The other two replays show [camera occlusion](experiments/回放/mask_620101/demo.mp4) and [the 23 N push](experiments/回放/push_620101/demo.mp4).

To check the recorded trials, install the [simulation dependencies](AIR5058_Dynamic/requirements.txt) and run these commands from the repository root on Linux.

```bash
cd experiments
sha256sum -c SHA256SUMS.txt --quiet
python -B 复现/analyze.py --out .
```
