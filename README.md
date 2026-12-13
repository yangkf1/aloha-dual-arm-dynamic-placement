# Packing and transferring a tote on an ALOHA bench

Internal engineering reference with AI assistance. The course prohibits direct use of AI-generated content. Review the course rules before using any material. This single offline package includes runnable source, the robot assets and 21 locked wheels. The AIR5058_Bench subfolder contains separate simulation evidence. The initial manifest includes historical summary.json files for baseline case IDs. The policy never replays logged actions or uses the review materials as commands.

## Start a fresh simulation

Test platform was Windows x64 with CPython 3.13.12, MuJoCo 4.1.0 and a desktop OpenGL context. Extract the entire ZIP to a short local path and open PowerShell in the folder that contains bootstrap.py.

```powershell
py -3.13 bootstrap.py
```

If the Python launcher is absent, use the full path to a 64-bit Python 3.13 executable in place of `py -3.13`. The 21 wheels are included. Installation uses the local wheels directory, with PyPI disabled. Setup verifies SHA-256 hashes, creates a private .bench-env directory, checks pip, and then starts the simulation. It changes no system packages. A complete simulation takes longer than its simulated duration. A window is not required. Do not close the terminal while a test is running.

The default run starts a new simulation of trial 02 with seed 507002. Watch the resulting demo.mp4 after it finishes. View the complete history under the new results folder printed in the terminal. The movie uses three fixed spectator views of the same 30 Hz saved state sequence. The RGB-D streams used for control are separate. Use `--no-video` to skip that last rendering step. A fresh result directory is created by default. The script refuses to overwrite a trial group.

## Repeat the experiments

Each line is independent unless it explicitly reuses the same output folder. Use an empty output path for a new campaign.

```powershell
py -3.13 bootstrap.py --verify-only
py -3.13 bootstrap.py --mode tests --out checks_run
py -3.13 bootstrap.py --mode single --out sample
py -3.13 bootstrap.py --mode eval10 --out review
py -3.13 bootstrap.py --mode robustness --jobs 3 --out review
py -3.13 bootstrap.py --mode holdout --jobs 3 --out review
py -3.13 bootstrap.py --mode force --jobs 3 --out review
py -3.13 bootstrap.py --mode wrist --out review
py -3.13 bootstrap.py --mode load --out review
py -3.13 bootstrap.py --mode analysis --out review
```

The full campaign is also available in a single command. Allow several hours and several GB of free space. The default worker count is one for the experimental sweeps. The load mode controls its own parallelism. Three or more simultaneous vision processes require adequate GPU memory. The load experiment adds one bounded worker to each of up to three disjoint CPU pairs. Only its own subprocesses are pinned. Run it on an otherwise idle workstation.

```powershell
py -3.13 bootstrap.py --mode all --jobs 3 --out complete
```

To work with an IDE, run `py -3.13 bootstrap.py --setup-only`, select .bench-env/Scripts/python.exe and execute run_demo.py from this folder. To make edits after verifying, use that interpreter directly. Bootstrap integrity checks intentionally fail after modifying archive files. A manual install into a clean virtual environment is possible with `python -m pip install --require-hashes --only-binary=:all: -r locked.txt` and `python run_demo.py`. The Windows lock is specific to CPython 3.13 x64. requirements.txt lists versions without platform hashes. Other systems have not been validated. Python 3.12 and older are outside the target environment.

## Optional manual Linux setup

On Linux x86-64 with CPython 3.13 and a working OpenGL display, use the source files in this directory and skip the Windows bootstrap and wheels. This is a suggested manual procedure. The full environment test was run on Windows only. If your host cannot resolve platform wheels, use the validated Windows setup.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python run_demo.py --mode tests
.venv/bin/python run_demo.py
```

## What each run measures

- tests runs the inherited controller checks, camera and mechanism checks, and experiment boundary checks. Only synthetic fixtures in the tests use known object poses.
- eval10 runs all seeds 508001 through 508010 sequentially without retries. The yellow probe starts low, middle and high in rotation. The program logs failed trials as well as successful trials. A completed batch can have task failures. They are counted in the denominator.
- robustness runs 14 groups of 10 matched trials. Conditions include the instrumented reference, ignoring probes, waiting without detours, a frozen rack target, a 0.45 s tote mask with or without recovery, a 0.60 s yellow tip mask, a lateral 35 N pulse, both disturbances with and without recovery, randomized disturbances, no translation trim under push, right command lag and an alternative joint-space approach.
- holdout compares the moving placement controller with the previous rolling placement on 12 new paired seeds 526401 through 526412. It is a further simulation check on one setup.
- force adds 60 runs at 5 to 30 N in 5 N increments. The analysis reuses the 0 and 35 N conditions from robustness. Pulse onset is 0.92 s into carrying. Duration is 0.13 s.
- wrist runs the optional elevation experiment on 10 and 12 cases separately. It never changes the accepted 16 degree control law in other modes.
- load uses three pairs of repeat runs at one fixed seed 507002. It measures local contention on a machine with a simulated clock. It does not prove real-time control.
- analysis validates the matching of pre-transfer state sequences, intervention timing, contact records and success flags. It computes paired results and compares trackers on the same saved measurements. Run it after eval10, robustness, holdout and load in the same output path. Optional force and wrist results are evaluated if present.

## Recreate the main evaluation movie

After eval10, export the third trial with the same native MuJoCo views at 1.0x. Output filenames must be unused.

```powershell
.\.bench-env\Scripts\python.exe -m bench_eval.film review/eval10/trial_03 review/trial03.mp4 --shots review/keyframes
```

To build the paired example clips after the full campaign, run the following command. These examples expect the documented trials and event ordering. If a fresh run has different failure cases, inspect its logs before selecting examples.

```powershell
.\.bench-env\Scripts\python.exe -m bench_eval.comparison review review/analysis review/comparisons
```

The movie never feeds the controller. State acquisition is 30 Hz. The physics rate is 500 Hz. contacts.csv records physical obstacle contacts even between recorded frames. The time in a movie can differ by one frame at the end. Scheduling of the online planner depends on hardware. Do not expect identical video hashes from separate simulations on different machines. Keep all original outcomes if a result differs.

After eval10, export the complete ten-run set using the command below. Append `--faults` only after robustness to include the tote and yellow-tip masks and the 35 N push. The program verifies existing movies against their own logs before resuming a partial set.

```powershell
.\.bench-env\Scripts\python.exe -m bench_eval.videos review review/videos
```

After `--mode analysis`, the runs.csv table contains one row per trial, including failure flags, observed operations, actual force and source hashes. The run_steps.csv table covers only the operations actually reached. An interrupted run contributes no synthetic rows for later operations. The complete experiment catalog has 262 rows in 31 groups. The 0 and 35 N endpoints use the existing controls. Do not count the endpoints twice. Successful docking alone does not guarantee that the part remained within its tolerance.

## Implementation map

| Path | Function |
|---|---|
| run_demo.py and bench_eval/suite.py | Experiment selection, seed order and source fingerprints |
| packing_v1/scene.py, alloy.py, alloy_rack.py, bench.py | Passive sliding cover, latch, payload and probe fixtures, plus a rail-mounted Carry-Lab receiver |
| packing_v1/flat_policy.py and policy.py | Visual checks and online arm trajectories for operations 1 to 4 |
| packing_v1/flat_vision.py and rack_vision.py | Calibrated RGB-D recognition of tote, part, cover and rack |
| packing_v1/approach.py, transfer.py, crossing.py | Synchronous pregrasp, grip, lift, crossing and moving placement |
| aloha_code/improvements/controller | Tracking, planning, docking and execution supervision |
| packing_v1/study.py and evidence.py | Controlled perturbations and independent scoring |
| bench_eval/metrics.py, diagnosis.py, figures.py | Offline measurements, reconstructed grip evidence and plots |

The motion policy is a model-based state machine with known object dimensions, work regions, thresholds, timing constraints and camera calibration. It uses live vision and motor measurements to choose targets. The simulator supplies initial conditions, actuator compensation, contacts and ground truth for the independent evaluator. The controller does not read future obstacle trajectories. Full details and limitations are in NOTICES.md and the study notes supplied separately.


## Navigate the recorded evidence

Open the 00 HTML file in the top directory, or open the [local hub](AIR5058_Bench/index.html) in a browser. The hub contains playback, a step selector, chapter navigation, the individual experiment records and links to the code. The seven operations and their sensors are documented in the Chinese guide next to the hub. All supplied media are silent. The unedited 1x example is AIR5058_Bench/video/Trial03_ThreeViews_1x.mp4. Review_EN.mp4 mixes the full example with separately labelled comparisons and measurements. The seed 507002 cinematic views at the top level are separate from the 22 instrumented review movies.

The recorded evidence is immutable input for review. Please use fresh output directories for new simulations. The checks/clean_repeats folder contains the independently rerun demo and ten trials used for reproduction. The historical package hashes inside checks/reproduction.json identify the two build variants used to run the checks. This delivery contains the expanded offline runtime with the same simulator and no nested distribution archives. Absolute workstation paths in human-readable logs have been replaced by location labels.

To verify the recorded evidence with Python alone, run the following command from this folder. It detects files missing or changed since packaging.

```powershell
py -3.13 AIR5058_Bench/checks/verify_files.py
```

The media checker decodes every instrumented movie and verifies the trial state hashes. It requires the environment prepared by bootstrap.py. Keep an unmodified copy of this package before changing files. Media validation writes a new validation log, so run it on a working copy.

```powershell
.\.bench-env\Scripts\python.exe -B AIR5058_Bench/checks/verify_media.py
```

The three probe centres follow the original Stage 17 motion generator. The probe mounts, collision sizes, tote, docking feedback and grasp path differ from earlier projects. The film cameras are independent of the controller cameras. The nominal local wrist elevation limit is 16 degrees. The 22 degree local variant is an experiment only.

## Method references

The implementation uses the supplied ALOHA assets. See the [ALOHA 2 team project](https://aloha-2.github.io/) for the upstream platform and NOTICES.md for the supplied asset license. The planning notes refer to [Ruckig](https://arxiv.org/abs/2105.04830), [RRT*](https://arxiv.org/abs/1105.1186) and [Kalman filtering](https://doi.org/10.1115/1.3662552). Simulation results in this package are local measurements.
