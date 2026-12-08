"""Capture one uninterrupted simulator replay per documented scenario or comparison."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import csv
from dataclasses import dataclass
import itertools
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from importlib import import_module


VIDEO_ROOT = Path(__file__).resolve().parent
ROOT = VIDEO_ROOT.parent
MOTION_RESULTS = ROOT / "continuous_manipulation" / "verification"
STRESS_RESULTS = ROOT / "continuous_manipulation" / "stress_verification"
LATERAL_RESULTS = ROOT / "continuous_manipulation" / "lateral_verification"
MOTION_CAPTION_HEIGHT = 100
WIDTH, HEIGHT, FPS = 960, 540, 30
THREE_VIEW_INSET_WIDTH = 400
EXPANDED_OBSTACLE_CASE = "expanded_obstacle_motion"
UNSEEN_MOTION_CASE = "unseen_motion"
UNSEEN_TRIALS = (
    (617053, "bottom"), (729177, "middle"), (835921, "top"),
    (913387, "middle"), (1021681, "bottom"), (1167293, "top"),
)
YELLOW_STARTS = ("bottom", "middle", "top")


@dataclass(frozen=True)
class Clip:
    stage: str
    name: str
    kind: str
    scene: str
    mode: str
    seed: int
    trial: int = 1
    source: str = ""
    yellow_start: str = ""

    @property
    def key(self):
        return f"{self.stage}/{self.name}"


def manifest():
    clips = []

    def add(stage, kind, scene, mode, seed, trial=1, *, name=None, source=""):
        clips.append(Clip(stage, name or f"{scene}__{mode}", kind, scene, mode, seed, trial, source))

    for scene, seed in (("nominal", 5058), ("seeded_disturbances", 5058), ("push35_pass", 5058),
                        ("push35_drop", 5059), ("push35_tilt", 5060), ("push25_matched", 5059)):
        add("01_original_baseline", "original", scene, "original", seed, name=scene)
    for scene in ("nominal", "left", "right", "push"):
        add("02_fixture_and_physics", "fixture", scene, "fixture", 5058, name=scene)
    for scene in ("nominal", "recover", "stop"):
        source = "stage3_vision/verification/trial03_recover" if scene == "recover" else ""
        add("03_camera_localization", "vision", scene, "camera", 5058, 3, name=scene, source=source)
    for scene, mode, source in (
        ("nominal", "adaptive", ""), ("push", "baseline", ""), ("push", "clamp", ""),
        ("push", "adaptive", "stage4_control/verification/trial08_adaptive"),
        ("high_force", "adaptive", "stage4_control/verification/trial08_high_force"),
        ("combined", "adaptive", ""),
    ):
        add("04_grasp_and_recovery", "grasp", scene, mode, 5058, 8, source=source)

    preexisting = {
        ("push", "full"): "shared_trim/full",
        ("push", "no_trim"): "shared_trim/no_trim",
        ("combined", "full"): "vision_recovery/full",
        ("combined", "no_vision_recovery"): "vision_recovery/no_vision_recovery",
    }
    formal = json.loads((ROOT / "stage5_experiments/protocol.json").read_text())
    for scene, modes in formal["cells"].items():
        for mode in modes:
            local = preexisting.get((scene, mode))
            source = f"stage5_experiments/verification/examples/{local}" if local else ""
            trial = json.loads((ROOT / source / "summary.json").read_text())["setup"]["trial"] if source else 1
            add("05_ablation_experiments", "study", scene, mode, formal["base_seed"], trial, source=source)
    for mode in ("full", "no_trim"):
        source = f"stage5_experiments/verification/examples/trim_limit/{mode}"
        trial = json.loads((ROOT / source / "summary.json").read_text())["setup"]["trial"]
        add("05_ablation_experiments", "study", "trim_limit", mode, formal["base_seed"], trial, source=source)

    for scene in ("nominal", "positive", "negative", "combined", "overload"):
        for mode in (("locked", "revised") if scene in ("nominal", "positive", "negative") else ("revised",)):
            add("06_feedback_docking", "docking", scene, mode, 5058, 3)
    for scene in ("stationary", "carry", "orient", "lower", "twice", "outside"):
        for mode in (("adaptive", "frozen") if scene in ("carry", "orient", "lower", "twice") else ("adaptive",)):
            add("07_movable_tray", "tray", scene, mode, 5058, 1)
    for scene in ("cross", "reverse", "waypoints"):
        add("08_random_cart_tracking", "track", scene, "tracking", 45058)
    add("08_random_cart_tracking", "track", "integrated_transfer", "tracking", 35058)
    for scene in ("clear", "cross", "dropout", "park", "mixed", "blocked", "blind"):
        for mode in (("ignore", "wait", "detour") if scene in ("cross", "park") else ("detour",)):
            add("09_single_cart_avoidance", "single", scene, mode, 75058)
    for scene in ("traffic", "park", "change", "dropout", "blind"):
        add("10_two_cart_planning", "traffic", scene, "adaptive", 95058)
    protocol = json.loads((ROOT / "dynamic_stage6/protocol.json").read_text())
    for batch in protocol["batches"].values():
        for scene, mode in itertools.product(batch["cases"], batch["strategies"]):
            add("11_full_system_validation", "validation", scene, mode, protocol["seed"])
    for scene in ("nominal", "crossing", "combined_carry", "combined_lower", "side", "slow_left", "stalled_left"):
        controls = (("adaptive", "frozen_target") if scene.startswith("combined") else
                    ("adaptive", "wait") if scene == "side" else ("adaptive",))
        for mode in controls:
            add("12_optimized_system", "optimized", scene, mode, 135058)
    for stage, results in (("13_markerless_continuous_motion", MOTION_RESULTS),
                           ("14_fast_target_multi_obstacle", STRESS_RESULTS),
                           ("15_continuous_lateral_three_views", LATERAL_RESULTS)):
        for path in sorted(results.glob("*/*/trial_*/summary.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            case, mode, trial = data["case"], data["strategy"], data["trial"]
            filename = (f"fast_tray__three_obstacles__{mode}__trial_{trial:02d}" if stage.startswith("14")
                        else f"{case}__{mode}__trial_{trial:02d}")
            add(stage, "markerless", case, mode, data["seed"], trial, name=filename)
    for start in YELLOW_STARTS:
        clips.append(Clip("16_expanded_obstacle_motion", f"{EXPANDED_OBSTACLE_CASE}__yellow_{start}",
                          "markerless", EXPANDED_OBSTACLE_CASE, "adaptive", 175058, yellow_start=start))
    for trial, (seed, start) in enumerate(UNSEEN_TRIALS, 1):
        clips.append(Clip("17_unseen_motion_validation", f"{UNSEEN_MOTION_CASE}__trial_{trial:02d}",
                          "markerless", UNSEEN_MOTION_CASE, "adaptive", seed, trial, yellow_start=start))
    return clips


def ffmpeg():
    candidates = sorted((ROOT / ".video-tools/imageio_ffmpeg/binaries").glob("ffmpeg-*"))
    executable = shutil.which("ffmpeg") or next(iter(candidates), None)
    if executable is None:
        raise RuntimeError("FFmpeg with libx264 is required.")
    return str(executable)


def encoder_settings():
    return ["-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "21",
            "-threads", "1", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]


class Recorder:
    def __init__(self, file, clip, *, fps=FPS, three_views=False):
        self.file, self.clip = file, clip
        self.frames = 0
        self.fps = fps
        self.caption_height = MOTION_CAPTION_HEIGHT if clip.kind == "markerless" or three_views else 0
        self.side_view = None
        self.presentation = None
        self.three_views = three_views or clip.stage.startswith("15")
        self.side_width = THREE_VIEW_INSET_WIDTH if self.three_views else 320 if clip.stage.startswith("14") else 0

    def __enter__(self):
        self.process = subprocess.Popen(
            [ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin", "-n", "-f", "rawvideo",
             "-pixel_format", "rgb24", "-video_size", f"{WIDTH + self.side_width}x{HEIGHT + self.caption_height}",
             "-framerate", str(self.fps),
             "-i", "-", *encoder_settings(), str(self.file)], stdin=subprocess.PIPE,
        )
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.process.stdin.close()
        status = self.process.wait()
        if exc_type is None and (status or not self.frames):
            raise RuntimeError(f"No video produced for {self.clip.key}. Encoder exit {status}.")

    def frame(self, rgb, t, phase, detail, secondary=None, vertical_mm=None, end_view=None):
        import cv2

        image = cv2.resize(rgb, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        if self.caption_height or self.side_width:
            image = cv2.copyMakeBorder(image, self.caption_height, 0, 0, self.side_width,
                                       cv2.BORDER_CONSTANT, value=(24, 30, 40))
        cv2.rectangle(image, (0, 0), (WIDTH + self.side_width, 100), (24, 30, 40), -1)
        if self.three_views:
            for inset, y, label in ((secondary, 137, "2  Overhead"), (end_view, 395, "3  End view")):
                image[y:y + 225, WIDTH:] = cv2.resize(inset, (self.side_width, 225), interpolation=cv2.INTER_AREA)
                cv2.putText(image, label, (WIDTH + 14, y - 11), cv2.FONT_HERSHEY_SIMPLEX, .61,
                            (237, 243, 249), 1, cv2.LINE_AA)
            cv2.rectangle(image, (0, 610), (194, 639), (24, 30, 40), -1)
            cv2.putText(image, "1  Side view", (18, 630), cv2.FONT_HERSHEY_SIMPLEX, .65,
                        (237, 243, 249), 1, cv2.LINE_AA)
        elif secondary is not None:
            offset = self.caption_height + 64
            image[offset:offset + 180, WIDTH:] = cv2.resize(secondary, (self.side_width, 180),
                                                           interpolation=cv2.INTER_AREA)
            for label, y in (("Oblique view", offset - 17),
                             (f"Yellow obstacle height: {vertical_mm:.0f} mm", offset + 218)):
                cv2.putText(image, label, (WIDTH + 14, y), cv2.FONT_HERSHEY_SIMPLEX, .60,
                            (237, 243, 249), 1, cv2.LINE_AA)
        scenario = (f"Yellow ball starts at {self.clip.yellow_start}" if self.clip.yellow_start
                    else f"{self.clip.scene}  /  {self.clip.mode}")
        lines = (
            (f"{self.clip.stage[:2]}  {scenario}  /  seed {self.clip.seed}, run {self.clip.trial}", 24, .53),
            (f"{t:06.2f} s  |  {phase}", 56, .68),
            (detail, 83, .48),
        )
        for value, y, scale in lines:
            cv2.putText(image, value, (18, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (237, 243, 249), 1, cv2.LINE_AA)
        if self.three_views and vertical_mm is not None:
            cv2.putText(image, f"Yellow ball z: {vertical_mm:.0f} mm", (WIDTH + 14, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, .66, (252, 236, 135), 1, cv2.LINE_AA)
        self.process.stdin.write(image.tobytes())
        self.frames += 1


def import_paths(*names):
    sys.path[:0] = [str(ROOT / name) for name in names]


def observe_video(cls, recorder):
    init, record = cls.__init__, cls.record
    previous = None
    markerless = recorder.clip.kind == "markerless"

    def init_capture(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self.video = recorder

    def record_capture(self, *, rgb, **sample):
        nonlocal previous
        self.video = None
        try:
            record(self, rgb=rgb, **sample)
        finally:
            self.video = recorder
        if rgb is None:
            return
        state = sample["state"].replace("_", " ")
        labels = {"cart": "aerial obstacle"} if markerless else {}
        tracks = [f"{labels.get(name, name)} {previous[f'{name}_status']}" for name in ("cart", "cart_b")
                  if previous and previous.get(f"{name}_status")]
        details = [state]
        if markerless:
            measurements = sample["current"]
            if recorder.clip.stage.startswith(("14", "15")):
                detected = sum(name in measurements for name in ("cart", "cart_b", "cart_c"))
                details += [f"RGB-D obstacles {detected}/3",
                            f"tray {'seen' if 'rack' in measurements else 'unseen'}"]
                if previous and previous.get("rack_speed_mm_s") is not None:
                    details.append(f"tray speed {previous['rack_speed_mm_s']:.0f} mm/s")
            else:
                details += [f"RGB-D tote {'seen' if 'tote' in measurements else 'unseen'}",
                            f"tray {'seen' if 'rack' in measurements else 'unseen'}"]
                if recorder.clip.scene in ("moving_obstacle", "combined"):
                    details += tracks
        else:
            details += tracks
        if previous and previous.get("route"):
            details.append(previous["route"])
        if sample["blocked"]:
            details.append("camera measurement withheld")
        if getattr(self, "pulse", None) and self.pulse.applied:
            details.append(f"push {self.pulse.applied:+.1f} N")
        if sample["phase"] == "Hold for tray stability":
            details.append("waiting for new tray pose")
        details.append("grip " + "/".join("on" if p else "off" for p in sample["pinching"]))
        vertical = self.rows[-1].get("cart_c_truth_z_m")
        if recorder.presentation is not None:
            primary, secondary, end_view = recorder.presentation(rgb)
        else:
            primary, end_view = rgb, None
            secondary = recorder.side_view() if recorder.side_view is not None else None
        recorder.frame(primary, sample["time_s"], sample["phase"], " | ".join(details), secondary,
                       None if vertical is None else 1000 * vertical, end_view)
        previous = self.rows[-1]

    cls.__init__, cls.record = init_capture, record_capture


class TraceCamera:
    def __init__(self, recorder, renderer):
        import mujoco as mj

        self.recorder, self.renderer = recorder, renderer
        self.camera = mj.MjvCamera()
        self.camera.lookat[:] = [0, .035, .135]
        self.camera.distance = 1.08
        self.camera.azimuth, self.camera.elevation = 123, -37
        self.camera.type = mj.mjtCamera.mjCAMERA_FREE
        self.next_frame = 0

    def trace(self, transfer, row):
        t = float(transfer.data.time)
        self.renderer.update_scene(transfer.data, camera=self.camera)
        rgb = self.renderer.render()
        while t + .001 >= self.next_frame / FPS:
            self.recorder.frame(rgb, t, row[1], f"{row[-1]} | grasp {'on' if row[12] else 'off'}")
            self.next_frame += 1


def render_original(clip, recorder):
    import mujoco as mj
    import numpy as np

    import_paths("stage1_audit", "stage2_design")
    from run_audit import FixedDisturbance, LAB, Transfer, run

    model = mj.MjModel.from_xml_path(str(LAB / "scene.xml"))
    transfer = Transfer(model, np.random.default_rng(clip.seed))
    stresses = {"push35_pass": (35, 1), "push35_drop": (35, -1), "push35_tilt": (35, 1),
                "push25_matched": (25, -1)}
    rng = FixedDisturbance(*stresses[clip.scene]) if clip.scene in stresses else None
    if clip.scene == "seeded_disturbances":
        rng = np.random.default_rng(clip.seed + 1)
    with mj.Renderer(model, height=360, width=640) as renderer:
        camera = TraceCamera(recorder, renderer)

        class Trace:
            def writerow(self, row):
                if transfer.data.time + .001 >= camera.next_frame / FPS:
                    camera.trace(transfer, row)

        return run(transfer, trace=Trace(), disturbances=rng)


def render_fixture(clip, recorder):
    import mujoco as mj

    import_paths("stage2_design")
    import validate_scene as scene

    base_probe = scene.TrialProbe
    with ExitStack() as stack:
        class Probe(base_probe):
            def __init__(self, transfer, save_frames):
                super().__init__(transfer, save_frames)
                renderer = stack.enter_context(mj.Renderer(transfer.model, height=360, width=640))
                self.camera = TraceCamera(recorder, renderer)

            def writerow(self, row):
                if self.transfer.data.time + .001 >= self.camera.next_frame / FPS:
                    self.camera.trace(self.transfer, row)
                super().writerow(row)

        scene.TrialProbe = Probe
        result, _ = scene.run_trial(scene.sample_trial(clip.seed, clip.trial), clip.scene)
        return result


def run_cli(module, args):
    sys.argv = [module.__name__, *map(str, args)]
    module.main()


def capture_markerless(clip, recorder, output):
    import_paths(".")
    from continuous_manipulation import run

    observe_video(run.Evidence, recorder)
    if clip.stage.startswith(("14", "15")):
        camera_init = run.ColorDepthCamera.__init__

        def capture_oblique(camera, renderer, model, data, *args):
            camera_init(camera, renderer, model, data, *args)

            def side_frame():
                renderer.update_scene(data, camera="markerless_oblique", scene_option=camera.options)
                return renderer.render()

            if clip.stage.startswith("15"):
                def three_frames(overhead):
                    renderer.update_scene(data, camera="lateral_demo", scene_option=camera.options)
                    side = renderer.render()
                    renderer.update_scene(data, camera="lateral_end", scene_option=camera.options)
                    return side, overhead, renderer.render()

                recorder.presentation = three_frames
            else:
                recorder.side_view = side_frame

        run.ColorDepthCamera.__init__ = capture_oblique
    return run.run_trial((output, clip.seed, clip.trial, clip.scene, clip.mode))


def render_experiment(clip, recorder, output):
    if clip.kind == "markerless":
        result = capture_markerless(clip, recorder, output)
        directory = Path(clip.scene) / clip.mode / f"trial_{clip.trial:02d}"
        results = (LATERAL_RESULTS if clip.stage.startswith("15") else
                   STRESS_RESULTS if clip.stage.startswith("14") else MOTION_RESULTS)
        reference_path = results / directory
        reference = json.loads((reference_path / "summary.json").read_text(encoding="utf-8"))
        for key in ("success", "failure", "sim_time_s", "time_of_release_s", "final_xy_error_mm",
                    "routes", "obstacle_contact_steps"):
            if result[key] != reference[key]:
                raise RuntimeError(f"Replay differs from reference at {key}: {clip.key}")
        matched = ("frames.csv", "control.csv", "decisions.csv", "guards.csv", "contacts.csv")
        for name in matched:
            if (output / directory / name).read_bytes() != (reference_path / name).read_bytes():
                raise RuntimeError(f"Replay telemetry differs from reference in {name}: {clip.key}")
        result["matched_reference_logs"] = len(matched)
        return result
    if clip.kind == "original":
        return render_original(clip, recorder)
    if clip.kind == "fixture":
        return render_fixture(clip, recorder)
    if clip.kind == "vision":
        import_paths("stage3_vision")
        import demo
        observe_video(demo.Evidence, recorder)
        run_cli(demo, ["--mode", clip.scene, "--trial", clip.trial, "--output", output])
        return json.loads((output / "summary.json").read_text())
    if clip.kind == "grasp":
        import_paths("stage4_control")
        import experiment
        observe_video(experiment.ControlEvidence, recorder)
        flags = {"nominal": ["--no-push"], "combined": ["--dropout"], "high_force": ["--force", 46]}
        run_cli(experiment, ["--control", clip.mode, "--trial", clip.trial, "--output", output,
                             *flags.get(clip.scene, [])])
        return json.loads((output / "summary.json").read_text())
    if clip.kind == "study":
        import_paths("stage5_experiments")
        import trial
        observe_video(trial.ControlEvidence, recorder)
        return trial.run_trial(clip.scene, clip.mode, clip.trial, output, base_seed=clip.seed)

    stage_dir = {
        "docking": "dynamic_stage1", "tray": "dynamic_stage2", "track": "dynamic_stage3",
        "single": "dynamic_stage4", "traffic": "dynamic_stage5", "validation": "dynamic_stage5",
        "optimized": "dynamic_stage5",
    }[clip.kind]
    import_paths(stage_dir, ".")
    if clip.kind == "track":
        import validate as run
    elif clip.kind == "validation":
        import_paths("dynamic_stage6")
        import evaluate as run
        # Match its worker bootstrap before loading the evidence class.
        import_module("dynamic_stage5.run")
    elif clip.kind == "optimized":
        from dynamic_optimization import run
    else:
        run = import_module(f"{stage_dir}.run")
    from experiment import ControlEvidence
    observe_video(ControlEvidence, recorder)
    if clip.kind == "docking":
        direction = dict(run.CASE_PLAN, combined=1, overload=1)[clip.scene]
        return run.run_case((output, clip.mode, clip.seed, clip.trial, clip.scene, direction))
    if clip.kind == "tray":
        return run.run_case((output, clip.seed, clip.trial, clip.scene, clip.mode, False))
    if clip.kind == "track":
        if clip.scene == "integrated_transfer":
            return run.integrated(output, clip.trial)
        estimate, observe = run.CartEstimator.estimate, run.CartEvidence.observe
        latest = None

        def remember(self, rgb, *args, **kwargs):
            nonlocal latest
            latest = rgb
            return estimate(self, rgb, *args, **kwargs)

        def capture(self, t, *args, **kwargs):
            row = observe(self, t, *args, **kwargs)
            recorder.frame(latest, t, "Seeded cart tracking", f"cart status {row['cart_status']} | simulated vision outage and reacquisition")
            return row

        run.CartEstimator.estimate, run.CartEvidence.observe = remember, capture
        return run.isolated((output, clip.seed, clip.trial, clip.scene, False))
    if clip.kind == "single":
        return run.run_case((output, clip.seed, clip.trial, clip.scene, clip.mode, False))
    if clip.kind == "traffic":
        return run.run_case((output, clip.seed, clip.trial, clip.scene, clip.mode, False))
    if clip.kind == "validation":
        return run.run_job((output, clip.scene, clip.trial, clip.mode))
    if clip.kind == "optimized":
        return run.run_trial((output, clip.seed, clip.trial, clip.scene, clip.mode))
    raise ValueError(clip.kind)


def probe_video(path, *, expected_size=None):
    result = subprocess.run([ffmpeg(), "-hide_banner", "-xerror", "-threads", "1", "-i", str(path),
                             "-map", "0:v:0", "-f", "null", "-"],
                            capture_output=True, text=True, check=True)
    if "Video: h264" not in result.stderr:
        raise RuntimeError(f"Missing H.264 video in {path}")
    if expected_size is not None and not re.search(rf"\b{expected_size}\b", result.stderr):
        raise RuntimeError(f"Unexpected video dimensions in {path}: expected {expected_size}")
    stamp = re.findall(r"time=(\d+):(\d+):(\d+[.]\d+)", result.stderr)
    if not stamp:
        raise RuntimeError(f"No decodable duration for {path}")
    hours, minutes, seconds = map(float, stamp[-1])
    return round(3600 * hours + 60 * minutes + seconds, 3)


def clip_ready(clip):
    video = VIDEO_ROOT / f"{clip.key}.mp4"
    metadata = VIDEO_ROOT / f"{clip.key}.json"
    if not video.is_file() or not metadata.is_file():
        return False
    return (clip.kind != "markerless" or
            json.loads(metadata.read_text(encoding="utf-8")).get("caption_height") == MOTION_CAPTION_HEIGHT)


def record_clip(clip):
    import cv2

    cv2.setNumThreads(1)
    directory = VIDEO_ROOT / clip.stage
    directory.mkdir(exist_ok=True)
    video = directory / f"{clip.name}.mp4"
    metadata = directory / f"{clip.name}.json"
    if clip_ready(clip):
        return
    with TemporaryDirectory(prefix=".capture-", dir=directory) as temp:
        pending = Path(temp) / "transfer.mp4"
        if clip.source:
            source = ROOT / clip.source
            result = json.loads((source / "summary.json").read_text())
            subprocess.run([ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin", "-n", "-i",
                            str(source / "transfer.mp4"), "-vf", f"scale={WIDTH}:{HEIGHT}",
                            *encoder_settings(), str(pending)], check=True)
        else:
            with Recorder(pending, clip) as recorder:
                result = render_experiment(clip, recorder, Path(temp) / "trial")
        seconds = probe_video(pending)
        pending.replace(video)
    success = next((result[key] for key in ("success", "completed", "task_completed", "seated_against_truth",
                                           "original_success") if key in result), None)
    if result.get("stop_reason") and success:
        success = False
    row = dict(clip.__dict__, video=video.relative_to(VIDEO_ROOT).as_posix(), duration_s=seconds,
               success=success, phase=result.get("phase", result.get("exit_phase")),
               outcome_note=result.get("failure") or result.get("stop_reason"),
               recording="existing simulator recording" if clip.source else "simulator replay")
    if clip.kind == "markerless":
        row.update(caption_height=MOTION_CAPTION_HEIGHT, matched_reference_logs=result["matched_reference_logs"],
                   release_xy_mm=result["release_xy_mm"], obstacle_contact_steps=result["obstacle_contact_steps"])
    metadata.write_text(json.dumps(row, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def legacy_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip")
    parser.add_argument("--stages", nargs="+", help="rerun only specified two-digit stage numbers")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    clips = manifest()
    if args.clip is not None:
        record_clip(next(clip for clip in clips if clip.key == args.clip))
        return
    log_dir = VIDEO_ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    environment = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")

    def replay(clip):
        if clip_ready(clip):
            return 0
        log = log_dir / f"{clip.stage[:2]}__{clip.name}.log"
        with log.open("w", encoding="utf-8") as stream:
            result = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--clip", clip.key],
                                    cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT)
        print(f"{'OK' if result.returncode == 0 else 'ERROR'} {clip.key}", flush=True)
        return result.returncode

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        selected = (clip for clip in clips if args.stages is None or clip.stage[:2] in args.stages)
        failures = sum(code != 0 for code in pool.map(replay, selected))
    rows = []
    for clip in clips:
        metadata = VIDEO_ROOT / f"{clip.key}.json"
        if metadata.exists():
            rows.append(json.loads(metadata.read_text(encoding="utf-8")))
    if rows:
        with (VIDEO_ROOT / "index.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            columns = list(dict.fromkeys(key for row in rows for key in row))
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        lines = ["# 逐条视频索引", "", "点击文件名可打开对应 MP4。", ""]
        for stage, records in itertools.groupby(rows, key=lambda row: row["stage"]):
            lines += [f"## {stage}", "", "| 视频 | 种子 | 轮次 | 时长（秒） | 结果 |",
                      "|---|---:|---:|---:|---|"]
            for row in records:
                result = {True: "通过", False: "未完成", None: "跟踪验证"}[row["success"]]
                name = row["name"].replace("__", " · ")
                lines.append(f"| [{name}]({row['video']}) | {row['seed']} | {row['trial']} | "
                             f"{row['duration_s']:.2f} | {result} |")
            lines.append("")
        (VIDEO_ROOT / "catalog.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"{len(rows)} of {len(clips)} videos; {failures} recording failures.")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    from remake import main

    main(default_output=VIDEO_ROOT)
