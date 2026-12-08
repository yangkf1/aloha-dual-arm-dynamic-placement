"""A kinematic slide-and-turn tray with a separate, seeded disturbance driver."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np

import vision


PHASES = {
    "carry": "Carry above rack",
    "orient": "Orient above guides",
    "lower": "Lower inside guides",
}
SCENE = Path(__file__).resolve().parents[1] / "stage2_design" / "scene.xml"
RACK_START = np.array([0.0, 0.21, 0.0])
START_YAW_DEG = 20.0
CERTIFIED_X_M = 0.065
CERTIFIED_YAW_DEG = 10.0
TRAY_EXTENSION_TAGS = {4: (0.0, -0.232, 0.0307), 5: (0.0, 0.232, 0.0307)}

# The estimator and the fixture share this surveyed tag geometry. The extra
# plates stay with the tray and remain outside the box's seating footprint.
vision.TAG_LAYOUT["rack"].update(TRAY_EXTENSION_TAGS)


@dataclass(frozen=True)
class Move:
    phase: str
    onset_s: float
    duration_s: float
    end_x_m: float
    end_yaw_deg: float


def planned_moves(kind, seed, index):
    generator = np.random.default_rng(np.random.SeedSequence([seed, index, 12]))
    direction = generator.choice([-1, 1]).item()
    displacement = direction * generator.uniform(0.033, 0.052)
    yaw = START_YAW_DEG + direction * generator.uniform(3.5, 6.5)
    duration = generator.uniform(0.68, 0.86)
    early = Move(PHASES["carry"], generator.uniform(0.88, 1.10), duration, displacement, yaw)
    rotate = Move(PHASES["orient"], generator.uniform(0.30, 0.43), duration, displacement, yaw)
    lower = Move(PHASES["lower"], generator.uniform(0.53, 0.65), duration, displacement, yaw)
    return {
        "stationary": (),
        "carry": (early,),
        "orient": (rotate,),
        "lower": (lower,),
        "twice": (early, Move(PHASES["lower"], lower.onset_s, lower.duration_s,
                              -0.85 * displacement, START_YAW_DEG - (yaw - START_YAW_DEG))),
        "outside": (Move(PHASES["carry"], early.onset_s, duration, 0.089, START_YAW_DEG),),
    }[kind]


def make_model(payload_x, payload_mass, *, extend_world=None):
    """Reuse the original visual and physical models with a controllable tray root."""
    root = ET.parse(SCENE).getroot()
    root.set("model", "aloha_movable_tray")
    root.find("include").set("file", str((SCENE.parent / root.find("include").get("file")).resolve()))
    compiler = root.find("compiler")
    for key in ("meshdir", "texturedir"):
        compiler.set(key, str((SCENE.parent / compiler.get(key)).resolve()))
    world = root.find("worldbody")
    rack = world.find("body[@name='rack']")
    rack.set("mocap", "true")
    for tag, (x, y, _) in TRAY_EXTENSION_TAGS.items():
        ET.SubElement(rack, "geom", name=f"tray_marker_support_{tag}", type="box", pos=f"{x} {y * .70} 0.026",
                      size="0.040 0.108 0.004", rgba="0.22 0.28 0.34 1", contype="0", conaffinity="0",
                      mass="0")
    for name, y in (("slide_rail_front", 0.122), ("slide_rail_back", 0.298)):
        ET.SubElement(world, "geom", name=name, type="box", pos=f"0 {y} 0.002",
                      size="0.292 0.004 0.003", rgba="0.32 0.34 0.39 1", contype="0", conaffinity="0")
    if extend_world is not None:
        extend_world(world)
    with TemporaryDirectory(prefix="aloha-tray-") as directory:
        path = Path(directory) / "scene.xml"
        ET.ElementTree(root).write(path, encoding="utf-8")
        old_scene = vision.SCENE
        try:
            vision.SCENE = path
            return vision.visual_fixture(payload_x, 0, payload_mass)
        finally:
            vision.SCENE = old_scene


class TrayDriver:
    """Apply scheduled physical fixture poses independently of robot perception."""

    def __init__(self, model, data, schedule):
        self.index = model.body("rack").mocapid.item()
        if self.index < 0:
            raise ValueError("The receiver tray must be a mocap body")
        self.schedule = schedule
        self.completed = 0
        self.phase_start = {}
        self.started = None
        self.current = np.array([0.0, START_YAW_DEG])
        self.start_pose = self.current.copy()
        self.events = []
        self._position(data)

    def _position(self, data):
        x, yaw = self.current
        half = np.deg2rad(yaw) / 2
        data.mocap_pos[self.index] = RACK_START + [x, 0, 0]
        data.mocap_quat[self.index] = [np.cos(half), 0, 0, np.sin(half)]

    def step(self, data, phase):
        now = float(data.time)
        self.phase_start.setdefault(phase, now)
        if self.completed == len(self.schedule):
            return
        move = self.schedule[self.completed]
        entered = self.phase_start.get(move.phase)
        if self.started is None:
            if entered is None or now - entered < move.onset_s:
                return
            self.started = now
            self.start_pose = self.current.copy()
            self.events.append({"event": "tray_move_begin", "time_s": round(now, 6), "phase": phase})
        u = min((now - self.started) / move.duration_s, 1)
        blend = u**2 * (3 - 2*u)
        self.current = self.start_pose + blend * (np.array([move.end_x_m, move.end_yaw_deg]) - self.start_pose)
        self._position(data)
        if u == 1:
            self.events.append({"event": "tray_move_end", "time_s": round(now, 6), "phase": phase})
            self.completed += 1
            self.started = None
