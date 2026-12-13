"""Two contact-enabled carts on independently seeded tabletop lanes."""

from contextlib import contextmanager
from dataclasses import dataclass
from math import sqrt
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dynamic_stage4"))
from obstacle import ACCEL_MAX, LANE_X_MAX, SIDE_CAMERA, SPEED_MAX, Segment, add_cart, make_model, vision
from tray_control import TrayEstimator
from cart_scene import cart_state


SCENES = ("traffic", "park", "change", "dropout", "blind")
CART_NAMES = ("cart", "cart_b")
BAY_Y = -.087
OBLIQUE_CAMERA = "traffic_oblique_cam"


@dataclass(frozen=True)
class CartSpec:
    name: str
    lane_y: float
    height: float
    tags: dict
    color: str


def cart_specs(scene):
    heights = (.128, .128) if scene in ("traffic", "dropout", "blind") else (.133, .166)
    specs = []
    for i, (name, height) in enumerate(zip(CART_NAMES, heights, strict=True)):
        y = .012 if i == 0 else -.031
        top = height + .0012
        spread = .068
        sign = 1 if i == 0 else -1
        tags = {10 + 4*i: (-spread, .022 * sign, top),
                11 + 4*i: (spread, .022 * sign, top),
                12 + 4*i: (0, .097 * sign, top)}
        specs.append(CartSpec(name, y, height, tags, "0.90 0.44 0.19 1" if i == 0 else "0.24 0.68 0.34 1"))
    return tuple(specs)


@contextmanager
def cart_tags(specs):
    previous = vision.TAG_LAYOUT.copy()
    vision.TAG_LAYOUT.update({spec.name: spec.tags for spec in specs})
    try:
        yield
    finally:
        vision.TAG_LAYOUT.clear()
        vision.TAG_LAYOUT.update(previous)


def traffic_model(payload_x, payload_mass, specs):
    def extend(world):
        ET.SubElement(world, "camera", name=SIDE_CAMERA, pos="0.08 0.72 0.96",
                      xyaxes="-1 0 0 0 -0.82 0.57", fovy="46", mode="fixed")
        camera_pos = np.array([.69, -.27, .79])
        local_z = camera_pos - np.array([0., -.025, .080])
        local_z /= np.linalg.norm(local_z)
        local_x = np.cross([0., 0., 1.], local_z)
        local_x /= np.linalg.norm(local_x)
        local_y = np.cross(local_z, local_x)
        ET.SubElement(world, "camera", name=OBLIQUE_CAMERA,
                      pos=" ".join(map(str, camera_pos)), xyaxes=" ".join(map(str, [*local_x, *local_y])),
                      fovy="46", mode="fixed")
        for spec in specs:
            add_cart(world)
            cart = world.find("body[@name='cart']") if spec.name == "cart" else world.findall("body")[-1]
            cart.set("name", spec.name)
            chassis = cart.find("geom[@name='cart_chassis']")
            chassis.set("size", "0.067 0.014 0.028")
            chassis.set("rgba", spec.color)
            for i, x in enumerate((-.043, .043)):
                for j, y in enumerate((-.009, .009)):
                    wheel = cart.find(f"geom[@name='cart_wheel_{i}_{j}']")
                    wheel.set("pos", f"{x} {y} 0.018")
            ET.SubElement(cart, "geom", name="cart_load", type="box",
                          pos=f"0 0 {(spec.height + .074) / 2}",
                          size=f"0.032 0.013 {(spec.height - .074) / 2}", rgba=spec.color)
            for tag, (x, y, z) in spec.tags.items():
                ET.SubElement(cart, "geom", name=f"tag_mount_{tag}", type="box",
                              pos=f"{x} {y} {z - .002}", size=".028 .028 .001",
                              rgba=".27 .31 .34 1", contype="0", conaffinity="0", mass="0")
            for geom in cart.findall("geom"):
                geom.set("name", f"{spec.name}/{geom.get('name')}")
    with cart_tags(specs):
        return make_model(payload_x, payload_mass, extend_world=extend)


def traffic_plans(seed, index, scene, specs):
    rng = np.random.default_rng(np.random.SeedSequence([seed, index, 53]))
    side = float(rng.choice([-1, 1]))
    schedules = {}
    for i, spec in enumerate(specs):
        sign = side if i == 0 else -side
        x = sign * float(rng.uniform(.200, .215))
        center = sign * float(rng.uniform(.025, .042))
        lane = spec.lane_y + float(rng.uniform(-.002, .002))
        start = (x, lane, 0.)
        if scene in ("dropout", "blind"):
            bay = (sign * .092, -.303 + .002 * i, 0.)
            schedules[spec.name] = [Segment(0., 22., bay, bay, "clear_bay", 0.)]
            continue
        begin = (.10 + float(rng.uniform(0., .069)) + .14*i
                 if scene != "change" else .11 + 1.70*i + float(rng.uniform(0., .07)))
        parts = [Segment(0., begin, start, start, "initial_wait", 0.)]

        def append(target, kind, hold=0.):
            previous = parts[-1]
            distance = float(np.linalg.norm(np.subtract(target[:2], previous.end[:2])))
            seconds = max(hold, 1.875 * distance / SPEED_MAX, sqrt(5.774 * distance / ACCEL_MAX))
            parts.append(Segment(previous.start_s + previous.duration_s, seconds, previous.end, target,
                                 kind, SPEED_MAX if distance else 0.))

        if scene == "traffic":
            append((-x, lane, 0.), "cross")
            append((-x, BAY_Y, 0.), "to_bay")
        else:
            append((center, lane, 0.), "encroach")
            hold = (5.65 - .55*i) if scene == "park" else (4.85 - .35*i)
            append((center, lane, 0.), "dwell", hold)
            append((x, lane, 0.), "clear_lane")
            append((x, BAY_Y, 0.), "to_bay")
        schedules[spec.name] = parts
    return schedules


class TrafficDriver:
    def __init__(self, model, data, schedules):
        self.schedules = schedules
        self.mocap = {name: model.body(name).mocapid.item() for name in schedules}
        self.states = {}
        self.apply(data, -1.)

    def apply(self, data, elapsed):
        for name, phases in self.schedules.items():
            position, velocity, _ = cart_state(phases, elapsed)
            self.states[name] = position, velocity
            index = self.mocap[name]
            data.mocap_pos[index] = [*position[:2], 0.]


class TrafficCamera(TrayEstimator):
    def __init__(self, renderer, model, data, specs):
        super().__init__(renderer, model, data)
        self.specs = specs
        self.names = {spec.name for spec in specs}
        self.data = data
        original = vision.CAMERA
        try:
            self.alternates = {}
            for label, name in (("side", SIDE_CAMERA), ("oblique", OBLIQUE_CAMERA)):
                vision.CAMERA = name
                self.alternates[label] = (name, TrafficView(renderer, model, data, self.names))
        finally:
            vision.CAMERA = original
        self.cameras = {}

    def _fit(self, body, tag_ids, detections, time_s, level_z):
        return fit_source(super()._fit, self.names, body, tag_ids, detections, time_s, level_z)

    def estimate(self, rgb, time_s, tote_table_z=None):
        with cart_tags(self.specs):
            poses, tags = super().estimate(rgb, time_s, tote_table_z)
            interested = self.names | {"rack"}
            self.cameras = {name: "overhead" for name in poses if name in interested}
            missing = interested - poses.keys()
            for label, (camera, estimator) in self.alternates.items():
                if not missing:
                    break
                self.renderer.update_scene(self.data, camera=camera, scene_option=self.options)
                extra, _ = estimator.estimate(self.renderer.render(), time_s, tote_table_z)
                for name in missing & extra.keys():
                    poses[name] = extra[name]
                    self.cameras[name] = label
                missing -= extra.keys()
        return poses, tags


class TrafficView(TrayEstimator):
    def __init__(self, renderer, model, data, names):
        super().__init__(renderer, model, data)
        self.names = names

    def _fit(self, body, tag_ids, detections, time_s, level_z):
        return fit_source(super()._fit, self.names, body, tag_ids, detections, time_s, level_z)


def fit_source(fit, names, body, tag_ids, detections, time_s, level_z):
    if body not in names:
        return fit(body, tag_ids, detections, time_s, level_z)
    pose = fit(body, tag_ids, detections, time_s, 0.)
    if pose is None and len(tag_ids) > 1:
        alternatives = [fit(body, (tag,), detections, time_s, 0.) for tag in tag_ids]
        pose = min((item for item in alternatives if item is not None),
                   key=lambda item: item.reprojection_px, default=None)
    return pose
