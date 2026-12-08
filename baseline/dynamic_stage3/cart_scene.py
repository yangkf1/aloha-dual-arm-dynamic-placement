"""Seeded bounded motion of the independently driven cart."""

from dataclasses import dataclass
from math import ceil, sqrt
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dynamic_stage2"))
from tray_control import TrayEstimator
from tray_scene import make_model
import vision


CART_TAGS = {10: (-0.048, 0.0, 0.0765), 11: (0.048, 0.0, 0.0765)}
CART_BODY_Z = 0.0
CART_HALF_LENGTH_M = 0.090
CART_HALF_WIDTH_M = 0.048
CART_HALF_HEIGHT_M = 0.038
POSITION_BOX = np.array([[-0.245, 0.245], [-0.302, -0.275]])
SPEED_MAX = 0.29
ACCEL_MAX = 0.88
YAW_SPEED_MAX = 1.7
YAW_ACCEL_MAX = 5.0
FAMILIES = ("cross", "reverse", "waypoints")
vision.TAG_LAYOUT["cart"] = CART_TAGS


def add_cart(world):
    cart = ET.SubElement(world, "body", name="cart", mocap="true", pos="0 -0.19 0")
    ET.SubElement(cart, "geom", name="cart_chassis", type="box",
                  size=f"{CART_HALF_LENGTH_M} 0.042 0.028", pos="0 0 0.048",
                  rgba="0.88 0.35 0.14 1", friction="0.85 0.005 0.0001")
    for i, x in enumerate((-0.060, 0.060)):
        for j, y in enumerate((-0.042, 0.042)):
            ET.SubElement(cart, "geom", name=f"cart_wheel_{i}_{j}", type="cylinder",
                          pos=f"{x} {y} 0.018", size="0.018 0.006",
                          quat="0.707106781 0.707106781 0 0", rgba="0.12 0.14 0.18 1")


def cart_model(payload_x, payload_mass):
    return make_model(payload_x, payload_mass, extend_world=add_cart)


@dataclass(frozen=True)
class Segment:
    start_s: float
    duration_s: float
    start: tuple[float, float, float]
    end: tuple[float, float, float]
    kind: str
    axis_speed_limit_m_s: float


def plan_cart(seed, index, family):
    rng = np.random.default_rng(np.random.SeedSequence([seed, index, 23]))
    side = rng.choice([-1, 1]).item()
    a, b = side * rng.uniform(0.189, 0.221), -side * rng.uniform(0.189, 0.221)
    y_low, y_high = POSITION_BOX[1]
    if family == "cross":
        ys = rng.uniform(y_low, y_high, size=3)
        points = [(a, ys[0]), (b, ys[1]), (-b * 0.73, ys[2])]
    elif family == "reverse":
        y = rng.uniform(y_low + .005, y_high - .005)
        points = [(a, y), (b * 0.64, y), (a * 0.86, y), (b, y + rng.uniform(-0.005, 0.005))]
    elif family == "waypoints":
        points = [(a, rng.uniform(y_low, y_high))]
        for _ in range(3):
            margin = np.array([.022, .002])
            candidates = rng.uniform(POSITION_BOX[:, 0] + margin, POSITION_BOX[:, 1] - margin, size=(10, 2))
            # Keep the route meaningful, even when two randomly sampled points are close.
            endpoint = next((point for point in candidates if np.linalg.norm(point - points[-1]) > 0.13),
                            candidates[np.argmax(np.linalg.norm(candidates - points[-1], axis=1))])
            points.append(tuple(endpoint))
    elif family == "lane":
        points = [(a, -0.222), (b, -0.222), (a * 0.88, -0.222)]
    else:
        raise ValueError(f"Unknown cart route: {family}")

    current = np.array([*points[0], rng.uniform(-0.16, 0.16)])
    timestamp, segments = 0.0, []

    def append(end, seconds, kind, cap):
        nonlocal current, timestamp
        duration = ceil(seconds * 1000) / 1000
        segments.append(Segment(timestamp, duration, tuple(map(float, current)),
                                tuple(map(float, end)), kind, float(cap)))
        timestamp += duration
        current = end

    append(current, rng.uniform(0.18, 0.30), "pause", 0)
    for point in points[1:]:
        target = np.array([*point, rng.uniform(-0.16, 0.16) if family != "lane" else 0.0])
        distance = np.linalg.norm(target[:2] - current[:2])
        yaw_delta = abs(target[2] - current[2])
        cap = rng.uniform(0.15, SPEED_MAX)
        duration = max(1.875 * distance / cap, sqrt(5.774 * distance / ACCEL_MAX),
                       1.875 * yaw_delta / YAW_SPEED_MAX, sqrt(5.774 * yaw_delta / YAW_ACCEL_MAX))
        append(target, duration, "travel", cap)
        append(current, rng.uniform(0.16, 0.48), "pause", 0)
    return segments


def cart_state(plan, elapsed):
    if elapsed < 0:
        return np.asarray(plan[0].start), np.zeros(3), np.zeros(3)
    final = plan[-1]
    if elapsed >= final.start_s + final.duration_s:
        return np.asarray(final.end), np.zeros(3), np.zeros(3)
    segment = next(part for part in plan if elapsed < part.start_s + part.duration_s)
    u = (elapsed - segment.start_s) / segment.duration_s
    start = np.asarray(segment.start)
    delta = np.asarray(segment.end) - start
    blend = u**3 * (10 - 15*u + 6*u*u)
    rate = 30*u*u*(1 - u)**2 / segment.duration_s
    acceleration = 60*u*(1 - u)*(1 - 2*u) / segment.duration_s**2
    return start + delta*blend, delta*rate, delta*acceleration


class CartDriver:
    def __init__(self, model, data, plan):
        self.index = model.body("cart").mocapid.item()
        self.plan = plan
        self.pose = self.velocity = self.acceleration = None
        self.apply(data, 0)

    def apply(self, data, elapsed):
        self.pose, self.velocity, self.acceleration = cart_state(self.plan, elapsed)
        half = self.pose[2] / 2
        data.mocap_pos[self.index] = [*self.pose[:2], CART_BODY_Z]
        data.mocap_quat[self.index] = [np.cos(half), 0, 0, np.sin(half)]


class CartEstimator(TrayEstimator):
    def _fit(self, body, tag_ids, detections, time_s, level_z):
        height = CART_BODY_Z if body == "cart" else level_z
        pose = super()._fit(body, tag_ids, detections, time_s, height)
        if body != "cart" or pose is not None or len(tag_ids) < 2:
            return pose
        fit = super()._fit
        candidates = [fit(body, (tag,), detections, time_s, height) for tag in tag_ids]
        return min((item for item in candidates if item is not None),
                   key=lambda item: item.reprojection_px, default=None)
