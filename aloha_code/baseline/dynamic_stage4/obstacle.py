"""Contact-enabled cart and sampled configuration-space clearance queries."""

from contextlib import contextmanager
from dataclasses import dataclass
from math import sqrt
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import mujoco as mj

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dynamic_stage3"))
from cart_scene import ACCEL_MAX, SPEED_MAX, CartEstimator, Segment, add_cart, make_model, vision
from check_workspace import set_tote, yaw_matrix


LOAD_TOP = 0.136
CART_TAGS = {10: (-.052, 0, LOAD_TOP + .0012), 11: (.052, 0, LOAD_TOP + .0012),
             12: (0, -.084, LOAD_TOP + .0012), 13: (0, .084, LOAD_TOP + .0012)}
DISTANCE_LIMIT = .18
MIN_CLEARANCE = .012
LANE_X_MAX = .225
BAY_Y = -.207
SCENES = ("clear", "cross", "dropout", "park", "mixed", "blocked", "blind")
SIDE_CAMERA = "cart_side_cam"


@contextmanager
def obstacle_tags():
    previous = vision.TAG_LAYOUT["cart"]
    vision.TAG_LAYOUT["cart"] = CART_TAGS
    try:
        yield
    finally:
        vision.TAG_LAYOUT["cart"] = previous


class ObstacleEstimator(CartEstimator):
    """Use a calibrated second view when the overhead camera loses the cart."""

    def __init__(self, renderer, model, data):
        super().__init__(renderer, model, data)
        self.data = data
        original_camera = vision.CAMERA
        try:
            vision.CAMERA = SIDE_CAMERA
            self.side = CartEstimator(renderer, model, data)
        finally:
            vision.CAMERA = original_camera
        self.cart_camera = None
        self.rack_camera = None

    def estimate(self, rgb, time_s, tote_table_z=None):
        with obstacle_tags():
            poses, detections = super().estimate(rgb, time_s, tote_table_z)
            missing = {"cart", "rack"} - poses.keys()
            self.cart_camera = "overhead" if "cart" in poses else None
            self.rack_camera = "overhead" if "rack" in poses else None
            if missing:
                self.renderer.update_scene(self.data, camera=SIDE_CAMERA, scene_option=self.options)
                side_poses, _ = self.side.estimate(self.renderer.render(), time_s, tote_table_z)
                if "cart" in missing and "cart" in side_poses:
                    poses["cart"] = side_poses["cart"]
                    self.cart_camera = "side"
                if "rack" in missing and "rack" in side_poses:
                    poses["rack"] = side_poses["rack"]
                    self.rack_camera = "side"

        return poses, detections


def obstacle_model(payload_x, payload_mass):
    def extend(world):
        ET.SubElement(world, "camera", name=SIDE_CAMERA, pos="0.08 0.72 0.96",
                      xyaxes="-1 0 0 0 -0.82 0.57", fovy="46", mode="fixed")
        add_cart(world)
        body = world.find("body[@name='cart']")
        body.find("geom[@name='cart_chassis']").set("size", "0.075 0.021 0.028")
        for i, x in enumerate((-.052, .052)):
            for j, y in enumerate((-.015, .015)):
                body.find(f"geom[@name='cart_wheel_{i}_{j}']").set("pos", f"{x} {y} 0.018")
        ET.SubElement(body, "geom", name="cart_load", type="box",
                      pos=f"0 0 {(LOAD_TOP + .074) / 2}", size=f"0.038 0.020 {(LOAD_TOP - .074) / 2}",
                      rgba="0.94 0.54 0.16 1", friction="0.7 0.005 0.0001")
        ET.SubElement(body, "geom", name="cart_tag_rail", type="box", pos=f"0 0 {LOAD_TOP - .002}",
                      size="0.088 0.113 0.002", rgba="0.29 0.32 0.35 1",
                      contype="0", conaffinity="0", mass="0")
    with obstacle_tags():
        return make_model(payload_x, payload_mass, extend_world=extend)


def obstacle_plan(seed, index, scene):
    rng = np.random.default_rng(np.random.SeedSequence([seed, index, 34]))
    sign = float(rng.choice([-1, 1]))
    lane = float(rng.uniform(.007, .013))
    x = float(rng.uniform(.201, .219)) * sign
    stopped_x = float(rng.uniform(.057, .071)) * sign
    start = (x, lane, 0.)
    if scene in ("clear", "dropout", "blind"):
        parked = (0., -.310, 0.)
        return [Segment(0, 15, parked, parked, "outside_lane", 0.)]
    if scene == "blocked":
        stopped = (stopped_x, lane, 0.)
        return [Segment(0., 20., stopped, stopped, "blocked_for_trial", 0.)]
    plan = [Segment(0, float(rng.uniform(.05, .19)), start, start, "initial_wait", 0.)]

    def add(end, name, hold=0.):
        previous = plan[-1]
        distance = float(np.linalg.norm(np.subtract(end[:2], previous.end[:2])))
        duration = max(hold, 1.875 * distance / SPEED_MAX, sqrt(5.774 * distance / ACCEL_MAX))
        plan.append(Segment(previous.start_s + previous.duration_s, duration,
                            previous.end, end, name, SPEED_MAX if distance else 0.))

    if scene == "park":
        add((stopped_x, lane, 0.), "approach_then_park")
        add((stopped_x, lane, 0.), "lane_blocked", hold=6.1)
        add((x, lane, 0.), "back_out")
        add((x, BAY_Y, 0.), "park_in_side_bay")
    else:
        add((-x, lane, 0.), "cross_lane")
        add((-x, BAY_Y, 0.), "park_in_side_bay")
    return plan


@dataclass(frozen=True)
class Clearance:
    distance_m: float
    group: str
    reachable: bool = True


class SweepGeometry:
    """Use measured joint angles plus predicted dual-arm commands and object geometry."""

    def __init__(self, robot):
        self.robot = robot
        self.model = model = robot.model
        self.query = mj.MjData(model)
        self.cart = model.body("cart").id
        self.cart_mocap = model.body("cart").mocapid.item()
        self.tote = model.body("tote").id
        self.groups = {}
        for geom in range(model.ngeom):
            if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
                continue
            body = int(model.geom_bodyid[geom])
            name = model.body(body).name
            group = ("cart" if body == self.cart else "tote" if body == self.tote else
                     "left" if name.startswith("left/") else
                     "right" if name.startswith("right/") else "static")
            self.groups[geom] = group
        pairs = [(cart, geom) for cart, group in self.groups.items() if group == "cart"
                 for geom, other in self.groups.items() if other in ("tote", "left", "right")]
        self.cart_geoms, self.carried_geoms = np.asarray(pairs).T
        self.radii = model.geom_rbound[self.cart_geoms] + model.geom_rbound[self.carried_geoms]

    def distance(self, data):
        separation = data.geom_xpos[self.cart_geoms] - data.geom_xpos[self.carried_geoms]
        lower = np.linalg.norm(separation, axis=1) - self.radii
        distance, nearest = DISTANCE_LIMIT, "outside_query_range"
        for i in np.argsort(lower):
            if lower[i] >= distance:
                break
            cart, geom = int(self.cart_geoms[i]), int(self.carried_geoms[i])
            value = mj.mj_geomDistance(self.model, data, cart, geom, distance, None)
            if value < distance:
                distance, nearest = value, self.groups[geom]
        return Clearance(float(distance), nearest)

    def reset(self, rack_pose):
        robot, data = self.robot, self.query
        # Copy only encoder values. Cart and tote geometry are positioned explicitly.
        for arm in robot.arms:
            data.qpos[arm.qpos] = robot.data.qpos[arm.qpos]
            data.qpos[arm.fingers] = robot.data.qpos[arm.fingers]
        rack = self.model.body("rack").mocapid.item()
        data.mocap_pos[rack] = rack_pose.center
        half = rack_pose.yaw / 2
        data.mocap_quat[rack] = [np.cos(half), 0, 0, np.sin(half)]

    def sample(self, center, yaw, cart_xy, cart_yaw, *, solve, static_check=False,
               tote_offset=None, tote_yaw_offset=0., x_samples=None):
        robot, model, data = self.robot, self.model, self.query
        half = cart_yaw / 2
        data.mocap_pos[self.cart_mocap] = [*cart_xy, 0.]
        data.mocap_quat[self.cart_mocap] = [np.cos(half), 0., 0., np.sin(half)]
        set_tote(model, data, center if tote_offset is None else center + tote_offset,
                 yaw + tote_yaw_offset)
        if solve:
            command_yaw = yaw + robot.yaw_correction
            rotation = yaw_matrix(command_yaw)
            command = center + yaw_matrix(yaw) @ [*robot.slip_correction, 0.]
            for offset, arm in zip(robot.offsets, robot.arms, strict=True):
                position, angle = arm.solve(model, data, command + rotation @ offset,
                                            command_yaw, 0, arm.sign)
                if position > .002 or angle > np.deg2rad(2):
                    return Clearance(0., "ik_limit", False)
        if static_check:
            mj.mj_fwdPosition(model, data)
            for contact in data.contact:
                if contact.dist > -.0005 or min(contact.geom) < 0:
                    continue
                groups = {self.groups.get(int(geom)) for geom in contact.geom}
                if groups in ({"static", "tote"}, {"static", "left"},
                              {"static", "right"}, {"left", "right"}):
                    return Clearance(0., "fixture_or_arm_contact", False)
        else:
            mj.mj_kinematics(model, data)
        nearest = self.distance(data)
        if x_samples is not None:
            for x in x_samples:
                data.mocap_pos[self.cart_mocap, 0] = x
                mj.mj_kinematics(model, data)
                sample = self.distance(data)
                nearest = min(nearest, sample, key=lambda item: item.distance_m)
        return nearest
