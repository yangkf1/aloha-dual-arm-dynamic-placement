"""Evaluate both arms and their payload against all observed obstacles."""

from dataclasses import dataclass
from math import ceil

import mujoco as mj
import numpy as np

from traffic_scene import ACCEL_MAX, LANE_X_MAX
from obstacle import DISTANCE_LIMIT, SweepGeometry, set_tote, yaw_matrix


MIN_CLEARANCE = .018
HORIZONS = (0., .08, .16, .25, .34)
LIFT_HORIZONS = (0., .07, .14, .21)
SAMPLE_STEP_M = .016
LOOKAHEAD_LIMIT_S = .85


@dataclass(frozen=True)
class Conflict:
    margin: float | None
    obstacle: str
    group: str
    horizon: float


class TrafficGeometry(SweepGeometry):
    def __init__(self, robot, specs):
        super().__init__(robot)
        model = self.model
        names = tuple(spec.name for spec in specs)
        self.lanes = {spec.name: spec.lane_y for spec in specs}
        body_ids = {model.body(name).id: name for name in names}
        self.mocap_ids = {name: model.body(name).mocapid.item() for name in names}
        self.obstacles = {name: [] for name in names}
        for g, group in self.groups.items():
            body = int(model.geom_bodyid[g])
            if body in body_ids:
                name = body_ids[body]
                self.groups[g] = name
                self.obstacles[name].append(g)
        occupied = [g for g, group in self.groups.items() if group in ("tote", "left", "right")]
        self.pairs = {}
        for name, obstacle in self.obstacles.items():
            first = np.repeat(obstacle, len(occupied))
            second = np.tile(occupied, len(obstacle))
            self.pairs[name] = first, second, model.geom_rbound[first] + model.geom_rbound[second]

    def nearest(self, data, name):
        obstacles, robot, radii = self.pairs[name]
        bounds = np.linalg.norm(data.geom_xpos[obstacles] - data.geom_xpos[robot], axis=1) - radii
        distance, part = DISTANCE_LIMIT, "outside_query_range"
        for i in np.argsort(bounds):
            if bounds[i] >= distance:
                break
            first, second = int(obstacles[i]), int(robot[i])
            result = mj.mj_geomDistance(self.model, data, first, second, distance, None)
            if result < distance:
                distance, part = result, self.groups[second]
        return float(distance), part

    def configure(self, center, yaw, offset, yaw_offset, *, solve, static_check):
        robot, data, model = self.robot, self.query, self.model
        set_tote(model, data, center + offset, yaw + yaw_offset)
        if solve:
            command = center + yaw_matrix(yaw) @ [*robot.slip_correction, 0.]
            command_yaw = yaw + robot.yaw_correction
            rotation = yaw_matrix(command_yaw)
            for handle, arm in zip(robot.offsets, robot.arms, strict=True):
                residual, angle = arm.solve(model, data, command + rotation @ handle,
                                            command_yaw, 0., arm.sign)
                if residual > .002 or angle > np.deg2rad(2):
                    return "ik_limit"
        if static_check:
            mj.mj_fwdPosition(model, data)
            invalid = ({"static", "tote"}, {"static", "left"}, {"static", "right"}, {"left", "right"})
            for contact in data.contact:
                if contact.dist < -.0005 and min(contact.geom) >= 0:
                    groups = {self.groups.get(int(g)) for g in contact.geom}
                    if groups in invalid:
                        return "fixture_or_arm_contact"

    def check_obstacles(self, tracks, now, horizon, *, robust):
        worst = Conflict(DISTANCE_LIMIT, "", "", horizon)
        for name, cart in tracks.items():
            prediction_time = min(LOOKAHEAD_LIMIT_S, max(0., now - cart.time_s + horizon))
            age = now - cart.observation_time_s
            future = cart.position_m + prediction_time * cart.velocity_m_s
            # A measured side turn is approximately along y. During lane motion,
            # test the x-reachable interval instead of inflating all directions.
            departing = (abs(cart.position_m[0]) > .175
                         and (cart.position_m[1] < self.lanes[name] - .025 or abs(cart.velocity_m_s[1]) > .025))
            acceleration = .5 * ACCEL_MAX * (horizon + age)**2 if robust else 0.
            uncertainty_x = min(acceleration, .007) if departing else acceleration
            limits = np.clip(future[0] + np.array([-uncertainty_x, uncertainty_x]),
                             -LANE_X_MAX, LANE_X_MAX)
            width = float(limits[1] - limits[0])
            steps = max(1, ceil(width / SAMPLE_STEP_M))
            xs = np.linspace(*limits, steps + 1) if width > .001 else (float(limits.mean()),)
            margin = MIN_CLEARANCE + 2 * cart.position_sigma_m + .015 * prediction_time + .5 * width / steps
            if departing and abs(cart.velocity_m_s[1]) > .025:
                margin += min(acceleration, .021)
            half = cart.yaw_rad / 2
            index = self.mocap_ids[name]
            self.query.mocap_quat[index] = [np.cos(half), 0., 0., np.sin(half)]
            for x in xs:
                self.query.mocap_pos[index] = [x, future[1], 0.]
                mj.mj_kinematics(self.model, self.query)
                distance, group = self.nearest(self.query, name)
                if distance - margin < worst.margin:
                    worst = Conflict(distance - margin, name, group, horizon)
        return worst

    def query_route(self, route, active, yaw, tracks, *, now, horizons, nominal, offset, yaw_offset,
                    holding=False, static_check=False, robust=True):
        worst = Conflict(DISTANCE_LIMIT, "", "", 0.)
        margins = []
        for t in horizons:
            center = nominal if holding or (robust and t == 0.) else route.point(active + t)
            issue = self.configure(center, yaw, offset, yaw_offset, solve=not robust or t > 0.,
                                   static_check=static_check)
            if issue is not None:
                return Conflict(-1., "", issue, float(t)), margins
            result = self.check_obstacles(tracks, now, float(t), robust=robust)
            margins.append(result.margin)
            if result.margin < worst.margin:
                worst = result
            if worst.margin < 0. and not robust:
                break
        return worst, margins
