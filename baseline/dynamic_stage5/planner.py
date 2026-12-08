"""Receding-horizon transport with ranked feasible routes and a measured stop guard."""

from dataclasses import dataclass, replace

import numpy as np

from traffic_scene import CartSpec
from traffic_geometry import Conflict, HORIZONS, LIFT_HORIZONS, TrafficGeometry
from cart_track import CartTracker, MAX_PREDICTION_AGE_S
from controller import MAX_HOLD_S, RESUME_FRAMES, Route
from tray_control import MovingTrayController
from demo import COMMAND_INTERVAL, DemoStop, angle_difference
from control import tilt_deg


ROUTE_HEIGHTS = (.055, .075, .095)
SIDE_LANES = (-.125, .125)
PLAN_SAMPLE_S = .125
MIN_PLAN_MARGIN_M = .006
PLAN_RETRY_S = .33
CLEARANCE_WEIGHT_S = .65
HYSTERESIS_S = .12


@dataclass(frozen=True)
class MotionState:
    nominal: np.ndarray
    tote_offset: np.ndarray
    tote_yaw_offset: float


def routes_between(start, goal):
    direct = Route.build("direct", [start, goal], direct=True)
    routes = [direct]
    if goal[1] - start[1] < .075:
        return routes
    # The goal remains the same even after interrupting an elevated route.
    for rise in ROUTE_HEIGHTS:
        z = goal[2] + rise
        if z < start[2] - .006:
            continue
        above_start = np.array([*start[:2], z])
        above_goal = np.array([*goal[:2], z])
        points = [start, above_goal, goal] if abs(start[2] - z) < .006 else [start, above_start, above_goal, goal]
        routes.append(Route.build(f"raise_{round(1000 * rise)}mm", points))
    for x in SIDE_LANES:
        routes.append(Route.build(f"side_{1000*x:+.0f}mm", [
            start, np.array([x, start[1], start[2]]), np.array([x, goal[1], goal[2]]), goal,
        ]))
    return routes


class TrafficController(MovingTrayController):
    def __init__(self, robot, estimator, evidence, setup, pulse, *, mode, specs: tuple[CartSpec, ...], masked):
        super().__init__(robot, estimator, evidence, setup, pulse, adaptive=True)
        self.strategy = mode
        self.names = tuple(spec.name for spec in specs)
        self.masks = masked
        self.trackers = {name: CartTracker() for name in self.names}
        self.tracks = {}
        self.last_traffic_frame = None
        self.geometry = TrafficGeometry(robot, specs)
        self.decisions = []
        self.guards = []
        self.route_name = "direct"
        self.obstacle_state = "outside_carry"

    def observe(self, state="track", blocked=False):
        try:
            super().observe(state, blocked)
        finally:
            self.update_traffic()

    def update_traffic(self):
        measurement, rgb = self.evidence.current_frame
        if measurement is None or measurement[0] == self.last_traffic_frame:
            return
        timestamp, poses = measurement
        self.last_traffic_frame = timestamp
        row = self.evidence.rows[-1]
        for name, tracker in self.trackers.items():
            masked = self.masks(name)
            pose = None if masked else poses.get(name)
            track = replace(tracker.update(timestamp, pose), object_id=name)
            self.tracks[name] = track
            xy, v = track.position_m, track.velocity_m_s
            source = self.estimator.cameras.get(name) if pose is not None else None
            for field, value in (
                ("status", track.status), ("masked", masked), ("camera", source),
                ("tags", "" if pose is None else " ".join(map(str, pose.tag_ids))),
                ("seen_s", track.observation_time_s), ("estimate_x_m", None if xy is None else float(xy[0])),
                ("estimate_y_m", None if xy is None else float(xy[1])),
                ("estimate_vx_m_s", None if v is None else float(v[0])),
                ("estimate_vy_m_s", None if v is None else float(v[1])),
            ):
                row[f"{name}_{field}"] = value
        row.update(route=self.route_name, obstacle_state=self.obstacle_state)
        if self.phase == "Carry above rack":
            self.evidence.snapshot(f"{self.route_name}_{self.obstacle_state}", rgb, timestamp)
            ref = self.robot.reference_center
            if ref is not None and self.route_name.startswith("raise") and -.045 < ref[1] < .045:
                self.evidence.snapshot(f"{self.route_name}_over_traffic", rgb, timestamp)
        elif self.phase == "Verify stable seat":
            self.evidence.snapshot("verify_stable_seat", rgb, timestamp)

    def unavailable(self):
        for name in self.names:
            track = self.tracks.get(name)
            if (track is None or track.position_m is None
                    or self.time - track.observation_time_s > MAX_PREDICTION_AGE_S + 1e-9):
                return name
        return None

    def measured_all(self):
        return len(self.tracks) == len(self.names) and all(t.status == "measured" for t in self.tracks.values())

    def motion_state(self, yaw):
        ref = self.robot.reference_center
        pose = self.fresh()
        offset = np.zeros(3) if pose is None else np.clip(pose.center - ref, -.022, .022)
        angle = 0. if pose is None else float(np.clip(angle_difference(pose.yaw, yaw), -.14, .14))
        return MotionState(ref.copy(), offset, angle)

    def check(self, route, progress, yaw, *, holding=False):
        unknown = self.unavailable()
        if unknown is not None:
            return Conflict(None, unknown, "observation_unavailable", 0.)
        state = self.motion_state(yaw)
        self.geometry.reset(self.command_rack)
        preview = route.point(progress + LIFT_HORIZONS[-1]) - state.nominal
        lifting = preview[2] > .002 and np.linalg.norm(preview[:2]) < .003
        horizons = LIFT_HORIZONS if lifting and not holding else HORIZONS
        risk, _ = self.geometry.query_route(
            route, progress, yaw, self.tracks, now=self.time, horizons=horizons,
            nominal=state.nominal, offset=state.tote_offset, yaw_offset=state.tote_yaw_offset,
            holding=holding,
        )
        return risk

    def emerging_conflict(self, route, progress, yaw):
        if self.unavailable() or not self.measured_all():
            return False
        if not any(np.linalg.norm(track.velocity_m_s) > .035 for track in self.tracks.values()):
            return False
        state = self.motion_state(yaw)
        self.geometry.reset(self.command_rack)
        risk, _ = self.geometry.query_route(
            route, progress, yaw, self.tracks, now=self.time, horizons=(.23, .40, .57, .72),
            nominal=state.nominal, offset=state.tote_offset, yaw_offset=state.tote_yaw_offset,
            robust=False,
        )
        return risk.margin < .009

    def choose(self, route, progress, goal, yaw, reason):
        if not self.measured_all() or self.unavailable():
            return route, progress
        state = self.motion_state(yaw)
        by_name = {candidate.name: (candidate, 0.) for candidate in routes_between(state.nominal, goal)}
        by_name[route.name] = (route, progress)
        scores, valid = [], []
        for name, (candidate, elapsed) in by_name.items():
            remaining = max(0., candidate.duration - elapsed)
            horizons = np.linspace(0., remaining, max(2, int(np.ceil(remaining / PLAN_SAMPLE_S)) + 1))
            self.geometry.reset(self.command_rack)
            risk, margins = self.geometry.query_route(
                candidate, elapsed, yaw, self.tracks, now=self.time, horizons=horizons,
                nominal=state.nominal, offset=state.tote_offset, yaw_offset=state.tote_yaw_offset,
                static_check=True, robust=False,
            )
            feasible = risk.margin >= MIN_PLAN_MARGIN_M
            cost = None
            if feasible:
                soft_clearance = np.maximum(0., .040 - np.asarray(margins)) / .040
                cost = remaining + CLEARANCE_WEIGHT_S * float(np.mean(soft_clearance))
                if candidate is not route:
                    cost += HYSTERESIS_S
                valid.append((cost, name, candidate, elapsed))
            scores.append({"time_s": round(self.time, 6), "reason": reason, "current": route.name,
                           "candidate": name, "feasible": feasible, "remaining_s": remaining,
                           "min_margin_mm": 1000 * risk.margin, "near_obstacle": risk.obstacle,
                           "near_group": risk.group, "cost_s": cost, "selected": False})
        if valid:
            _, name, selected, elapsed = min(valid, key=lambda item: (item[0], item[1]))
            for row in scores:
                row["selected"] = row["candidate"] == name
            if selected is not route:
                self.mark("traffic_route_switch", previous=route.name, route=name, reason=reason,
                          chosen_cost_s=next(row["cost_s"] for row in scores if row["selected"]))
        else:
            selected, elapsed = route, progress
        self.decisions.extend(scores)
        return selected, elapsed

    def update_carry_route(self, route, progress):
        return route

    def carry(self, start, goal, yaw):
        self.phase = "Carry above rack"
        self.obstacle_state = "advance"
        start = np.asarray(start)
        goal = np.asarray(goal)
        route = routes_between(start, goal)[0]
        if self.strategy == "fixed":
            rise = np.array([0., 0., .060])
            apex = max(start[2], goal[2] + rise[2])
            route = Route.build("fixed_raise_60mm", [start, np.array([*start[:2], apex]), goal + rise, goal])
        self.route_name = route.name
        started = next_command = self.time
        progress, clear_frames = 0., 0
        checked = hold_since = hold_target = arrival_since = None
        planned = False
        next_plan = self.time
        try:
            while self.time - started < 18.:
                self.observe(self.obstacle_state)
                wrists, pose = self.robot.wrists(), self.fresh()
                self.feedback.step(self.time, self.dt, pose, wrists)
                self.robot.grip = self.feedback.grip
                if self.feedback.state == "abort":
                    raise DemoStop("bilateral grasp could not be recovered")
                timestamp = self.last_traffic_frame
                if timestamp != checked:
                    checked = timestamp
                    if self.strategy == "adaptive" and not planned and self.measured_all():
                        route, progress = self.choose(route, progress, goal, yaw, "initial")
                        self.route_name = route.name
                        planned = True
                        next_plan = self.time + PLAN_RETRY_S
                    if self.strategy == "adaptive" and hold_since is None and self.time >= next_plan:
                        next_plan = self.time + .16
                        if self.emerging_conflict(route, progress, yaw):
                            route, progress = self.choose(route, progress, goal, yaw, "emerging_conflict")
                            self.route_name = route.name
                            next_plan = self.time + PLAN_RETRY_S
                    proposed_route = self.update_carry_route(route, progress)
                    conflict = self.check(proposed_route, progress, yaw)
                    if conflict.margin is not None and conflict.margin >= 0.:
                        route = proposed_route
                    elif proposed_route is not route:
                        conflict = self.check(route, progress, yaw)
                    blocked = conflict.margin is None or conflict.margin < 0.
                    if blocked and hold_since is None:
                        hold_since, hold_target = self.time, self.robot.target.copy()
                        self.obstacle_state = "traffic_hold"
                        self.mark("traffic_hold_begin", obstacle=conflict.obstacle, group=conflict.group,
                                  route=route.name, horizon_s=conflict.horizon)
                    if hold_since is not None:
                        if not np.array_equal(self.robot.target, hold_target):
                            raise RuntimeError("traffic hold changed the joint target")
                        if (blocked and conflict.margin is not None and self.strategy == "adaptive"
                                and self.time >= next_plan and self.time - hold_since >= .13 and self.measured_all()):
                            next_plan = self.time + PLAN_RETRY_S
                            old_route = route
                            route, progress = self.choose(route, progress, goal, yaw, "conflict")
                            if route is not old_route:
                                self.route_name = route.name
                                conflict = self.check(route, progress, yaw)
                                blocked = conflict.margin is None or conflict.margin < 0.
                        clear_frames = clear_frames + 1 if not blocked and self.measured_all() else 0
                        if clear_frames >= RESUME_FRAMES:
                            self.mark("traffic_hold_end", seconds=self.time - hold_since, route=route.name)
                            hold_since, clear_frames = None, 0
                            self.obstacle_state = "advance"
                    self.guards.append({
                        "time_s": round(self.time, 6), "route": route.name, "path_s": progress,
                        "goal_x_m": float(route.points[-1][0]),
                        "state": self.obstacle_state, "obstacle": conflict.obstacle, "group": conflict.group,
                        "future_s": conflict.horizon,
                        "margin_mm": None if conflict.margin is None else 1000 * conflict.margin,
                    })
                if hold_since is not None and self.time - hold_since >= MAX_HOLD_S:
                    self.mark("traffic_hold_timeout", seconds=self.time - hold_since)
                    raise DemoStop("no confirmed clear route before the traffic hold timeout")
                moving = hold_since is None and self.feedback.state != "recover"
                if self.time >= next_command - 1e-10:
                    if moving:
                        self.apply_shared_trim()
                        self.robot.solve(route.point(progress), yaw)
                    next_command += COMMAND_INTERVAL
                self.sample_step(self.obstacle_state, wrists, progress)
                endpoint = route.points[-1]
                arrived = (moving and progress >= route.duration and pose is not None and all(wrists.pinching)
                           and np.linalg.norm(pose.center[:2] - endpoint[:2]) <= .018
                           and abs(pose.center[2] - endpoint[2]) <= .023 and tilt_deg(pose) <= 4.0)
                arrival_since = (self.time if arrival_since is None else arrival_since) if arrived else None
                if arrival_since is not None and self.time - arrival_since >= .14:
                    self.mark("traffic_route_finished", route=route.name)
                    return
                self.robot.step()
                if moving:
                    progress += self.dt
            raise DemoStop("traffic carry exceeded the execution budget")
        finally:
            if hold_since is not None:
                self.mark("traffic_hold_interrupted", seconds=self.time - hold_since)
            self.obstacle_state = "outside_carry"
