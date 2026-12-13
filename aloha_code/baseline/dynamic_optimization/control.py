"""Feedback-confirmed motion and traffic planning for a movable receiver."""

from dataclasses import replace
import mujoco as mj
import numpy as np

from planner import (
    CLEARANCE_WEIGHT_S, HYSTERESIS_S, MIN_PLAN_MARGIN_M, TrafficController, routes_between,
)
from controller import Route
from demo import COMMAND_INTERVAL, DemoStop, angle_difference, smooth
from control import BOTTOM_CLEARANCE_M, GUIDE_TOP_M, yaw_matrix
from traffic_geometry import Conflict, TrafficGeometry
from tray_control import HIGH_PHASES, TrayUpdate


class FixtureAwareGeometry(TrafficGeometry):
    def __init__(self, robot, specs, docked_cart):
        super().__init__(robot, specs)
        self.docked_cart = docked_cart

    def check_obstacles(self, tracks, now, horizon, *, robust):
        # The parked cart is mechanically restrained in this test fixture. Its pose
        # must still be freshly measured and the inherited visual uncertainty is retained.
        stationary = {self.docked_cart: replace(tracks[self.docked_cart], velocity_m_s=np.zeros(2))}
        moving = {name: track for name, track in tracks.items() if name != self.docked_cart}
        dynamic_risk = super().check_obstacles(moving, now, horizon, robust=robust)
        fixed_risk = super().check_obstacles(stationary, now, horizon, robust=False)
        return min(dynamic_risk, fixed_risk, key=lambda risk: risk.margin)


class CombinedController(TrafficController):
    def __init__(self, *args, follow_tray=True, carry_height_limit=None, docked_cart=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.adaptive_target = follow_tray
        self.carry_height_limit = carry_height_limit
        self.endpoint_data = mj.MjData(self.robot.model)
        self.motion_goal = None
        self.motion_start = None
        self.pending_rack_update = False
        if docked_cart is not None:
            self.geometry = FixtureAwareGeometry(self.robot, kwargs["specs"], docked_cart)

    def observe(self, state="track", blocked=False):
        previous_frame = self.last_traffic_frame
        adaptive = self.adaptive_target
        use_carry_threshold = adaptive and self.command_rack is not None and self.phase in HIGH_PHASES
        try:
            if use_carry_threshold:
                self.adaptive_target = False
            super().observe(state, blocked)
            if use_carry_threshold and self.last_traffic_frame != previous_frame:
                self.check_tray_during_carry()
        except TrayUpdate as exc:
            self.pending_rack_update = True
            raise exc
        finally:
            self.adaptive_target = adaptive
            if self.last_traffic_frame != previous_frame:
                row = self.evidence.rows[-1]
                row["rack_update_pending"] = self.pending_rack_update
                if self.command_rack is not None:
                    row["approved_rack_x_m"] = self.command_rack.center[0]

    def check_tray_during_carry(self):
        pose = self.latest.get("rack")
        if pose is None or self.time - pose.time_s > .20:
            raise TrayUpdate("tray observation expired")
        if pose.time_s == self.last_compared_frame:
            return
        self.last_compared_frame = pose.time_s
        shift = np.linalg.norm(pose.center[:2] - self.command_rack.center[:2])
        rotation = abs(np.rad2deg(angle_difference(pose.yaw, self.command_rack.yaw)))
        # A single tag at grazing incidence can shift the estimate by about a centimeter.
        # High transport can tolerate a wider gate. Lowering keeps the tighter parent gate.
        self.misses = self.misses + 1 if shift >= .015 or rotation >= 3.2 else 0
        if self.misses >= 2:
            self.mark("tray_change_detected", shift_mm=1000 * shift, yaw_change_deg=rotation,
                      latest_frame_s=pose.time_s)
            raise TrayUpdate("tray moved away from the planned target")

    def freeze_and_update(self, cause):
        super().freeze_and_update(cause)
        self.pending_rack_update = False

    def endpoint_errors(self):
        return [float(np.linalg.norm(self.robot.data.site_xpos[arm.site] - target))
                for arm, target in zip(self.robot.arms, self.motion_goal, strict=True)]

    def move(self, name, duration, update=None, guard=None, timeout=0.0):
        guarded = {
            "Move to pregrasp", "Descend outside box", "Align to visual handles", "Lift", "Withdraw",
            "Lower inside guides", "Lift back to guide entrance", "Lift to clear moving tray",
        }
        if name not in guarded:
            return super().move(name, duration, update, guard, timeout)

        self.phase = name
        start = next_command = self.time
        self.motion_start = self.robot.reference_center
        self.motion_goal = None
        since = None
        try:
            while self.time - start < duration + max(timeout, 1.4 if name == "Move to pregrasp" else .75):
                self.observe()
                if self.time >= next_command - 1e-10:
                    progress = float(smooth((self.time - start) / duration))
                    self.set_endpoint(update)
                    update(progress)
                    next_command += COMMAND_INTERVAL
                errors = self.endpoint_errors()
                if name == "Lower inside guides":
                    # Support can arrest descent before the compliant command reaches its endpoint.
                    ready = guard()
                elif name in ("Lift", "Lift back to guide entrance", "Lift to clear moving tray"):
                    pose = self.fresh()
                    wrists = self.robot.wrists()
                    lifted = (name != "Lift" or self.motion_start is None
                              or (pose is not None and pose.center[2] - self.motion_start[2] >= .075))
                    ready = (max(errors) <= .007 and lifted and pose is not None and all(wrists.pinching)
                             and self.lowest_bottom(pose) >= GUIDE_TOP_M + BOTTOM_CLEARANCE_M)
                elif name == "Withdraw":
                    ready = max(errors) <= .005 and not any(self.robot.wrists().touches)
                else:
                    ready = max(errors) <= .005 and (guard is None or guard())
                since = (self.time if since is None else since) if ready else None
                if since is not None and self.time - since >= .04:
                    self.mark("motion_feedback_confirmed", motion=name, elapsed_s=self.time - start,
                              left_error_mm=1000 * errors[0], right_error_mm=1000 * errors[1])
                    return True
                self.robot.step()
            self.mark("motion_feedback_timeout", motion=name, elapsed_s=self.time - start,
                      left_error_mm=1000 * errors[0], right_error_mm=1000 * errors[1])
            if guard is not None:
                return False
            raise DemoStop(f"{name} did not reach its feedback target")
        finally:
            self.motion_goal = None
            self.motion_start = None

    def set_endpoint(self, update):
        # Evaluate the endpoint against the same frame without issuing it to the actuators.
        robot = self.robot
        saved = (robot.target.copy(), robot.ik.qpos.copy(), robot.reference_center, robot.reference_yaw,
                 robot.slip_correction.copy(), robot.yaw_correction, self.dock_target, self.dock_yaw_command)
        try:
            update(1.)
            self.endpoint_data.qpos[:] = robot.data.qpos
            for arm in robot.arms:
                self.endpoint_data.qpos[arm.qpos] = robot.target[arm.actuators]
            mj.mj_kinematics(robot.model, self.endpoint_data)
            self.motion_goal = [self.endpoint_data.site_xpos[arm.site].copy() for arm in robot.arms]
        finally:
            (target, ik, robot.reference_center, robot.reference_yaw, slip, robot.yaw_correction,
             self.dock_target, self.dock_yaw_command) = saved
            robot.target[:] = target
            robot.ik.qpos[:] = ik
            robot.slip_correction[:] = slip

    def approach_tray(self, high, initial_yaw):
        center, yaw = high, initial_yaw
        while True:
            goal = self.active_dock_goal()
            target = np.array([*goal[:2], high[2]])
            try:
                if np.linalg.norm(center[:2] - target[:2]) > .005:
                    self.mark("guarded_tray_reposition", shift_mm=1000 * np.linalg.norm(center[:2] - target[:2]))
                    self.carry(center, target, yaw)
                    self.verify_carry(target)
                self.orient(target, yaw)
                self.dock_target = target + yaw_matrix(self.rack_yaw) @ [*self.robot.slip_correction, 0.]
                self.dock_yaw_command = self.rack_yaw + self.robot.yaw_correction
                return target, self.recenter(target)
            except TrayUpdate as changed:
                self.freeze_and_update(changed)
                center = self.robot.reference_center.copy()
                yaw = self.require().yaw

    def carry_to_current_target(self, lifted, yaw):
        start = lifted
        transit_x = self.active_dock_goal()[0]
        while True:
            goal = self.active_dock_goal()
            # Pass the cart lanes in the central part of the dual-arm workspace.
            # Reposition laterally once clear of the lanes, at the height used for docking.
            high = np.array([transit_x, goal[1], lifted[2]])
            try:
                self.carry(start, high, yaw)
                self.verify_carry(high)
                return high
            except TrayUpdate as changed:
                self.freeze_and_update(changed)
                start = self.robot.reference_center.copy()

    def carry(self, start, goal, yaw):
        if self.gates and any(gate["gate"] == "tray_target_replanned" for gate in self.gates):
            self.mark("recover_carry_started")
        super().carry(start, goal, yaw)

    def candidates(self, start, goal):
        for route in routes_between(start, goal):
            if not route.name.startswith("side_"):
                yield route
        if goal[1] - start[1] < .075:
            return
        # Sample around the actual carry centerline. Full-route dual-arm IK and swept geometry
        # subsequently determine which offsets are reachable and unobstructed.
        center = (start[0] + goal[0]) / 2
        if self.carry_height_limit is None:
            offsets = (-.105, -.08, -.055, .055, .08, .105)
            rises = (0.,)
        else:
            offsets = (-.085, -.065, -.04, .04, .065, .085)
            rises = (0., .016, .029)
            for rise in rises[1:]:
                z = max(start[2], goal[2]) + rise
                yield Route.build(f"low_raise_{1000*rise:.0f}mm",
                                  [start, np.array([*start[:2], z]), np.array([*goal[:2], z]), goal])
        for rise in rises:
            z = max(start[2], goal[2]) + rise
            for x in np.unique(np.clip(center + offsets, -.11, .11)):
                yield Route.build(f"side_{1000*x:+.0f}mm_rise_{1000*rise:.0f}mm", [
                    start, np.array([x, start[1], z]), np.array([x, goal[1], z]), goal,
                ])

    def allowed_height(self, route):
        if self.carry_height_limit is None:
            return True
        return max(point[2] for point in route.points) <= self.carry_height_limit

    def check(self, route, progress, yaw, *, holding=False):
        if not self.allowed_height(route):
            return Conflict(-1., "", "height_envelope", 0.)
        return super().check(route, progress, yaw, holding=holding)

    def rank_candidate(self, candidate, elapsed, route, margins):
        remaining = max(0., candidate.duration - elapsed)
        penalty = float(np.mean(np.maximum(0., .040 - np.asarray(margins)) / .040))
        return (remaining + CLEARANCE_WEIGHT_S * penalty + (HYSTERESIS_S if candidate is not route else 0.),)

    def candidate_evidence(self, candidate, elapsed):
        return {}

    def choose(self, route, progress, goal, yaw, reason):
        if not self.measured_all() or self.unavailable():
            return route, progress
        state = self.motion_state(yaw)
        candidates = {item.name: (item, 0.) for item in self.candidates(state.nominal, goal)}
        candidates[route.name] = route, progress
        scores, feasible = [], []
        for name, (candidate, elapsed) in candidates.items():
            remaining = max(0., candidate.duration - elapsed)
            if self.allowed_height(candidate):
                self.geometry.reset(self.command_rack)
                horizons = np.linspace(0., remaining, max(2, int(np.ceil(remaining / .10)) + 1))
                risk, margins = self.geometry.query_route(
                    candidate, elapsed, yaw, self.tracks, now=self.time, horizons=horizons,
                    nominal=state.nominal, offset=state.tote_offset, yaw_offset=state.tote_yaw_offset,
                    static_check=True, robust=False,
                )
            else:
                risk, margins = Conflict(-1., "", "height_envelope", 0.), []
            rank = None
            if risk.margin >= MIN_PLAN_MARGIN_M:
                rank = self.rank_candidate(candidate, elapsed, route, margins)
                feasible.append((rank, name, candidate, elapsed))
            scores.append({"time_s": round(self.time, 6), "reason": reason, "current": route.name,
                           "candidate": name, "feasible": rank is not None, "remaining_s": remaining,
                           "min_margin_mm": 1000 * risk.margin, "near_obstacle": risk.obstacle,
                           "near_group": risk.group, "cost_s": None if rank is None else rank[0],
                           "selected": False, **self.candidate_evidence(candidate, elapsed)})
        selected, elapsed = route, progress
        if feasible:
            rank, name, selected, elapsed = min(feasible, key=lambda item: (item[0], item[1]))
            for score in scores:
                score["selected"] = score["candidate"] == name
            if selected is not route:
                self.mark("traffic_route_switch", previous=route.name, route=name, reason=reason, chosen_cost_s=rank[0])
        self.decisions.extend(scores)
        return selected, elapsed
