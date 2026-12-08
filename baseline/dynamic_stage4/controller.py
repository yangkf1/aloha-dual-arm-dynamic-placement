"""Carry a shared payload through a lane with a camera-tracked obstacle."""

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

from obstacle import ACCEL_MAX, LANE_X_MAX, MIN_CLEARANCE, SweepGeometry
from cart_track import CartTracker, MAX_PREDICTION_AGE_S

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dynamic_stage2"))
from tray_control import MovingTrayController
from demo import COMMAND_INTERVAL, DemoStop, angle_difference, smooth


FORECAST_S = (0., .07, .14, .21)
SWEEP_CART_STEP_M = .010
RESUME_FRAMES = 3
MAX_HOLD_S = 9.0
STATIONARY_CONFIRM_S = .36
CARRY_SPEED_M_S = .145
DETOUR_RISES_M = (.060, .083)
DETOUR_SHIFTS_M = (-.125, .125)


@dataclass(frozen=True)
class Route:
    name: str
    points: tuple
    durations: tuple

    @property
    def duration(self):
        return sum(self.durations)

    @classmethod
    def build(cls, name, points, *, direct=False):
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        durations = np.maximum(.38, 1.5 * lengths / CARRY_SPEED_M_S)
        if direct:
            durations = np.maximum(1.15, durations)
        return cls(name, tuple(points), tuple(float(d) for d in durations))

    def point(self, progress):
        for start, end, duration in zip(self.points[:-1], self.points[1:], self.durations, strict=True):
            if progress <= duration:
                return start + float(smooth(progress / duration)) * (end - start)
            progress -= duration
        return self.points[-1]


class ObstacleController(MovingTrayController):
    def __init__(self, robot, estimator, evidence, setup, pulse, *, mode, cart_mask=None):
        super().__init__(robot, estimator, evidence, setup, pulse, adaptive=True)
        self.obstacle_mode = mode
        self.cart_mask = cart_mask or (lambda: False)
        self.tracker = CartTracker()
        self.cart = None
        self.cart_masked = False
        self.cart_steady_since = None
        self.geometry = SweepGeometry(robot)
        self.sweeps = []
        self.obstacle_state = "outside_carry"
        self.route_name = "direct"

    def observe(self, state="track", blocked=False):
        try:
            super().observe(state, blocked)
        finally:
            self.update_cart()

    def update_cart(self):
        frame, rgb = self.evidence.current_frame
        if frame is None or (self.cart is not None and frame[0] <= self.cart.time_s):
            return
        t, measurements = frame
        self.cart_masked = self.cart_mask()
        self.cart = self.tracker.update(t, None if self.cart_masked else measurements.get("cart"))
        if self.cart.status == "measured" and np.linalg.norm(self.cart.velocity_m_s) <= .027:
            if self.cart_steady_since is None:
                self.cart_steady_since = t
        else:
            self.cart_steady_since = None
        if self.phase == "Carry above rack":
            self.evidence.snapshot(f"{self.route_name}_{self.obstacle_state}", rgb, t)
        elif self.phase in ("Hold for tray stability", "Verify stable seat"):
            self.evidence.snapshot(self.phase.lower().replace(" ", "_"), rgb, t)
        row = self.evidence.rows[-1]
        xy, velocity = self.cart.position_m, self.cart.velocity_m_s
        detected = None if self.cart_masked else measurements.get("cart")
        row.update(cart_status=self.cart.status, cart_masked=self.cart_masked,
                   cart_camera=self.estimator.cart_camera if detected is not None else None,
                   rack_camera=self.estimator.rack_camera if "rack" in measurements else None,
                   cart_marker_ids="" if detected is None else " ".join(map(str, detected.tag_ids)),
                   cart_source_time_s=self.cart.observation_time_s,
                   cart_est_x_m=None if xy is None else float(xy[0]),
                   cart_est_y_m=None if xy is None else float(xy[1]),
                   cart_est_vx_m_s=None if velocity is None else float(velocity[0]),
                   cart_est_vy_m_s=None if velocity is None else float(velocity[1]),
                   cart_position_sigma_mm=None if xy is None else 1000 * self.cart.position_sigma_m,
                   route=self.route_name, obstacle_state=self.obstacle_state)

    def sweep(self, route, active, yaw, holding=False):
        cart = self.cart
        if cart is None or cart.position_m is None or self.time - cart.observation_time_s > MAX_PREDICTION_AGE_S:
            return None, "cart_observation_unavailable", None
        self.geometry.reset(self.command_rack)
        nominal = self.robot.reference_center
        pose = self.fresh()
        delta = np.zeros(3) if pose is None else pose.center - nominal
        yaw_delta = 0. if pose is None else angle_difference(pose.yaw, yaw)
        delta = np.clip(delta, -.022, .022)
        yaw_delta = float(np.clip(yaw_delta, -.14, .14))
        worst = np.inf
        nearest, when = None, None
        for horizon in FORECAST_S:
            t = self.time - cart.time_s + horizon
            last_seen_age = self.time - cart.observation_time_s
            prediction = cart.position_m + t * cart.velocity_m_s
            # The scene has an x-axis vehicle lane with surveyed travel limits.
            uncertainty_x = .5 * ACCEL_MAX * (horizon + last_seen_age)**2
            limits = np.clip(prediction[0] + np.array([-uncertainty_x, uncertainty_x]),
                             -LANE_X_MAX, LANE_X_MAX)
            width = limits[1] - limits[0]
            intervals = max(1, int(np.ceil(width / SWEEP_CART_STEP_M)))
            x_samples = np.linspace(*limits, intervals + 1) if width > .001 else None
            prediction[0] = np.clip(prediction[0], -LANE_X_MAX, LANE_X_MAX)
            margin = MIN_CLEARANCE + 2 * cart.position_sigma_m + .018 * t + .5 * width / intervals
            if abs(cart.position_m[0]) > .187 and abs(cart.velocity_m_s[1]) > .015:
                # Turning into a side bay adds lateral model uncertainty.
                margin += .5 * ACCEL_MAX * (horizon + last_seen_age)**2
            point = nominal if holding or horizon == 0. else route.point(active + horizon)
            result = self.geometry.sample(point, yaw, prediction, cart.yaw_rad, solve=horizon > 0.,
                                          tote_offset=delta, tote_yaw_offset=yaw_delta, x_samples=x_samples)
            if not result.reachable:
                return 0., result.group, horizon
            safety = result.distance_m - margin
            if safety < worst:
                worst, nearest, when = safety, result.group, horizon
        return float(worst), nearest, when

    def choose_detour(self, goal, yaw):
        cart, start = self.cart, self.robot.reference_center.copy()
        if (cart is None or cart.status != "measured"
                or self.cart_steady_since is None or self.time - self.cart_steady_since < STATIONARY_CONFIRM_S
                or goal[1] - start[1] < .10 or abs(cart.position_m[0] - start[0]) > .13):
            return
        candidates = []
        for rise in DETOUR_RISES_M:
            lift = np.array([0., 0., rise])
            candidates.append(Route.build(f"raise_{1000*rise:.0f}mm", [start, start + lift, goal + lift, goal]))
        for shift in DETOUR_SHIFTS_M:
            points = [start, np.array([shift, start[1], start[2]]),
                      np.array([shift, goal[1], goal[2]]), goal]
            candidates.append(Route.build(f"side_{1000*shift:+.0f}mm", points))
        reasons = {}
        for route in sorted(candidates, key=lambda path: path.duration):
            self.geometry.reset(self.command_rack)
            minimum = np.inf
            for domain in np.linspace(0, route.duration, int(np.ceil(route.duration / .075)) + 1):
                result = self.geometry.sample(route.point(domain), yaw, cart.position_m,
                                              cart.yaw_rad, solve=True, static_check=True)
                if not result.reachable or result.distance_m < .022:
                    reasons[route.name] = {"group": result.group, "route_time_s": float(domain),
                                           "distance_mm": 1000 * result.distance_m}
                    break
                minimum = min(minimum, result.distance_m)
            else:
                self.mark("cart_detour_selected", route=route.name, min_sampled_clearance_mm=1000 * minimum,
                          predicted_duration_s=route.duration, rejected_candidates=reasons)
                return route
        self.mark("cart_detours_rejected", candidates=reasons)

    def carry(self, start, goal, yaw):
        self.phase = "Carry above rack"
        started = next_command = self.time
        route = Route.build("direct", [np.asarray(start), np.asarray(goal)], direct=True)
        self.route_name, self.obstacle_state = route.name, "advance"
        active, checked_frame, clear_frames = 0., None, 0
        hold_started = hold_target = None
        next_detour_attempt = self.time
        feedback_state = self.feedback.state
        try:
            while self.time - started < 16.:
                self.observe(self.obstacle_state)
                wrists, pose = self.robot.wrists(), self.fresh()
                self.feedback.step(self.time, self.dt, pose, wrists)
                state = self.feedback.state
                self.robot.grip = self.feedback.grip
                if state == "abort":
                    self.mark("carry_grasp_abort")
                    raise DemoStop("bilateral grasp could not be recovered")
                if state != feedback_state and (state == "recover" or feedback_state == "recover"):
                    self.mark("carry_grasp_recovery" if state == "recover" else "carry_grasp_recovered")
                feedback_state = state
                if self.obstacle_mode != "ignore" and self.cart is not None and checked_frame != self.cart.time_s:
                    checked_frame = self.cart.time_s
                    safety, group, horizon = self.sweep(route, active, yaw)
                    blocked = safety is None or safety < 0.
                    if blocked and hold_started is None:
                        hold_started = self.time
                        hold_target = self.robot.target.copy()
                        self.mark("cart_hold_begin", reason=group, route=route.name,
                                  margin_mm=None if safety is None else 1000 * safety,
                                  predicted_conflict_s=horizon)
                    if hold_started is not None:
                        self.obstacle_state = "cart_hold"
                        if not np.array_equal(self.robot.target, hold_target):
                            raise RuntimeError("Cart hold changed the joint target")
                        clear_frames = (clear_frames + 1 if not blocked and self.cart.status == "measured" else 0)
                        if clear_frames >= RESUME_FRAMES:
                            self.mark("cart_hold_end", hold_s=self.time - hold_started, route=route.name)
                            hold_started = None
                            self.obstacle_state = "advance"
                            clear_frames = 0
                        elif (blocked and self.obstacle_mode == "detour" and route.name == "direct"
                              and self.time >= next_detour_attempt and self.time - hold_started >= .20):
                            next_detour_attempt = self.time + .35
                            detour = self.choose_detour(goal, yaw)
                            if detour is not None:
                                route, active = detour, 0.
                                self.route_name = route.name
                    hold_margin = (self.sweep(route, active, yaw, holding=True)[0]
                                   if hold_started is not None else None)
                    self.sweeps.append({
                        "time_s": round(self.time, 6), "remaining_margin_mm": None if safety is None else 1000 * safety,
                        "nearest_group": group, "forecast_time_s": horizon,
                        "hold_margin_mm": None if hold_margin is None else 1000 * hold_margin,
                        "state": self.obstacle_state, "route": route.name, "path_s": active,
                    })
                if hold_started is not None and self.time - hold_started >= MAX_HOLD_S:
                    self.mark("cart_hold_timeout", hold_s=self.time - hold_started)
                    raise DemoStop("no freshly observed clear cart route within the hold budget")
                progressing = hold_started is None and state != "recover"
                if self.time >= next_command - 1e-10:
                    if progressing:
                        self.apply_shared_trim()
                        self.robot.solve(route.point(active), yaw)
                    next_command += COMMAND_INTERVAL
                self.sample_step(self.obstacle_state if state != "recover" else state, wrists, active)
                if (progressing and active >= route.duration and all(wrists.pinching) and pose is not None
                        and np.linalg.norm(pose.center - goal) < .050):
                    if route.name != "direct":
                        self.mark("cart_detour_completed", route=route.name)
                    return
                self.robot.step()
                if progressing:
                    active += self.dt
            raise DemoStop("carry motion exceeded its time budget")
        finally:
            if hold_started is not None:
                self.mark("cart_hold_interrupted", hold_s=self.time - hold_started)
            self.obstacle_state = "outside_carry"
