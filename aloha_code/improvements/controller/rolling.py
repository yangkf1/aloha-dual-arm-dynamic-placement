"""Receding-horizon trajectories towards a visually tracked receiver."""

from collections import deque
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from ruckig import RuckigError

from improvements.controller.safety import ACCEL, JERK, SPEED, SafetyController
from improvements.reference import angle_delta, trajectory

HORIZON = .48
ALTERNATE_BUDGET_S = .075
RECOVERY_MIN_HOLD_S = .60


@dataclass(frozen=True)
class Candidate:
    name: str
    target: np.ndarray
    velocity: np.ndarray


def approach_time(position, receiver, velocity):
    # The outstanding horizontal transfer and vertical alignment can overlap.
    delta = position[:3] - receiver[:3]
    closing = max(.05, .115 - np.linalg.norm(velocity[:2]))
    return max(np.linalg.norm(delta[:2]) / closing, abs(delta[2]) / .08)


def stalled(samples, direction=(0., 1.)):
    if len(samples) < 2 or samples[-1][0] - samples[0][0] < .92:
        return False
    positions = np.array([pose for _, pose in samples])
    change = positions[-1] - positions[0]
    transfer = change[:2] @ direction
    # A deliberate climb or descent is progress even with little translation towards the tray.
    return transfer < .022 and np.linalg.norm(change[:2]) < .045 and abs(change[2]) < .045


def recovery_allowed(hold_start, now, backup_until):
    return hold_start is not None and now - hold_start[0] >= RECOVERY_MIN_HOLD_S and now >= backup_until


class RollingController(SafetyController):
    def __init__(self, initial, policy):
        super().__init__(initial, policy)
        self.carry_profile = None
        self.progress = deque()
        self.switch_route = False
        self.next_switch = 0.
        self.planner_events = []
        self.finish_deadline = None
        self.worker_job = None

    def stop(self, reason, now):
        if reason == "placement was not verified within the execution budget" and self._finish_at_receiver(now):
            return
        return super().stop(reason, now)

    def _finish_at_receiver(self, now):
        if self.phase == "Withdraw" and self.finish_deadline is not None and now < self.finish_deadline:
            return True
        if self.phase not in ("Align and lower", "Open grippers") or self.plan is None or self.hold_start is not None:
            return False
        box = self.measured("box", now, .12)
        tray = self.measured("tray", now, .12)
        if box is None or tray is None:
            return False
        relative = box.center - tray.center
        if (np.linalg.norm(relative[:2]) > .014 or abs(relative[2]) > .009
                or abs(angle_delta(tray.yaw, box.yaw)) > np.deg2rad(4.5)):
            return False
        if self.finish_deadline is None:
            # The transfer budget ends here. A nearly seated load gets one bounded window to finish opening.
            self.finish_deadline = now + 1.20
            self.planner_events.append({"time_s": round(now, 6), "event": "bounded seating completion",
                                        "route": self.route_name})
        if now >= self.finish_deadline:
            return False
        pose = self.motion_state(now)[0]
        return self.ik_command(pose + np.r_[self.trim, 0.], self.guard_motors)

    def carry(self, now, motors, box, tray):
        if self.phase == "Carry and avoid" and box is not None and tray is not None and self.policy.detour:
            if self.carry_profile is None and self.policy.flight_guard:
                self._configure_carry(now, box)
            if not self.progress or now - self.progress[-1][0] >= .085:
                self.progress.append((now, box.center.copy()))
                while now - self.progress[0][0] > 1.22:
                    self.progress.popleft()
            direction = tray.center[:2] - self.pick[:2]
            direction /= max(np.linalg.norm(direction), 1e-9)
            if (now >= self.next_switch and stalled(self.progress, direction)
                    and np.linalg.norm(box.center[:2] - tray.center[:2]) > .064):
                self.switch_route = True
                self.next_switch = now + 1.1
                self.planner_events.append({"time_s": round(now, 6), "event": "low progress", "route": self.route_name})
        return super().carry(now, motors, box, tray)

    def _configure_carry(self, now, box):
        if self.measured("yellow", now, .14) is None:
            return
        self.carry_profile = "standard"
        center, _, velocity, _ = self.tracks["yellow"].predict(now, .20)
        if velocity[2] >= -.012 or np.linalg.norm(center[:2] - box.center[:2]) > .30:
            return
        # A descending ball can reverse before we finish crossing its horizontal corridor.
        self.carry_profile = "short"
        self.yellow_height_clears_corridor = False
        self.guide_yellow_target = False
        self.scan_horizon = .40
        self.plan_interval_s = .096
        self.plan_lead_s = .048
        self.planner_events.append({"time_s": round(now, 6), "event": "shorter planning cycle for descending obstacle",
                                    "route": self.route_name})

    def _start_state(self, motors, time):
        start, velocity, accel = self.motion_state(time)
        samples = self.tracks["box"].samples
        if not samples:
            return start, velocity, accel
        stamp, item = samples[-1]
        measured = self.object_pose(item)
        observed_velocity = np.zeros(3)
        if len(samples) >= 3 and self.hold_start is None:
            older, previous = samples[-3]
            if stamp - older <= .12:
                observed_velocity = np.clip((item.center - previous.center) / (stamp - older), -.12, .12)
        measured[:3] += observed_velocity * np.clip(time - stamp, 0., .12)
        correction = np.r_[measured[:3] - start[:3], angle_delta(measured[3], start[3])]
        stopped = self.hold_start is not None and np.linalg.norm(motors.velocity, ord=np.inf) < .16
        if stopped:
            return start + np.clip(correction, -.075, .075), np.zeros(4), np.zeros(4)
        delta = np.clip(.24 * correction, [-.004, -.004, -.003, -.015], [.004, .004, .003, .015])
        return start + delta, velocity, accel

    def _candidates(self, start, goal, time):
        receiver, _ = self.support_goal(time, .30)
        receiver[3] = start[3] + angle_delta(receiver[3], start[3])
        receiver[2] = max(goal[2], self.pick[2] + .105)
        xy = receiver[:2] - start[:2]
        distance = np.linalg.norm(xy)
        direction = xy / max(distance, 1e-9)
        lateral = np.array([-direction[1], direction[0]])
        if start[2] > receiver[2] + .045:
            lower = start.copy()
            lower[2] = max(receiver[2], start[2] - .065)
            yield Candidate("lower to regain reach", lower, np.zeros(4))
        for lead in (.18, .50):
            intercept, velocity = self.support_goal(time, lead)
            intercept[2] = receiver[2]
            intercept[3] = start[3] + angle_delta(intercept[3], start[3])
            yield Candidate(f"intercept-{lead:.2f}", intercept, np.r_[np.clip(velocity, -.048, .048), 0.])
        if np.linalg.norm(goal[:2] - receiver[:2]) > .025:
            guarded = goal.copy()
            guarded[3] = start[3] + angle_delta(guarded[3], start[3])
            yield Candidate("clearance approach", guarded, np.zeros(4))
        for name, side, rise, advance in (
            ("left", .074, .025, .088), ("right", -.074, .025, .088), ("rise", 0., .078, .075),
            ("lower and advance", 0., -.050, .068), ("low left", .092, -.032, .054),
            ("low right", -.092, -.032, .054),
        ):
            target = start.copy()
            target[:2] += direction * min(advance, distance) + lateral * side
            target[2] = np.clip(start[2] + rise, receiver[2] - .012, self.pick[2] + .218)
            target[3] += np.clip(angle_delta(receiver[3], start[3]), -.12, .12)
            yield Candidate(name, target, np.zeros(4))
        if self.switch_route:
            for name, turn in (("turn left", .15), ("turn right", -.15)):
                target = start.copy()
                target[:2] += direction * .026
                target[3] += turn
                yield Candidate(name, target, np.zeros(4))

    def _rank(self, action, start, velocity, accel, receiver, receiver_speed, motors, now):
        try:
            curve = trajectory(start, velocity, accel, action.target, action.velocity, SPEED, ACCEL, JERK)
        except (RuntimeError, RuckigError):
            return None, "trajectory generation failed", None
        horizon = min(curve.duration, HORIZON)
        self.kin.set_joints(motors.position, motors.fingers)
        checks = np.unique(np.minimum([0., .04, .14, .27, HORIZON], horizon))
        trace = np.array([curve.at_time(t)[0] for t in checks])
        if horizon == 0.:
            return None, "stationary candidate", None
        margin, joint_room = .25, .5
        for lead, pose in zip(checks[1:], trace[1:], strict=True):
            if self.policy.low_clearance and pose[2] > self.pick[2] + .151:
                return None, "task clearance ceiling", None
            joints = self.kin.solve(pose + np.r_[self.trim, 0.], self.handles)
            if joints is None:
                return None, "unreachable", None
            joint_room = min(joint_room, float(np.min(np.minimum(joints - self.kin.limits[0], self.kin.limits[1] - joints))))
            margin = min(margin, self.collision_margin(pose, joints, motors, now, lead))
            if margin < .006:
                return None, "predicted clearance", margin
        end = trace[-1]
        remaining = np.linalg.norm(end[:2] - receiver[:2])
        duration = HORIZON + approach_time(end, receiver, receiver_speed)
        length = np.linalg.norm(np.diff(trace[:, :3], axis=0), axis=1).sum()
        cost = duration + .7 * length + .12 * abs(angle_delta(receiver[3], end[3]))
        cost += .18 * max(0., 1 - margin / .032)**2 + .24 * max(0., 1 - joint_room / .15)**2
        cost += .045 * (action.name != self.route_name)
        yellow = self.measured("yellow", now, .20)
        if yellow is not None and any(self.closes_yellow_corridor(pose, start, now, float(lead))
                                      for lead, pose in zip(checks[1:], trace[1:], strict=True) if lead >= .20):
            cost += .44
        if remaining < .16 and joint_room < .16:
            # Check there is a reachable continuation toward the receiver before favouring a tight endpoint.
            continuation = end.copy()
            continuation[:2] += (receiver[:2] - end[:2]) * min(1., .034 / max(remaining, .001))
            continuation[2] += np.clip(receiver[2] - end[2], -.035, .025)
            if self.kin.solve(continuation + np.r_[self.trim, 0.], self.handles) is None:
                return None, "receiver continuation unreachable", None
        if self.switch_route and action.name == self.route_name:
            cost += .28
        return (float(cost), action.name, curve, float(remaining), float(duration)), "", margin

    def select_motion(self, goal, tracking_speed, motors, time, *, deadline=float("inf")):
        if self.phase != "Carry and avoid" or not self.policy.detour or not self._obstacle_tracks():
            return super().select_motion(goal, tracking_speed, motors, time, deadline=deadline)
        prior_count = len(self.decisions)
        prior = super().select_motion(goal, tracking_speed, motors, time, deadline=deadline)
        # A stall authorizes a search. Adoption still waits for the checked incumbent to fail.
        if prior is not None or not recovery_allowed(self.hold_start, time, self.backup_until):
            return prior
        del self.decisions[prior_count:]
        start, velocity, accel = self._start_state(motors, time)
        receiver, receiver_speed = self.support_goal(time, .36)
        receiver[2] = max(goal[2] - .020, self.pick[2] + .105)
        args = start, velocity, accel, receiver, receiver_speed, motors, time
        deadline = perf_counter() + ALTERNATE_BUDGET_S
        scored = []
        for action in self._candidates(start, goal, time):
            if scored and perf_counter() >= deadline:
                break
            scored.append((action.name, *self._rank_stoppable(action, *args)))
        if perf_counter() < deadline and (not any(result is not None for _, result, _, _ in scored) or self.switch_route):
            for name, target in self.detour_search(start, receiver, time):
                if perf_counter() >= deadline:
                    break
                scored.append((name, *self._rank_stoppable(Candidate(name, target, np.zeros(4)), *args)))
        best = min((value for _, value, _, _ in scored if value is not None),
                   key=lambda value: (value[0], value[1]), default=None)
        for name, value, reason, margin in scored:
            self.decisions.append({"time_s": round(time, 6), "reason": self.phase, "candidate": name,
                                   "feasible": value is not None, "selected": value is not None and value is best,
                                   "cost_s": None if value is None else value[0],
                                   "remaining_mm": None if value is None else 1000 * value[3],
                                   "remaining_s": None if value is None else value[4],
                                   "min_margin_mm": None if margin is None else 1000 * margin,
                                   "rejection": reason, "active_switch": True})
        return best

    def _rank_stoppable(self, action, start, velocity, accel, receiver, receiver_speed, motors, now):
        result, reason, margin = self._rank(action, start, velocity, accel, receiver, receiver_speed, motors, now)
        if result is None:
            return result, reason, margin
        stop_gap = self._stopping_clearance(result[2], motors, now)
        if stop_gap is None or stop_gap < .006:
            return None, "backup not clear", stop_gap
        return result, reason, min(margin, stop_gap)

    def _stopping_clearance(self, curve, motors, now):
        at = min(.18, curve.duration)
        position, speed, accel = map(np.asarray, curve.at_time(at))
        try:
            braking = trajectory(position, speed, accel, position + speed * .11, np.zeros(4), SPEED, ACCEL, JERK)
        except (RuntimeError, RuckigError):
            return None
        margin = .25
        self.kin.set_joints(motors.position, motors.fingers)
        times = np.unique([0., braking.duration / 2., braking.duration, braking.duration + .10])
        for lead in times:
            pose = np.asarray(braking.at_time(min(lead, braking.duration))[0])
            joints = self.kin.solve(pose + np.r_[self.trim, 0.], self.handles)
            if joints is None:
                return None
            margin = min(margin, self.collision_margin(pose, joints, motors, now, at + lead))
        return margin

    def start_search(self, goal, velocity, motors, now):
        if self.worker_job is not None and not self.worker_job.done():
            if self.carry_profile == "short":
                self.next_plan = min(self.next_plan, now + .012)
            return
        super().start_search(goal, velocity, motors, now)
        self.worker_job = self.pending[1]

    def adopt_search(self, now):
        if self.pending is not None:
            activation, future = self.pending
            late_by = now - activation
            if (-1e-8 <= late_by < .026 and not future.done() and self.plan is not None
                    and now - self.plan_start < self.scan_horizon - .11 and self.hold_start is None):
                return
            if late_by >= -1e-8 and future.done():
                candidate, decisions, duration = future.result()
                alternate = any(row.get("active_switch") and row["selected"] for row in decisions)
                late_carry = late_by > .01 and self.phase == "Carry and avoid"
                if candidate is not None and (alternate or late_carry):
                    margin = (self._stopping_clearance(candidate[2], self.guard_motors, now)
                              if self.phase == "Carry and avoid" and self.guard_motors is not None else None)
                    if margin is None or margin < .006:
                        self.pending = None
                        self.decisions.extend(decisions)
                        self.planning_ms.append(duration)
                        self.planner_events.append({"time_s": round(now, 6), "event": "backup rejected at handoff",
                                                    "route": candidate[1]})
                        return
        previous = self.plan
        previous_route = self.route_name
        decisions_before = len(self.decisions)
        super().adopt_search(now)
        selected = any(row["selected"] and row["active_switch"] for row in self.decisions[decisions_before:]
                       if "active_switch" in row)
        if self.plan is not previous and selected:
            if self.route_name != previous_route:
                self.planner_events.append({"time_s": round(now, 6), "event": "replanned after low progress",
                                            "route": self.route_name, "previous_route": previous_route})
            self.switch_route = False
