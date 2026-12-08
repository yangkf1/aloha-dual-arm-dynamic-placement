"""Runtime clearance supervision from camera tracks and measured motor state."""

from collections import deque
from dataclasses import dataclass
from math import ceil

import numpy as np
from ruckig import RuckigError

from improvements.controller.trajectory_control import TrackingController
from improvements.reference import Kinematics, angle_delta, sphere_box_distance, trajectory, yaw_matrix

MARGIN = .004
SPEED = [.125, .125, .085, .50]
ACCEL = [.65, .65, .42, 2.5]
JERK = [5., 5., 3.5, 15.]
HELD = {"Lift", "Carry and avoid", "Align and lower", "Open grippers"}
PAUSABLE = {"Move to pregrasp", "Descend outside box", "Align to visual handles", "Lift", "Open grippers", "Withdraw"}
PREGRASP_LOOKAHEAD = .78


def sample_times(duration, step=.045):
    return np.linspace(0., duration, max(2, ceil(duration / step) + 1))


@dataclass(frozen=True)
class Clearance:
    nominal: float
    envelope: float


def backup_is_clear(profile):
    """Require a full checked path, including an exit from any initial uncertainty."""
    if not profile:
        return False
    if all(value.envelope >= MARGIN for value in profile):
        return True
    first = profile[0]
    return (first.envelope < MARGIN and profile[-1].envelope >= MARGIN
            and min(value.nominal for value in profile) >= max(.002, first.nominal - .006)
            and min(value.envelope for value in profile) >= first.envelope - .006)


def short_escape_improves_clearance(profile):
    """Allow a short step out of uncertainty only with positive predicted physical clearance."""
    return (bool(profile) and profile[0].envelope < MARGIN
            and profile[-1].envelope > profile[0].envelope + .009
            and min(value.nominal for value in profile) >= max(.004, profile[0].nominal - .007)
            and min(value.envelope for value in profile) >= profile[0].envelope - .007)


def retained_pose(tools, handles, reference_yaw):
    span = tools[1] - tools[0]
    local_span = handles[1] - handles[0]
    heading = np.arctan2(span[1], span[0]) - np.arctan2(local_span[1], local_span[0])
    yaw = reference_yaw + angle_delta(heading, reference_yaw)
    center = (tools - handles @ yaw_matrix(yaw).T).mean(axis=0)
    return np.r_[center, yaw]


def preview_joint_pose(plan, elapsed, joints, lead):
    elapsed = max(0., elapsed)
    start = np.asarray(plan.at_time(min(elapsed, plan.duration))[0])
    future = np.asarray(plan.at_time(min(elapsed + lead, plan.duration))[0])
    return future + (joints - start) * np.exp(-lead / .075)


class SafetyController(TrackingController):
    def __init__(self, initial, policy):
        super().__init__(initial, policy)
        self.guard_kin = None
        self.guard_motors = None
        self.next_guard_check = 0.
        self.next_backup_search = 0.
        self.backup_until = 0.
        self.guard_blocked = False
        self.hold_joints = None
        self.guard_clock = initial.time_s
        self.guard_events = []
        self.guard_checks = {}
        self.pregrasp_recheck = 0.
        self.clear_poses = deque(maxlen=40)
        self.release_pose_in_tray = None

    def _geometry(self):
        if self.guard_kin is None:
            self.guard_kin = Kinematics()
        return self.guard_kin

    def score(self, action, trim, goal, target_speed, motors, time):
        result, reason, margin = super().score(action, trim, goal, target_speed, motors, time)
        tracks = self._obstacle_tracks()
        if result is None or not tracks:
            return result, reason, margin
        # Screen the space needed to stop after the next executable part of this plan.
        plan = result[2]
        at = min(.18, plan.duration)
        position, speed, _ = map(np.asarray, plan.at_time(at))
        stopping_pose = position + .11 * speed
        self.kin.set_joints(self.target, motors.fingers)
        joints = self.kin.solve(stopping_pose + np.r_[trim, 0.], self.handles)
        if joints is None:
            if margin > .024:
                return result, reason, margin
            return None, "braking pose unreachable", None
        stop_gaps = []
        for lead in (.28, .40, .62, .78):
            spheres = [(name, track.predict(time, lead)[0], track.samples[-1][1].radius + .003)
                       for name, track in tracks]
            self.kin.set_joints(joints, motors.fingers)
            stop_gaps.append(min(self.kin.arm_clearance(spheres), *(sphere_box_distance(
                (center, radius), stopping_pose, self.dimensions + [.006, .006, .006]
            ) for _, center, radius in spheres)))
        stop_gap = min(stop_gaps[:2])
        if margin <= .024 and stop_gap < .006:
            return None, "insufficient braking clearance", stop_gap
        if self.phase == "Carry and avoid":
            # Prefer poses where braking would leave room for another planning cycle.
            hold_gap = min(stop_gaps[2:])
            penalty = .24 * np.clip((.022 - hold_gap) / .032, 0., 1.)
            penalty += self._brake_workspace_cost(joints, stop_gap)
            result = (result[0] + float(penalty), *result[1:])
        return result, reason, margin

    def _brake_workspace_cost(self, joints, stop_gap):
        return 0.

    def _obstacle_tracks(self):
        return [(name, track) for name, track in self.tracks.items()
                if name not in ("box", "tray") and track.samples]

    def _clearance(self, joints, box, motors, now, lead, tracks):
        kin = self._geometry()
        kin.set_joints(joints, motors.fingers)
        nominal, enlarged = [], []
        for name, track in tracks:
            center, _, _, spread = track.predict(now, lead)
            radius = track.samples[-1][1].radius
            nominal.append((name, center, radius))
            enlarged.append((name, center, radius + spread))
        nominal_gap = kin.arm_clearance(nominal)
        enlarged_gap = kin.arm_clearance(enlarged)
        if box is not None:
            nominal_gap = min(nominal_gap, self._payload_gap(nominal, box))
            enlarged_gap = min(enlarged_gap, self._payload_gap(enlarged, box))
        return Clearance(nominal_gap, enlarged_gap)

    def _payload_gap(self, spheres, pose):
        dimensions = self.dimensions + [.006, .006, .006]
        return min((sphere_box_distance((center, radius), pose, dimensions) for _, center, radius in spheres),
                   default=.25)

    def _box_pose(self, now):
        if self.dimensions is None or self.release_s is not None or self.phase not in (HELD | {"Protected stop"}):
            return None
        box = self.measured("box", now, .20)
        if box is not None:
            return self.object_pose(box)
        if self.carry_started is not None and self.grip_confirmed(self.guard_motors):
            kin = self._geometry()
            kin.set_joints(self.guard_motors.position, self.guard_motors.fingers)
            return retained_pose(kin.tool_centers(), self.handles, self.motion_state(now)[0][3])
        return None

    def _probe_command(self, target, motors, now, tracks, *, stationary=False):
        kin = self._geometry()
        box = self._box_pose(now)
        kin.set_joints(motors.position, motors.fingers)
        tools = kin.tool_centers().mean(axis=0) if box is not None else None
        wait = self.route_name in ("brake", "retreat", "safety-hold") or self.phase == "Protected stop"
        pregrasp = self.phase == "Move to pregrasp" and self.plan is not None
        leads = (.045, .095, .16, .24, .36, .51, .64) if wait or pregrasp or stationary else (.045, .095, .16, .24)
        risks = []
        for lead in leads:
            if stationary:
                joints = motors.position + motors.velocity * lead * np.exp(-lead / .05)
            elif pregrasp:
                joints = preview_joint_pose(self.plan, now - self.phase_start, motors.position, lead)
            else:
                mix = min(1., lead / .10)
                joints = motors.position + mix * (target - motors.position) + motors.velocity * lead * np.exp(-lead / .05)
            joints = np.clip(joints, *kin.limits)
            pose = None
            if box is not None:
                kin.set_joints(joints, motors.fingers)
                pose = box.copy()
                pose[:3] += kin.tool_centers().mean(axis=0) - tools
            risks.append(self._clearance(joints, pose, motors, now, lead, tracks))
        return Clearance(min(value.nominal for value in risks), min(value.envelope for value in risks))

    def _pregrasp_start_clear(self, now, motors, tracks):
        for lead in sample_times(min(PREGRASP_LOOKAHEAD, self.plan.duration), .065):
            joints = preview_joint_pose(self.plan, 0., motors.position, lead)
            moving = self._clearance(joints, None, motors, now, lead, tracks)
            holding = self._clearance(motors.position, None, motors, now, lead, tracks)
            if moving.nominal < .012 and holding.nominal >= .012:
                return False
        return True

    def _review_backup(self, plan, motors, now, tracks, box, *, settle_s=.10):
        kin = self._geometry()
        kin.set_joints(motors.position, motors.fingers)
        start = np.asarray(plan.at_time(0.)[0])
        correction = np.clip(box[:3] - start[:3], -.025, .025) if box is not None else np.zeros(3)
        profile = []
        for lead in sample_times(plan.duration + settle_s):
            pose = np.array(plan.at_time(min(lead, plan.duration))[0])
            joints = motors.position if lead == 0. else kin.solve(pose + np.r_[self.trim, 0.], self.handles)
            if joints is None:
                return None
            if box is not None:
                pose[:3] += correction * np.exp(-lead / .20)
            clearance = self._clearance(joints, pose if box is not None else None, motors, now, lead, tracks)
            if clearance.nominal < .002:
                return None
            profile.append(clearance)
        return profile

    def _log(self, now, action, reason, margin=None):
        self.guard_events.append({"time_s": round(now, 6), "phase": self.phase, "action": action, "reason": reason,
                                  "margin_mm": None if margin is None else round(1000 * margin, 3)})

    def _discard_pending(self):
        if self.pending is not None:
            self.pending[1].cancel()
            self.pending = None

    def _backup(self, now, motors, reason, *, prefer_stop=False):
        tracks = self._obstacle_tracks()
        box = self._box_pose(now)
        if self.carry_started is None or self.release_s is not None or box is None or not tracks:
            return False
        self.next_backup_search = now + .10
        start, velocity, acceleration = self.motion_state(now)
        start = start.copy()
        # Re-anchor a stalled reference to the retained payload before a new escape.
        if np.max(np.abs(velocity)) < .015:
            start[:] = self._backup_anchor(motors, box)
        nearest, _ = min(((track.predict(now, lead)[0], track.samples[-1][1].radius)
                          for _, track in tracks for lead in (.12, .32, .52)),
                         key=lambda sphere: sphere_box_distance(sphere, box, self.dimensions))
        away = start[:2] - nearest[:2]
        away = away / max(np.linalg.norm(away), .001)
        away_x = .048 if away[0] >= 0. else -.048
        candidates = [("brake", start + velocity * .11)] if prefer_stop else []
        if self.phase == "Carry and avoid":
            for age in (.45, .85):
                previous = next((pose for stamp, pose in reversed(self.clear_poses) if now - stamp >= age), None)
                if previous is not None and np.linalg.norm(previous[:3] - start[:3]) > .025:
                    target = previous.copy()
                    target[:3] = start[:3] + np.clip(target[:3] - start[:3], -.095, .095)
                    candidates.append(("retreat-recent-pose", target))
        candidates.extend((name, start + [dx, dy, dz, 0.]) for name, dx, dy, dz in (
            ("retreat-away", .055 * away[0], .055 * away[1], .026),
            ("retreat-across", away_x, 0., .032),
            ("escape-short", .030 * away[0], .030 * away[1], .015),
            ("escape-level", .032 * away[0], .032 * away[1], 0.),
            ("escape-left", -.038, 0., 0.),
            ("escape-right", .038, 0., 0.),
            ("escape-back", 0., -.042, 0.),
            ("escape-forward", 0., .042, 0.),
            ("retreat-up", 0., 0., .052),
            ("retreat-back", 0., -.060, .022),
            ("retreat-forward", 0., .053, .030),
        ))
        if self.phase == "Carry and avoid" and start[2] > self.pick[2] + .15:
            candidates.append(("retreat-lower", start + [.022 * away[0], .022 * away[1], -.036, 0.]))
        limited = None
        brake = None
        fresh = all(now - track.samples[-1][0] <= .18 for _, track in tracks)
        additions = self._additional_backup_targets(start, now)
        for action, target in (*candidates, *additions):
            if self.policy.low_clearance and target[2] > self.pick[2] + .151:
                continue
            try:
                plan = trajectory(start, velocity, acceleration, target, np.zeros(4), SPEED, ACCEL, JERK)
            except (RuckigError, RuntimeError):
                continue
            tail = .32 if action == "brake" else .10
            profile = self._review_backup(plan, motors, now, tracks, box, settle_s=tail)
            if profile is None:
                continue
            if backup_is_clear(profile):
                self._commit_backup(action, plan, profile, now, reason)
                return True
            if fresh and reason != "stale visual observation" and action == "brake":
                if min(value.nominal for value in profile) >= .012:
                    brake = plan, profile
            if fresh and action.startswith("escape-") and reason != "stale visual observation":
                final_hold = self._clearance(motors.position, box, motors, now, plan.duration + .10, tracks)
                if (short_escape_improves_clearance(profile) or (
                    profile[-1].nominal > final_hold.nominal + .018
                    and min(value.nominal for value in profile) >= .005
                    and profile[-1].envelope > final_hold.envelope + .012
                )):
                    quality = min(value.nominal for value in profile)
                    if limited is None or quality > limited[0]:
                        limited = quality, plan, profile
        if limited is not None:
            self._commit_backup("limited-clearance escape", *limited[1:], now, reason)
            return True
        if brake is not None:
            self._commit_backup("brake", *brake, now, "nominal brake with ongoing review")
            return True
        self._log(now, "no verified backup", reason)
        return False

    def _additional_backup_targets(self, start, now):
        return ()

    def _backup_anchor(self, motors, box):
        return box

    def _commit_backup(self, action, plan, profile, now, reason):
        self._discard_pending()
        self.plan, self.plan_start, self.route_name = plan, now, action
        self.backup_until = 0. if action == "brake" else now + plan.duration
        self.retreat_started = action != "brake"
        self.hold_joints = None
        self._log(now, action, reason, min(value.envelope for value in profile))

    def _hold_measured(self, now, motors):
        entering = self.hold_joints is None
        if entering or self.plan is not None:
            self._discard_pending()
        if entering:
            self.hold_joints = motors.position.copy()
        if (entering or self.plan is not None) and self.carry_started is not None and self.release_s is None:
            observed = self._box_pose(now)
            self.reference = observed if observed is not None else self.motion_state(now)[0].copy()
            self.velocity = self.acceleration = np.zeros(4)
            self.plan = None
        self.route_name = "safety-hold"
        self.target = self.hold_joints.copy()

    def brake(self, now, reason):
        if self.hold_start is not None:
            return
        if not self._obstacle_tracks() or self.guard_motors is None:
            return super().brake(now, reason)
        self.hold_start = now, reason
        if not self._backup(now, self.guard_motors, reason, prefer_stop=True):
            self._hold_measured(now, self.guard_motors)

    def retreat_from_lost_obstacle(self, now, motors):
        if now >= self.next_backup_search:
            self._backup(now, motors, "continued risk during hold")

    def _withdraw(self, now, motors, step):
        tray = self.measured("tray", now)
        if tray is None:
            self.phase_start += step
            return
        tray_pose, _ = self.support_goal(now, .055)
        if self.release_pose_in_tray is None:
            box = self.measured("box", now)
            tray_now, _ = self.support_goal(now, 0.)
            aligned_pose = self.object_pose(box) if box is not None else self.motion_state(now)[0]
            self.release_pose_in_tray = aligned_pose - tray_now
        goal = tray_pose + self.release_pose_in_tray
        elapsed = now - self.phase_start
        backoff = self.backoff * min(1., elapsed / .55)
        goal[2] += .004 + .095 * np.clip((elapsed - .62) / .80, 0., 1.)
        if self.ik_command(goal, motors, backoff) and elapsed >= 1.48:
            self.transition("Complete", now)

    def command(self, now, motors):
        step = now - self.guard_clock
        self.guard_clock = now
        self.guard_motors = motors
        if now >= self.backup_until:
            self.backup_until = 0.
        tracks = self._obstacle_tracks()
        if not tracks:
            return super().command(now, motors)

        if self.phase == "Observe" and now < self.pregrasp_recheck:
            return self.target, self.grip

        previous = self.phase, self.phase_start, self.release_s, self.grip, len(self.events), self.carry_started
        if self.backup_until and self.plan is not None:
            pose = self.motion_state(now)[0]
            self.ik_command(pose + np.r_[self.trim, 0.], motors)
        elif self.phase == "Withdraw":
            self._withdraw(now, motors, step)
        else:
            super().command(now, motors)
        if previous[0] == "Observe" and self.phase == "Move to pregrasp":
            if not self._pregrasp_start_clear(now, motors, tracks):
                self.phase, self.phase_start = previous[:2]
                del self.events[previous[4]:]
                self.pregrasp_recheck = now + .084
                self.plan = None
                self.target = motors.position.copy()
                self._log(now, "defer pregrasp", "predicted conflict before first safe waypoint")
                return self.target, self.grip
        check = now >= self.next_guard_check or self.phase != previous[0] or self.guard_blocked
        if check:
            self.next_guard_check = now + .034
            self.guard_checks[self.phase] = self.guard_checks.get(self.phase, 0) + 1
            risk = self._probe_command(self.target, motors, now, tracks)
            if self.phase == "Carry and avoid" and risk.nominal > .024 and risk.envelope > MARGIN:
                box = self._box_pose(now)
                if box is not None:
                    self.clear_poses.append((now, box))
            self.guard_blocked = False
            urgent_risk = risk.nominal < .007 or (risk.envelope < 0. and risk.nominal < .013
                                                   and self.route_name in ("brake", "retreat", "safety-hold"))
            if urgent_risk and self.phase == "Move to pregrasp":
                hold_risk = self._probe_command(self.target, motors, now, tracks, stationary=True)
                urgent_risk = hold_risk.nominal > max(.007, risk.nominal + .004)
            if urgent_risk:
                if self.backup_until and risk.nominal >= .002:
                    return self.target, self.grip
                self._log(now, "veto", self.route_name, risk.envelope)
                if self.phase != previous[0] and self.phase != "Protected stop":
                    self.phase, self.phase_start, self.release_s = previous[:3]
                    del self.events[previous[4]:]
                    self.carry_started = previous[5]
                    self.stable_since = None
                self.grip = previous[3]
                if now >= self.next_backup_search and self._backup(now, motors, "forecast collision"):
                    self.ik_command(self.motion_state(now)[0] + np.r_[self.trim, 0.], motors)
                else:
                    self.backup_until = 0.
                    self.guard_blocked = True
                    self._hold_measured(now, motors)
                    if self.phase in PAUSABLE:
                        self.phase_start += step
            else:
                self.hold_joints = None
        return self.target, self.grip
