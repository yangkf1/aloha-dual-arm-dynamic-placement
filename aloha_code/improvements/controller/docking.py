"""Close the box-to-tray feedback loop through placement and release."""

from collections import deque
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from ruckig import ControlInterface, InputParameter, Result, Ruckig, RuckigError, Trajectory

from improvements.controller.rolling import RollingController
from improvements.controller.safety import ACCEL, JERK, MARGIN, SPEED, preview_joint_pose, retained_pose
from improvements.reference import angle_delta, trajectory, yaw_matrix


@dataclass(frozen=True)
class DockObservation:
    box: np.ndarray
    tray: np.ndarray
    box_velocity: np.ndarray
    tray_velocity: np.ndarray
    tray_yaw_rate: float
    box_yaw_rate: float

    @property
    def relative(self):
        return relative_pose(self.box, self.tray)

    def seated(self, *, opening=False, xy_limit=None):
        relative = self.relative
        velocity = self.box_velocity - self.tray_velocity
        if xy_limit is None:
            xy_limit = .011 if opening else .008
        return (np.linalg.norm(relative[:2]) <= xy_limit
                and abs(relative[2]) <= .0055 and abs(relative[3]) <= np.deg2rad(4.)
                and np.linalg.norm(velocity[:2]) <= (.038 if opening else .028)
                and abs(velocity[2]) <= .024 and abs(self.box_yaw_rate - self.tray_yaw_rate) <= .20)


def relative_pose(pose, tray):
    return np.r_[(pose[:3] - tray[:3]) @ yaw_matrix(tray[3]), angle_delta(pose[3], tray[3])]


def tray_pose(offset, tray):
    return np.r_[tray[:3] + offset[:3] @ yaw_matrix(tray[3]).T, tray[3] + offset[3]]


def velocity_segment(start, velocity, acceleration, target):
    command = InputParameter(4)
    command.control_interface = ControlInterface.Velocity
    command.current_position = start.tolist()
    command.current_velocity = velocity.tolist()
    command.current_acceleration = acceleration.tolist()
    command.target_velocity = target.tolist()
    command.max_velocity = SPEED
    command.max_acceleration = ACCEL
    command.max_jerk = JERK
    command.minimum_duration = .18
    curve = Trajectory(4)
    if Ruckig(4).calculate(command, curve) == Result.Error:
        raise RuntimeError("Docking velocity segment is infeasible")
    return curve


@dataclass(frozen=True)
class JointApproach:
    first: Trajectory
    second: Trajectory

    @property
    def duration(self):
        return self.first.duration + self.second.duration

    def at_time(self, elapsed):
        if elapsed <= self.first.duration:
            return self.first.at_time(elapsed)
        return self.second.at_time(elapsed - self.first.duration)


def approach_segment(start, velocity, target):
    zero = np.zeros(12)
    return trajectory(start, velocity, zero, target, zero, [.70] * 12, [2.50] * 12, [12.] * 12)


class DockingController(RollingController):
    def __init__(self, initial, policy):
        super().__init__(initial, policy)
        self.planning_kin.ik_max_iterations = 52
        self.next_dock_plan = initial.time_s
        self.dock_clear_until = initial.time_s
        self.opening_offset = None
        self.opening_mismatch_since = None
        self.next_open_preview = initial.time_s
        self.withdraw_frame = None
        self.needs_regrip = False
        self.dock_events = []
        self.checked_carry_plan = None
        self.checked_carry_until = initial.time_s
        self.approach_checked_until = initial.time_s
        self.approach_blocked = False
        self.next_standby_review = initial.time_s + .14
        self.standby_maneuver = None
        self.standby_time = 0.
        self.next_hold_review = initial.time_s
        self.next_receiver_review = initial.time_s
        self.receiver_history = deque(maxlen=120)
        self.risk_samples = np.empty((0, 4))
        self.dock_started = None
        self.release_target = np.zeros(4)

    def _dock_event(self, now, event, observation=None):
        relative = observation.relative if observation is not None else None
        self.dock_events.append({
            "time_s": round(now, 6), "event": event,
            "xy_mm": None if relative is None else 1000 * np.linalg.norm(relative[:2]),
            "z_mm": None if relative is None else 1000 * relative[2],
            "yaw_deg": None if relative is None else np.rad2deg(relative[3]),
            "xy_speed_mm_s": None if observation is None else
            1000 * np.linalg.norm(observation.box_velocity[:2] - observation.tray_velocity[:2]),
        })

    def start_search(self, goal, velocity, motors, now):
        if self.phase == "Carry and avoid":
            super().start_search(goal, velocity, motors, now)

    def select_motion(self, goal, tracking_speed, motors, time):
        # Return an already checked candidate before spending the remaining time on refinement.
        deadline = perf_counter() + .070 if self.carry_profile == "short" else float("inf")
        return super().select_motion(goal, tracking_speed, motors, time, deadline=deadline)

    def _brake_workspace_cost(self, joints, stop_gap):
        lower, upper = self.kin.limits
        joint_room = float(np.min(np.minimum(joints - lower, upper - joints)))
        return (.22 * np.clip((.18 - joint_room) / .18, 0., 1.) ** 2
                + .17 * np.clip((.020 - stop_gap) / .025, 0., 1.) ** 2)

    def _backup_anchor(self, motors, box):
        if self.hold_start is None or self.guard_clock - self.hold_start[0] < .25:
            return box
        return self._grasp_pose(motors, box[3]) - np.r_[self.trim, 0.]

    def _start_state(self, motors, time):
        if self.hold_start is not None and np.linalg.norm(motors.velocity, ord=np.inf) < .12:
            box = self.measured("box", time, .18)
            if box is not None:
                self.kin.set_joints(motors.position, motors.fingers)
                pose = retained_pose(self.kin.tool_centers(), self.handles, box.yaw) - np.r_[self.trim, 0.]
                return pose, np.zeros(4), np.zeros(4)
        return super()._start_state(motors, time)

    def _pregrasp_start_clear(self, now, motors, tracks):
        leads = (.16, .32, .48, .64, .80, .96, 1.12, 1.28, 1.44)
        moving = self._approach_margin(self.plan, now, motors, tracks, leads)
        if moving >= .012:
            return True
        stationary = min(self._clearance(motors.position, None, motors, now, lead, tracks).nominal
                         for lead in leads)
        if stationary >= .012:
            return False
        # Deflect an arm when its home pose and direct approach both intersect a forecast.
        terminal = np.asarray(self.plan.at_time(self.plan.duration)[0])
        alternatives = []
        for waypoint in self._joint_waypoints(motors.position, .29):
            try:
                first = approach_segment(motors.position, motors.velocity, waypoint)
                second = approach_segment(waypoint, np.zeros(12), terminal)
            except (RuntimeError, RuckigError):
                continue
            plan = JointApproach(first, second)
            clearance = self._approach_margin(plan, now, motors, tracks, leads)
            if clearance >= .012:
                alternatives.append((clearance, -plan.duration, plan))
        if not alternatives:
            return False
        clearance, _, self.plan = max(alternatives, key=lambda candidate: candidate[:2])
        self._log(now, "safe pregrasp waypoint", "hold and direct approach forecast conflict", clearance)
        return True

    def _approach_margin(self, plan, now, motors, tracks, leads):
        return min(self._clearance(preview_joint_pose(plan, 0., motors.position, lead), None, motors, now,
                                   lead, tracks).nominal for lead in leads)

    def _joint_waypoints(self, joints, distance, *, combined=False):
        limits = self._geometry().limits
        for joint in (0, 1, 2, 6, 7, 8):
            for delta in (-distance, distance):
                waypoint = joints.copy()
                waypoint[joint] += delta
                yield np.clip(waypoint, *limits)
        if combined:
            for first, second in ((0, 1), (6, 7), (7, 8)):
                for da in (-distance, distance):
                    for db in (-distance, distance):
                        waypoint = joints.copy()
                        waypoint[[first, second]] += (da, db)
                        yield np.clip(waypoint, *limits)

    def _observe_standby(self, now, motors, tracks):
        if self.standby_maneuver is not None:
            start, plan = self.standby_maneuver
            elapsed = now - start
            if elapsed >= plan.duration + .10:
                self.standby_maneuver = None
                return False
            if now >= self.next_standby_review:
                self.next_standby_review = now + .048
                for lead in (.045, .095, .16):
                    q = preview_joint_pose(plan, elapsed, motors.position, lead)
                    motion = self._clearance(q, None, motors, now, lead, tracks)
                    if motion.nominal < .007:
                        hold = self._clearance(motors.position, None, motors, now, lead, tracks)
                        if hold.nominal >= max(.008, motion.nominal + .004):
                            self.standby_maneuver = None
                            self.target = motors.position.copy()
                            return False
            self.target = np.asarray(plan.at_time(min(elapsed, plan.duration))[0])
            step = now - self.guard_clock
            self.phase_start += step
            self.standby_time += step
            self.guard_clock = now
            self.guard_motors = motors
            return True
        if now < self.next_standby_review or self.standby_time > 1.9:
            return False
        self.next_standby_review = now + .060
        leads = (.08, .16, .24, .32, .40, .48, .56, .64, .72, .84, .96, 1.08)
        if all(self._clearance(motors.position, None, motors, now, lead, tracks).nominal > .015
               for lead in leads):
            return False
        candidates = []
        for waypoint in self._joint_waypoints(motors.position, .31, combined=True):
            try:
                plan = approach_segment(motors.position, motors.velocity, waypoint)
            except (RuntimeError, RuckigError):
                continue
            gap = self._approach_margin(plan, now, motors, tracks, leads)
            if gap >= .010:
                candidates.append((gap, -plan.duration, plan))
        if not candidates:
            return False
        gap, _, plan = max(candidates, key=lambda item: item[:2])
        self.standby_maneuver = now, plan
        self._log(now, "clear initial posture", "forecast obstacle through stationary arms", gap)
        return self._observe_standby(now, motors, tracks)

    def _pregrasp_path_clear(self, now, motors, tracks, horizon, elapsed):
        for lead in np.arange(.08, horizon + .001, .08):
            joints = preview_joint_pose(self.plan, elapsed, motors.position, lead)
            moving = self._clearance(joints, None, motors, now, lead, tracks)
            if moving.nominal >= .017:
                continue
            holding = self._clearance(motors.position, None, motors, now, lead, tracks)
            if holding.nominal > max(.014, moving.nominal + .006):
                return False
        return True

    def _pause_pregrasp(self, now, motors, tracks):
        if self.phase != "Move to pregrasp" or self.plan is None:
            return False
        if now >= self.approach_checked_until:
            self.approach_checked_until = now + .048
            self.approach_blocked = not self._pregrasp_path_clear(now, motors, tracks, .56, now - self.phase_start)
            if self.approach_blocked:
                self._log(now, "pause pregrasp", "measured obstacle approaches the joint trajectory")
        return self.approach_blocked

    def carry_plan_expired(self, now, motors):
        if not super().carry_plan_expired(now, motors):
            return False
        elapsed = now - self.plan_start
        if (self.phase != "Carry and avoid" or self.carry_profile != "short" or self.hold_start is not None
                or elapsed > self.scan_horizon - .13):
            return True
        if self.checked_carry_plan is self.plan and now < self.checked_carry_until:
            return False
        tracks = self._obstacle_tracks()
        measured_box = self.measured("box", now, .115)
        if measured_box is None or not tracks or any(now - track.samples[-1][0] > .18 for _, track in tracks):
            return True
        start = np.asarray(self.plan.at_time(min(elapsed, self.plan.duration))[0])
        correction = np.clip(measured_box.center - start[:3], -.025, .025)
        lead = .096
        if not self._segment_clear(self.plan, now, motors, tracks, correction, (.036, .066, lead), elapsed):
            return True
        pose, speed, acceleration = map(np.asarray, self.plan.at_time(min(elapsed + lead, self.plan.duration)))
        try:
            brake = trajectory(pose, speed, acceleration, pose + speed * .11, np.zeros(4), SPEED, ACCEL, JERK)
        except (RuntimeError, RuckigError):
            return True
        brake_samples = (0., brake.duration / 2., brake.duration, brake.duration + .08)
        if not self._segment_clear(brake, now + lead, motors, tracks, correction, brake_samples):
            return True
        self.checked_carry_plan, self.checked_carry_until = self.plan, now + .036
        self._dock_event(now, "carry continuation and braking verified")
        return False

    def transition(self, phase, now):
        if phase == "Align and lower" and self.phase == "Carry and avoid":
            self._discard_pending()
            self.next_dock_plan = now
            self.dock_started = now
            self.dock_clear_until = min(now + .06, self.plan_start + self.scan_horizon - .12)
        super().transition(phase, now)

    def carry(self, now, motors, box, tray):
        if self.phase == "Carry and avoid":
            self._review_carry_hold(now, motors, box)
            return super().carry(now, motors, box, tray)
        observation = self._dock_observation(now)
        stale_obstacle = any(now - track.samples[-1][0] > .26 for _, track in self._obstacle_tracks())
        if observation is None or stale_obstacle:
            self._abort_opening(now, "fresh observation required")
            self.stable_since = None
            self.brake(now, "stale visual observation")
            if self.visibility_loss_started is None:
                self.visibility_loss_started = now
            if not self.policy.recover_vision or now - self.visibility_loss_started > 1.25:
                return self.stop("visual observation unavailable", now)
        else:
            self.visibility_loss_started = None
            if self.phase == "Open grippers" and self._opening_outside_window(now, observation):
                self._abort_opening(now, "relative placement left tolerance", observation)
            if self.phase == "Open grippers" and self.hold_start is None:
                self._update_dock_grip(now, motors, observation)
                if self.phase == "Withdraw":
                    return
            if now >= self.next_dock_plan - 1e-8:
                self.next_dock_plan = now + .060
                if not self._plan_dock(now, motors, tray, observation) and now >= self.dock_clear_until - .06:
                    self.brake(now, "docking trajectory failed clearance or reachability")
            if self.phase == "Align and lower" and self.hold_start is None:
                self._update_dock_grip(now, motors, observation)
            elif self.hold_start is not None:
                self.stable_since = None
        budget = 24. if self.policy.flight_guard else 18.
        if self.policy.flight_guard and self.dock_started is not None:
            # Reserve time for closed-loop docking after a late but verified approach.
            budget = max(budget, min(27.0, self.dock_started - self.carry_started + 12.0))
        if now - self.carry_started > budget:
            self.stop("placement was not verified within the execution budget", now)
        if self.plan is not None and self.phase in ("Align and lower", "Open grippers"):
            pose = self.motion_state(now)[0]
            self.ik_command(pose + np.r_[self.trim, 0.], motors)

    def _review_carry_hold(self, now, motors, box):
        if (self.hold_start is None or self.backup_until > now or box is None or now < self.next_hold_review
                or now - self.hold_start[0] < .20):
            return
        self.next_hold_review = now + .16
        tracks = self._obstacle_tracks()
        pose = self.object_pose(box)
        if any(self._clearance(motors.position, pose, motors, now, lead, tracks).nominal < .029
               for lead in (.32, .52, .72, .92)):
            self._backup(now, motors, "forecast sweep through stationary pose")

    def _additional_backup_targets(self, start, now):
        if self.phase != "Carry and avoid" or self.hold_start is None or now - self.hold_start[0] < .32:
            return ()
        toward_pick = self.pick[:2] - start[:2]
        toward_pick /= max(np.linalg.norm(toward_pick), .001)
        candidates = [(toward_pick * .093, -.035, 0.), (toward_pick * .080, 0., 0.),
                      (np.array([-.067, -.051]), -.028, 0.), (np.array([.067, -.051]), -.028, 0.)]
        if start[2] - self.pick[2] > .165:
            candidates += [(-toward_pick * .051, -.056, 0.), (np.zeros(2), -.068, 0.),
                           (toward_pick * .043, -.039, -.18), (toward_pick * .043, -.039, .18)]
        return [("escape-from-sweep", start + [*shift, height, yaw]) for shift, height, yaw in candidates]

    def _dock_observation(self, now):
        box = self.measured("box", now, .115)
        if box is None or self.measured("tray", now, .115) is None:
            return None
        box_track = self.tracks["box"]
        _, box_yaw, box_velocity, _ = box_track.predict(now)
        _, next_box_yaw, _, _ = box_track.predict(now, .10)
        receiver, receiver_velocity = self.support_goal(now, 0.)
        next_receiver, _ = self.support_goal(now, .10)
        stamp = box_track.samples[-1][0]
        box_pose = self.object_pose(box)
        box_pose[:3] += box_velocity * min(now - stamp, .035)
        return DockObservation(box_pose, receiver, box_velocity, receiver_velocity,
                               angle_delta(next_receiver[3], receiver[3]) / .10,
                               angle_delta(next_box_yaw, box_yaw) / .10)

    def _dock_velocity(self, now, motors, tray, observation):
        receiver = observation.tray
        goal = receiver.copy()
        feedback = observation.box
        feedforward = observation.tray_velocity
        yaw_rate = observation.tray_yaw_rate
        if self.opening_offset is not None:
            goal = tray_pose(self.opening_offset, receiver)
            feedback = self.motion_state(now)[0]
        elif self.needs_regrip:
            goal = observation.box
            feedback = self._grasp_pose(motors, observation.box[3])
            feedforward = observation.box_velocity
            yaw_rate = observation.box_yaw_rate
        else:
            relative = observation.relative
            goal = tray_pose(self.release_target, receiver)
            lateral = np.linalg.norm(relative[:2])
            lateral_speed = np.linalg.norm(observation.box_velocity[:2] - observation.tray_velocity[:2])
            pose_room = np.clip((.035 - lateral) / .019, 0., 1.)
            yaw_room = np.clip((np.deg2rad(9.) - abs(relative[3])) / np.deg2rad(5.), 0., 1.)
            speed_room = np.clip((.095 - lateral_speed) / .047, 0., 1.)
            blend = min(pose_room, yaw_room, speed_room)
            guide_height = max(tray.guide_top + .016, receiver[2] + .018)
            goal[2] = (1. - blend) * guide_height + blend * (receiver[2] - .001)
        error = goal - feedback
        velocity = feedforward + np.array([4.3, 4.3, 5.2]) * error[:3]
        if self.opening_offset is None and not self.needs_regrip:
            velocity[:2] += .22 * (observation.tray_velocity[:2] - observation.box_velocity[:2])
        yaw_rate += 4.0 * angle_delta(goal[3], feedback[3])
        return np.clip(np.r_[velocity, yaw_rate], [-.114, -.114, -.072, -.42], [.114, .114, .055, .42])

    def _plan_dock(self, now, motors, tray, observation):
        desired = self._dock_velocity(now, motors, tray, observation)
        if self.hold_start is not None and np.linalg.norm(motors.velocity, ord=np.inf) < .12:
            start, speed, acceleration = self._start_state(motors, now)
        else:
            start, speed, acceleration = self.motion_state(now)
        alternatives = [("tray tracking", desired)]
        if self.opening_offset is None:
            relative = observation.relative
            if not self.needs_regrip and relative[2] > .024 and np.linalg.norm(relative[:2]) < .045:
                # Keep closing the vertical gap when lateral or yaw corrections make the full segment infeasible.
                lateral = observation.tray_velocity[:2] + np.clip(
                    desired[:2] - observation.tray_velocity[:2], -.021, .021)
                alternatives.append(("lower while following tray",
                                     np.r_[lateral, min(desired[2], -.035), np.clip(desired[3], -.14, .14)]))
            alternatives.append(("track at current height", np.r_[desired[:2], max(0., desired[2]), desired[3]]))
            if not self.needs_regrip and relative[2] < .055:
                alternatives.append(("rise while following tray", np.r_[desired[:2], .040, desired[3]]))
        tracks = self._obstacle_tracks()
        correction = np.clip(observation.box[:3] - start[:3], -.025, .025)
        checks = (.045, .10, .16, .22) if self.phase == "Open grippers" else (.045, .12, .21, .30)
        for route, velocity in alternatives:
            try:
                plan = velocity_segment(start, speed, acceleration, velocity)
            except (RuntimeError, RuckigError):
                continue
            if not self._segment_clear(plan, now, motors, tracks, correction, checks, extend=True):
                continue
            self.end_hold(now)
            self.route_name, self.plan, self.plan_start = route, plan, now
            self.dock_clear_until = now + .18
            return True
        return False

    def _segment_clear(self, plan, now, motors, tracks, correction, leads, elapsed=0., *, extend=False):
        kin = self._geometry()
        kin.set_joints(motors.position, motors.fingers)
        for lead in leads:
            at = elapsed + lead
            pose = np.asarray(plan.at_time(at if extend else min(at, plan.duration))[0])
            joints = kin.solve(pose + np.r_[self.trim, 0.], self.handles)
            if joints is None:
                return False
            if tracks:
                pose[:3] += correction * np.exp(-lead / .20)
                risk = self._clearance(joints, pose, motors, now, lead, tracks)
                if risk.nominal < .007 or risk.envelope < MARGIN:
                    return False
        return True

    def _opening_path_clear(self, now, motors, seated_offset):
        tracks = self._obstacle_tracks()
        if self._receiver_clearance(seated_offset) < .002:
            return False
        kin = self._geometry()
        kin.set_joints(motors.position, motors.fingers)
        yaw = self.motion_state(now)[0][3]
        for lead in (.14, .28, .44, .58):
            receiver, _ = self.support_goal(now, lead)
            pose = tray_pose(seated_offset, receiver)
            pose[3] = yaw + angle_delta(pose[3], yaw)
            joints = kin.solve(pose + np.r_[self.trim, 0.], self.handles)
            if joints is None:
                return False
            if tracks:
                risk = self._clearance(joints, pose, motors, now, lead, tracks)
                if risk.nominal < .016 or (lead <= .44 and risk.envelope < MARGIN):
                    return False
        return True

    def _receiver_clearance(self, offset):
        if not len(self.risk_samples):
            return .25
        centers = (self.risk_samples[:, :3] - offset[:3]) @ yaw_matrix(offset[3])
        return self._box_geometry_gap(centers, self.risk_samples[:, 3])

    def _payload_gap(self, spheres, pose):
        if not spheres:
            return .25
        centers = (np.asarray([center for _, center, _ in spheres]) - pose[:3]) @ yaw_matrix(pose[3])
        radii = np.array([radius + .003 for _, _, radius in spheres])
        return self._box_geometry_gap(centers, radii)

    def _box_geometry_gap(self, centers, radii):
        half = self.dimensions / 2.
        core = np.maximum(np.abs(centers - [0., 0., half[2]]) - half, 0.)
        gap = np.min(np.linalg.norm(core, axis=1) - radii)
        for handle in self.handles:
            # Include the visually located handle and the two supports back to the box wall.
            extension = (abs(handle[0]) - half[0]) / 2.
            center = handle - [np.copysign(extension, handle[0]), 0., 0.]
            extent = [abs(extension) + .006, half[1] * .64, .007]
            outside = np.maximum(np.abs(centers - center) - extent, 0.)
            gap = min(gap, np.min(np.linalg.norm(outside, axis=1) - radii))
        return float(gap)

    def _review_receiver(self, now, tracks):
        if now < self.next_receiver_review or self.measured("tray", now, .12) is None:
            return
        self.next_receiver_review = now + .084
        receiver, _ = self.support_goal(now, 0.)
        centers = []
        for _, track in tracks:
            if now - track.samples[-1][0] <= .12:
                point, _, _, _ = track.predict(now)
                radius = track.samples[-1][1].radius
                if np.linalg.norm(point[:2] - receiver[:2]) < .32:
                    centers.append(np.r_[point, radius + .003])
        self.receiver_history.append((now, receiver[:3].copy(), centers))
        while self.receiver_history and now - self.receiver_history[0][0] > 8.0:
            self.receiver_history.popleft()
        world = np.asarray([point for _, _, points in self.receiver_history for point in points]).reshape(-1, 4)
        if len(world):
            receivers = np.asarray([pose for _, pose, _ in self.receiver_history])
            lower = receivers.min(axis=0) - [.024, .012, 0.]
            upper = receivers.max(axis=0) + [.024, .012, 0.]
            occupancy = []
            for lead in (0., .65, 1.4, 2.35, 3.4):
                future, _ = self.support_goal(now, lead)
                position = np.clip(future[:3], lower, upper)
                relative = (world[:, :3] - position) @ yaw_matrix(future[3])
                occupancy.append(np.column_stack((relative, world[:, 3])))
            self.risk_samples = np.concatenate(occupancy)
        else:
            self.risk_samples = world
        if self.dimensions is None or self.phase not in ("Carry and avoid", "Align and lower"):
            return
        centered = np.zeros(4)
        if self._receiver_clearance(centered) >= .008:
            self.release_target = centered
            return
        options = [np.r_[x, y, 0., 0.] for x, y in
                   ((0., 0.), (0., .006), (0., -.006), (.006, 0.), (-.006, 0.),
                    (.005, .005), (-.005, .005), (.005, -.005), (-.005, -.005))]
        self.release_target = max(options, key=lambda offset: self._receiver_clearance(offset) - .20 * np.linalg.norm(offset))

    def _update_dock_grip(self, now, motors, observation):
        if self.needs_regrip:
            self._regrip(now, motors, observation)
            return
        if self.phase == "Align and lower":
            self.grip = self.hold_grip
            if self.ready(observation.seated(), now, .11) and now >= self.next_open_preview:
                self.next_open_preview = now + .048
                arm_offset = relative_pose(self.motion_state(now)[0], observation.tray)
                if self._opening_path_clear(now, motors, observation.relative):
                    self.opening_offset = arm_offset
                    self.opening_mismatch_since = None
                    self.next_dock_plan = now
                    self._dock_event(now, "relative placement ready", observation)
                    self.transition("Open grippers", now)
                else:
                    self._dock_event(now, "opening deferred for clearance", observation)
            return
        elapsed = now - self.phase_start
        self.grip = self.hold_grip + (self.open_grip - self.hold_grip) * min(elapsed / .40, 1.)
        jaws_clear = min(motors.fingers[[0, 2]]) > .024
        if self.ready(elapsed >= .40 and jaws_clear and observation.seated(opening=True), now, .10):
            pose = self.motion_state(now)[0] + np.r_[self.trim, 0.]
            self.withdraw_frame = relative_pose(pose, observation.tray)
            self.release_s = now
            self.transition("Withdraw", now)
        elif elapsed > 1.0:
            self._abort_opening(now, "relative placement did not settle after opening", observation)

    def _opening_outside_window(self, now, observation):
        relative = observation.relative
        drift = observation.box_velocity - observation.tray_velocity
        lateral = np.linalg.norm(relative[:2])
        if lateral > .018 or abs(relative[2]) > .012:
            return True
        outside = (lateral > .014 or abs(relative[2]) > .008 or abs(relative[3]) > np.deg2rad(5.)
                   or np.linalg.norm(drift[:2]) > .065 or abs(drift[2]) > .040)
        if not outside:
            self.opening_mismatch_since = None
            return False
        if self.opening_mismatch_since is None:
            self.opening_mismatch_since = now
        return now - self.opening_mismatch_since >= .07

    def _abort_opening(self, now, reason, observation=None):
        if self.phase == "Open grippers":
            self._dock_event(now, reason, observation)
            self.needs_regrip = self.grip > self.hold_grip + .002
            motors = self.guard_motors
            if self.needs_regrip and motors is not None:
                box = self.measured("box", now, .10)
                if box is not None and self._can_capture(motors, self.object_pose(box)):
                    self.grip = self.hold_grip
            self.opening_offset = None
            self.next_dock_plan = now
            self.transition("Align and lower", now)

    def _grasp_pose(self, motors, yaw):
        kin = self._geometry()
        kin.set_joints(motors.position, motors.fingers)
        return retained_pose(kin.tool_centers(), self.handles, yaw)

    def _can_capture(self, motors, box_pose):
        error = self._grasp_pose(motors, box_pose[3]) - box_pose
        return np.linalg.norm(error[:3]) < .016 and abs(angle_delta(error[3], 0.)) < np.deg2rad(7.)

    def _regrip(self, now, motors, observation):
        if self._can_capture(motors, observation.box):
            self.grip = self.hold_grip
            if max(motors.fingers[[0, 2]]) < .018 and self.grip_confirmed(motors):
                self.needs_regrip = False
                self._dock_event(now, "grasp verified after interruption", observation)
        elif abs(observation.relative[2]) < .012 and np.linalg.norm(observation.relative[:2]) < .032:
            self.grip = self.open_grip
        else:
            self.stop("payload moved outside gripper capture after protection", now)

    def _commit_backup(self, action, plan, profile, now, reason):
        self._abort_opening(now, "release interrupted by protection")
        super()._commit_backup(action, plan, profile, now, reason)

    def _hold_measured(self, now, motors):
        self._abort_opening(now, "release interrupted by hold")
        super()._hold_measured(now, motors)

    def command(self, now, motors):
        tracks = self._obstacle_tracks()
        if tracks:
            if self.phase == "Observe" and self._observe_standby(now, motors, tracks):
                return self.target, self.grip
            self._review_receiver(now, tracks)
            if self._pause_pregrasp(now, motors, tracks):
                self.phase_start += now - self.guard_clock
                self.guard_clock = now
                self.guard_motors = motors
                self.target = motors.position.copy()
                return self.target, self.grip
        if self.phase == "Withdraw" and not tracks:
            self._withdraw(now, motors, now - self.guard_clock)
            self.guard_clock = now
            return self.target, self.grip
        released = self.release_s is not None
        target = super().command(now, motors)
        if not released and self.release_s is not None:
            self._dock_event(now, "release verified", self._dock_observation(now))
        return target

    def _withdraw(self, now, motors, step):
        if now - self.release_s > 3.5:
            return self.stop("placement could not be confirmed after withdrawal", now)
        if self.measured("tray", now, .15) is None:
            self.phase_start += step
            return
        elapsed = now - self.phase_start
        receiver, _ = self.support_goal(now, .055)
        goal = tray_pose(self.withdraw_frame, receiver)
        backoff = self.backoff * min(1., elapsed / .55)
        goal[2] += .004 + .095 * np.clip((elapsed - .62) / .80, 0., 1.)
        if self.ik_command(goal, motors, backoff) and elapsed >= 1.48:
            observation = self._dock_observation(now)
            if observation is not None and observation.seated(opening=True, xy_limit=.012):
                self._dock_event(now, "placement verified after withdrawal", observation)
                self.transition("Complete", now)
