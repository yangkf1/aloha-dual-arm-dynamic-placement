"""Dual-arm controller driven by measured geometry and motor feedback."""

from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass
from time import perf_counter
from pathlib import Path

import mujoco as mj
import numpy as np
from ruckig import InputParameter, Result, Ruckig, Trajectory

from check_workspace import ARMS, Arm, yaw_matrix
from visual_perception import OBSTACLE_COLORS, Track, angle_delta


@dataclass(frozen=True)
class Motors:
    position: np.ndarray
    velocity: np.ndarray
    fingers: np.ndarray
    grip_effort: np.ndarray


@dataclass(frozen=True)
class Policy:
    trim: bool = True
    grip: str = "adaptive"
    freeze_target: bool = False
    recover_vision: bool = True
    detour: bool = True
    fixed_approach: bool = False
    elevated_carry: bool = False
    low_clearance: bool = False
    flight_guard: bool = False


class Kinematics:
    """Build the robot query model independently of the scene being evaluated."""

    def __init__(self):
        self.ik_max_iterations = 150
        path = Path(__file__).resolve().parents[1] / "transfer_project/ALOHA/aloha.xml"
        spec = mj.MjSpec.from_file(str(path))
        for name in OBSTACLE_COLORS:
            body = spec.worldbody.add_body(name=f"query_{name}", mocap=True)
            body.add_geom(name=name, type=mj.mjtGeom.mjGEOM_SPHERE, size=[.025, 0, 0],
                          contype=0, conaffinity=0)
        self.model = spec.compile()
        self.data = mj.MjData(self.model)
        mj.mj_resetDataKeyframe(self.model, self.data, 0)
        mj.mj_forward(self.model, self.data)
        self.arms = [Arm(self.model, self.data, side) for side in ARMS]
        self.qpos = np.concatenate([arm.qpos for arm in self.arms])
        self.fingers = np.concatenate([arm.fingers for arm in self.arms])
        model = self.model
        self.links = np.flatnonzero((model.geom_contype != 0) & (model.geom_bodyid != 0))
        self.limits = np.vstack([np.concatenate([arm.lower for arm in self.arms]),
                                 np.concatenate([arm.upper for arm in self.arms])])
        self.spheres = {name: (model.geom(name).id, model.body(f"query_{name}").mocapid.item())
                        for name in OBSTACLE_COLORS}
        mocaps = model.body_mocapid[model.geom_bodyid]
        assert {model.body(i).name.split("/")[0] for i in range(1, model.nbody)
                if model.body_mocapid[i] < 0} <= set(ARMS)
        assert not any(mocaps[self.links] >= 0)

    def set_joints(self, position, fingers):
        self.data.qpos[self.qpos] = position
        self.data.qpos[self.fingers] = fingers

    def tool_centers(self):
        mj.mj_kinematics(self.model, self.data)
        return np.array([self.data.site_xpos[arm.site] + self.data.site_xmat[arm.site].reshape(3, 3) @ arm.offset
                         for arm in self.arms])

    def solve(self, pose, handles, backoff=0.):
        model, data = self.model, self.data
        rotation = yaw_matrix(pose[3])
        for arm, offset in zip(self.arms, handles, strict=True):
            p, a = arm.solve(model, data, pose[:3] + rotation @ offset, pose[3], backoff, arm.sign,
                             .0004, np.deg2rad(.35), max_iterations=self.ik_max_iterations)
            if p > .002 or a > np.deg2rad(2.):
                return None
        return data.qpos[self.qpos].copy()

    def arm_clearance(self, spheres):
        model, data = self.model, self.data
        for name, center, radius in spheres:
            geom, mocap = self.spheres[name]
            data.mocap_pos[mocap] = center
            model.geom_size[geom, 0] = radius
        mj.mj_kinematics(model, data)
        clearance = .25
        for name, center, radius in spheres:
            geom, _ = self.spheres[name]
            bounds = np.linalg.norm(data.geom_xpos[self.links] - center, axis=1) - model.geom_rbound[self.links] - radius
            for link in self.links[bounds < .045]:
                clearance = min(clearance, mj.mj_geomDistance(model, data, int(link), geom, .045, None))
        return clearance


def trajectory(start, velocity, acceleration, target, target_velocity, speed, accel, jerk):
    dims = len(start)
    parameters = InputParameter(dims)
    parameters.current_position = start.tolist()
    parameters.current_velocity = velocity.tolist()
    parameters.current_acceleration = acceleration.tolist()
    parameters.target_position = target.tolist()
    parameters.target_velocity = target_velocity.tolist()
    parameters.max_velocity = list(speed)
    parameters.max_acceleration = list(accel)
    parameters.max_jerk = list(jerk)
    curve = Trajectory(dims)
    if Ruckig(dims).calculate(parameters, curve) == Result.Error:
        raise RuntimeError("Ruckig could not compute a valid trajectory")
    return curve


def sphere_box_distance(sphere, box_pose, dimensions):
    center, radius = sphere
    local = (center - box_pose[:3]) @ yaw_matrix(box_pose[3]) - [0., 0., dimensions[2] / 2]
    outside = np.maximum(np.abs(local) - dimensions / 2, 0.)
    return np.linalg.norm(outside) - radius


class Controller:
    """Receives measurements through observe() and motor data through command()."""

    open_grip = .030
    close_grip = .005
    backoff = .040
    scan_horizon = .40
    guide_yellow_target = True
    yellow_height_clears_corridor = True

    def __init__(self, initial, policy):
        self.policy = policy
        self.scan_horizon = .48 if policy.flight_guard else self.scan_horizon
        self.plan_interval_s = .132 if policy.flight_guard else .096
        self.plan_lead_s = .096 if policy.flight_guard else .048
        self.kin = Kinematics()
        self.tracks = {name: Track() for name in ("box", "tray", *OBSTACLE_COLORS)}
        self.phase = "Observe"
        self.phase_start = 0.
        self.failure = None
        self.release_s = None
        self.target = initial.position.copy()
        self.grip = self.open_grip
        self.hold_grip = .001 if policy.grip == "strong" else self.close_grip
        self.pick = self.handles = self.dimensions = self.frozen_tray = None
        self.plan = None
        self.plan_start = 0.
        self.reference = self.velocity = self.acceleration = None
        self.next_plan = 0.
        self.events, self.decisions = [], []
        self.route_name = "none"
        self.stable_since = None
        self.trim = np.zeros(3)
        self.carry_started = None
        self.withdraw_offset = np.zeros(3)
        self.withdraw_yaw = 0.
        self.withdraw_follows_motion = False
        self.hold_start = None
        self.holds = []
        self.retreat_started = False
        self.observed_box = None
        self.visibility_loss_started = None
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.planning_kin = Kinematics()
        self.pending = None
        self.deadline_misses = 0
        self.planning_ms = []

    def close(self):
        self.executor.shutdown(cancel_futures=True)

    def transition(self, phase, time):
        self.phase, self.phase_start = phase, time
        self.stable_since = None
        self.events.append({"time_s": time, "phase": phase})
        if phase == "Carry and avoid":
            self.carry_started = time
        elif phase == "Withdraw":
            self.end_hold(time)

    def stop(self, reason, time):
        self.failure = reason
        self.end_hold(time)
        self.transition("Protected stop", time)

    def observe(self, time, values):
        self.observed_box = values.get("box")
        for key, item in values.items():
            self.tracks[key].add(time, item)

    def measured(self, name, now, max_age=.19):
        samples = self.tracks[name].samples
        return samples[-1][1] if samples and now - samples[-1][0] <= max_age else None

    def object_pose(self, item):
        return np.r_[item.center, item.yaw]

    def support_goal(self, time, lead):
        if self.frozen_tray is not None and self.policy.freeze_target:
            center, yaw = self.frozen_tray.center.copy(), self.frozen_tray.yaw
            speed = np.zeros(3)
        else:
            center, yaw, speed, _ = self.tracks["tray"].predict(time, lead)
        return np.r_[center, yaw], speed

    def grip_confirmed(self, motors):
        return bool(np.all(motors.fingers[[0, 2]] > self.grip + .0007))

    def ik_command(self, pose, motors, backoff=0.):
        self.kin.set_joints(self.target, motors.fingers)
        target = self.kin.solve(pose, self.handles, backoff)
        if target is not None:
            self.target = target
        return target is not None

    def ready(self, condition, now, duration):
        self.stable_since = (now if self.stable_since is None else self.stable_since) if condition else None
        return self.stable_since is not None and now - self.stable_since >= duration

    def approach(self, time, motors, box, tray):
        elapsed = time - self.phase_start
        if self.phase == "Observe":
            if box is not None and tray is not None and elapsed > .35:
                self.pick = self.object_pose(box)
                self.handles = box.handles
                self.dimensions = box.size
                self.frozen_tray = tray
                high = self.pick + [0., 0., .083, 0.]
                if not self.ik_command(high, motors, self.backoff):
                    return self.stop("visually located pregrasp is outside the reachable workspace", time)
                self.plan = trajectory(motors.position, np.zeros(12), np.zeros(12), self.target, np.zeros(12),
                                       [.70] * 12, [2.50] * 12, [12.] * 12)
                self.transition("Move to pregrasp", time)
            elif elapsed > 2.5:
                self.stop("box or tray geometry unavailable from the cameras", time)
            return
        if self.phase == "Move to pregrasp":
            self.target = np.array(self.plan.at_time(min(elapsed, self.plan.duration))[0])
            if elapsed > self.plan.duration + .20:
                self.transition("Descend outside box", time)
            return
        if self.phase in ("Descend outside box", "Align to visual handles"):
            if box is None:
                if elapsed > 2.0:
                    self.stop("visual handle observation expired", time)
                return
            current = self.object_pose(box)
            if self.phase == "Descend outside box":
                fraction = min(elapsed / 1.20, 1.)
                current[2] += .083 * (1. - fraction)
                self.ik_command(current, motors, self.backoff)
                if elapsed > 1.30:
                    self.transition("Align to visual handles", time)
            else:
                self.ik_command(current, motors, self.backoff * max(0., 1. - elapsed / .75))
                if elapsed > .91:
                    self.grip = self.hold_grip
                    self.transition("Confirm grasp from motors", time)
            return
        if self.phase == "Confirm grasp from motors":
            if self.ready(self.grip_confirmed(motors), time, .20) and box is not None:
                self.pick = self.object_pose(box)
                self.transition("Lift", time)
            elif elapsed > 1.1:
                self.stop("jaw encoders did not confirm a bilateral grasp", time)
            return
        lift = min(elapsed / 1.65, 1.) * .112
        self.ik_command(self.pick + [0., 0., lift, 0.], motors)
        if elapsed >= 1.75:
            if box is None or box.center[2] - self.pick[2] < .070 or not self.grip_confirmed(motors):
                return self.stop("vision and jaw encoders did not confirm a retained lift", time)
            self.reference = self.pick + [0., 0., lift, 0.]
            self.velocity = self.acceleration = np.zeros(4)
            self.plan = None
            self.transition("Carry and avoid", time)

    def spheres(self, time, horizon, fresh_only=False):
        result = []
        for name in OBSTACLE_COLORS:
            track = self.tracks[name]
            if not track.samples or (fresh_only and time - track.samples[-1][0] > .26):
                continue
            center, _, _, spread = track.predict(time, horizon)
            radius = track.samples[-1][1].radius + spread
            result.append((name, center, radius))
        return result

    def collision_margin(self, pose, target, motors, time, horizon, *, fresh_only=False):
        spheres = self.spheres(time, horizon, fresh_only)
        if not spheres:
            return .25
        margin = min(sphere_box_distance((center, radius), pose, self.dimensions + [.006, .006, .006])
                     for _, center, radius in spheres)
        self.kin.set_joints(target, motors.fingers)
        return min(margin, self.kin.arm_clearance(spheres))

    def motion_state(self, time):
        if self.plan is None:
            return self.reference, self.velocity, self.acceleration
        end = min(self.plan.duration, max(0., time - self.plan_start))
        return tuple(np.asarray(value) for value in self.plan.at_time(end))

    def score(self, action, trim, goal, target_speed, motors, time):
        tag, target = action
        start, speed, accel = self.motion_state(time)
        profile = trajectory(start, speed, accel, target, target_speed,
                             [.125, .125, .085, .50], [.65, .65, .42, 2.5], [5., 5., 3.5, 15.])
        horizon = min(self.scan_horizon, profile.duration)
        checked = (.038, .105, .235, self.scan_horizon) if self.aerial_traffic else (
            .105, .235, self.scan_horizon)
        measured_error = np.zeros(3)
        if self.observed_box is not None and self.aerial_traffic:
            measured_error = np.clip(self.observed_box.center - self.motion_state(time)[0][:3], -.022, .022)
        margin = .25
        self.kin.set_joints(self.target, motors.fingers)
        for delta in checked:
            at = min(horizon, delta)
            pose = np.asarray(profile.at_time(at)[0])
            if self.policy.low_clearance and pose[2] > self.pick[2] + .151:
                return None, "task clearance ceiling", None
            actual = pose.copy()
            actual[:3] += measured_error * np.exp(-at / .24)
            if (self.aerial_traffic and self.policy.detour and self.phase == "Carry and avoid"
                    and at >= .20 and self.closes_yellow_corridor(actual, start, time, at)):
                return None, "yellow lateral clearance", None
            joints = self.kin.solve(pose + np.r_[trim, 0.], self.handles)
            if joints is None:
                return None, "unreachable", None
            margin = min(margin, self.collision_margin(actual, joints, motors, time, at))
            if margin < .006:
                return None, "predicted clearance", margin
        end = np.asarray(profile.at_time(horizon)[0])
        remaining = float(np.linalg.norm(goal[:3] - end[:3]))
        budget = self.scan_horizon if self.policy.flight_guard else horizon
        time_to_go = budget + remaining / .105
        switch_cost = .035 if self.route_name not in (tag, "none", "brake") else 0.
        cost = time_to_go + .30 * np.linalg.norm(end[:3] - start[:3]) + .08 * abs(angle_delta(goal[3], end[3]))
        cost += .14 * max(0., 1. - margin / .025)**2 + switch_cost
        return (float(cost), tag, profile, remaining, float(time_to_go)), "", margin

    def select_motion(self, goal, tracking_speed, motors, time, *, deadline=float("inf")):
        start, speed, _ = self.motion_state(time)
        distance = goal[:2] - start[:2]
        length = np.linalg.norm(distance)
        direction = distance / max(length, 1e-9)
        lateral = np.array([-direction[1], direction[0]])
        actions = [("direct", goal.copy())]
        obstacles = any(self.tracks[name].samples for name in OBSTACLE_COLORS)
        if self.policy.detour and obstacles and self.phase == "Carry and avoid":
            if self.aerial_traffic:
                if self.measured("yellow", time, .18) is not None and abs(goal[0] - start[0]) > .018:
                    lateral_only = start.copy()
                    lateral_only[0] = goal[0]
                    lateral_only[2] = max(start[2], goal[2])
                    actions.append(("lateral clearance", lateral_only))
                above = start.copy()
                above[2] = max(goal[2], min(start[2] + .090, self.pick[2] + .222))
                if above[2] - start[2] >= .012:
                    actions.append(("vertical clearance", above))
                if start[2] - goal[2] > .038:
                    lower = start.copy()
                    lower[2] -= .052
                    lower[:2] += direction * min(.048, length)
                    actions.append(("lower while advancing", lower))
                for direction_sign, tag in ((-1, "safe left"), (1, "safe right")):
                    side = above.copy()
                    side[:2] += lateral * direction_sign * .040
                    actions.append((tag, side))
            for tag, shift, rise in (("rise", 0., .068), ("rise-left", .045, .068), ("rise-right", -.045, .068),
                                      ("left", .070, .015), ("right", -.070, .015)):
                waypoint = start.copy()
                waypoint[:2] += direction * min(.10 if rise < .04 else .064, length) + lateral * shift
                waypoint[2] = max(goal[2], start[2] + min(rise, max(0., goal[2] + .095 - start[2])))
                actions.append((tag, waypoint))
        results = []
        found_feasible = False
        for action in actions:
            if found_feasible and perf_counter() >= deadline:
                break
            target_v = np.r_[np.clip(tracking_speed, -.048, .048), 0.] if action[0] == "direct" else np.zeros(4)
            if not np.isfinite(target_v).all():
                target_v[:] = 0.
            scored, reason, margin = self.score(action, self.trim, goal, target_v, motors, time)
            results.append((action[0], scored, reason, margin))
            found_feasible = found_feasible or scored is not None
        if self.policy.detour and obstacles and self.phase == "Carry and avoid" and not found_feasible:
            for action in self.detour_search(start, goal, time, deadline=deadline):
                if perf_counter() >= deadline:
                    break
                scored, reason, margin = self.score(action, self.trim, goal, np.zeros(4), motors, time)
                results.append((action[0], scored, reason, margin))
        feasible = [scored for _, scored, _, _ in results if scored is not None]
        selected = min(feasible, key=lambda item: (item[0], item[1]), default=None)
        for action, scored, reason, margin in results:
            self.decisions.append({"time_s": round(time, 6), "reason": self.phase, "candidate": action,
                                   "feasible": scored is not None, "selected": scored is not None and scored is selected,
                                   "cost_s": None if scored is None else scored[0],
                                   "remaining_mm": None if scored is None else 1000 * scored[3],
                                   "remaining_s": None if scored is None else scored[4],
                                   "min_margin_mm": None if margin is None else 1000 * margin,
                                   "rejection": reason})
        return selected

    def detour_search(self, start, goal, time, *, deadline=float("inf")):
        """Bounded RRT* search in observed box space, followed by timed checks."""
        random = np.random.default_rng(int(round(time * 1000)))
        nodes, parents, costs = [start[:3]], [None], [0.]
        low = np.minimum(start[:3], goal[:3]) - [.085, .040, 0.]
        high = np.maximum(start[:3], goal[:3]) + [.085, .040, .110]

        def clear(a, b, arrival):
            distance = np.linalg.norm(b - a)
            for fraction in (.35, .70, 1.):
                point = a + fraction * (b - a)
                lead = min(self.scan_horizon, (arrival + fraction * distance) / .10)
                pose = np.r_[point, start[3]]
                for _, center, radius in self.spheres(time, lead):
                    if sphere_box_distance((center, radius), pose, self.dimensions) < .012:
                        return False
            return True

        for index in range(22):
            if perf_counter() >= deadline:
                break
            sample = goal[:3] if index % 4 == 0 else random.uniform(low, high)
            closest = min(range(len(nodes)), key=lambda i: np.linalg.norm(nodes[i] - sample))
            direction = sample - nodes[closest]
            point = nodes[closest] + direction * min(1., .050 / max(np.linalg.norm(direction), 1e-7))
            neighbors = [(costs[i] + np.linalg.norm(node - point), i)
                         for i, node in enumerate(nodes) if np.linalg.norm(node - point) < .08]
            for cost, parent in sorted(neighbors):
                if clear(nodes[parent], point, costs[parent]):
                    break
            else:
                continue
            new = len(nodes)
            nodes.append(point)
            parents.append(parent)
            costs.append(cost)
            for _, i in neighbors:
                improved = cost + np.linalg.norm(nodes[i] - point)
                if i > 0 and improved < costs[i] and clear(point, nodes[i], cost):
                    previous = costs[i]
                    parents[i] = new
                    costs[i] = improved
                    frontier = [i]
                    while frontier:
                        p = frontier.pop()
                        for child, origin in enumerate(parents):
                            if origin == p:
                                costs[child] += improved - previous
                                frontier.append(child)
        ranked = sorted(range(1, len(nodes)), key=lambda i: costs[i] + np.linalg.norm(nodes[i] - goal[:3]))
        outgoing = []
        for node in ranked[:12]:
            if perf_counter() >= deadline:
                break
            while parents[node] != 0:
                node = parents[node]
            if node in outgoing:
                continue
            outgoing.append(node)
            if len(outgoing) > 4:
                break
            yield f"rrt-star-{node}", np.r_[nodes[node], goal[3]]

    def start_search(self, goal, velocity, motors, now):
        snapshot = copy(self)
        snapshot.kin = self.planning_kin
        snapshot.tracks = {name: copy(track) for name, track in self.tracks.items()}
        for name, track in snapshot.tracks.items():
            track.samples = copy(self.tracks[name].samples)
        snapshot.trim = self.trim.copy()
        snapshot.target = self.target.copy()
        snapshot.decisions = []
        activation = round(now + self.plan_lead_s, 6)

        def search():
            begin = perf_counter()
            chosen = snapshot.select_motion(goal, velocity, motors, activation)
            return chosen, snapshot.decisions, 1000 * (perf_counter() - begin)

        self.pending = activation, self.executor.submit(search)

    def adopt_search(self, now):
        if self.pending is None or now < self.pending[0] - 1e-8:
            return
        activation, future = self.pending
        self.pending = None
        if not future.done():
            self.deadline_misses += 1
            future.cancel()
            return
        selected, decisions, duration = future.result()
        self.decisions.extend(decisions)
        self.planning_ms.append(duration)
        if selected is None:
            self.brake(now, "predicted clearance or reachability")
        else:
            self.end_hold(now)
            self.route_name, self.plan, self.plan_start = selected[1], selected[2], activation

    def brake(self, now, reason):
        if self.hold_start is None:
            self.hold_start = (now, reason)
            position, speed, accel = self.motion_state(now)
            target = position + speed * .11
            self.plan = trajectory(position, speed, accel, target, np.zeros(4),
                                   [.125, .125, .085, .50], [.65, .65, .42, 2.5], [5., 5., 3.5, 15.])
            self.plan_start, self.route_name = now, "brake"

    def end_hold(self, now):
        if self.hold_start is not None:
            stamp, reason = self.hold_start
            self.holds.append({"start_s": stamp, "duration_s": now - stamp, "reason": reason})
            self.hold_start = None
            self.retreat_started = False

    def retreat_from_lost_obstacle(self, now, motors):
        start, speed, accel = self.motion_state(now)
        backward = self.pick[:2] - start[:2]
        backward *= min(1., .095 / max(np.linalg.norm(backward), 1e-7))
        target = start + [*backward, .060, 0.]
        if self.policy.flight_guard:
            target[2] = min(target[2], max(start[2], self.pick[2] + .222))
        candidate = trajectory(start, speed, accel, target, np.zeros(4),
                               [.125, .125, .085, .50], [.65, .65, .42, 2.5], [5., 5., 3.5, 15.])
        self.kin.set_joints(self.target, motors.fingers)
        for lead in np.linspace(0., candidate.duration, 6):
            pose = np.array(candidate.at_time(lead)[0])
            joints = self.kin.solve(pose + np.r_[self.trim, 0.], self.handles)
            if joints is None or self.collision_margin(
                pose, joints, motors, now, min(.10, lead), fresh_only=True
            ) < .006:
                return
        self.plan, self.plan_start, self.route_name = candidate, now, "retreat"
        self.retreat_started = True

    @property
    def aerial_traffic(self):
        return self.policy.flight_guard and any(self.tracks[name].samples for name in OBSTACLE_COLORS)

    def closes_yellow_corridor(self, pose, start, now, lead):
        obstacle = self.measured("yellow", now, .18)
        if obstacle is None:
            return False
        center, _, _, uncertainty = self.tracks["yellow"].predict(now, lead)
        if self.yellow_height_clears_corridor and center[2] + obstacle.radius + uncertainty + .018 < pose[2]:
            return False
        gap_y = self.dimensions[1] * .63 + obstacle.radius + .073
        if abs(center[1] - pose[1]) >= gap_y:
            return False
        width = self.dimensions[0] * .56 + obstacle.radius + min(uncertainty, .025) + .026
        if abs(center[0] - pose[0]) >= width:
            return False
        return (pose[1] >= start[1] + .007
                or abs(center[0] - pose[0]) + .003 < abs(center[0] - start[0]))

    def guide_around_aerial_traffic(self, now, box, goal):
        """Slow the forward approach while the load is below an observed ball's top."""
        for name in OBSTACLE_COLORS:
            obstacle = self.measured(name, now, .14)
            if obstacle is None:
                continue
            if name == "yellow":
                if not self.guide_yellow_target:
                    continue
                # While the load passes a visible lateral obstacle, preserve room to
                # either climb or slow down. Its future altitude is uncertain.
                track = self.tracks[name]
                center, _, _, uncertainty = track.predict(now, .22)
                if center[2] + obstacle.radius + uncertainty + .018 < box.center[2]:
                    continue
                gap_y = min(.25, self.dimensions[1] * .61 + obstacle.radius + .060)
                if center[1] - .24 < box.center[1] < center[1] + gap_y:
                    width = self.dimensions[0] * .56 + obstacle.radius + uncertainty + .024
                    # Choose the side away from the observed center relative to the pick-to-tray line.
                    side = np.sign(center[0] - (self.pick[0] + goal[0]) / 2.)
                    if side >= 0.:
                        goal[0] = min(goal[0], center[0] - width)
                    else:
                        goal[0] = max(goal[0], center[0] + width)
                continue
            lateral_reach = self.dimensions[0] * .55 + obstacle.radius + .036
            if abs(obstacle.center[0] - box.center[0]) > lateral_reach:
                continue
            if not box.center[1] - .022 < obstacle.center[1] < box.center[1] + .23:
                continue
            upper = obstacle.center[2] + obstacle.radius
            goal[2] = max(goal[2], min(self.pick[2] + .214, upper + .030))
            if box.center[2] < upper + .017:
                approach_limit = obstacle.center[1] - self.dimensions[1] * .51 - obstacle.radius - .056
                goal[1] = min(goal[1], max(box.center[1] + .012, approach_limit))

    def carry_plan_expired(self, now, motors):
        reserve = .25 if self.policy.flight_guard else self.scan_horizon - .21
        return (self.plan is not None and self.route_name not in ("brake", "retreat")
                and now - self.plan_start > self.scan_horizon - reserve)

    def carry(self, now, motors, box, tray):
        phase = self.phase
        elapsed = now - self.phase_start
        lost_obstacle = any(self.tracks[name].samples and self.measured(name, now, .26) is None
                            for name in OBSTACLE_COLORS)
        if box is None or tray is None or lost_obstacle:
            if self.pending is not None:
                self.pending[1].cancel()
                self.pending = None
            self.brake(now, "stale visual observation")
            if (lost_obstacle and box is not None and tray is not None and not self.retreat_started
                    and now - self.hold_start[0] > .32):
                self.retreat_from_lost_obstacle(now, motors)
            if self.visibility_loss_started is None:
                self.visibility_loss_started = now
            loss_start = self.visibility_loss_started if self.policy.flight_guard else self.hold_start[0]
            if not self.policy.recover_vision or now - loss_start > 1.25:
                return self.stop("visual observation unavailable", now)
        else:
            self.visibility_loss_started = None
            self.adopt_search(now)
            goal, speed = self.support_goal(now, .14 if phase == "Carry and avoid" else .055)
            live_goal, _ = self.support_goal(now, 0.)
            error = np.linalg.norm(box.center[:2] - live_goal[:2])
            yaw_error = abs(angle_delta(goal[3], box.yaw))
            goal[3] = self.reference[3] + angle_delta(goal[3], self.reference[3])
            height = goal[2]
            capture_speed = np.linalg.norm(speed[:2])
            aligned = error < .010 and yaw_error < np.deg2rad(4.5) and capture_speed < .065
            if self.policy.fixed_approach and self.phase != "Carry and avoid":
                self.trim[:] = 0.
            elif self.policy.trim and self.plan is not None:
                reference = self.motion_state(now)[0]
                needed = np.clip(reference[:3] - box.center, -.012, .012)
                self.trim += np.clip(needed - self.trim, -.0003, .0003)
            if self.policy.grip == "adaptive" and not self.grip_confirmed(motors):
                self.hold_grip = self.grip = max(.001, self.grip - .00025)
            if phase == "Carry and avoid":
                # Heading can rotate during the approach once the box clears the guides.
                raise_by = .170 if self.policy.elevated_carry and error > .13 else .105
                goal[2] = max(self.pick[2] + raise_by, tray.guide_top + .045)
                if self.aerial_traffic and self.policy.detour:
                    self.guide_around_aerial_traffic(now, box, goal)
                if error < .055 and capture_speed < .080 and box.center[2] > tray.guide_top + .022:
                    self.transition("Align and lower", now)
            elif phase == "Align and lower":
                current_height = self.motion_state(now)[0][2]
                goal[2] = max(height + .001, current_height - .020) if aligned else min(
                    current_height, tray.guide_top + .024)
                if self.ready(aligned and abs(box.center[2] - height) < .006, now, .13):
                    self.trim[:] = 0.
                    self.transition("Open grippers", now)
            elif phase == "Open grippers":
                goal[2] = height + .004
                self.trim[:] = 0.
                self.grip = self.hold_grip + (self.open_grip - self.hold_grip) * min(elapsed / .42, 1.)
                if elapsed > .63 and min(motors.fingers[[0, 2]]) > .024:
                    self.release_s = now
                    self.withdraw_offset = self.motion_state(now)[0][:3] - goal[:3]
                    self.withdraw_yaw = self.motion_state(now)[0][3]
                    self.withdraw_follows_motion = np.linalg.norm(speed[:2]) > .012
                    self.transition("Withdraw", now)
            if now >= self.next_plan - 1e-8 and self.pending is None:
                self.next_plan = now + self.plan_interval_s
                self.start_search(goal, speed, motors, now)
            if (self.aerial_traffic and self.phase == "Carry and avoid" and self.hold_start is not None
                    and not self.retreat_started and now - self.hold_start[0] > .24):
                self.retreat_from_lost_obstacle(now, motors)
            if self.carry_plan_expired(now, motors):
                self.brake(now, "new plan not ready before validated segment ended")
        carry_budget = 24. if self.policy.flight_guard else 18.
        if self.carry_started is not None and now - self.carry_started > carry_budget:
            return self.stop("placement was not verified within the execution budget", now)
        if self.plan is not None:
            pose, _, _ = self.motion_state(now)
            self.ik_command(pose + np.r_[self.trim, 0.], motors)

    def command(self, time, motors):
        if self.phase in ("Protected stop", "Complete"):
            return self.target, self.grip
        box, tray = self.measured("box", time), self.measured("tray", time)
        if self.phase in ("Carry and avoid", "Align and lower", "Open grippers"):
            self.carry(time, motors, box, tray)
        elif self.phase == "Withdraw":
            elapsed = time - self.phase_start
            if self.withdraw_follows_motion:
                goal, _ = self.support_goal(time, .055)
                goal[:3] += self.withdraw_offset
                goal[3] = self.withdraw_yaw
                # Back out horizontally before the open pads pass the handle height.
                backoff = self.backoff * min(1., elapsed / .50)
                goal[2] += .004 + .095 * np.clip((elapsed - .58) / .80, 0., 1.)
                duration = 1.44
            else:
                goal, _ = self.support_goal(time, .06)
                goal[2] += .007 + .115 * np.clip((elapsed - .32) / .90, 0., 1.)
                backoff = self.backoff * .85 * np.clip(elapsed / .50, 0., 1.)
                duration = 1.36
            self.ik_command(goal, motors, backoff)
            if elapsed > duration:
                self.transition("Complete", time)
        else:
            self.approach(time, motors, box, tray)
        return self.target, self.grip
