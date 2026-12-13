"""Plan clearance against multiple moving balls and intercept the receiver when reachable."""

import itertools

import mujoco as mj
import numpy as np

from demo import DemoStop, angle_difference
from controller import Route
from traffic_geometry import Conflict
from .controller import AerialGeometry, ContinuousDocking, RangeTracker


DISTANCE_COST_SECONDS_PER_METER = 2.5
CLEARANCE_COST_SECONDS = .18
PREFERRED_MARGIN_M = .020


def route_cost(remaining_s, remaining_m, margin_m):
    clearance_penalty = max(0., 1. - margin_m / PREFERRED_MARGIN_M)**2
    return remaining_s + DISTANCE_COST_SECONDS_PER_METER * remaining_m + CLEARANCE_COST_SECONDS * clearance_penalty


class MultiAerialGeometry(AerialGeometry):
    def __init__(self, robot, specs):
        super().__init__(robot, specs)
        self.extra = {spec.name: spec for spec in specs if spec.name != "cart"}
        self.heights = {name: [] for name in self.extra}

    def primary_conflict(self, tracks, now, horizon, *, robust):
        return super().check_obstacles(tracks, now, horizon, robust=robust)

    def check_obstacles(self, tracks, now, horizon, *, robust):
        closest = self.primary_conflict(tracks, now, horizon, robust=robust)
        for name, spec in self.extra.items():
            track = tracks[name]
            age = np.inf if track.observation_time_s is None else now - track.observation_time_s
            if track.position_m is None or age > .20 or (not robust and horizon > .55):
                xs = np.linspace(spec.x - spec.amplitude_x, spec.x + spec.amplitude_x, 3)
                ys = np.linspace(spec.lane_y - spec.amplitude_y, spec.lane_y + spec.amplitude_y, 3)
                base, top = spec.z - spec.amplitude_z, spec.z + spec.amplitude_z
                if spec.amplitude_z:
                    # Distance to the swept vertical segment is bounded by checking discrete centers
                    # and subtracting half the distance between samples.
                    heights = np.linspace(base, top, 7)
                    z_padding = spec.amplitude_z / 6.
                else:
                    heights, z_padding = (spec.z,), 0.
                samples = itertools.product(xs, ys, heights)
                padding = np.linalg.norm([spec.amplitude_x / 2., spec.amplitude_y / 2., z_padding])
                sigma = .0015
            else:
                center = np.array([spec.x, spec.lane_y])
                span = np.array([spec.amplitude_x, spec.amplitude_y])
                lead = np.clip(now - track.time_s + horizon, 0., .45)
                xy = np.clip(track.position_m + lead * track.velocity_m_s, center - span, center + span)
                heights = self.heights[name]
                if heights:
                    ztime, z = heights[-1]
                    if len(heights) > 1:
                        previous_t, previous_z = heights[0]
                        rate = (z - previous_z) / (ztime - previous_t)
                        z = float(np.clip(z + (now - ztime + horizon) * rate,
                                          spec.z - spec.amplitude_z, spec.z + spec.amplitude_z))
                else:
                    z = spec.z
                samples = ((*xy, z),)
                acceleration = np.linalg.norm([
                    spec.amplitude_x * (2 * np.pi * spec.frequency)**2,
                    spec.amplitude_y * (2 * np.pi * spec.y_frequency)**2,
                    spec.amplitude_z * (2 * np.pi * spec.frequency_z)**2,
                ])
                padding = .5 * acceleration * (horizon + age)**2 if robust else 0.
                sigma = track.position_sigma_m
            for point in samples:
                self.query.mocap_pos[self.mocap_ids[name]] = point
                mj.mj_kinematics(self.model, self.query)
                distance, part = self.nearest(self.query, name)
                margin = distance - .011 - 2 * sigma - padding
                if margin < closest.margin:
                    closest = Conflict(float(margin), name, part, horizon)
        return closest


class ReceiverWindowClosed(DemoStop):
    """The tray has left the current capture envelope."""


class FastReceiverDocking(ContinuousDocking):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        specs = kwargs["specs"]
        self.geometry = MultiAerialGeometry(self.robot, specs)
        self.trackers = {spec.name: RangeTracker() for spec in specs}

    def candidates(self, start, goal):
        yield from super().candidates(start, goal)
        if goal[1] - start[1] >= .075:
            for lift in (.100, .110):
                z = goal[2] + lift
                if z >= start[2] - .006:
                    yield Route.build(f"raise_{round(1000 * lift)}mm", (
                        start, np.array([*start[:2], z]), np.array([*goal[:2], z]), goal,
                    ))

    @staticmethod
    def remaining_distance(candidate, elapsed):
        point = candidate.point(elapsed)
        for index, boundary in enumerate(np.cumsum(candidate.durations)):
            if elapsed < boundary:
                path = [point, *candidate.points[index + 1:]]
                return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
        return 0.

    def rank_candidate(self, candidate, elapsed, route, margins):
        remaining_s = max(0., candidate.duration - elapsed)
        remaining_m = self.remaining_distance(candidate, elapsed)
        margin_m = float(np.min(margins))
        return (route_cost(remaining_s, remaining_m, margin_m), remaining_s, remaining_m, -margin_m)

    def candidate_evidence(self, candidate, elapsed):
        return {"remaining_mm": 1000 * self.remaining_distance(candidate, elapsed)}

    def observe(self, state="track", blocked=False):
        super().observe(state, blocked)
        for name in self.geometry.extra:
            pose = self.latest.get(name)
            history = self.geometry.heights[name]
            if pose is not None and (not history or pose.time_s > history[-1][0]):
                history.append((pose.time_s, float(pose.center[2])))
                history[:] = [sample for sample in history if pose.time_s - sample[0] <= .14]

    def receiver_speed(self):
        recent = list(self.track.samples)[-9:]
        if len(recent) < 5 or self.time - recent[-1].time_s > .12:
            return np.inf, np.inf
        span = recent[-1].time_s - recent[0].time_s
        return (float(np.linalg.norm(recent[-1].center[:2] - recent[0].center[:2]) / span),
                abs(angle_difference(recent[-1].yaw, recent[0].yaw)) / span)

    def check_receiving_window(self):
        speed, yaw_rate = self.receiver_speed()
        rack = self.command_rack
        if rack is None or abs(rack.center[0]) > .045 or speed > .060 or yaw_rate > .35:
            if self.phase == "Release to moving tray":
                raise DemoStop("receiver accelerated before bilateral release was verified")
            raise ReceiverWindowClosed("receiver left the observed capture window")

    def wait_for_window(self):
        self.phase = "Wait at safe height for fast tray"
        started = self.time
        ready_since = None
        self.mark("fast_receiver_wait_started")
        while self.time - started < 24.:
            self.observe("predict capture window")
            wrists = self.robot.wrists()
            self.sample_step("maintain grasp", wrists)
            if not all(wrists.pinching):
                raise DemoStop("lost bilateral grasp while waiting at safe height")
            rack = self.command_rack
            speed, yaw_rate = self.receiver_speed()
            ready = rack is not None and abs(rack.center[0]) <= .033 and speed <= .033 and yaw_rate <= .18
            ready_since = (self.time if ready_since is None else ready_since) if ready else None
            if ready_since is not None and self.time - ready_since >= .34:
                self.mark("fast_receiver_capture_window_confirmed", speed_mm_s=1000 * speed,
                          wait_s=self.time - started, receiver_x_mm=1000 * rack.center[0])
                return
            self.robot.step()
        raise DemoStop("no observable low-speed capture window in the receiver workspace")

    def dock(self, high, yaw):
        self.wait_for_window()
        try:
            self.follow_and_place(high, yaw)
        except ReceiverWindowClosed:
            self.mark("fast_receiver_capture_interrupted")
            start = self.robot.reference_center.copy()
            retreat = np.array([*start[:2], high[2]])
            self.robot.grip = self.robot.grip_limit
            self.move("Lift to clear moving tray", 1.15, self.line(start, retreat, self.robot.reference_yaw))
            self.wait_for_window()
            self.follow_and_place(retreat, self.require().yaw)


class LateralReceiverDocking(FastReceiverDocking):
    def dock_command_center(self, center):
        command = center.copy()
        previous = self.robot.reference_center
        command[:2] = previous[:2] + np.clip(command[:2] - previous[:2], -.0014, .0014)
        return command

    def check_receiving_window(self):
        rack = self.command_rack
        if rack is not None and abs(rack.center[0]) <= .102:
            return
        if self.phase == "Release to moving tray":
            raise DemoStop("receiver left the supported release workspace")
        raise ReceiverWindowClosed("receiver passed the reachable docking area")

    def wait_for_window(self):
        self.phase = "Intercept continuously moving tray"
        started = self.time
        while self.time - started < 23.:
            self.observe("observe tray approach")
            wrists = self.robot.wrists()
            self.sample_step("maintain grasp", wrists)
            if not all(wrists.pinching):
                raise DemoStop("lost bilateral grasp while waiting for the receiver to enter reach")
            rack = self.command_rack
            if rack is not None and .049 <= abs(rack.center[0]) <= .079:
                future = self.predict_tray(.15)
                if abs(rack.center[0]) - abs(future.center[0]) >= .002:
                    self.mark("lateral_interception_started", receiver_x_mm=1000 * rack.center[0],
                              receiver_speed_mm_s=1000 * self.receiver_speed()[0], wait_s=self.time - started)
                    return
            self.robot.step()
        raise DemoStop("no observable inward pass through the docking workspace")

    def dock(self, high, yaw):
        super().dock(high, yaw)
        self.verify_motion_after_release()

    def verify_motion_after_release(self):
        self.phase = "Verify tote travels with the moving tray"
        started = self.time
        while self.time - started < 4.:
            self.observe("monitor after release")
            self.sample_step("monitor tray support")
            self.robot.step()
        self.mark("lateral_motion_after_release_verified")
