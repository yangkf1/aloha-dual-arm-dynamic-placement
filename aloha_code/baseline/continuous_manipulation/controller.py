"""Replan around a suspended obstacle and dock against a continuously tracked frame."""

import mujoco as mj
import numpy as np

from cart_track import CartTracker
from control import tilt_deg
from demo import BACKOFF, COMMAND_INTERVAL, LIFT, OPEN, RACK_TARGET, DemoStop, angle_difference, smooth
from dynamic_optimization.control import CombinedController
from feedback import yaw_matrix
from traffic_geometry import Conflict, TrafficGeometry
from vision import Pose


class RangeTracker(CartTracker):
    @staticmethod
    def noise(pose):
        return .0015


class AerialGeometry(TrafficGeometry):
    altitude = None

    def reset(self, rack_pose):
        for arm in self.robot.arms:
            self.query.qpos[arm.qpos] = self.robot.data.qpos[arm.qpos]
            self.query.qpos[arm.fingers] = self.robot.data.qpos[arm.fingers]
        for name, coordinate in (("receiver_x", rack_pose.center[0]),
                                 ("receiver_y", rack_pose.center[1] - .210),
                                 ("receiver_yaw", rack_pose.yaw)):
            self.query.joint(name).qpos[0] = coordinate

    def check_obstacles(self, tracks, now, horizon, *, robust):
        track = tracks["cart"]
        if self.altitude is None:
            return Conflict(-1., "cart", "altitude_unavailable", horizon)
        age = np.inf if track.observation_time_s is None else max(0., now - track.observation_time_s)
        # When the load occludes both views, check the entire mechanically bounded sweep.
        # The last observed center is not assumed to describe an unseen moving obstacle.
        envelope = track.position_m is None or age > .20 or (not robust and horizon > .55)
        if envelope:
            samples = ([x, y] for x in (-.05, -.025, 0., .025, .05) for y in (.006, .024, .042))
            padding = .016
            sigma = .0015
            z = .148
        else:
            lead = max(0., now - track.time_s + horizon)
            xy = track.position_m + min(lead, .45) * track.velocity_m_s
            xy = np.clip(xy, [-.058, .002], [.058, .046])
            samples = (xy,)
            padding = .5 * .22 * (horizon + age)**2 if robust else 0.
            sigma = track.position_sigma_m
            z = self.altitude
        nearest = (np.inf, "")
        for position in samples:
            self.query.mocap_pos[self.mocap_ids["cart"]] = [*position, z]
            mj.mj_kinematics(self.model, self.query)
            distance, group = self.nearest(self.query, "cart")
            if distance < nearest[0]:
                nearest = distance, group
        margin = nearest[0] - .011 - 2 * sigma - padding
        return Conflict(float(margin), "cart", nearest[1], horizon)


class ContinuousDocking(CombinedController):
    def __init__(self, *args, obstacle_active, **kwargs):
        super().__init__(*args, follow_tray=False, **kwargs)
        self.geometry = AerialGeometry(self.robot, kwargs["specs"])
        self.trackers["cart"] = RangeTracker()
        self.obstacle_active = obstacle_active
        self.release_s = None

    def check(self, route, progress, yaw, *, holding=False):
        if not self.obstacle_active:
            return Conflict(.15, "", "", 0.)
        return super().check(route, progress, yaw, holding=holding)

    def unavailable(self):
        return None if self.geometry.altitude is not None else super().unavailable()

    def measured_all(self):
        return self.geometry.altitude is not None or super().measured_all()

    def emerging_conflict(self, route, progress, yaw):
        if not super().measured_all():
            return False
        return super().emerging_conflict(route, progress, yaw)

    def observe(self, state="track", blocked=False):
        super().observe(state, blocked)
        rack, obstacle = self.latest.get("rack"), self.latest.get("cart")
        if rack is not None and self.time - rack.time_s <= .12:
            self.command_rack = rack
        if obstacle is not None and self.time - obstacle.time_s <= .20:
            self.geometry.altitude = float(obstacle.center[2])

    def predict_tray(self, lead):
        if self.command_rack is None or self.time - self.command_rack.time_s > .14:
            raise DemoStop("receiver observation expired")
        recent = list(self.track.samples)[-7:]
        latest = self.command_rack
        if len(recent) < 3:
            return latest
        times = np.array([sample.time_s - latest.time_s for sample in recent])
        design = np.column_stack((np.ones(len(times)), times))
        measurements = np.array([[*sample.center[:2], angle_difference(sample.yaw, latest.yaw)]
                                 for sample in recent])
        offset, speed = np.linalg.lstsq(design, measurements, rcond=None)[0]
        speed = np.clip(speed, [-.035, -.015, -.06], [.035, .015, .06])
        delta = offset + speed * (self.time - latest.time_s + lead)
        center = np.array([*delta[:2], latest.center[2]])
        return Pose(center, yaw_matrix(latest.yaw + delta[2]), latest.time_s, 0., (), "predicted_receiver")

    def run(self):
        self.move("Observe", .65)
        pick = self.require()
        self.rack_yaw = self.predict_tray(0.).yaw
        self.approach_and_grasp(pick)
        pick = self.require()
        lifted = pick.center + [0., 0., LIFT]
        self.lift_clear(pick, lifted)
        self.settle_reference()
        rack = self.predict_tray(.10)
        high = np.array([0., rack.center[1], lifted[2]])
        self.carry(lifted, high, pick.yaw)
        self.verify_carry(high)
        self.dock(high, pick.yaw)

    def dock(self, high, yaw):
        self.follow_and_place(high, yaw)

    def check_receiving_window(self):
        pass

    def dock_command_center(self, center):
        return center

    def follow_and_place(self, high, initial_yaw, *, approach_height_m=None, pinch_loss_s=0.):
        self.phase = "Align to moving tray"
        started = next_command = self.time
        height = high[2]
        centered_for = supported_for = withdrawing = incomplete_pinch_for = 0.
        offset = np.zeros(2)
        trim_yaw = 0.
        backoff = 0.
        command_yaw = initial_yaw
        opening = 0.
        held_grip = self.robot.grip
        while self.time - started < 10.:
            self.observe("track moving receiver")
            if self.release_s is None:
                self.check_receiving_window()
            rack = self.predict_tray(.055)
            current_rack = self.predict_tray(0.)
            goal = current_rack.center + RACK_TARGET
            pose = self.fresh()
            wrists, shelf = self.robot.wrists(), self.robot.shelf()
            self.sample_step(self.phase, wrists)
            if pose is None:
                self.robot.step()
                continue
            error = goal[:2] - pose.center[:2]
            yaw_error = angle_difference(current_rack.yaw, pose.yaw)
            self.rack_yaw = current_rack.yaw
            aligned = np.linalg.norm(error) <= .009 and self.dock_geometry_ok(goal, require_height=False)
            centered_for = centered_for + self.dt if aligned else 0.
            weight = shelf.normal_n / self.robot.tote_weight
            support = (weight >= .64
                       and aligned and abs(pose.center[2] - goal[2]) <= .006)
            supported_for = supported_for + self.dt if support else 0.
            released = self.release_s is not None
            if not released and self.phase != "Release to moving tray":
                if all(wrists.pinching):
                    incomplete_pinch_for = 0.
                else:
                    incomplete_pinch_for += self.dt
                    if incomplete_pinch_for >= pinch_loss_s:
                        raise DemoStop("bilateral pinch lost while tracking the receiver")
                    held_grip = self.robot.grip = self.robot.grip_limit
                    centered_for = supported_for = 0.
            if self.phase == "Align to moving tray":
                if centered_for >= .12:
                    self.phase = "Descend with moving tray"
                    self.mark("moving_guide_alignment_confirmed")
                elif approach_height_m is not None:
                    # Start lowering during alignment, above the guide edges.
                    height -= min(.038 * self.dt, max(0., height - approach_height_m))
            if self.phase == "Descend with moving tray" and aligned:
                height = max(goal[2] - .003, height - .038 * self.dt)
                if supported_for >= .12:
                    self.phase = "Release to moving tray"
                    self.mark("moving_tray_support_confirmed", weight_ratio=weight)
            if self.phase == "Release to moving tray":
                if support:
                    opening += self.dt
                self.robot.grip = held_grip + float(smooth(opening / .35)) * (OPEN - held_grip)
                if opening >= .35 and support and not any(wrists.touches) and min(wrists.openings) >= .024:
                    self.release_s = self.time
                    self.mark("released_on_moving_tray", horizontal_error_mm=1000 * np.linalg.norm(error))
                    self.phase = "Withdraw from moving tray"
            if released:
                withdrawing += self.dt
                backoff = BACKOFF * float(smooth(withdrawing / 1.10))
                if withdrawing >= 1.3 and supported_for >= .18 and not any(wrists.touches):
                    self.mark("moving_tray_seat_verified")
                    return
            if self.time >= next_command - 1e-10:
                next_command += COMMAND_INTERVAL
                if not released:
                    offset = np.clip(offset + .16 * error, -.017, .017)
                    trim_yaw = float(np.clip(trim_yaw + .08 * yaw_error, -.060, .060))
                command_yaw += float(np.clip(angle_difference(rack.yaw + trim_yaw, command_yaw), -.009, .009))
                center = np.array([*(rack.center[:2] + offset), height])
                if self.phase == "Release to moving tray":
                    height = float(np.clip(height + np.clip((weight - 1.04) * .00008, -.00009, .00010),
                                           goal[2] - .004, goal[2] + .001))
                if released:
                    center[2] += .066 * float(smooth(max(0., (withdrawing - .56) / .52)))
                self.robot.slip_correction[:] = 0.
                self.robot.yaw_correction = 0.
                self.robot.solve(self.dock_command_center(center), command_yaw, backoff)
            self.robot.step()
        raise DemoStop("moving receiver did not meet the placement and release criteria")
