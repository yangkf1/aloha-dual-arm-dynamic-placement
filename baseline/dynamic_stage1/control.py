"""Feedback-gated transfer and rack-frame docking for the fixed stage-one fixture."""

from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage4_control"))
from experiment import BACKOFF, CLOSED, COMMAND_INTERVAL, GUARDS, LIFT, OPEN, RACK_TARGET, TUNING
from experiment import CarryAndDock, DemoStop, angle_difference, smooth, yaw_matrix
from feedback import bounded
from vision import ImagePoseEstimator, Pose, TAG_CORNERS, TAG_LAYOUT


ALIGN_POSITION_M = 0.006
ALIGN_ANGLE_DEG = 6.0
PINCH_HOLD_S = 0.080
CARRY_HORIZONTAL_M = 0.020
GUIDE_TOP_M = 0.059
BOTTOM_CLEARANCE_M = 0.015
DOCK_XY_M = 0.008
SEATED_PHASES = {"Release both jaws", "Observe seated tote", "Withdraw", "Verify stable seat"}


def tilt_deg(pose):
    return float(np.rad2deg(np.arccos(np.clip(pose.rotation[2, 2], -1, 1))))


class SeatEstimator(ImagePoseEstimator):
    """Refine full orientation with a surveyed-height prior at the seated rack."""

    seated_height = None

    def _fit(self, body, tag_ids, detections, time_s, level_z):
        if body != "tote" or self.seated_height is None:
            return super()._fit(body, tag_ids, detections, time_s, level_z)
        if len(tag_ids) < 2:
            return None
        plane = np.array([0, 0, TAG_LAYOUT[body][tag_ids[0]][2]])
        points = np.vstack([np.asarray(TAG_LAYOUT[body][tag]) + TAG_CORNERS for tag in tag_ids])
        pixels = np.vstack([detections[tag] for tag in tag_ids])
        initial = self._fit_level(points - plane, pixels, plane[2], self.seated_height, time_s, tag_ids)
        if initial is None:
            return None
        rotation, _ = cv2.Rodrigues(initial.rotation)
        parameters = np.r_[initial.center, rotation.ravel()]

        def residual(values):
            transform, _ = cv2.Rodrigues(values[3:])
            world = points @ transform.T + values[:3]
            camera = (world - self.camera_origin) @ self.world_from_cv
            projections = (camera @ self.intrinsics.T)[:, :2] / camera[:, 2, None]
            return np.r_[(projections - pixels).ravel(), (values[2] - self.seated_height) / 0.003]

        offsets = np.eye(6) * 1e-5
        for _ in range(6):
            error = residual(parameters)
            jac = np.column_stack([(residual(parameters + delta) - error) / 1e-5 for delta in offsets])
            step = np.linalg.lstsq(jac, -error, rcond=None)[0]
            parameters += step
            if np.linalg.norm(step) < 1e-6:
                break
        error = float(np.sqrt(np.mean(np.sum(residual(parameters)[:-1].reshape(-1, 2) ** 2, axis=1))))
        rotation, _ = cv2.Rodrigues(parameters[3:])
        if error > self.max_reprojection_px or rotation[2, 2] < 0.75:
            return None
        # The level-plane fit is more precise for lateral position once the tilt
        # passes its separate gate; keep the independently optimized attitude.
        center = np.array([*initial.center[:2], parameters[2]])
        return Pose(center, rotation, time_s, error, tag_ids, "seated_full_rotation")


class RevisedDocking(CarryAndDock):
    def __init__(self, robot, estimator, evidence, setup, pulse, dropout):
        super().__init__(robot, estimator, evidence, setup, "adaptive", pulse, dropout)
        self.gates = []
        self.retry_count = 0
        self.dock_target = None
        self.dock_yaw_command = None
        self.seated_height = None

    def mark(self, name, **signals):
        self.gates.append({"gate": name, "time_s": round(self.time, 6), **signals})
        self.event(name)

    def gripper_alignment(self, pose):
        box_rotation = yaw_matrix(pose.yaw)
        offsets = []
        angles = []
        for arm, offset in zip(self.robot.arms, self.robot.offsets, strict=True):
            rotation = self.robot.data.site_xmat[arm.site].reshape(3, 3)
            center = self.robot.data.site_xpos[arm.site] + rotation @ arm.offset
            offsets.append(float(np.linalg.norm(center - (pose.center + box_rotation @ offset))))
            forward = box_rotation[:, 0] * arm.sign
            closure = np.array([0, 0, arm.sign])
            reference = np.column_stack((forward, closure, np.cross(forward, closure)))
            c = (np.trace(reference.T @ rotation) - 1) / 2
            angles.append(float(np.rad2deg(np.arccos(np.clip(c, -1, 1)))))
        return offsets, angles

    def approach_and_grasp(self, pick):
        neutral = self.robot.target.copy()
        high = pick.center + [0, 0, 0.085]
        self.robot.solve(high, pick.yaw, BACKOFF)
        pregrasp = self.robot.target.copy()

        def approach(u):
            self.robot.target[:] = neutral + u * (pregrasp - neutral)

        def align(u):
            pose = self.require()
            self.robot.solve(pose.center, pose.yaw, BACKOFF * (1 - u))

        self.move("Move to pregrasp", 2.0, approach)
        self.move("Descend outside box", 1.3, self.line(high, pick.center, pick.yaw, BACKOFF, BACKOFF))
        for attempt in range(3):
            def aligned():
                pose = self.fresh()
                return pose is not None and self.alignment_ok(pose)

            duration = 1.6 if attempt == 0 else 0.85
            align_step = align if attempt == 0 else lambda _: align(1.0)
            if not self.move("Align to visual handles", duration, align_step, aligned, timeout=0.7):
                raise DemoStop("both grippers did not meet the visual alignment tolerance")
            errors, angles = self.gripper_alignment(self.require())
            self.mark("bilateral_handle_alignment", position_error_m=errors, orientation_error_deg=angles)
            self.robot.grip = CLOSED
            self.phase = "Verify continuous pinch"
            hold_start = self.time
            if self.confirm_pinch(1.10, minimum_elapsed_s=0.65):
                return
            self.mark("grasp_retry", attempt=attempt + 1, elapsed_s=self.time - hold_start)
            self.robot.grip = OPEN
            self.move("Reopen", 0.45)
        raise DemoStop("bilateral grasp did not persist for 80 ms")

    def alignment_ok(self, pose):
        errors, angles = self.gripper_alignment(pose)
        return max(errors) <= ALIGN_POSITION_M and max(angles) <= ALIGN_ANGLE_DEG

    def confirm_pinch(self, timeout, minimum_elapsed_s=0.0):
        start = self.time
        since = None
        while self.time - start < timeout:
            self.observe("verify pinch")
            wrists = self.robot.wrists()
            self.sample_step("verify pinch", wrists)
            if all(wrists.pinching):
                since = self.time if since is None else since
                if self.time - since + 1e-9 >= PINCH_HOLD_S and self.time - start >= minimum_elapsed_s:
                    self.mark("continuous_bilateral_pinch", window_s=self.time - since,
                              minimum_pad_load_n=[min(side) for side in wrists.loads])
                    return True
            else:
                since = None
            self.robot.step()
        return False

    def lift_clear(self, pick, lifted):
        self.pose_level_z = None
        self.move("Lift", 1.8, self.line(pick.center, lifted, pick.yaw))
        pose = self.require()
        bottom = self.lowest_bottom(pose)
        rise = pose.center[2] - pick.center[2]
        if not all(self.robot.wrists().pinching) or rise < 0.075 or bottom < GUIDE_TOP_M + BOTTOM_CLEARANCE_M:
            raise DemoStop("lift failed contact, rise, or guide clearance")
        self.mark("lift_clearance_confirmed", measured_rise_m=rise, estimated_bottom_z_m=bottom)

    def lowest_bottom(self, pose):
        size = self.robot.model.geom("tote_floor").size
        radius = np.abs(pose.rotation[2]) @ size
        return float(pose.center[2] - radius)

    def verify_carry(self, goal):
        self.phase = "Verify high carry arrival"
        start = self.time
        while self.time - start < 0.52:
            self.observe("carry arrival")
            pose = self.fresh()
            wrists = self.robot.wrists()
            self.sample_step("carry arrival", wrists)
            if pose is not None and all(wrists.pinching):
                error = float(np.linalg.norm(pose.center[:2] - goal[:2]))
                bottom = self.lowest_bottom(pose)
                if error <= CARRY_HORIZONTAL_M and bottom >= GUIDE_TOP_M + BOTTOM_CLEARANCE_M:
                    self.mark("high_carry_arrival_confirmed", horizontal_error_m=error, bottom_z_m=bottom)
                    return
            self.robot.step()
        raise DemoStop("carried tote did not reach the high approach region")

    def solve_dock(self, center, yaw):
        """Command the explicit dock pose, in place of the stale carry correction."""
        self.robot.slip_correction[:] = 0
        self.robot.yaw_correction = 0.0
        self.dock_target, self.dock_yaw_command = np.asarray(center).copy(), float(yaw)
        return self.robot.solve(self.dock_target, self.dock_yaw_command)

    def recenter(self, carry):
        self.phase = "Recenter over guides"
        self.estimator.seated_height = None
        self.pose_level_z = None
        rack = self.require("rack")
        self.rack_yaw = rack.yaw
        goal = rack.center + rack.rotation @ RACK_TARGET
        last, next_command, since = None, self.time, None
        begin = self.time
        while self.time - begin < 1.55:
            self.observe("rack visual correction")
            pose, wrists = self.fresh(), self.robot.wrists()
            self.sample_step("rack visual correction", wrists)
            if pose is not None and all(wrists.pinching):
                delta = yaw_matrix(self.rack_yaw).T @ (goal - pose.center)
                yaw_error = angle_difference(self.rack_yaw, pose.yaw)
                if self.time >= next_command - 1e-10 and pose.time_s != last:
                    move = yaw_matrix(self.rack_yaw) @ np.r_[bounded(delta[:2], 0.004) * 0.42, 0.0]
                    change = float(np.clip(yaw_error * 0.35, -0.018, 0.018))
                    center = carry.copy()
                    center[:2] = goal[:2] + bounded(self.dock_target[:2] + move[:2] - goal[:2], 0.020)
                    yaw = self.rack_yaw + np.clip(angle_difference(
                        self.dock_yaw_command + change, self.rack_yaw), -0.0873, 0.0873)
                    self.solve_dock(center, yaw)
                    next_command = self.time + COMMAND_INTERVAL
                    last = pose.time_s
                close = (np.linalg.norm(delta[:2]) <= DOCK_XY_M and abs(np.rad2deg(yaw_error)) <= 2.5
                         and self.lowest_bottom(pose) >= GUIDE_TOP_M + BOTTOM_CLEARANCE_M
                         and self.dock_geometry_ok(goal, require_height=False))
                since = (pose.time_s if since is None else since) if close else None
                if since is not None and pose.time_s - since >= 0.10:
                    self.mark("rack_relative_dock_confirmed", lateral_error_m=float(delta[1]),
                              horizontal_error_m=float(np.linalg.norm(delta[:2])),
                              yaw_error_deg=float(np.rad2deg(yaw_error)), observed_tilt_deg=tilt_deg(pose),
                              dock_command_xy_m=self.dock_target[:2].tolist())
                    return goal
            else:
                since = None
            self.robot.step()
        raise DemoStop("rack-relative centering or approach clearance did not stabilize")

    def lower_and_transfer(self, goal):
        high = self.dock_target.copy()
        seated = np.array([*high[:2], goal[2] - 0.002])
        yaw = self.dock_yaw_command

        def descend(u):
            self.solve_dock(high + u * (seated - high), yaw)

        if not self.move("Lower inside guides", 2.2, descend,
                         lambda: self.robot.shelf().normal_n >= self.pressure_threshold, timeout=0.50):
            raise DemoStop("shelf did not take the load")
        # The old pressure controller still owns release gating and z compliance.
        # Transfer reuses this measured dock command and its specific yaw.
        original_solve = self.robot.solve

        def seat_solve(center, _rack_yaw, backoff=0):
            self.dock_target = np.asarray(center).copy()
            return original_solve(center, yaw, backoff)

        self.robot.solve = seat_solve
        try:
            self.load_transfer(goal, seated)
        finally:
            self.robot.solve = original_solve

    def reseat(self, high):
        self.robot.grip = self.robot.grip_limit
        self.phase = "Confirm supported regrasp"
        if not self.confirm_pinch(0.40):
            raise DemoStop("re-seat unavailable: the two-sided grasp was not restored")
        if self.fresh() is None:
            raise DemoStop("re-seat unavailable: no fresh box observation")
        # Keep the current planar command during the vertical withdrawal.
        current = self.dock_target.copy()
        target = np.array([*current[:2], high[2]])
        yaw = self.dock_yaw_command
        def withdraw(u):
            if not any(self.robot.wrists().touches):
                raise DemoStop("re-seat withdrawal lost all handle contacts")
            self.solve_dock(current + u * (target - current), yaw)

        self.move("Lift back to guide entrance", 1.25, withdraw)
        pose = self.require()
        if not all(self.robot.wrists().pinching) or self.lowest_bottom(pose) < GUIDE_TOP_M + BOTTOM_CLEARANCE_M:
            raise DemoStop("re-seat withdrawal did not clear the guides")
        self.mark("reseat_entrance_reached", bottom_z_m=self.lowest_bottom(pose))
        return self.recenter(high)

    def observe(self, state="track", blocked=False):
        self.estimator.seated_height = self.seated_height if self.phase in SEATED_PHASES else None
        super().observe(state, blocked)

    def run(self):
        self.move("Observe", 0.65)
        pick, rack = self.require(), self.require("rack")
        self.rack_yaw = rack.yaw
        goal = rack.center + rack.rotation @ RACK_TARGET
        self.approach_and_grasp(pick)
        pick = self.require()
        lifted = pick.center + [0, 0, LIFT]
        self.lift_clear(pick, lifted)
        self.settle_reference()
        high = np.array([*goal[:2], lifted[2]])
        self.carry(lifted, high, pick.yaw)
        self.verify_carry(high)
        self.orient(high, pick.yaw)
        self.dock_target = high + yaw_matrix(self.rack_yaw) @ [*self.robot.slip_correction, 0]
        self.dock_yaw_command = self.rack_yaw + self.robot.yaw_correction
        goal = self.recenter(high)
        try:
            self.lower_and_transfer(goal)
        except DemoStop as error:
            self.retry_count = 1
            self.mark("reseat_requested", reason=str(error))
            goal = self.reseat(high)
            self.lower_and_transfer(goal)
        self.seated_height = float(goal[2])
        self.open_held_jaws()
        self.withdraw_and_verify(goal)
        pose = self.require()
        if pose.method != "seated_full_rotation" or tilt_deg(pose) > GUARDS["guard_upright_error_deg"]:
            raise DemoStop("independent seated tilt check did not pass")
        self.mark("seated_visual_tilt_confirmed", tilt_deg=tilt_deg(pose), method=pose.method)
