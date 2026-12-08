"""On-line target updates from the tray's camera track."""

from collections import deque
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dynamic_stage1"))
from control import BOTTOM_CLEARANCE_M, GUIDE_TOP_M, RevisedDocking, SeatEstimator, tilt_deg
from experiment import GUARDS, LIFT, RACK_TARGET, DemoStop, angle_difference, yaw_matrix
from vision import Pose

from tray_scene import CERTIFIED_X_M, CERTIFIED_YAW_DEG


TRACK_WINDOW_S = 0.28
TRACK_STILL_S = 0.16
REPLAN_XY_M = 0.010
REPLAN_YAW_DEG = 2.4
MAX_REPLANS = 3
HIGH_PHASES = frozenset((
    "Carry above rack", "Verify high carry arrival", "Orient above guides", "Recenter over guides",
))
LOW_PHASES = frozenset(("Lower inside guides", "Transfer load to shelf"))


class TrayUpdate(DemoStop):
    """A current path uses a stale landing location."""


class TrayEstimator(SeatEstimator):
    def _fit(self, body, tag_ids, detections, time_s, level_z):
        pose = super()._fit(body, tag_ids, detections, time_s, level_z)
        if pose is not None or body != "rack":
            return pose
        # A partly obstructed marker can spoil a joint fit. Preserve the largest
        # consistent set of surveyed markers for that frame.
        fit = super()._fit
        for count in range(len(tag_ids) - 1, 0, -1):
            estimates = [fit(body, subset, detections, time_s, level_z)
                         for subset in combinations(tag_ids, count)]
            valid = [estimate for estimate in estimates if estimate is not None]
            if valid:
                return min(valid, key=lambda estimate: estimate.reprojection_px)
        return None


class TrayTrack:
    def __init__(self):
        self.samples = deque()

    def append(self, pose):
        if pose is not None and (not self.samples or pose.time_s > self.samples[-1].time_s):
            self.samples.append(pose)
            while self.samples[0].time_s < pose.time_s - TRACK_WINDOW_S:
                self.samples.popleft()

    def stable(self, now):
        if not self.samples or now - self.samples[-1].time_s > 0.12:
            return None
        cutoff = self.samples[-1].time_s - TRACK_STILL_S
        recent = [pose for pose in self.samples if pose.time_s >= cutoff - 0.0334]
        if len(recent) < 4 or recent[-1].time_s - recent[0].time_s < TRACK_STILL_S:
            return None
        positions = np.array([pose.center for pose in recent])
        center = np.median(positions, axis=0)
        yaw = float(np.median([pose.yaw for pose in recent]))
        if (np.max(np.linalg.norm(positions[:, :2] - center[:2], axis=1)) > 0.004
                or max(abs(angle_difference(pose.yaw, yaw)) for pose in recent) > np.deg2rad(1.4)):
            return None
        return Pose(center, yaw_matrix(yaw), recent[-1].time_s,
                    max(p.reprojection_px for p in recent), recent[-1].tag_ids, "rack_window")


class MovingTrayController(RevisedDocking):
    def __init__(self, robot, estimator: SeatEstimator, evidence, setup, pulse, *, adaptive):
        super().__init__(robot, estimator, evidence, setup, pulse, False)
        self.adaptive_target = adaptive
        self.track = TrayTrack()
        self.start_rack = None
        self.command_rack = None
        self.replans = 0
        self.clearance_lifts = 0
        self.misses = 0
        self.last_compared_frame = None

    def fresh(self, body="tote"):
        if body == "rack" and self.command_rack is not None:
            # Centering uses the latest approved stationary target. Raw frames
            # remain available to the change monitor and the evaluator.
            return self.command_rack
        return super().fresh(body)

    def observe(self, state="track", blocked=False):
        previous_frames = len(self.evidence.rows)
        super().observe(state, blocked)
        pose = self.latest.get("rack")
        self.track.append(pose)
        if (not self.adaptive_target or self.command_rack is None
                or self.phase not in HIGH_PHASES | LOW_PHASES):
            return
        # Evidence frames, not servo ticks, drive detection hysteresis.
        if len(self.evidence.rows) == previous_frames:
            return
        stale_limit = 0.20 if self.phase in HIGH_PHASES else 0.12
        if pose is None or self.time - pose.time_s > stale_limit:
            raise TrayUpdate("tray observation expired")
        if pose.time_s == self.last_compared_frame:
            return
        self.last_compared_frame = pose.time_s
        dx = np.linalg.norm(pose.center[:2] - self.command_rack.center[:2])
        dyaw = abs(np.rad2deg(angle_difference(pose.yaw, self.command_rack.yaw)))
        changed = dx >= REPLAN_XY_M or dyaw >= REPLAN_YAW_DEG
        self.misses = self.misses + 1 if changed else 0
        if self.misses >= 2:
            self.mark("tray_change_detected", shift_mm=float(1000 * dx), yaw_change_deg=float(dyaw),
                      latest_frame_s=float(pose.time_s))
            raise TrayUpdate("tray moved away from the planned target")

    def freeze_and_update(self, cause):
        self.replans += 1
        if self.replans > MAX_REPLANS:
            raise DemoStop("tray planning retry budget exhausted")
        previous = self.command_rack
        self.phase = "Hold for tray stability"
        target = self.robot.target.copy()
        start = self.time
        self.mark("tray_hold_started", reason=str(cause))
        while self.time - start < 2.3:
            self.observe("high hold")
            wrists = self.robot.wrists()
            self.sample_step("high hold", wrists)
            if not all(wrists.pinching):
                raise DemoStop("holding over the tray lost the bilateral pinch")
            if not np.array_equal(self.robot.target, target):
                raise RuntimeError("High hold changed joint targets")
            stable = self.track.stable(self.time)
            if stable is not None and self.time - start >= TRACK_WINDOW_S:
                dx = float(stable.center[0] - self.start_rack.center[0])
                dyaw = float(np.rad2deg(angle_difference(stable.yaw, self.start_rack.yaw)))
                if abs(dx) > CERTIFIED_X_M or abs(dyaw) > CERTIFIED_YAW_DEG:
                    self.mark("tray_outside_certified_region", shift_mm=1000 * dx, yaw_change_deg=dyaw)
                    raise DemoStop("receiver tray outside the validated workspace envelope")
                self.command_rack = stable
                self.misses = 0
                self.last_compared_frame = stable.time_s
                self.rack_yaw = stable.yaw
                moved = (np.linalg.norm(stable.center[:2] - previous.center[:2]) >= REPLAN_XY_M
                         or abs(np.rad2deg(angle_difference(stable.yaw, previous.yaw))) >= REPLAN_YAW_DEG)
                event = "tray_target_replanned" if moved else "tray_observation_recovered"
                self.mark(event, old_position_m=previous.center.tolist(),
                          new_position_m=stable.center.tolist(), old_yaw_deg=float(np.rad2deg(previous.yaw)),
                          new_yaw_deg=float(np.rad2deg(stable.yaw)), observed_frame_s=stable.time_s,
                          hold_time_s=self.time - start)
                return
            self.robot.step()
        raise DemoStop("tray motion or occlusion did not settle in the available time")

    def active_dock_goal(self):
        rack = self.command_rack
        return rack.center + rack.rotation @ RACK_TARGET

    def carry_to_current_target(self, lifted, yaw):
        start = lifted
        while True:
            goal = self.active_dock_goal()
            high = np.array([*goal[:2], lifted[2]])
            try:
                self.carry(start, high, yaw)
                self.verify_carry(high)
                return high
            except TrayUpdate as changed:
                self.freeze_and_update(changed)
                start = self.robot.reference_center.copy()

    def approach_tray(self, high, initial_yaw):
        current_center, yaw = high, initial_yaw
        while True:
            goal = self.active_dock_goal()
            new_high = np.array([*goal[:2], high[2]])
            try:
                if np.linalg.norm(current_center[:2] - new_high[:2]) > 0.005:
                    # The vertical lift has already established guide clearance.
                    self.move("Carry above rack", 1.2, self.line(current_center, new_high, yaw))
                    self.verify_carry(new_high)
                self.orient(new_high, yaw)
                self.dock_target = new_high + yaw_matrix(self.rack_yaw) @ [*self.robot.slip_correction, 0]
                self.dock_yaw_command = self.rack_yaw + self.robot.yaw_correction
                return new_high, self.recenter(new_high)
            except TrayUpdate as changed:
                self.freeze_and_update(changed)
                current_center = self.robot.reference_center.copy()
                pose = self.require()
                yaw = pose.yaw

    def lift_clear_of_moving_tray(self, high):
        self.clearance_lifts += 1
        self.phase = "Lift to clear moving tray"
        self.robot.grip = self.robot.grip_limit
        self.mark("lowering_interrupted_for_tray_motion")
        if not all(self.robot.wrists().pinching) and not self.confirm_pinch(0.38):
            raise DemoStop("tray moved during seating and the tote could not be regrasped")
        start = self.robot.reference_center.copy()
        target = np.array([*start[:2], high[2]])
        yaw = self.dock_yaw_command

        def retreat(u):
            if not all(self.robot.wrists().pinching):
                raise DemoStop("moving tray retreat lost bilateral pinch")
            self.solve_dock(start + u * (target - start), yaw)

        self.move("Lift to clear moving tray", 1.15, retreat)
        pose = self.require()
        bottom = self.lowest_bottom(pose)
        if bottom < GUIDE_TOP_M + BOTTOM_CLEARANCE_M:
            raise DemoStop("could not re-establish clearance over the moving tray")
        self.mark("moving_tray_vertical_clearance_confirmed", measured_bottom_z_m=bottom)
        return target, pose.yaw

    def run(self):
        self.move("Observe", 0.65)
        pick = self.require()
        rack = self.track.stable(self.time)
        if rack is None:
            raise DemoStop("initial tray observation did not stabilize")
        self.start_rack = self.command_rack = rack
        self.rack_yaw = rack.yaw
        self.approach_and_grasp(pick)
        pick = self.require()
        lifted = pick.center + [0, 0, LIFT]
        self.lift_clear(pick, lifted)
        self.settle_reference()
        high = self.carry_to_current_target(lifted, pick.yaw)
        high, goal = self.approach_tray(high, pick.yaw)
        while True:
            try:
                self.lower_and_transfer(goal)
                break
            except TrayUpdate as changed:
                high, yaw = self.lift_clear_of_moving_tray(high)
                self.freeze_and_update(changed)
                high, goal = self.approach_tray(high, yaw)
            except DemoStop as error:
                if self.retry_count:
                    raise
                self.retry_count = 1
                self.mark("reseat_requested", reason=str(error))
                goal = self.reseat(high)
        self.seated_height = float(goal[2])
        self.open_held_jaws()
        self.withdraw_and_verify(goal)
        pose = self.require()
        if pose.method != "seated_full_rotation" or tilt_deg(pose) > GUARDS["guard_upright_error_deg"]:
            raise DemoStop("independent seated tilt check did not pass")
        self.mark("seated_visual_tilt_confirmed", tilt_deg=tilt_deg(pose), method=pose.method)
