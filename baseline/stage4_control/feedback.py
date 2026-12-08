"""Grasp-frame feedback and instrumented support measurements for dual-arm transport."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np

from check_workspace import ARMS, yaw_matrix
from demo import CLOSED, Robot
from run_transfer import angle_difference


@dataclass(frozen=True)
class WristState:
    loads: tuple
    touches: tuple
    vertical_load_n: float
    midpoint: np.ndarray
    yaw: float
    tool_roll_deg: float
    openings: tuple

    @property
    def pinching(self):
        return tuple(min(side) > 0.15 for side in self.loads)


@dataclass(frozen=True)
class ShelfState:
    normal_n: float
    minor_spread_m: float
    contacts: int


class InstrumentedRobot(Robot):
    def __init__(self, model, setup):
        super().__init__(model, setup)
        self.handles = tuple(model.geom(f"{side}_handle_bar").id for side in ARMS)
        self.handle_sides = {geom: index for index, geom in enumerate(self.handles)}
        self.pad_groups = tuple({pad: index // 2 for index, pad in enumerate(arm.pad_ids)}
                                for arm in self.arms)
        self.tote_weight = float(model.body("tote").mass.item() * abs(model.opt.gravity[2]))
        self.grip_limit = max(float(model.actuator_ctrlrange[a.grip_actuator, 0]) for a in self.arms)
        self.slip_correction = np.zeros(2)
        self.yaw_correction = 0.0

    def solve(self, center, yaw, backoff=0):
        shift = yaw_matrix(yaw) @ [*self.slip_correction, 0]
        return super().solve(np.asarray(center) + shift, yaw + self.yaw_correction, backoff)

    def wrists(self):
        data, model = self.data, self.model
        loads = [[0.0, 0.0], [0.0, 0.0]]
        touch = [False, False]
        upward = 0.0
        wrench = np.zeros(6)
        for i, contact in enumerate(data.contact):
            g0, g1 = map(int, contact.geom)
            if contact.dist > 0:
                continue
            side = self.handle_sides.get(g0)
            pad = g1
            if side is None:
                side = self.handle_sides.get(g1)
                pad = g0
            if side is None or pad not in self.pad_groups[side]:
                continue
            mj.mj_contactForce(model, data, i, wrench)
            touch[side] = True
            loads[side][self.pad_groups[side][pad]] += max(float(wrench[0]), 0)
            signed = wrench[:3] @ contact.frame.reshape(3, 3)
            upward += float(signed[2]) * (1 if g1 == self.handles[side] else -1)
        centers = np.array([data.site_xpos[a.site] + data.site_xmat[a.site].reshape(3, 3) @ a.offset
                            for a in self.arms])
        span = centers[1] - centers[0]
        return WristState(tuple(tuple(side) for side in loads), tuple(touch), upward,
                          centers.mean(axis=0), float(np.arctan2(span[1], span[0])),
                          abs(float(np.rad2deg(np.arctan2(span[2], np.linalg.norm(span[:2]))))),
                          tuple(float(data.qpos[a.fingers[0]]) for a in self.arms))

    def shelf(self):
        points, loads = [], []
        wrench = np.zeros(6)
        for i, contact in enumerate(self.data.contact):
            if set(contact.geom) != self.shelf_pair or contact.dist > 0.0005:
                continue
            mj.mj_contactForce(self.model, self.data, i, wrench)
            upward = max(float(wrench[0] * abs(contact.frame[2])), 0)
            if upward > 0.05:
                points.append(contact.pos[:2].copy())
                loads.append(upward)
        if len(points) < 3:
            return ShelfState(sum(loads), 0.0, len(points))
        points, loads = np.asarray(points), np.asarray(loads)
        relative = points - np.average(points, axis=0, weights=loads)
        covariance = (relative.T * loads) @ relative / loads.sum()
        spread = float(np.sqrt(max(0, np.linalg.eigvalsh(covariance)[0])))
        return ShelfState(float(loads.sum()), spread, len(points))


def bounded(vector, radius):
    length = np.linalg.norm(vector)
    return vector * (min(1, radius / length) if length > 0 else 1)


class GraspFeedback:
    """Track visual displacement relative to the measured two-wrist frame."""

    def __init__(self, config, settled_samples, grip_limit):
        self.config, self.grip_limit = config, grip_limit
        self.relative_xy = np.median([self.relative(p, w) for p, w in settled_samples], axis=0)
        self.relative_yaw = float(np.median([angle_difference(p.yaw, w.yaw) for p, w in settled_samples]))
        self.last_frame = settled_samples[-1][0].time_s
        self.residual = np.zeros(2)
        self.residual_yaw = 0.0
        self.current_xy = np.zeros(2)
        self.current_yaw = 0.0
        self.release_of_both_since = None
        self.incomplete_grip_since = None
        self.hold_since = None
        self.stable_since = None
        self.grip_boosted = False
        self.state = "track"
        self.max_slip = 0.0
        self.max_yaw_slip = 0.0

    @staticmethod
    def relative(pose, wrists):
        return (yaw_matrix(wrists.yaw).T @ (pose.center - wrists.midpoint))[:2]

    def update_frame(self, pose, wrists):
        if pose is None or pose.time_s <= self.last_frame:
            return
        interval = pose.time_s - self.last_frame
        self.last_frame = pose.time_s
        smoothing = min(0.65, 1 - np.exp(-interval / self.config["visual_filter_s"]))
        measured = self.relative(pose, wrists) - self.relative_xy
        yaw = angle_difference(angle_difference(pose.yaw, wrists.yaw), self.relative_yaw)
        self.residual += smoothing * (measured - self.residual)
        self.residual_yaw += smoothing * angle_difference(yaw, self.residual_yaw)
        self.max_slip = max(self.max_slip, float(np.linalg.norm(self.residual)))
        self.max_yaw_slip = max(self.max_yaw_slip, abs(self.residual_yaw))

    def step(self, now, dt, observed, wrists):
        self.update_frame(observed, wrists)
        both = all(wrists.pinching)
        self.incomplete_grip_since = (None if both else now if self.incomplete_grip_since is None
                                      else self.incomplete_grip_since)
        self.release_of_both_since = (None if any(wrists.touches) else now if self.release_of_both_since is None
                                      else self.release_of_both_since)
        slip = float(np.linalg.norm(self.residual))
        angle = abs(self.residual_yaw)
        risk = (
            not both or slip >= self.config["soft_slip_threshold_m"]
            or angle >= np.deg2rad(self.config["soft_yaw_threshold_deg"])
        )
        self.grip_boosted |= risk
        lost = (self.release_of_both_since is not None
                and now - self.release_of_both_since >= self.config["loss_confirm_s"])
        if lost or self.hold_since is not None and now - self.hold_since > self.config["recovery_timeout_s"]:
            self.state = "abort"
            return
        need_hold = (
            observed is None or slip >= self.config["hold_slip_threshold_m"]
            or self.incomplete_grip_since is not None
            and now - self.incomplete_grip_since >= self.config["pinch_interruption_s"]
        )
        if need_hold and self.hold_since is None:
            self.hold_since, self.stable_since = now, None
        if self.hold_since is not None:
            stable = both and observed is not None and slip < self.config["hold_slip_threshold_m"]
            self.stable_since = (now if self.stable_since is None else self.stable_since) if stable else None
            if self.stable_since is not None and now - self.stable_since >= self.config["resume_stable_s"]:
                self.hold_since = None
        self.state = "recover" if self.hold_since is not None else ("correct" if self.grip_boosted else "track")
        deadband = self.config["translation_deadband_m"]
        corrected = np.zeros(2) if slip <= deadband else self.residual * (1 - deadband / slip)
        # With poor contact, track the displaced grip briefly; with contact, undo the displacement.
        gain = self.config["position_gain"] if both else -0.45
        desired = bounded(-gain * corrected, self.config["maximum_translation_m"])
        yaw_deadband = np.deg2rad(self.config["yaw_deadband_deg"])
        yaw_delta = np.sign(self.residual_yaw) * max(0.0, angle - yaw_deadband)
        max_yaw = np.deg2rad(self.config["maximum_yaw_deg"])
        desired_yaw = float(np.clip(-self.config["yaw_gain"] * yaw_delta, -max_yaw, max_yaw))
        if observed is not None:
            self.current_xy += bounded(desired - self.current_xy, dt * self.config["translation_rate_m_s"])
            yaw_rate = dt * np.deg2rad(self.config["yaw_rate_deg_s"])
            self.current_yaw += float(np.clip(desired_yaw - self.current_yaw, -yaw_rate, yaw_rate))

    @property
    def grip(self):
        return self.grip_limit if self.grip_boosted else max(self.grip_limit, CLOSED - self.config["preload_m"])
