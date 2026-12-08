"""Image-driven cart position, heading, velocity, and observation lifetime."""

from dataclasses import dataclass

import numpy as np


MAX_PREDICTION_AGE_S = 0.20
MAX_FRAME_GAP_S = 0.09
ACCEL_NOISE_M_S2 = 1.15


@dataclass(frozen=True)
class CartObservation:
    object_id: str
    time_s: float
    observation_time_s: float | None
    position_m: np.ndarray | None
    velocity_m_s: np.ndarray | None
    yaw_rad: float | None
    position_sigma_m: float | None
    marker_ids: tuple[int, ...]
    reprojection_px: float | None
    status: str


class CartTracker:
    measurement_matrix = np.eye(2, 4)

    def __init__(self):
        self.state = None
        self.covariance = None
        self.frame_time = None
        self.last_seen = None
        self.candidate = None
        self.rejected_count = 0

    @staticmethod
    def noise(pose):
        return max(0.0013, (0.001 + 0.0016 * pose.reprojection_px) / np.sqrt(len(pose.tag_ids)))

    def predict(self, dt):
        if self.state is None or dt <= 0:
            return
        transition = np.eye(4)
        transition[:2, 2:] = np.eye(2) * dt
        disturbance = np.vstack((np.eye(2) * dt**2 / 2, np.eye(2) * dt))
        self.state = transition @ self.state
        self.covariance = (transition @ self.covariance @ transition.T
                           + ACCEL_NOISE_M_S2**2 * disturbance @ disturbance.T)

    def correct(self, pose):
        h = self.measurement_matrix
        noise = self.noise(pose)**2 * np.eye(2)
        innovation = pose.center[:2] - h @ self.state
        variance = h @ self.covariance @ h.T + noise
        if innovation @ np.linalg.solve(variance, innovation) > 25:
            self.rejected_count += 1
            return False
        gain = np.linalg.solve(variance, h @ self.covariance).T
        self.state += gain @ innovation
        remainder = np.eye(4) - gain @ h
        self.covariance = remainder @ self.covariance @ remainder.T + gain @ noise @ gain.T
        return True

    def update(self, time_s, pose):
        if self.frame_time is not None and time_s <= self.frame_time:
            raise ValueError("cart timestamps must strictly increase")
        if pose is not None and abs(pose.time_s - time_s) > 1e-8:
            raise ValueError("cart measurement timestamp does not match its source frame")
        dt = 0.0 if self.frame_time is None else time_s - self.frame_time
        self.frame_time = time_s
        age = np.inf if self.last_seen is None else time_s - self.last_seen.time_s
        if age > MAX_PREDICTION_AGE_S:
            self.state = self.covariance = None
        if self.state is None:
            previous = self.candidate
            self.candidate = pose
            if pose is not None and previous is not None and 0 < time_s - previous.time_s <= MAX_FRAME_GAP_S:
                delta_t = time_s - previous.time_s
                velocity = (pose.center[:2] - previous.center[:2]) / delta_t
                self.state = np.r_[pose.center[:2], velocity]
                position_var = self.noise(pose)**2
                self.covariance = np.diag([position_var, position_var, 0.10**2, 0.10**2])
                self.last_seen = pose
                self.candidate = None
                return self.result("measured")
            return self.result("reacquiring" if pose is not None else "stale")
        self.predict(dt)
        if pose is not None and self.correct(pose):
            self.last_seen = pose
            return self.result("measured")
        return self.result("predicted")

    def result(self, status):
        last = self.last_seen
        uncertainty = None if self.covariance is None else float(
            np.sqrt(np.linalg.eigvalsh(self.covariance[:2, :2])[-1]))
        return CartObservation("cart", self.frame_time, None if last is None else last.time_s,
                               None if self.state is None else self.state[:2].copy(),
                               None if self.state is None else self.state[2:].copy(),
                               None if self.state is None else last.yaw,
                               uncertainty, () if last is None else last.tag_ids,
                               None if last is None else last.reprojection_px, status)
