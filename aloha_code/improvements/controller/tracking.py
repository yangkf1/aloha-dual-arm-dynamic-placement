"""Estimate short-horizon motion without supplying an environment motion law."""

from collections import deque

import numpy as np

from improvements.reference import angle_delta


class MotionTrack:
    """Independent position/velocity Kalman filters for XYZ and pi-periodic yaw."""

    def __init__(self, *, ball=False):
        self.ball = ball
        self.samples = deque(maxlen=2)
        self.pending = None
        self.rejected = 0
        self.reacquired = 0
        self.measurement_noise = np.square([.002 if ball else .0045] * 3 + [.055])
        self.process_noise = np.square([.35 if ball else .95] * 3 + [3.])
        self.gate_noise = np.square([.007 if ball else .012] * 3 + [.11])

    def _reset(self, time, value):
        self.position = np.r_[value.center, value.yaw]
        self.velocity = np.zeros(4)
        self.covariance = (self.measurement_noise.copy(), np.zeros(4), np.square([.20] * 3 + [.8]))
        self.samples.append((time, value))
        self.pending = None
        return value

    def _project(self, dt):
        var_pos, cross, var_vel = self.covariance
        noise = self.process_noise
        # Acceleration is an unknown disturbance over one observation interval.
        return (self.position + self.velocity * dt,
                var_pos + 2 * dt * cross + dt**2 * var_vel + noise * dt**4 / 4,
                cross + dt * var_vel + noise * dt**3 / 2,
                var_vel + noise * dt**2)

    def _confirm(self, time, candidates, age):
        if not candidates:
            self.pending = None
            return None
        value, support = candidates[0]
        if not self.samples and support >= 2:
            return self._reset(time, value)
        if self.samples:
            allowance = .045 + age * (.32 + np.linalg.norm(self.velocity[:3]))
            if (age < .20 or np.linalg.norm(value.center - self.samples[-1][1].center) > allowance):
                self.pending = None
                return None
        count = 1
        if self.pending is not None:
            stamp, prior, old_count = self.pending
            if (time - stamp <= .09 and np.linalg.norm(prior.center - value.center) < .040
                    and (not self.ball or .65 <= value.radius / prior.radius <= 1.55)):
                count += old_count
        self.pending = time, value, count
        if count >= (2 if support >= 2 else 3):
            self.reacquired += bool(self.samples)
            return self._reset(time, value)
        return None

    def update(self, time, candidates):
        """Choose an observation consistent with the track, or wait for corroboration."""
        if not self.samples:
            return self._confirm(time, candidates, 0.)
        stamp, previous = self.samples[-1]
        age = time - stamp
        if not candidates:
            self.pending = None
            return None
        predicted, var_pos, cross, var_vel = self._project(age)
        ranked = []
        size_compatible = []
        for value, support in candidates:
            if self.ball and not .62 <= value.radius / previous.radius <= 1.6:
                self.rejected += 1
                continue
            size_compatible.append((value, support))
            residual = np.r_[value.center - predicted[:3], angle_delta(value.yaw, predicted[3])]
            score = float(np.sum(residual**2 / (var_pos + self.measurement_noise + self.gate_noise)))
            # A stale filter cannot accept a large jump merely because its covariance grew.
            maximum_jump = .055 + .35 * min(age, .25)
            if score <= 16. and np.linalg.norm(value.center - predicted[:3]) <= maximum_jump:
                ranked.append((score / (1. + .35 * (support - 1)), value, support, residual))
            else:
                self.rejected += 1
        if not ranked or age > .30:
            return self._confirm(time, size_compatible, age)

        _, value, support, residual = min(ranked, key=lambda item: item[0])
        observation_noise = self.measurement_noise / min(support, 2)
        total = var_pos + observation_noise
        self.position = predicted + var_pos / total * residual
        self.velocity = self.velocity + cross / total * residual
        self.covariance = (var_pos * observation_noise / total, cross * observation_noise / total,
                           np.maximum(var_vel - cross**2 / total, 0.))
        self.samples.append((time, value))
        self.pending = None
        return value

    def predict(self, now, lead=0.):
        horizon = max(0., now - self.samples[-1][0] + lead)
        var_pos, cross, var_vel = self.covariance
        projected = self.position + horizon * self.velocity
        position_variance = np.maximum(var_pos + 2 * horizon * cross + horizon**2 * var_vel, 0.)
        spread = .003 + 2 * np.sqrt(position_variance[:3].max()) + .08 * horizon**2
        return projected[:3], projected[3], self.velocity[:3].copy(), float(spread)
