"""Baseline trajectory control with numerical handling for sensor estimates."""

import numpy as np
from ruckig import RuckigError

from improvements.reference import Controller


class TrackingController(Controller):
    def motion_state(self, time):
        position, velocity, acceleration = super().motion_state(time)
        if velocity is None:
            return position, velocity, acceleration
        velocity = np.where(np.abs(velocity) < 1e-10, 0., velocity)
        acceleration = np.where(np.abs(acceleration) < 1e-10, 0., acceleration)
        return position, velocity, acceleration

    def score(self, action, trim, goal, target_speed, motors, time):
        try:
            return super().score(action, trim, goal, target_speed, motors, time)
        except RuckigError:
            return None, "trajectory generation failed", None
