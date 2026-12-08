"""The runtime interface exposed to the controller."""

from dataclasses import dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True, slots=True)
class RGBDFrame:
    time_s: float
    views: tuple[tuple[np.ndarray, np.ndarray], ...]

    def __post_init__(self):
        if not isfinite(self.time_s) or self.time_s < 0 or type(self.views) is not tuple or not self.views:
            raise ValueError("Camera data requires a timestamp and at least one RGB-D view")
        for view in self.views:
            if type(view) is not tuple or len(view) != 2:
                raise ValueError("Each camera view contains exactly RGB and depth")
            rgb, depth = view
            if (type(rgb) is not np.ndarray or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8
                    or type(depth) is not np.ndarray or depth.shape != rgb.shape[:2]
                    or depth.dtype.kind != "f"):
                raise ValueError("Camera view must contain RGB uint8 and matching floating-point depth")


@dataclass(frozen=True, slots=True)
class MotorFrame:
    time_s: float
    position: np.ndarray
    velocity: np.ndarray
    fingers: np.ndarray
    grip_effort: np.ndarray

    def __post_init__(self):
        if not isfinite(self.time_s) or self.time_s < 0:
            raise ValueError("Motor data requires a nonnegative timestamp")
        for name, length in (("position", 12), ("velocity", 12), ("fingers", 4), ("grip_effort", 2)):
            value = getattr(self, name)
            if (type(value) is not np.ndarray or value.shape != (length,) or value.dtype.kind != "f"
                    or not np.isfinite(value).all()):
                raise ValueError(f"{name} must contain {length} finite motor values")
