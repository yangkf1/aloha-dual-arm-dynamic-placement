"""Metric observations from RGB-D arrays and fixed camera calibration."""

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

OBSTACLE_COLORS = ("purple", "red", "yellow")


def angle_delta(target, current):
    return (target - current + np.pi / 2) % np.pi - np.pi / 2


@dataclass
class Measurement:
    center: np.ndarray
    size: np.ndarray
    yaw: float = 0.
    handles: np.ndarray | None = None
    guide_top: float | None = None
    radius: float | None = None


class Track:
    def __init__(self):
        self.samples = deque(maxlen=9)
        self.fit = None

    def add(self, time, value):
        if self.samples and time - self.samples[-1][0] > .30:
            self.samples.clear()
        self.samples.append((time, value))
        self.fit = None

    def predict(self, now, lead=0.):
        stamp, item = self.samples[-1]
        if len(self.samples) < 3:
            return item.center.copy(), item.yaw, np.zeros(3), .004
        if self.fit is None:
            times = np.array([t - stamp for t, _ in self.samples])
            design = np.column_stack((np.ones(len(times)), times))
            values = np.array([(*obs.center, angle_delta(obs.yaw, item.yaw)) for _, obs in self.samples])
            coefficients = np.linalg.lstsq(design, values, rcond=None)[0]
            residual = values - design @ coefficients
            self.fit = (*coefficients, np.sqrt(np.mean(residual[:, :3] ** 2)))
        intercept, speed, spread = self.fit
        horizon = max(0., now - stamp + lead)
        prediction = intercept + speed * horizon
        return prediction[:3], item.yaw + prediction[3], speed[:3], .003 + 2 * spread + .10 * horizon**2


def local_points(points, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return points @ np.array([[c, -s], [s, c]])


def rectangle(points):
    if len(points) < 35:
        return None
    rect = cv2.minAreaRect(points[:, :2].astype(np.float32))
    center, sides, angle = rect
    yaw = np.deg2rad(angle + (90. if sides[1] > sides[0] else 0.))
    return np.asarray(center), np.array(sorted(sides, reverse=True)), angle_delta(yaw, 0.)


class Observer:
    """Recognize visible surfaces by appearance, then fit their measured geometry."""

    def __init__(self, calibrations):
        self.calibrations = calibrations
        self.box_height = None
        self.handles_local = None
        self.tray_size = None
        self.guide_offset = None
        self.cyan_guides_seen = False

    def clouds(self, image, depth, calibration):
        ray_x, ray_y, origin, rotation = calibration
        r, g, b = np.moveaxis(image.astype(np.int16), -1, 0)
        masks = {
            "box": (b - r > 52) & (g - r > 26) & (b > g + 13),
            "tray": (g - r > 50) & (g - b > 44),
            "handle": (r - g > 32) & (g - b > 32) & (r - g < 190),
            "guide": (r > 145) & (g > 140) & (b < 105) & (np.abs(r - g) < 32),
            "guide_cyan": (g - r > 65) & (b - r > 65) & (np.abs(g - b) < 32),
            "yellow": (r > 151) & (g > 144) & (b < 95) & (np.abs(r - g) < 32),
            "purple": (r - g > 39) & (b - g > 36),
            "red": (r - g > 76) & (r - b > 77) & (np.abs(g - b) < 24),
        }
        result = {}
        for name, mask in masks.items():
            ys, xs = np.nonzero(mask)
            distance = depth[ys, xs]
            camera = np.column_stack((distance * ray_x[xs], -distance * ray_y[ys], -distance))
            points = origin + camera @ rotation.T
            if name in ("box", *OBSTACLE_COLORS):
                mask = np.zeros_like(mask, dtype=np.uint8)
                if len(points) == 0:
                    result[name] = points
                    continue
                if name == "box":
                    floor = np.median(points[:, 2])
                    keep = points[:, 2] > floor + .035
                else:
                    keep = np.ones(len(points), dtype=bool)
                mask[ys[keep], xs[keep]] = 1
                count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
                if count > 1:
                    label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
                    points = points[labels[ys, xs] == label]
                else:
                    points = points[:0]
            result[name] = points
        return result

    def measure(self, views):
        by_view = [self.clouds(image, depth, calibration)
                   for (image, depth), calibration in zip(views, self.calibrations[:len(views)], strict=True)]
        clouds = {name: np.concatenate([view[name] for view in by_view]) for name in by_view[0]}
        # The wooden support plane is the dominant height among warm pixels in the overhead view.
        warm = by_view[0]["handle"][:, 2]
        if len(warm) < 60:
            return {}
        millimetres, count = np.unique(np.rint(warm * 1000), return_counts=True)
        support = millimetres[np.argmax(count)] / 1000.
        clouds["box"] = clouds["box"][clouds["box"][:, 2] > support + .004]
        overhead = by_view[0]["box"]
        result = {}
        box = self.box(overhead[overhead[:, 2] > support + .004], clouds, support)
        if box is not None:
            result["box"] = box
        tray = self.tray(by_view, clouds["guide"], clouds["guide_cyan"])
        if tray is not None:
            result["tray"] = tray
        for name in OBSTACLE_COLORS:
            if name == "yellow" and not self.cyan_guides_seen:
                continue
            ball = self.sphere(clouds[name])
            if ball is None and name == "yellow":
                detected = [self.sphere(view[name]) for view in by_view]
                ball = next((item for item in detected if item is not None), None)
            if ball is not None:
                result[name] = ball
        return result

    def box(self, overhead, clouds, support):
        if len(overhead) < 40 or len(clouds["box"]) < 50:
            return None
        points = clouds["box"]
        high = np.quantile(overhead[:, 2], .98)
        fit = rectangle(overhead[overhead[:, 2] >= high - .012])
        if fit is None:
            return None
        center, size, yaw = fit
        if size[1] < .025 or size[0] > .65:
            return None
        if self.box_height is None:
            if .025 < high - support < .30:
                self.box_height = high - support
        if self.box_height is None:
            return None
        height = self.box_height
        if self.handles_local is None:
            handle = clouds["handle"]
            local = local_points(handle[:, :2] - center, yaw)
            inside = ((np.abs(local[:, 1]) < size[1] * .48)
                      & (np.abs(local[:, 0]) < size[0] * .92)
                      & (np.abs(handle[:, 2] - high) < .035))
            handles = []
            for sign in (-1, 1):
                side = inside & (sign * local[:, 0] > size[0] * .53)
                if np.count_nonzero(side) < 12:
                    return None
                points_local = local[side]
                xy = np.mean(np.quantile(points_local, [.02, .98], axis=0), axis=0)
                # The top and side pixels give the center of the grasp bar.
                z_limits = np.quantile(handle[side, 2], [.02, .98])
                handles.append([*xy, np.mean(z_limits) - (high - height)])
            self.handles_local = np.array(handles)
        center_3d = np.array([*center, high - height])
        return Measurement(center_3d, np.r_[size, height], yaw, self.handles_local.copy())

    def tray(self, views, old_guides, cyan_guides):
        candidates = []
        tray_views = [view["tray"] for view in views]
        for points in (*tray_views, np.concatenate(tray_views)):
            if len(points) < 60:
                continue
            millimetres, count = np.unique(np.rint(points[:, 2] * 1000), return_counts=True)
            top = millimetres[np.argmax(count)] / 1000.
            fit = rectangle(points[np.abs(points[:, 2] - top) < .004])
            if fit is not None:
                center, size, yaw = fit
                if self.tray_size is not None and np.any(np.abs(size / self.tray_size - 1.) > .20):
                    continue
                candidates.append((np.prod(size), center, size, yaw, top))
        if not candidates:
            return None
        _, center, size, yaw, top = max(candidates, key=lambda item: item[0])
        if size[1] < .035 or size[0] > .7:
            return None
        if self.tray_size is None:
            self.tray_size = size
        def guide_points(guides):
            local = local_points(guides[:, :2] - center, yaw)
            nearby = ((np.abs(local[:, 0]) < size[0] * .53)
                      & (np.abs(local[:, 1]) > size[1] * .38)
                      & (np.abs(local[:, 1]) < size[1] * .55)
                      & (guides[:, 2] > top + .006) & (guides[:, 2] < top + .12))
            return guides[nearby]

        cyan = guide_points(cyan_guides)
        if self.guide_offset is None and len(cyan) > 40:
            self.cyan_guides_seen = True
        if self.cyan_guides_seen:
            measured = cyan
        else:
            # Preserve the original color detection for the two-obstacle scenes.
            local = local_points(old_guides[:, :2] - center, yaw)
            nearby = ((np.abs(local[:, 0]) < size[0] * .60) & (np.abs(local[:, 1]) < size[1] * .60)
                      & (old_guides[:, 2] > top) & (old_guides[:, 2] < top + .12))
            measured = old_guides[nearby]
        if len(measured) > 20:
            height = np.quantile(measured[:, 2], .96) - top
            self.guide_offset = max(height, self.guide_offset or 0.)
        if self.guide_offset is None:
            return None
        return Measurement(np.array([*center, top]), size, yaw, guide_top=top + self.guide_offset)

    @staticmethod
    def sphere(points):
        if len(points) < 35:
            return None
        origin = np.median(points, axis=0)
        relative = points - origin
        length = np.linalg.norm(relative, axis=1)
        relative = relative[length <= 1.45 * np.quantile(length, .90)]
        if len(relative) < 35:
            return None
        matrix = np.column_stack((2 * relative, np.ones(len(relative))))
        fit = np.linalg.lstsq(matrix, np.sum(relative**2, axis=1), rcond=None)[0]
        radius_squared = fit[3] + fit[:3] @ fit[:3]
        if radius_squared <= 0.:
            return None
        radius = float(np.sqrt(radius_squared))
        if radius < .007 or radius > .09:
            return None
        if np.quantile(np.abs(np.linalg.norm(relative - fit[:3], axis=1) - radius), .90) > .005:
            return None
        return Measurement(origin + fit[:3], np.repeat(2 * radius, 3), radius=radius)
