"""Build RGB-D obstacle candidates from consistent camera observations."""

from dataclasses import replace

import numpy as np

from improvements.reference import OBSTACLE_COLORS, Observer


def sphere_candidates(fitted):
    """Fuse nearby centers from distinct views before considering single-view fits."""
    groups = []
    for value in fitted:
        if value is None:
            continue
        for group in groups:
            nearest = group[0]
            if (np.linalg.norm(value.center - nearest.center) <= .018
                    and .65 <= value.radius / nearest.radius <= 1.55):
                group.append(value)
                break
        else:
            groups.append([value])
    result = []
    for group in sorted(groups, key=len, reverse=True):
        center = np.median([value.center for value in group], axis=0)
        radius = float(np.median([value.radius for value in group]))
        result.append((replace(group[0], center=center, radius=radius, size=np.repeat(2 * radius, 3)), len(group)))
    return result


class MultiviewObserver(Observer):
    def clouds(self, image, depth, calibration):
        valid = np.isfinite(depth) & (depth > 0.)
        if not valid.all():
            image = image.copy()
            image[~valid] = 0
        return super().clouds(image, depth, calibration)

    def candidates(self, views):
        by_view = [self.clouds(rgb, depth, calibration)
                   for (rgb, depth), calibration in zip(views, self.calibrations, strict=True)]
        clouds = {name: np.concatenate([view[name] for view in by_view])
                  for name in ("box", "handle", "guide", "guide_cyan")}
        warm = by_view[0]["handle"][:, 2]
        result = {}
        if len(warm) >= 60:
            millimetres, counts = np.unique(np.rint(warm * 1000), return_counts=True)
            support = millimetres[np.argmax(counts)] / 1000.
            clouds["box"] = clouds["box"][clouds["box"][:, 2] > support + .004]
            box = by_view[0]["box"]
            detected = self.box(box[box[:, 2] > support + .004], clouds, support)
            if detected is not None:
                result["box"] = [(detected, 1)]
        tray = self.tray(by_view, clouds["guide"], clouds["guide_cyan"])
        if tray is not None:
            result["tray"] = [(tray, 1)]
        for name in OBSTACLE_COLORS:
            if name == "yellow" and not self.cyan_guides_seen:
                continue
            proposed = sphere_candidates(self.sphere(view[name]) for view in by_view)
            if proposed:
                result[name] = proposed
        return result
