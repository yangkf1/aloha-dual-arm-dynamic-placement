"""Detect rigid bodies from unlabelled RGB images and metric range."""

import cv2
import mujoco as mj
import numpy as np

from vision import HEIGHT, WIDTH, Pose
from .scene import PRIMARY


class ColorDepthCamera:
    name = "markerless_camera"
    seated_height = None

    def __init__(self, renderer, model, data, obstacle_active, obstacles=(PRIMARY,)):
        self.renderer = renderer
        self.data = data
        self.options = mj.MjvOption()
        self.options.sitegroup[:] = 0
        self.obstacles = {obstacle.name: obstacle for obstacle in obstacles}
        self.wanted = {"tote", "rack"} | (self.obstacles.keys() if obstacle_active else set())
        self.views = {}
        for name in (self.name, "markerless_oblique"):
            renderer.update_scene(data, camera=name, scene_option=self.options)
            view = renderer.scene.camera[0]
            focal = HEIGHT * view.frustum_near / (view.frustum_top - view.frustum_bottom)
            ray_x = (np.arange(WIDTH) - (WIDTH - 1) * .5) / focal
            ray_y = (np.arange(HEIGHT) - (HEIGHT - 1) * .5) / focal
            index = model.camera(name).id
            origin = data.cam_xpos[index].copy()
            rotation = data.cam_xmat[index].reshape(3, 3).copy()
            self.views[name] = ray_x, ray_y, origin, rotation
        self.cameras = {}

    def frame(self, data):
        self.renderer.update_scene(data, camera=self.name, scene_option=self.options)
        return self.renderer.render()

    def estimate(self, rgb, time_s, tote_table_z=None):
        poses = self.measure(rgb, time_s, self.name, self.wanted)
        self.cameras = {name: self.name for name in poses}
        missing = self.wanted - poses.keys()
        if missing:
            camera = "markerless_oblique"
            self.renderer.update_scene(self.data, camera=camera, scene_option=self.options)
            extra = self.measure(self.renderer.render(), time_s, camera, missing)
            poses.update(extra)
            self.cameras.update({name: camera for name in extra})
        return poses, {}

    def measure(self, rgb, time_s, camera, wanted):
        self.renderer.enable_depth_rendering()
        try:
            depth = self.renderer.render()
        finally:
            self.renderer.disable_depth_rendering()
        r, g, b = np.moveaxis(rgb.astype(np.int16), -1, 0)
        masks = {
            "tote": (g - r > 30) & (b - r > 55) & (b >= g),
            "rack": (g - r > 42) & (g - b > 35),
            "cart": (r - g > 38) & (b - g > 37),
        }
        if "cart_b" in wanted:
            masks["cart_b"] = (r - g > 65) & (r - b > 65)
        if "cart_c" in wanted:
            masks["cart_c"] = (r > 150) & (g > 145) & (b < 95) & (np.abs(r - g) < 32)
        poses = {}
        for name, mask in masks.items():
            if name not in wanted:
                continue
            ys, xs = np.nonzero(mask)
            if len(xs) < 30:
                continue
            ranges = depth[ys, xs]
            ray_x, ray_y, origin, rotation = self.views[camera]
            points = origin + np.column_stack((ranges * ray_x[xs], -ranges * ray_y[ys], -ranges)) @ rotation.T
            if name == "tote":
                workspace = ((np.abs(points[:, 0]) < .205) & (points[:, 1] > -.32) & (points[:, 1] < .35)
                             & (points[:, 2] > .001) & (points[:, 2] < .385))
                points = points[workspace]
            elif name == "cart" and self.obstacles.get(name) == PRIMARY:
                workspace = ((np.abs(points[:, 0]) < .084) & (points[:, 1] > -.025) & (points[:, 1] < .075)
                             & (points[:, 2] > .119) & (points[:, 2] < .180))
                points = points[workspace]
            elif name in self.obstacles:
                obstacle = self.obstacles[name]
                workspace = ((np.abs(points[:, 0] - obstacle.x) < obstacle.amplitude_x + obstacle.radius + .007)
                             & (np.abs(points[:, 1] - obstacle.lane_y) < obstacle.amplitude_y + obstacle.radius + .007)
                             & (np.abs(points[:, 2] - obstacle.z) < obstacle.amplitude_z + obstacle.radius + .005)
                             & (points[:, 2] > .012))
                image_mask = np.zeros(mask.shape, dtype=np.uint8)
                image_mask[ys[workspace], xs[workspace]] = 1
                count, labels, stats, _ = cv2.connectedComponentsWithStats(image_mask, connectivity=8)
                if count < 2:
                    continue
                component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                workspace &= labels[ys, xs] == component
                points = points[workspace]
            if len(points) < 30:
                continue
            if name in self.obstacles:
                pose = self.ball(points, time_s, self.obstacles[name].radius)
            else:
                pose = self.rectangle(points, time_s, name)
            if pose is not None:
                poses[name] = pose
        return poses

    @staticmethod
    def ball(points, time_s, radius):
        matrix = np.column_stack((2 * points, np.ones(len(points))))
        proposal = np.linalg.lstsq(matrix, np.sum(points**2, axis=1), rcond=None)[0][:3]
        errors = np.abs(np.linalg.norm(points - proposal, axis=1) - radius)
        if np.quantile(errors, .85) > .004:
            return None
        return Pose(proposal, np.eye(3), time_s, 0., (), "rgbd_sphere")

    def rectangle(self, points, time_s, name):
        if name == "rack":
            top = points[np.abs(points[:, 2] - .030) < .002]
            extents = (.356, .210)
            top_offset = .030
        else:
            top_z = np.quantile(points[:, 2], .99)
            top = points[np.abs(points[:, 2] - top_z) < .006]
            extents = (.210, .140)
            top_offset = .130
        if len(top) < 40:
            return None
        center, sides, degrees = cv2.minAreaRect(np.asarray(top[:, :2], dtype=np.float32))
        length, width = sorted(sides, reverse=True)
        if abs(length - extents[0]) > .017 or abs(width - extents[1]) > .018:
            return None
        yaw = np.deg2rad(degrees + (90. if sides[1] > sides[0] else 0.))
        yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2
        c, s = np.cos(yaw), np.sin(yaw)
        axis_x = np.array([c, s, 0.])
        normal = np.array([0., 0., 1.])
        if name == "tote":
            _, _, basis = np.linalg.svd(top - top.mean(axis=0), full_matrices=False)
            normal = basis[-1] * np.sign(basis[-1, 2])
            if normal[2] < .94:
                return None
            axis_x -= (axis_x @ normal) * normal
            axis_x /= np.linalg.norm(axis_x)
        surface_z = float(np.median(top[:, 2] - (top[:, :2] - center) @ (-normal[:2] / normal[2])))
        surface = np.array([*center, surface_z])
        rotation = np.column_stack((axis_x, np.cross(normal, axis_x), normal))
        return Pose(surface - top_offset * normal, rotation, time_s, 0., (), "rgbd_rectangle")
