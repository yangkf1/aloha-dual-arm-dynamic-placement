"""Calibrated image-only pose observations for the Stage 2 docking fixture."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "stage2_design" / "scene.xml"
CAMERA = "overhead_cam"
WIDTH, HEIGHT = 1280, 720
TAG_SIDE_M = 0.056
QUIET_RATIO = 4 / 3
TAG_LAYOUT = {
    "tote": {0: (-0.046, 0.032, 0.1317), 1: (0.046, -0.032, 0.1317)},
    "rack": {2: (-0.139, -0.043, 0.0307), 3: (0.139, 0.043, 0.0307)},
}
# Top-left, top-right, bottom-right and bottom-left in the marker frame.
TAG_CORNERS = TAG_SIDE_M / 2 * np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]])


def marker_dictionary():
    return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def visual_fixture(payload_x, payload_y, payload_mass):
    """Add visual marker plates while preserving the compiled rigid-body inertia."""
    spec = mj.MjSpec.from_file(str(SCENE))
    payload = spec.geom("restrained_payload")
    payload.pos[:2] = [payload_x, payload_y]
    payload.mass = payload_mass
    top = TAG_CORNERS * QUIET_RATIO
    bottom = top - [0, 0, 0.001]
    faces = [
        0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7,
        0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5,
        2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7,
    ]
    spec.add_mesh(name="fiducial_plate", uservert=np.vstack((top, bottom)).ravel(),
                  userface=faces, usertexcoord=[0, 0, 1, 0, 1, 1, 0, 1] * 2,
                  userfacetexcoord=faces)
    dictionary = marker_dictionary()
    for body, tags in TAG_LAYOUT.items():
        for tag, center in tags.items():
            marker = cv2.aruco.generateImageMarker(dictionary, tag, 144)
            padded = np.pad(marker, 24, constant_values=255)
            rgb = np.repeat(padded[:, :, None], 3, axis=2)
            texture = f"tag_texture_{tag}"
            spec.add_texture(name=texture, type=mj.mjtTexture.mjTEXTURE_2D, width=192,
                             height=192, nchannel=3, data=rgb.ravel())
            texture_slots = [""] * int(mj.mjtTextureRole.mjNTEXROLE)
            texture_slots[int(mj.mjtTextureRole.mjTEXROLE_RGB)] = texture
            material = f"tag_material_{tag}"
            spec.add_material(name=material, textures=texture_slots, emission=0.25,
                              specular=0, shininess=0)
            spec.body(body).add_geom(name=f"fiducial_{tag}", type=mj.mjtGeom.mjGEOM_MESH,
                                     meshname="fiducial_plate", material=material, pos=center,
                                     mass=0, contype=0, conaffinity=0)
    model = spec.compile()
    model.vis.global_.offwidth = WIDTH
    model.vis.global_.offheight = HEIGHT
    return model


@dataclass(frozen=True)
class Pose:
    center: np.ndarray
    rotation: np.ndarray
    time_s: float
    reprojection_px: float
    tag_ids: tuple[int, ...]
    method: str

    @property
    def yaw(self):
        return float(np.arctan2(self.rotation[1, 0], self.rotation[0, 0]))


class ImagePoseEstimator:
    """Estimate tote and rack transforms from RGB frames and surveyed tag offsets."""

    def __init__(self, renderer, model, data, max_reprojection_px=1.25):
        self.renderer = renderer
        self.options = mj.MjvOption()
        # Use the original scene geometry and light without overlaid sites.
        self.options.sitegroup[:] = 0
        renderer.update_scene(data, camera=CAMERA, scene_option=self.options)
        view = renderer.scene.camera[0]
        camera_id = model.camera(CAMERA).id
        height_at_near = view.frustum_top - view.frustum_bottom
        fy = HEIGHT * view.frustum_near / height_at_near
        sensor_width = model.cam_sensorsize[camera_id, 0]
        fx = WIDTH * model.cam_intrinsic[camera_id, 0] / sensor_width if sensor_width else fy
        cx = (WIDTH - 1) / 2 - fx * view.frustum_center / view.frustum_near
        cy = HEIGHT * view.frustum_top / height_at_near - 0.5
        self.intrinsics = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        self.inverse_intrinsics = np.linalg.inv(self.intrinsics)
        self.camera_origin = data.cam_xpos[camera_id].copy()
        self.world_from_cv = data.cam_xmat[camera_id].reshape(3, 3).copy() @ np.diag([1, -1, -1])
        self.max_reprojection_px = max_reprojection_px
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(marker_dictionary(), params)
        self.previous = {}

    def frame(self, data):
        self.renderer.update_scene(data, camera=CAMERA, scene_option=self.options)
        return self.renderer.render()

    def estimate(self, rgb, time_s, tote_table_z=None):
        corners, ids, _ = self.detector.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        if ids is None:
            return {}, {}
        detections = {int(tag): points.reshape(4, 2) for tag, points in zip(ids.flat, corners, strict=True)}
        measurements = {}
        for body, tags in TAG_LAYOUT.items():
            tag_ids = tuple(tag for tag in tags if tag in detections)
            if tag_ids:
                level_z = 0.0 if body == "rack" else tote_table_z
                pose = self._fit(body, tag_ids, detections, time_s, level_z)
                if pose is not None:
                    measurements[body] = pose
                    self.previous[body] = pose
        return measurements, detections

    def _fit(self, body, tag_ids, detections, time_s, level_z):
        plane_origin = np.array([0, 0, TAG_LAYOUT[body][tag_ids[0]][2]])
        object_points = np.vstack([
            np.asarray(TAG_LAYOUT[body][tag]) + TAG_CORNERS - plane_origin for tag in tag_ids
        ])
        image_points = np.vstack([detections[tag] for tag in tag_ids]).astype(np.float64)
        level = self._fit_level(object_points, image_points, plane_origin[2], level_z, time_s, tag_ids)
        if level_z is not None:
            return level
        count, rotations, translations, _ = cv2.solvePnPGeneric(
            object_points, image_points, self.intrinsics, None, flags=cv2.SOLVEPNP_IPPE,
        )
        candidates = []
        for rvec, tvec in zip(rotations[:count], translations[:count], strict=True):
            if not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
                continue
            rvec, tvec = cv2.solvePnPRefineLM(
                object_points, image_points, self.intrinsics, None, rvec.copy(), tvec.copy(),
            )
            rotation_cv, _ = cv2.Rodrigues(rvec)
            if np.min((object_points @ rotation_cv.T + tvec.ravel())[:, 2]) <= 0:
                continue
            rotation = self.world_from_cv @ rotation_cv
            if rotation[2, 2] < 0.75:
                continue
            reprojection, _ = cv2.projectPoints(object_points, rvec, tvec, self.intrinsics, None)
            error = float(np.sqrt(np.mean(np.sum((reprojection.reshape(-1, 2) - image_points) ** 2, axis=1))))
            if error > self.max_reprojection_px:
                continue
            center = self.camera_origin + self.world_from_cv @ tvec.ravel() - rotation @ plane_origin
            pose = Pose(center, rotation, time_s, error, tag_ids, "pnp")
            previous = self.previous.get(body)
            change = 0 if previous is None else np.linalg.norm(center - previous.center)
            candidates.append((error + min(change, 0.04) * 4 + 3.5 * (1 - rotation[2, 2]), pose))
        general = min(candidates, key=lambda candidate: candidate[0])[1] if candidates else None
        if (level is not None and level.reprojection_px <= 0.95
                and (general is None or level.reprojection_px <= general.reprojection_px + 0.55)):
            return level
        return general

    def _fit_level(self, points, pixels, tag_z, body_z, time_s, tag_ids):
        rays = np.column_stack((pixels, np.ones(len(pixels)))) @ self.inverse_intrinsics.T
        world_rays = rays @ self.world_from_cv.T
        if np.any(world_rays[:, 2] >= 0):
            return None
        ray_plane = -world_rays[:, :2] / world_rays[:, 2, None]
        local = points[:, :2]
        local_mean, ray_mean = local.mean(axis=0), ray_plane.mean(axis=0)
        local_shifted = local - local_mean
        rays_shifted = ray_plane - ray_mean
        cross = local_shifted.T @ rays_shifted
        u, _, vt = np.linalg.svd(cross)
        rotation = np.eye(3)
        rotation[:2, :2] = vt.T @ np.diag([1, np.linalg.det(vt.T @ u.T)]) @ u.T
        method = "level"
        if body_z is None:
            scale = float(np.sum((local_shifted @ rotation[:2, :2].T) * rays_shifted)
                          / np.sum(local_shifted ** 2))
            if scale <= 0:
                return None
            distance = 1 / scale
            body_z = self.camera_origin[2] - distance - tag_z
            if not -0.03 <= body_z <= 0.25:
                return None
            method = "upright"
        distance = self.camera_origin[2] - body_z - tag_z
        xy = self.camera_origin[:2] + distance * ray_mean - rotation[:2, :2] @ local_mean
        center = np.array([*xy, body_z])
        world = points @ rotation.T + center + [0, 0, tag_z]
        cv_points = (world - self.camera_origin) @ self.world_from_cv
        projected = (cv_points @ self.intrinsics.T)[:, :2] / cv_points[:, 2, None]
        error = float(np.sqrt(np.mean(np.sum((projected - pixels) ** 2, axis=1))))
        if error <= self.max_reprojection_px:
            return Pose(center, rotation, time_s, error, tag_ids, method)
        return None
