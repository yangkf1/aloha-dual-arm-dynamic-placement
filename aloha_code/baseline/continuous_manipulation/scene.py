"""Physical tray and suspended obstacle with independent continuous motion."""

from pathlib import Path
from dataclasses import dataclass

import mujoco as mj
import numpy as np

from vision import HEIGHT, WIDTH


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "stage2_design" / "scene.xml"
TRAY_MATERIAL = (.07, .64, .10, 1.)
TOTE_MATERIAL = (.04, .40, .77, 1.)
FAST_CASE = "fast_target_multi_obstacle"
LATERAL_CASE = "continuous_lateral_tray"
MULTI_OBSTACLE_CASES = (FAST_CASE, LATERAL_CASE)
TRAY_HALF_STROKE_M = .122
TRAY_CRUISE_SPEED_M_S = (.025, .032)


@dataclass(frozen=True)
class Obstacle:
    name: str
    x: float
    lane_y: float
    z: float
    amplitude_x: float
    amplitude_y: float
    frequency: float
    rgba: tuple
    radius: float = .026
    amplitude_z: float = 0.
    frequency_z: float = 0.
    frequency_y: float | None = None

    @property
    def y_frequency(self):
        return self.frequency if self.frequency_y is None else self.frequency_y


PRIMARY = Obstacle("cart", 0., .024, .148, .050, .018, .29, (.73, .04, .63, 1.))
ADDITIONAL = (
    Obstacle("cart_b", -.138, .003, .099, .026, .012, .37, (.90, .012, .020, 1.), .024),
    Obstacle("cart_c", .188, .036, .090, .027, .013, .43, (.88, .77, .018, 1.), .020, .065, .23),
)


def obstacles_for(case):
    return (PRIMARY, *ADDITIONAL) if case in MULTI_OBSTACLE_CASES else (PRIMARY,)


def look_at_camera(spec, name, position, look_at, fovy):
    optical_z = np.asarray(position) - look_at
    optical_z /= np.linalg.norm(optical_z)
    optical_x = np.cross([0., 0., 1.], optical_z)
    optical_x /= np.linalg.norm(optical_x)
    optical_y = np.cross(optical_z, optical_x)
    spec.worldbody.add_camera(name=name, pos=position, xyaxes=[*optical_x, *optical_y], fovy=fovy)


def model_for(payload_x, payload_mass, obstacles=(PRIMARY,), *, clear_view=False):
    spec = mj.MjSpec.from_file(str(BASE))
    if clear_view:
        for geom in list(spec.worldbody.geoms):
            if geom.group == 1:
                spec.delete(geom)
        look_at_camera(spec, "lateral_demo", [.26, -.84, .36], [0., .03, .135], 51)
        look_at_camera(spec, "lateral_end", [.93, .10, .42], [0., .035, .12], 49)
        look_at_camera(spec, "markerless_opposite", [-.67, .12, .57], [0., .02, .12], 52)
    payload = spec.geom("restrained_payload")
    payload.pos[0] = payload_x
    payload.mass = payload_mass
    for geom in spec.body("tote").geoms:
        if not geom.name or geom.name.startswith(("left_handle", "right_handle")):
            geom.rgba = TOTE_MATERIAL if abs(geom.pos[0]) <= .105 else (.92, .45, .10, 1.)
    spec.geom("shelf").material = ""
    spec.geom("shelf").rgba = TRAY_MATERIAL
    rack = spec.body("rack")
    rack.quat = [1., 0., 0., 0.]
    for name, axis, kind, kp, kv in (
        ("receiver_x", [1, 0, 0], mj.mjtJoint.mjJNT_SLIDE, 3500., 155.),
        ("receiver_y", [0, 1, 0], mj.mjtJoint.mjJNT_SLIDE, 3500., 155.),
        ("receiver_yaw", [0, 0, 1], mj.mjtJoint.mjJNT_HINGE, 65., 3.0),
    ):
        rack.add_joint(name=name, axis=axis, type=kind, damping=1.0 if kind == mj.mjtJoint.mjJNT_SLIDE else .08)
        actuator = spec.add_actuator(name=name, target=name, trntype=mj.mjtTrn.mjTRN_JOINT)
        actuator.set_to_position(kp, kv=kv)
    spec.worldbody.add_camera(name="markerless_camera", pos=[0, .025, .97], quat=[1, 0, 0, 0], fovy=54)
    look_at_camera(spec, "markerless_oblique", [.59, -.45, .53], [0., -.015, .14], 54)
    for obstacle in obstacles:
        body = spec.worldbody.add_body(name=obstacle.name, mocap=True, pos=[.36, -.06, obstacle.z])
        geom = "suspended_ball" if obstacle.name == "cart" else f"suspended_ball_{obstacle.name}"
        body.add_geom(name=geom, type=mj.mjtGeom.mjGEOM_SPHERE, size=[obstacle.radius, 0, 0],
                      rgba=obstacle.rgba, contype=1, conaffinity=1)
    model = spec.compile()
    model.vis.global_.offwidth = WIDTH
    model.vis.global_.offheight = HEIGHT
    return model


class LateralDrive:
    """Integrate the seeded cruise speed along a rail with smooth reversals."""

    def __init__(self, seed, trial):
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, trial, 921]))
        self.turn_m = .009
        self.rail_span = 2 * TRAY_HALF_STROKE_M + self.turn_m
        start = float(self.rng.uniform(0., 2 * self.rail_span))
        speed = float(self.rng.uniform(*TRAY_CRUISE_SPEED_M_S))
        self.knots = [(0., start, speed)]

    def position(self, t):
        while t >= self.knots[-1][0]:
            then, distance, speed = self.knots[-1]
            duration = float(self.rng.uniform(.55, 1.35))
            new_speed = float(self.rng.uniform(*TRAY_CRUISE_SPEED_M_S))
            self.knots.append((then + duration, distance + .5 * (speed + new_speed) * duration, new_speed))
        end, _, final_speed = self.knots[-1]
        start, distance, speed = self.knots[-2]
        elapsed = t - start
        progress = distance + speed * elapsed + .5 * (final_speed - speed) * elapsed**2 / (end - start)
        position = self.rail_span - abs(progress % (2 * self.rail_span) - self.rail_span)
        d = min(position, self.rail_span - position)
        if d < self.turn_m:
            position += np.copysign((self.turn_m - d)**2 / (2 * self.turn_m), self.rail_span / 2 - position)
        return position - self.rail_span / 2


class SceneMotion:
    def __init__(self, model, seed, trial, case):
        ax = ("receiver_x", "receiver_y", "receiver_yaw")
        self.tray_controls = [model.actuator(name).id for name in ax]
        self.tray_qpos = [model.joint(name).qposadr.item() for name in ax]
        self.obstacles = [(spec, model.body(spec.name).mocapid.item()) for spec in obstacles_for(case)]
        self.fast_tray = case == FAST_CASE
        self.lateral_drive = LateralDrive(seed, trial) if case == LATERAL_CASE else None
        self.moving_tray = case in ("moving_target", "combined", *MULTI_OBSTACLE_CASES)
        self.moving_obstacle = case in ("moving_obstacle", "combined", *MULTI_OBSTACLE_CASES)
        rng = np.random.default_rng(np.random.SeedSequence([seed, trial, 319]))
        self.tray_phase, self.obstacle_phase = rng.uniform(0., 2 * np.pi, size=2)
        self.additional_phases = rng.uniform(0., 2 * np.pi, size=len(self.obstacles) - 1)

    def rapid_receiver(self, t, a):
        # Fast travel and a moving docking window repeat according to an independent drive command.
        cycle = (t + .20 * self.tray_phase) % 27.
        edge = max(0., min(1., (cycle - 15.8) / 1.2, (26.4 - cycle) / 1.3))
        window = edge * edge * (3. - 2. * edge)
        fast = 2 * np.pi * .47 * t + self.tray_phase
        x = (1. - window) * .126 * np.sin(fast) + window * .017 * np.sin(a)
        y = (1. - window) * .017 * np.cos(fast * .63) + window * .006 * np.cos(a)
        angle = 20. + (1. - window) * 7. * np.sin(fast * .72) + window * 2.4 * np.sin(a + .45)
        return x, y, np.deg2rad(angle)

    def step(self, data, *, initialize=False):
        time_s = float(data.time)
        a = 2 * np.pi * .16 * time_s + self.tray_phase
        x = .022 * np.sin(a) if self.moving_tray else 0.
        y = .006 * np.cos(a) if self.moving_tray else 0.
        angle = np.deg2rad(20. + (2.4 * np.sin(a + .45) if self.moving_tray else 0.))
        if self.fast_tray:
            x, y, angle = self.rapid_receiver(time_s, a)
        if self.lateral_drive is not None:
            x, y, angle = self.lateral_drive.position(time_s), 0., np.deg2rad(20.)
        data.ctrl[self.tray_controls] = [x, y, angle]
        if initialize:
            data.qpos[self.tray_qpos] = [x, y, angle]
        if self.moving_obstacle:
            for (spec, index), phase in zip(self.obstacles, (self.obstacle_phase, *self.additional_phases), strict=True):
                x_phase = 2 * np.pi * spec.frequency * time_s + phase
                y_phase = 2 * np.pi * spec.y_frequency * time_s + phase
                z = spec.z + spec.amplitude_z * np.sin(2 * np.pi * spec.frequency_z * time_s + phase)
                data.mocap_pos[index] = [spec.x + spec.amplitude_x * np.sin(x_phase),
                                         spec.lane_y + spec.amplitude_y * np.cos(y_phase), z]
        else:
            data.mocap_pos[self.obstacles[0][1]] = [.58, -.31, .148]
