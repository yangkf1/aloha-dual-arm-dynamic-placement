"""Online Cartesian control for the six-revolute-joint ViperX arm.

The tool center is the midpoint of the finger pads. Compute the elbow-down
solution of the two-link problem, then decompose the spherical wrist as XYX.
Only robot calibration is needed, never an object pose from the simulator.
"""
from math import atan2, acos, cos, sin, hypot, pi
import numpy as np


def rz(theta):
    c, s = cos(theta), sin(theta)
    return np.array(((c, -s, 0.), (s, c, 0.), (0., 0., 1.)))


def ry(theta):
    c, s = cos(theta), sin(theta)
    return np.array(((c, 0., s), (0., 1., 0.), (-s, 0., c)))


def wrap(a):
    return (a + pi) % (2. * pi) - pi


def top_rotation(side, yaw):
    # Tilt the right wrist toward the tote so it can reach the far side.
    return rz(yaw + side * pi) @ ry(pi / 2 - (0.31 if side else 0.))


class ReachError(ValueError):
    pass


class TopIK:
    def __init__(self, kin):
        self.arms = kin.arms
        self.base = [kin.model.body(side + '/base_link').pos.copy() for side in ('left', 'right')]
        self.wrist = [a.offset + [.069744 + .130, 0., -.003] for a in kin.arms]
        self.shoulder_z = .079 + .04805
        self.lengths = (hypot(.05955, .300), .300)
        self.phase = atan2(.300, .05955)

    def solve(self, side, tcp, yaw):
        rot = top_rotation(side, yaw)
        return self.solve_rotation(side,tcp,rot)

    def solve_rotation(self,side,tcp,rot,branch=1):
        wrist = tcp - rot @ self.wrist[side] - self.base[side]
        x, y, z = wrist
        z -= self.shoulder_z
        r = hypot(x, y)
        a, b = self.lengths
        c = (r*r + z*z - a*a - b*b) / (2*a*b)
        if abs(c) > 1.000001:
            raise ReachError(f'arm {side} cannot reach {tcp}, wrist distance {hypot(z, r):.3f}')
        angle = acos(max(-1., min(1., c)))
        az = atan2(y, x)
        shoulder = atan2(-z, r) - atan2(b*sin(angle), a+b*cos(angle)) + self.phase
        elbow = angle - self.phase
        wrist_rot = ry(-shoulder - elbow) @ rz(-az) @ rot
        pitch = branch*acos(max(-1., min(1., wrist_rot[0, 0])))
        roll = atan2(branch*wrist_rot[1, 0], -branch*wrist_rot[2, 0])
        spin = atan2(branch*wrist_rot[0, 1], branch*wrist_rot[0, 2])
        q = np.array([wrap(az - side*pi), shoulder, elbow, roll, pitch, spin])
        arm = self.arms[side]
        if np.any(q < arm.lower) or np.any(q > arm.upper):
            raise ReachError(f'arm {side} joint limit at {np.round(tcp,4)}: {np.round(q,3)}')
        return q

