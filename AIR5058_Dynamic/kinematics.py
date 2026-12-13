"""Closed-form position and orientation for both ViperX 300S arms (m, rad)."""
from math import atan2, acos, cos, sin, hypot, pi
import numpy as np

# CAD dimensions in scene.xml. TCP is the midpoint of the two contact pads.
SHOULDER = np.array([[-.469, -.019, .14705], [.469, -.019, .14705]])
L1, L2 = hypot(.05955, .300), .300
ALPHA = atan2(.300, .05955)
PAD = np.array([.2151194, .00000274, -.0033484])
LOW = np.array([-3.14158, -1.85005, -1.76278, -3.14158, -1.8675, -3.14158])
HIGH = np.array([3.14158, 1.25664, 1.6057, 3.14158, 2.23402, 3.14158])
HOME = np.array([[-.291, -.187, .250], [.273, -.200, .241]])


def rz(a):
    c, s = cos(a), sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def ry(a):
    c, s = cos(a), sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rx(a):
    c, s = cos(a), sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def fk(side, q):
    """Base yaw, planar shoulder and elbow, then an X-Y-X wrist."""
    base, a, b, roll, pitch, spin = q
    yaw = rz(base + side*pi)
    arm = yaw @ ry(a+b)
    R = arm @ rx(roll) @ ry(pitch) @ rx(spin)
    wrist = SHOULDER[side] + yaw @ ry(a-ALPHA)[:, 0]*L1 + arm[:, 0]*L2
    return wrist + R @ PAD, R


def ik(side, tcp, rotation, branch=1):
    x, y, z = tcp - rotation @ PAD - SHOULDER[side]
    r, az = hypot(x, y), atan2(y, x)
    c = (r*r + z*z - L1*L1 - L2*L2)/(2*L1*L2)
    if abs(c) > 1.000001:
        raise ValueError("wrist beyond reach")
    theta = acos(max(-1., min(1., c)))
    a = atan2(-z, r) - atan2(L2*sin(theta), L1 + L2*cos(theta)) + ALPHA
    b = theta - ALPHA
    W = ry(-a-b) @ rz(-az) @ rotation
    pitch = branch*acos(max(-1., min(1., W[0, 0])))
    roll = atan2(branch*W[1, 0], -branch*W[2, 0])
    spin = atan2(branch*W[0, 1], branch*W[0, 2])
    q = np.array([(az-side*pi+pi) % (2*pi)-pi, a, b, roll, pitch, spin])
    if np.any((q < LOW) | (q > HIGH)):
        raise ValueError(f"arm {side} joint limit at {np.round(tcp, 3)}")
    return q


def top(side, p, yaw=0.):
    return ik(side, p, rz(yaw + side*pi) @ ry(pi/2 - .31*side))


def grasp(pose, gap=0.):
    """One coordinated target. Both fingers straddle each horizontal handle."""
    R = rz(pose[3])
    u = min(1., max(0., (pose[2]-.10)/.20))
    tilt = np.deg2rad(16.) * u*u*(3-2*u)
    joints = []
    for i, sign in enumerate((1, -1)):
        tcp = pose[:3] + R @ [-sign*(.139+gap), 0., .121]
        tool = R @ ry(-sign*tilt) @ [[sign, 0, 0], [0, 0, -1], [0, sign, 0]]
        joints.append(ik(i, tcp, tool, branch=-1))
    return np.array(joints)
