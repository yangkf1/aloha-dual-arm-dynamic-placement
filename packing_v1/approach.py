"""A short, synchronized fingertip path into the two lateral grips.

Prescribe the fingertip position and let the last three joints rotate toward
their side-grasp configuration. Solving the first three joints analytically
avoids the unstable wrist decomposition at zero wrist pitch. Targets are built
from the current encoder readings and the current RGB-D estimate.
"""
from math import atan2, acos, hypot, sqrt, sin, cos, pi
import numpy as np
from .kinematics import TopIK, rz, ry, wrap, ReachError
from .bridge import Kinematics
from improvements.reference import trajectory


def rx(a):
    c,s = cos(a),sin(a)
    return np.array([[1.,0.,0.],[0.,c,-s],[0.,s,c]])


def constrained_ik(ik,side,p,wrist):
    """Solve shoulder and elbow with a free tool orientation at the given TCP."""
    roll,pitch,spin = wrist
    tip = rx(roll) @ ry(pitch) @ rx(spin) @ ik.wrist[side] + [ik.lengths[1],0.,0.]
    x,y,z = p-ik.base[side]-[0.,0.,ik.shoulder_z]
    span = x*x+y*y-tip[1]*tip[1]
    if span<=0.:
        raise ReachError("tool path crosses the shoulder axis")
    radial = sqrt(span)
    az = atan2(y,x)-atan2(tip[1],radial)
    a,b = ik.lengths[0],hypot(tip[0],tip[2])
    c = (span+z*z-a*a-b*b)/(2*a*b)
    if abs(c)>1.0000001:
        raise ReachError("side approach is outside reach")
    delta = acos(np.clip(c,-1.,1.))
    shoulder = atan2(-z,radial)-atan2(b*sin(delta),a+b*cos(delta))+ik.phase
    elbow = delta-ik.phase+atan2(tip[2],tip[0])
    return np.array([wrap(az-side*pi),shoulder,elbow,roll,pitch,spin])


class SideApproach:
    def __init__(self,kin,motors,center,handles,backoff):
        ik = TopIK(kin)
        kin.set_joints(motors.position,motors.fingers)
        positions = kin.tool_centers()
        angle = rz(center[3])
        paths = []
        u = np.linspace(0.,1.,121)
        for i,arm in enumerate(kin.arms):
            fwd = angle[:,0]*arm.sign
            closing = np.array([0.,0.,-arm.sign if getattr(kin,"inverted",False) else arm.sign])
            rot = np.column_stack((fwd,closing,np.cross(fwd,closing)))
            end = center[:3]+angle @ handles[i]-backoff*fwd
            q1 = ik.solve_rotation(i,end,rot,branch=-1)
            q0 = motors.position[6*i:6*i+6]
            # Complete most of the wrist change before fully descending. The
            # arc never sweeps out to the front edge of the table.
            path = []
            for s in u:
                xyz = positions[i]+s*(end-positions[i])
                xyz[2] += .017*sin(pi*s)
                wrist = q0[3:]+s*(q1[3:]-q0[3:])
                q = constrained_ik(ik,i,xyz,wrist)
                path.append(q)
            paths.append(np.array(path))
        q = np.concatenate(paths,axis=1)
        if np.max(abs(q[0]-motors.position))>1.e-4 or np.max(abs(np.diff(q,axis=0)))>.095:
            raise ReachError("discontinuous wrist branch")
        if np.any(q<kin.limits[0]) or np.any(q>kin.limits[1]):
            raise ReachError("joint limit during side approach")
        self.samples = len(u)-1
        self.q = q
        self.dq = np.gradient(q,axis=0)*self.samples
        self.ddq = np.gradient(self.dq,axis=0)*self.samples
        # One scalar progress curve keeps both grippers in phase. Respect joint
        # rates at the most demanding point of the particular observed path.
        vmax = min(.45,1.66/np.max(abs(self.dq)))
        acceleration = min(1.00,3.5/np.max(abs(self.dq)))
        zero = np.zeros(1)
        self.curve = trajectory(zero,zero,zero,np.ones(1),zero,[vmax],[acceleration],[4.6])
        self.duration = self.curve.duration
        dofs = np.concatenate([a.dof for a in kin.arms])
        actuators = np.concatenate([a.actuators for a in kin.arms])
        self.lead = kin.model.dof_damping[dofs]/kin.model.actuator_gainprm[actuators,0]

    def at_time(self,t):
        (s,),(v,),(a,) = self.curve.at_time(min(max(0.,t),self.duration))
        index = np.clip(s,0.,1.)*self.samples
        k = min(int(index),self.samples-1)
        f = index-k
        q,dq,ddq = ((1.-f)*arr[k]+f*arr[k+1] for arr in (self.q,self.dq,self.ddq))
        return q,dq*v,ddq*v*v+dq*a

    def servo(self,elapsed,reference,motors):
        # Match the damping compensation of the packing driver. The reference
        # in the logs is still the planned, uncompensated fingertip position.
        velocity = self.at_time(elapsed)[1]
        correction = np.clip(.78*(reference-motors.position),-.025,.025)
        return reference + self.lead*velocity + correction


def enter_side_grasp(controller,time,motors,box,tray):
    controller.pick = controller.object_pose(box)
    controller.handles = box.handles
    controller.dimensions = box.size
    controller.frozen_tray = tray
    try:
        controller.plan = SideApproach(controller.kin,motors,controller.pick,box.handles,controller.backoff)
    except ReachError as e:
        return controller.stop(str(e),time)
    controller.kin.pregrasp = False
    controller.target = controller.plan.at_time(0.)[0]
    controller.route_name = "side approach"
    controller.transition("Move to pregrasp",time)


def close_on_handles(controller,time,motors,box):
    elapsed = time-controller.phase_start
    if box is None:
        if elapsed>2.:
            controller.stop("visual handle observation expired",time)
        return
    f = np.clip(elapsed/.76,0.,1.)
    u = f*f*f*(10.+f*(-15.+6.*f))
    if not controller.ik_command(controller.object_pose(box),motors,controller.backoff*(1.-u)):
        return controller.stop("side grip target unreachable",time)
    if elapsed>.90:
        controller.grip = controller.hold_grip
        controller.transition("Confirm grasp from motors",time)
