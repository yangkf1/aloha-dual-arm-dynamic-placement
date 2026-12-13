"""Adapt the original closed-loop docking policy to a top-down packing handoff."""
import numpy as np
from .bridge import Kinematics, LiveController
from .kinematics import TopIK, ReachError, rz, ry
from improvements.controller.docking import DockingController
from improvements.controller.multiview import MultiviewObserver
from improvements.controller.tracking import MotionTrack
from improvements.reference import OBSTACLE_COLORS, angle_delta


class HandoffKinematics(Kinematics):
    """Select the inward, negative-wrist-pitch solution for a lateral grasp.

    The preceding top grasp ends in positive wrist pitch. Continuing on that
    branch can put the wrist roll at its limit as the tote moves across the
    table. Seed only the inverse solver, never the actuators or the live state.
    The original planner still interpolates from the measured motor positions.
    """
    def __init__(self):
        super().__init__()
        self.pregrasp = True

    def solve(self, pose, handles, backoff=0.):
        if self.pregrasp and backoff > 0:
            self.data.qpos[self.qpos] = self.model.key_qpos[0,self.qpos]
        elif self.pregrasp:
            self.pregrasp = False
        return super().solve(pose, handles, backoff)


class InvertedGrip(HandoffKinematics):
    """Exchange the two symmetric pads without changing either contact point."""
    inverted = True

    def solve(self,pose,handles,backoff=0.):
        rotation = rz(pose[3])
        for arm,offset in zip(self.arms,handles,strict=True):
            position,angle = arm.solve(self.model,self.data,pose[:3]+rotation @ offset,
                pose[3],backoff,-arm.sign,.0004,np.deg2rad(.35),max_iterations=self.ik_max_iterations)
            if position>.002 or angle>np.deg2rad(2.):
                return None
        return self.data.qpos[self.qpos].copy()


class TiltGrip(HandoffKinematics):
    """Use the extra rotation available about the two handle bars.

    A horizontal grasp makes wrist roll indeterminate during high crossings.
    Lift the tips symmetrically, keeping the TCP on the visual handle target.
    Use the same posture for planning, clearance previews and motor targets.
    The rule takes only the proposed box pose and the handle geometry.
    """
    def __init__(self,angle):
        super().__init__()
        self.ik = TopIK(self)
        self.angle = angle

    def solve(self,pose,handles,backoff=0.):
        rot = rz(pose[3])
        u = min(1.,max(0.,(pose[2]-.10)/.22))
        beta = self.angle*u*u*(3.-2.*u)
        target = []
        for i,(arm,offset) in enumerate(zip(self.arms,handles,strict=True)):
            sign = arm.sign
            frame = np.array([[sign,0.,0.],[0.,0.,-1.],[0.,sign,0.]])
            tool = rot @ ry(-sign*beta) @ frame
            tcp = pose[:3]+rot @ offset - rot[:,0]*sign*backoff
            try:
                target.append(self.ik.solve_rotation(i,tcp,tool,branch=-1))
            except ReachError:
                return None
        q = np.concatenate(target)
        self.data.qpos[self.qpos] = q
        return q


class PackedDocking(DockingController):
    """Keep the roll axes away from alignment and unload the pads on seating."""
    def __init__(self, initial, policy, *, rail=False):
        super().__init__(initial, policy)
        self.rail = rail
        if rail:
            from .rail import ProbeKinematics
            self.kin = ProbeKinematics(pregrasp=True)
            self.guard_kin = ProbeKinematics()
            self.planning_kin = ProbeKinematics()
            self.planning_kin.ik_max_iterations = 52
        else:
            self.kin = HandoffKinematics()

    def _payload_gap(self, spheres, pose):
        gap = super()._payload_gap(spheres,pose)
        if self.rail:
            from .rail import shaft_gap
            gap = min(gap,shaft_gap(self,spheres,pose))
        return gap

    def collision_margin(self, pose, target, motors, time, horizon, *, fresh_only=False):
        # A straight wrist can turn a small lateral motion into an almost
        # instantaneous half turn of the gripper. Test each predicted IK pose,
        # including the rolling planner's fallback and braking candidates.
        pitch = np.min(np.abs(target[[4,10]]))
        roll = np.max(np.abs((target-motors.position)[[3,5,9,11]]))
        if pitch < .075 or roll > .48 + 3.1*horizon:
            return -1.
        gap = super().collision_margin(pose,target,motors,time,horizon,fresh_only=fresh_only)
        if self.rail:
            gap = min(gap,self._payload_gap(self.spheres(time,horizon,fresh_only),pose))
        return gap

    def _dock_velocity(self, now, motors, tray, observation):
        command = super()._dock_velocity(now,motors,tray,observation)
        if self.opening_offset is not None or self.needs_regrip:
            return command
        # Following the camera alone can integrate a persistent small error
        # against the supporting tray. Blend in the arm reference so the hands
        # don't keep pushing down or twisting while the tote is already seated.
        ref = self.motion_state(now)[0]
        lag = observation.box - ref
        lag[3] = angle_delta(observation.box[3],ref[3])
        blend = np.clip((.090-observation.relative[2])/.060, 0., 1.)
        command += blend*np.array([3.,3.,3.6,3.2])*lag
        return np.clip(command,[-.114,-.114,-.072,-.42],[.114,.114,.055,.42])


class PackedLive(LiveController):
    """Use the original sensor interface and tracker with the packed-tote policy."""
    def __init__(self, initial, calibrations, policy, *, rail=False,rugged=False,flat=False,
                 entry="compact",planner="docking",inverted=False,grip_drop=0.,tilt=0.,bench=False,alloy=False,
                 rolling_place=False):
        if flat:
            from .crossing import RailCrossing
            cls = RailCrossing
            if rolling_place:
                from .study import RollingPlace
                cls = RollingPlace
            self.controller = cls(initial,policy,entry=entry,planner=planner,rail=rail,inverted=inverted,
                                           tilt=tilt,bench=bench)
        else:
            self.controller = PackedDocking(initial,policy,rail=rail)
        self.use_obstacles = True
        self.tracking = "kalman"
        self.observation_time_s = -1.
        self.motor_time_s = initial.time_s
        if alloy:
            from .rack_vision import RackObserver
            self.observer = RackObserver(calibrations,grip_drop)
        elif flat:
            from .flat_vision import FlatObserver
            self.observer = FlatObserver(calibrations,grip_drop)
        elif rugged:
            from .case_vision import CaseObserver
            self.observer = CaseObserver(calibrations)
        else:
            self.observer = MultiviewObserver(calibrations)
        self.tracks = {name: MotionTrack(ball=name!="tray") for name in ("tray",*OBSTACLE_COLORS)}
        self.controller.tracks.update(self.tracks)

    def observe(self,frame):
        detected = super().observe(frame)
        if getattr(self.controller,"bench",False):
            for name in OBSTACLE_COLORS:
                if name in detected:
                    self.controller.measured_radii[name]=detected[name].radius
        return detected

