"""RGB-D and motor feedback control of the rugged box. No simulator input."""
from math import ceil, sin, cos
import numpy as np
from .policy import PackController, PackStop, RIGHT, LEFT, DT, PUSH_GRIP, ease
from .scene import PARK
from .vision import PackVision
from .kinematics import rz,ry
from .case import SIDE_PARK, CATCH_TRAVEL, OPEN_ANGLE, PIVOT, side_pose, rim_point


class CasePack(PackController):
    def __init__(self,kinematics,calibration):
        super().__init__(kinematics,calibration)
        self.vision = PackVision(calibration,rugged=True)
        self.xyz[RIGHT] = SIDE_PARK
        self.goal[6:] = side_pose(self.ik,SIDE_PARK)
        self.pitch = 0.
        self.incline = np.array([0.,.31])

    def lateral(self,end,yaw,pitch,duration=None):
        start = self.xyz[RIGHT].copy()
        rot,theta = self.yaw[RIGHT],self.pitch
        q = side_pose(self.ik,end,yaw,pitch)
        seconds = max(.30,1.70*np.linalg.norm(end-start)/.32,
                      np.max(abs(q-self.goal[6:]))*1.10, duration or 0.)
        n = ceil(seconds/DT)
        for i in range(1,n+1):
            w = ease(i/n)
            self.xyz[RIGHT] = start+(end-start)*w
            self.pitch = theta+(pitch-theta)*w
            self.yaw[RIGHT] = rot+(yaw-rot)*w
            self.point_at_rim()
            yield
        yield from self.hold(.13)
        if np.linalg.norm(self.measured[RIGHT]-end)>.007:
            raise PackStop(self.action+": side approach blocked")

    def point_at_rim(self):
        q = side_pose(self.ik,self.xyz[RIGHT],self.yaw[RIGHT],self.pitch)
        self.speed[6:] = (q-self.goal[6:])/DT
        self.goal[6:] = q

    def hinge(self,opening):
        self.side = RIGHT
        angle = self.seen.hinge_angle
        tote = self.seen.tote
        if angle is None or tote is None:
            raise PackStop("Rim not localized")
        angle = np.clip(angle,0.,OPEN_ANGLE)
        end = OPEN_ANGLE+.007 if opening else -.005
        self.grip[RIGHT] = .023
        self.mark("Approach lid edge")
        yield from self.lateral(tote.world(rim_point(angle,.044)),tote.yaw,angle)
        self.mark("Capture lifting lip")
        yield from self.lateral(tote.world(rim_point(angle)),tote.yaw,angle,.56)
        self.grip[RIGHT] = .007
        yield from self.hold(.29)
        if min(self.motors.fingers[2:])<.010:
            raise PackStop("Missed lifting lip")
        self.mark("Swing lid open" if opening else "Swing lid closed")
        n = ceil(2.25/DT)
        for i in range(1,n+1):
            self.pitch = angle+(end-angle)*ease(i/n)
            self.xyz[RIGHT] = tote.world(rim_point(self.pitch))
            self.point_at_rim()
            if min(self.motors.fingers[2:])<.0095:
                raise PackStop("Grip lost during hinge rotation")
            yield
        yield from self.hold(.15)
        self.mark("Release lifting lip")
        self.grip[RIGHT] = .023
        yield from self.hold(.23)
        stop = np.clip(end,0.,OPEN_ANGLE)
        yield from self.lateral(tote.world(rim_point(stop,.044)),tote.yaw,stop,.56)
        self.mark("Clear hinged lid")
        yield from self.lateral(SIDE_PARK,0.,0.)
        self.mark("Inspect hinge")
        def verified(s):
            return s.tote is not None and s.hinge_angle is not None and (
                s.hinge_angle>OPEN_ANGLE-.095 if opening else abs(s.hinge_angle)<.036)
        yield from self.check("open" if opening else "closed",verified)

    def wrist_up(self):
        # Change grasp orientation in free space, with bounded joint rates.
        start = self.goal[6:].copy()
        delta = self.ik.solve(RIGHT,PARK[RIGHT],0.)-start
        n = ceil(1.06*np.max(np.abs(delta))/DT)
        self.mark("Reorient above workbench")
        for i in range(1,n+1):
            q = start+ease(i/n)*delta
            self.speed[6:] = (q-self.goal[6:])/DT
            self.goal[6:] = q
            self.kin.set_joints(self.goal,self.motors.fingers)
            self.xyz[RIGHT] = self.kin.tool_centers()[RIGHT]
            yield
        self.xyz[RIGHT] = PARK[RIGHT].copy()
        yield from self.hold(.18)

    def clasp_both(self):
        yield from self.check("clasps visible",lambda s:s.tote is not None and s.clasps is not None)
        tote = self.seen.tote
        initial = self.seen.clasps
        self.grip[:] = PUSH_GRIP
        self.mark("Align above orange catches")
        def push(side,progress):
            angle = (CATCH_TRAVEL-initial[side])*(1-progress)
            y = PIVOT[1]-.046*sin(angle)-.003*cos(angle)-.010
            z = PIVOT[2]+.046*cos(angle)-.0095
            return tote.world([PIVOT[0]*(2*side-1),y,z])
        def outside(side,dz):
            return push(side,0.)+tote.world([0.,-.018,dz])-tote.p
        yield from self.together([outside(i,.047) for i in (LEFT,RIGHT)],tote.yaw,.30)
        self.mark("Lower outside clasps")
        yield from self.together([outside(i,0.) for i in (LEFT,RIGHT)],tote.yaw,.13)
        self.mark("Press both clasps")
        yield from self.together([push(i,0.) for i in (LEFT,RIGHT)],tote.yaw,.083)
        n = ceil(1.05/DT)
        for j in range(1,n+1):
            for i in (LEFT,RIGHT):
                self.set_top(i,push(i,ease(j/n)),tote.yaw)
            yield
        yield from self.hold(.15)
        self.mark("Release catches")
        yield from self.together([push(i,1.)+tote.world([0.,-.026,.013])-tote.p
                                  for i in (LEFT,RIGHT)],tote.yaw,.13)
        yield from self.together([outside(i,.049) for i in (LEFT,RIGHT)],tote.yaw,.17)
        yield from self.together(PARK,0.,.38,retreat=True)
        self.mark("Verify both clasps")
        yield from self.check("locked",lambda s:s.clasps is not None and min(s.clasps)>CATCH_TRAVEL-.071
                              and s.hinge_angle is not None and abs(s.hinge_angle)<.028)

    def inclined(self,side,tip,yaw,tilt):
        return self.ik.solve_rotation(side,tip,rz(yaw+side*np.pi)@ry(np.pi/2-tilt))

    def set_top(self,side,tip,yaw):
        segment = slice(side*6,side*6+6)
        self.xyz[side],self.yaw[side] = tip,yaw
        q = self.inclined(side,tip,yaw,self.incline[side])
        self.speed[segment] = (q-self.goal[segment])/DT
        self.goal[segment] = q

    def together(self,targets,yaw,speed,retreat=False):
        start = self.xyz.copy()
        rot = self.yaw.copy()
        diff = np.asarray(targets)-start
        tilt0 = self.incline.copy()
        tilt1 = np.array([0.,.31] if retreat else [.48,.48])
        q = np.concatenate([self.inclined(i,targets[i],yaw,tilt1[i]) for i in (LEFT,RIGHT)])
        duration = max(.24,1.70*np.max(np.linalg.norm(diff,axis=1))/speed,1.06*np.max(abs(q-self.goal)))
        n = ceil(duration/DT)
        for j in range(1,n+1):
            w = ease(j/n)
            self.incline[:] = tilt0+w*(tilt1-tilt0)
            for i in (LEFT,RIGHT):
                self.set_top(i,start[i]+diff[i]*w,rot[i]+(yaw-rot[i])*w)
            yield
        yield from self.hold(.12)
        error = np.max(np.linalg.norm(self.measured-self.xyz,axis=1))
        if error>.009:
            raise PackStop(f"{self.action}: finger tracking error {1000*error:.1f} mm")

    def _pack(self):
        self.mark("Survey")
        yield from self.hold(.17)
        yield from self.check("initial",lambda s:s.tote is not None and s.supply is not None
                              and s.hinge_angle is not None and abs(s.hinge_angle)<.03
                              and s.clasps is not None and max(s.clasps)<.13)
        yield from self.hinge(True)
        self.step = 2
        # Close across the other dimension so the wrist clears the upright lid.
        yield from self.load(turn=-np.pi/2,inset=-.006)
        self.step = 3
        yield from self.check("ready to close",lambda s:s.hinge_angle is not None and s.hinge_angle>OPEN_ANGLE-.095)
        yield from self.hinge(False)
        self.step = 4
        yield from self.wrist_up()
        yield from self.clasp_both()
        self.mark("Transfer ready")

