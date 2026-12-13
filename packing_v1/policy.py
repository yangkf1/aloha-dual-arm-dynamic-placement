"""Contact-based packing. Targets are regenerated from RGB-D measurements and
joint encoders. There are no simulator handles, recorded arm motions, object
teleports, contact flags or randomization parameters in the policy interface.
"""
from math import ceil
import numpy as np

from .kinematics import TopIK, ReachError, wrap
from .scene import PARK, TAB, BOLT, SLIDE, THROW, POCKET_X
from .vision import PackVision

DT = .008
PUSH_GRIP = .010
OPEN = .035
PINCH = .012
LEFT, RIGHT = 0, 1
STEPS = ("", "Open the loading hatch", "Load the part", "Close the hatch",
         "Engage the safety bolt", "Lift the packed tote", "Navigate moving obstacles",
         "Dock on the moving tray")


class PackStop(Exception):
    pass


def ease(x):
    return x**3*(10.+x*(-15.+6.*x))


class PackController:
    def __init__(self, kinematics, calibration, *, molded=False):
        self.kin = kinematics
        self.ik = TopIK(kinematics)
        self.vision = PackVision(calibration,molded=molded)
        self.seen = None
        self.step, self.action, self.failure, self.done = 1, 'Survey', None, False
        self.grip = np.array([.012, .012])
        self.xyz = PARK.copy()
        self.yaw = np.zeros(2)
        self.goal = np.concatenate([self.ik.solve(i,p,0.) for i,p in enumerate(PARK)])
        self.speed = np.zeros(12)
        self.damping = self.kin.model.dof_damping[np.concatenate([a.dof for a in self.kin.arms])]
        self.kp = self.kin.model.actuator_gainprm[np.concatenate([a.actuators for a in self.kin.arms]),0]
        self.events, self.checks = [], {}
        self.t = 0.
        self.sequence = self._pack()
        self.side = RIGHT

    def observe(self, frame):
        self.seen = self.vision.measure(frame)

    def command(self, motors):
        self.motors = motors
        self.t = motors.time_s
        self.kin.set_joints(motors.position, motors.fingers)
        self.measured = self.kin.tool_centers()
        self.speed.fill(0.)
        if not self.done and not self.failure:
            try:
                next(self.sequence)
            except StopIteration:
                self.done = True
            except (PackStop, ReachError) as ex:
                self.failure = str(ex)
                self.goal = motors.position.copy()
                self.mark("Protected stop")
        # Joint PD actuators with calibrated viscous feed-forward, bounded tracking
        # correction and gravity bias in the low-level driver.
        delta = self.goal - motors.position
        lead = self.damping/self.kp*self.speed
        correction = np.clip(.78*delta, -.025, .025)
        return self.goal + lead + correction, self.grip.copy()

    def mark(self, action):
        self.action = action
        self.events.append(dict(time_s=round(self.t, 4), step=self.step, action=action))

    def hold(self, seconds):
        for _ in range(ceil(seconds/DT)):
            yield

    def check(self, name, predicate, timeout=.6):
        started = self.t
        since = None
        last_image = -1.
        while self.t-started < timeout:
            if self.seen is not None and self.seen.t > last_image:
                last_image = self.seen.t
                if last_image>=started and predicate(self.seen):
                    if since is None:
                        since = self.t
                    if self.t - since > .065:
                        self.checks[name] = round(self.t, 4)
                        return
                else:
                    since = None
            yield
        raise PackStop(f'Unable to verify {name}')

    def move(self, target, yaw, speed=.30, settle=.11, tol=.005):
        side = self.side
        segment = slice(6*side,6*side+6)
        start = self.xyz[side].copy()
        diff = np.array(target)-start
        initial = self.yaw[side]
        turn = wrap(yaw-initial)
        q_end = self.ik.solve(side,np.asarray(target),yaw)
        total = max(.25, 1.65*np.linalg.norm(diff)/speed,
                    1.7*np.max(np.abs(q_end-self.goal[segment]))/1.7)
        n = ceil(total/DT)
        for i in range(1,n+1):
            f = ease(i/n)
            self.xyz[side] = start+diff*f
            self.yaw[side] = initial+turn*f
            new = self.ik.solve(side,self.xyz[side],self.yaw[side])
            self.speed[segment] = (new-self.goal[segment])/DT
            self.goal[segment] = new
            yield
        yield from self.hold(settle)
        # Encoder FK, independent of the simulation's world-object poses.
        t0 = self.t
        while np.linalg.norm(self.measured[side]-target) > tol:
            if self.t-t0 > .40:
                raise PackStop(f"{self.action}: TCP error {1000*np.linalg.norm(self.measured[side]-target):.1f} mm")
            yield

    def park(self):
        yield from self.move(PARK[self.side],0.,speed=.39)

    def slide(self, opening):
        self.side = RIGHT
        self.grip[RIGHT] = PUSH_GRIP
        seen = self.seen
        start = seen.slide
        sgn = 1 if opening else -1
        tote = seen.tote
        def point(x,z):
            return tote.world([x,TAB[1],z])
        entry = TAB[0]+start-sgn*.032
        height = self.vision.tab_top-.014
        # The fingertip is slightly inclined. Use the distal face on the return pass.
        finish = TAB[0] + (SLIDE-.0175 if opening else .0120)
        self.mark("Approach cover tab")
        yield from self.move(point(entry,.213),tote.yaw)
        self.mark("Lower beside tab")
        yield from self.move(point(entry,height),tote.yaw,speed=.17)
        self.mark("Slide open" if opening else "Slide closed")
        yield from self.move(point(finish,height),tote.yaw,speed=.123,tol=.008)
        self.mark("Clear cover")
        yield from self.move(point(finish-sgn*.013,.166),tote.yaw,speed=.12)
        yield from self.move(point(finish-sgn*.013,.217),tote.yaw,speed=.19)
        yield from self.park()
        self.mark("Inspect cover")
        def verified(s):
            return (s.tote is not None and s.slide is not None and
                    (s.slide > SLIDE-.0045 if opening else s.slide < .0045))
        yield from self.check("open" if opening else "closed",verified)

    def load(self,turn=0.,inset=0.):
        self.side = LEFT
        yield from self.check("feeder",lambda s:s.tote is not None and s.supply is not None)
        part = self.seen.supply
        tote = self.seen.tote
        self.grip[LEFT] = OPEN
        self.mark("Localize and approach")
        yield from self.move(part.p+[0,0,.104],part.yaw+turn)
        self.mark("Center jaws")
        yield from self.move(part.p+[0,0,.004],part.yaw+turn,speed=.20)
        self.mark("Grip part")
        self.grip[LEFT] = PINCH
        yield from self.hold(.32)
        if min(self.motors.fingers[:2]) < PINCH+.0035:
            raise PackStop("Part missed at feeder")
        self.mark("Lift from feeder")
        yield from self.move(part.p+[0,0,.180],part.yaw+turn,speed=.24)
        if min(self.motors.fingers[:2]) < PINCH+.0035:
            raise PackStop("Lost part on lift")
        self.checks['grasp'] = round(self.t,4)
        self.mark("Carry to pocket")
        yield from self.move(tote.world([POCKET_X,inset,.225]),tote.yaw+turn,speed=.26)
        self.mark("Insert in pocket")
        yield from self.move(tote.world([POCKET_X,inset,.116]),tote.yaw+turn,speed=.17)
        if min(self.motors.fingers[:2]) < PINCH+.0035:
            raise PackStop("Lost part in transit")
        self.mark("Release part")
        self.grip[LEFT] = OPEN
        yield from self.hold(.32)
        self.mark("Clear opening")
        yield from self.move(tote.world([POCKET_X,inset,.227]),tote.yaw+turn,speed=.22)
        yield from self.park()
        self.mark("Verify pocket")
        yield from self.check("loaded",lambda s:s.packed_xy is not None and
                              np.linalg.norm(s.packed_xy-[POCKET_X,0]) < .023 and s.supply is None)

    def lock(self):
        self.side = RIGHT
        yield from self.check("bolt visible",lambda s:s.tote is not None and s.bolt is not None)
        tote = self.seen.tote
        self.grip[RIGHT] = PUSH_GRIP
        def point(y,z):
            return tote.world([BOLT[0]-.002,y,z])
        entry = BOLT[1]+self.seen.bolt-.032
        end = BOLT[1]+THROW-.016
        height = self.vision.lock_top-(.009 if self.vision.lock_top<.16 else .014)
        self.mark("Approach bolt")
        yield from self.move(point(entry,.224),tote.yaw)
        self.mark("Lower to bolt")
        yield from self.move(point(entry,height),tote.yaw,speed=.17)
        self.mark("Push bolt across keeper")
        yield from self.move(point(end,height),tote.yaw,speed=.085,tol=.007)
        self.mark("Clear bolt")
        yield from self.move(point(end-.019,.172),tote.yaw,speed=.13)
        yield from self.move(point(end-.019,.222),tote.yaw)
        yield from self.park()
        self.mark("Verify interlock")
        yield from self.check("locked",lambda s:s.slide is not None and -.003<s.slide<.0045
                              and s.bolt is not None and s.bolt>THROW-.0045)

    def _pack(self):
        self.mark("Survey")
        yield from self.hold(.15)
        yield from self.check("initial",lambda s:s.tote is not None and s.supply is not None
                              and s.slide is not None and s.slide<.004 and s.bolt is not None and s.bolt<.004)
        yield from self.slide(True)
        self.step = 2
        yield from self.load()
        self.step = 3
        yield from self.check("ready to close",lambda s:s.slide is not None and s.slide>SLIDE-.005)
        yield from self.slide(False)
        self.step = 4
        yield from self.lock()
        self.mark("Transfer ready")

