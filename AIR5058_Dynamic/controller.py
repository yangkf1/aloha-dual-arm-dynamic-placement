"""Pack, carry and dock the tote using joint encoders and RGB-D estimates."""
import numpy as np
from kinematics import HOME, top, grasp, fk, rz
from planner import DT, quintic, approach, Motion, choose

STEPS = ("", "Open lid", "Load part", "Close lid", "Press lock", "Lift together",
         "Avoid obstacles", "Dock and release")
OPEN, PINCH, HOLD = .035, .012, .002
LEFT, RIGHT = 0, 1


class Controller:
    def __init__(self, vision, damping_over_kp, mode="plan"):
        self.eye, self.lead, self.mode = vision, damping_over_kp, mode
        self.step, self.action, self.route = 1, "Inspect", ""
        self.target = np.array([top(i, p) for i, p in enumerate(HOME)])
        self.hand = np.full(2, PINCH)
        self.tcp = HOME.copy()
        self.angle = np.zeros(2)
        self.done, self.failure = False, ""
        self.task = self.sequence()

    def tick(self, t, q, fingers):
        self.t, self.q, self.fingers = t, q, fingers
        previous_target = self.target.copy()
        if not (self.done or self.failure):
            try:
                next(self.task)
            except StopIteration:
                self.done = True
                self.action = "Complete"
            except (ValueError, RuntimeError) as error:
                self.failure = str(error)
                self.target = q.copy()
                previous_target = q
        velocity = (self.target - previous_target) / DT
        damping_offset = self.lead * velocity
        correction = np.clip(.78 * (self.target - q), -.025, .025)
        return self.target + damping_offset + correction, self.hand

    def hold(self, duration):
        end = self.t + duration
        while self.t < end-1e-7:
            yield

    def inspect(self, key, check):
        self.action = "Inspect " + key
        start = self.t
        while self.t-start < .8:
            observation = self.eye.pack
            if (self.eye.last_pack > start and observation.get("box") is not None
                    and key in observation and check(observation[key])):
                return observation
            yield
        raise RuntimeError("vision could not confirm " + key)

    def move(self, arm, xyz, yaw, speed=.32):
        start_xyz, start_yaw = self.tcp[arm].copy(), self.angle[arm]
        goal = top(arm, xyz, yaw)
        duration = max(.24, 1.75 * np.linalg.norm(xyz - start_xyz) / speed,
                       np.max(abs(goal - self.target[arm])))
        for s in quintic(duration):
            self.tcp[arm] = start_xyz + (xyz - start_xyz) * s
            self.angle[arm] = start_yaw + (yaw - start_yaw) * s
            self.target[arm] = top(arm, self.tcp[arm], self.angle[arm])
            yield
        yield from self.hold(.10)
        if np.linalg.norm(fk(arm, self.q[arm])[0]-xyz) > .009:
            raise RuntimeError("tool tracking error in " + self.action)

    def slide(self, opening):
        obs = yield from self.inspect("slide", lambda x: x < .004 if opening else x > .082)
        box = obs["box"]
        sign = 1 if opening else -1
        entry = -.059 + obs["slide"] - sign*.025
        # Account for the projected width of the inclined fingertip.
        stop = -.059 + (.088-.014 if opening else .013)
        self.hand[RIGHT] = .010

        def sweep(x, z, v):
            p = box[:3] + rz(box[3]) @ [x, .003, z]
            return self.move(RIGHT, p, box[3], v)

        self.action = "Approach thumb pad"
        yield from sweep(entry, .177, .34)
        yield from sweep(entry, .1424, .09)
        self.action = "Push slider"
        yield from sweep(stop, .1424, .11)
        yield from sweep(stop-sign*.011, .163, .11)
        yield from self.move(RIGHT, HOME[RIGHT], 0., .39)
        yield from self.inspect("slide", lambda x: x > .0835 if opening else abs(x) < .003)

    def load(self):
        obs = yield from self.inspect("part", lambda p: True)
        part, box = obs["part"], obs["box"]
        self.action, self.hand[LEFT] = "Approach part", OPEN
        for dz in (.104, .004):
            yield from self.move(LEFT, part[:3]+[0, 0, dz], part[3], .24)
        self.action, self.hand[LEFT] = "Pinch and lift", PINCH
        yield from self.hold(.32)
        yield from self.move(LEFT, part[:3]+[0, 0, .180], part[3], .24)
        if min(self.fingers[LEFT]) < PINCH+.0035:
            raise RuntimeError("part slipped from left gripper")
        self.action = "Place in liner"
        pocket = box[:3] + rz(box[3]) @ [-.046, 0, 0]
        for z in (.225, .116):
            yield from self.move(LEFT, pocket+[0, 0, z], box[3], .23)
        self.hand[LEFT] = OPEN
        yield from self.hold(.32)
        yield from self.move(LEFT, pocket+[0, 0, .227], box[3], .22)
        yield from self.move(LEFT, HOME[LEFT], 0., .39)
        yield from self.inspect("loaded", bool)

    def lock(self):
        obs = yield from self.inspect("lock", lambda x: abs(x) < .003)
        box = obs["box"]
        self.action = "Press front plunger"
        yaw = box[3]
        entry = -.0825 + obs["lock"] - .0155
        contact = box[:3] + rz(yaw) @ [0, entry, .122]
        # Try shallower press angles when the wrist cannot reach the lock.
        for angle in (-.90, -.78, -.66, -.56):
            try:
                top(RIGHT, contact, yaw+angle)
                break
            except ValueError:
                continue
        else:
            raise RuntimeError("lock outside wrist workspace")
        for y, z, turn, speed in [(entry,.180,0,.30), (entry,.122,angle,.15),
                                  (-.082,.122,angle,.058), (entry,.122,angle,.11),
                                  (entry,.180,0,.30)]:
            p = box[:3] + rz(yaw) @ [0, y, z]
            yield from self.move(RIGHT, p, yaw+turn, speed)
        yield from self.move(RIGHT, HOME[RIGHT], 0., .39)
        result = yield from self.inspect("lock", lambda x: x > .0095)
        if abs(result.get("slide", 1.)) > .003:
            raise RuntimeError("lid shifted while locking")
        self.pose = result["box"].copy()

    def lift(self):
        self.action = "Reorient above handles"
        self.hand[:] = .030
        high = self.pose + [0, 0, .083, 0]
        for q in approach(self.target.copy(), grasp(high, .046)):
            self.target = q
            yield
        self.action = "Align both grippers"
        for u in quintic(.95):
            self.target = grasp(high + u*(self.pose-high), .046)
            yield
        for u in quintic(.90):
            self.target = grasp(self.pose, .046*(1-u))
            yield
        yield from self.hold(.15)
        self.hand[:] = HOLD
        self.action = "Confirm bilateral grip"
        yield from self.hold(.45)
        if self.fingers.min() < .007:
            raise RuntimeError("handle missed")
        self.action = "Lift from table"
        start = self.pose.copy()
        for u in quintic(1.5):
            self.pose[2] = start[2]+u*(.112-start[2])
            self.target = grasp(self.pose)
            yield
        yield from self.hold(.16)

    def carry(self):
        self.action = "Replan on measured probes"
        self.motion = Motion(self.pose)
        for k in range(int(16/DT)):
            if k % 12 == 0:
                self.route, v = choose(self.motion, self.eye, self.t, self.mode, self.route)
            self.pose = self.motion.step(v)
            self.target = grasp(self.pose)
            if self.fingers.min() < .006:
                raise RuntimeError("lost handle in transport")
            yield
            if self.pose[1] > .188:
                return
        raise RuntimeError("crossing timed out")

    def dock(self):
        self.action, self.route = "Align above guides", ""
        seated_time, release = 0., None
        for _ in range(int(9/DT)):
            box_track = self.eye.kf["box"]
            box = box_track.at(self.t)
            rack_track = self.eye.kf["rack"]
            rack = rack_track.at(self.t)
            if rack is None or box is None:
                raise RuntimeError("docking vision timeout")
            blind = self.t-min(rack_track.last, box_track.last) > .06
            position_error = rack[:3] - box[:3]
            velocity_error = rack[3:] - box[3:]
            xy = np.linalg.norm(position_error[:2])
            v = rack[3:] + 2.9*position_error + .28*velocity_error
            v = np.clip(v, [-.072, -.045, -.079], [.072, .045, .045])
            gap = 0.
            if release is None and blind:
                # Pause descent and restart the release timer until both tracks update.
                v[:] = (0. if self.mode == "freeze" else rack[3], 0., 0.)
                seated_time = 0.
            elif release is None:
                aligned = xy < .009 and np.linalg.norm(velocity_error[:2]) < .023
                if not aligned:
                    v[2] = max(v[2], min(0., 2*(.122-box[2])))
                elif box[2] < .135:
                    self.action = "Lower onto rack"
                seated = (aligned and xy < .006 and abs(position_error[2]) < .0025
                          and abs(self.eye.yaw) < .06)
                seated_time = seated_time+DT if seated else 0.
                if seated_time > .12:
                    self.action, release = "Release together", self.t
            else:
                dt = self.t-release
                v = rack[3:]
                self.hand[:] = HOLD + (.030-HOLD)*min(dt/.32, 1.)
                if dt > .38:
                    self.action = "Withdraw"
                    u = min(1., (dt-.38)/.78)
                    gap = .046*u*u*(3-2*u)
                if dt > 1.20:
                    yield from self.hold(1.1)
                    return
            yaw_rate = 0. if release or blind else np.clip(-1.6*self.eye.yaw, -.07, .07)
            self.pose = self.motion.step([*v, yaw_rate])
            self.target = grasp(self.pose, gap)
            yield
        raise RuntimeError("docking timed out")

    def sequence(self):
        yield from self.slide(True)
        self.step = 2
        yield from self.load()
        self.step = 3
        yield from self.slide(False)
        self.step = 4
        yield from self.lock()
        self.step = 5
        yield from self.lift()
        self.step = 6
        yield from self.carry()
        self.step = 7
        yield from self.dock()
