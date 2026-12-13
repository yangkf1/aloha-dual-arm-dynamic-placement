"""Time scaling and route selection for the two-arm carry."""
import numpy as np
import ruckig as rg
from kinematics import fk, SHOULDER
from vision import PROBES

DT = .008


def quintic(duration):
    """Zero velocity and acceleration at both ends."""
    n = max(1, int(np.ceil(duration/DT)))
    for i in range(1, n+1):
        s = i/n
        yield s**3*(10 - 15*s + 6*s*s)


def approach(q0, q1):
    """Transition between the two wrist orientations above the work surface."""
    start, finish = [[fk(i, q[i])[0] for i in range(2)] for q in (q0, q1)]
    for u in quintic(np.max(abs(q1-q0))*.9):
        q = q0 + u*(q1-q0)
        for i in range(2):
            # Blend the joint-space sweep toward a straight approach in XY.
            ray = fk(i, q[i])[0] - SHOULDER[i]
            dest = (1-u)*start[i] + u*finish[i] - SHOULDER[i]
            turn = np.arctan2(ray[0]*dest[1]-ray[1]*dest[0], ray@dest - ray[2]*dest[2])
            q[i, 0] += .5*turn
        yield q


class Motion:
    """One jerk-limited XYZ and yaw velocity generator for transport and docking."""
    def __init__(self, pose, period=DT):
        self.otg = rg.Ruckig(4, period)
        self.inp, self.out = rg.InputParameter(4), rg.OutputParameter(4)
        self.inp.control_interface = rg.ControlInterface.Velocity
        self.inp.synchronization = rg.Synchronization.No
        self.inp.max_acceleration = [.26, .34, .40, .50]
        self.inp.max_jerk = [1.8, 2.1, 2.6, 2.4]
        self.inp.current_position = pose

    def step(self, v):
        self.inp.target_velocity = v
        self.otg.update(self.inp, self.out)
        self.out.pass_to_input(self.inp)
        return np.array(self.out.new_position)


PERIOD = 12*DT
HORIZON = np.arange(1, 21)*PERIOD
DIRECT = (0., .112)


def velocity(p, goal):
    x, z = goal
    # A wide lateral offset makes the inside wrist turn faster near the bases.
    turn = max(0., 1-abs(p[1]+.019)/.105)
    speed = .093 - .044*turn*min(1., abs(p[0])/.060)
    vy = max(0., min(speed, 2.6*(.195-p[1]))) if p[2] > z-.027 or p[1] > -.065 else 0.
    return [max(-.063, min(.063, 2*(x-p[0]))), vy,
            max(-.09, min(.145, 2.6*(z-p[2]))), -1.8*p[3]]


def forecast(eye, now):
    """Predict probe positions and pad their radii using tracking uncertainty."""
    solids = {}
    for name in PROBES:
        track = eye.kf[name]
        sample = track.at(now, limit=.75)
        if sample is None:
            return {}
        xyz = sample[:3] + np.minimum(HORIZON[:, None], .45)*sample[3:]
        if name == "yellow":
            # A falling tip can stop and rise before the rollout ends. Extrapolate
            # downward for less time so the planner doesn't place it too low.
            vertical_horizon = .62 if sample[5] > 0 else .18
            dt = np.minimum(HORIZON, vertical_horizon)
            xyz[:, 2] = sample[2] + dt*sample[5]
        uncertainty = 2*np.sqrt(max(track.P.diagonal()[:3]))
        radius = eye.radius[name] + min(.012, uncertainty)
        solids[name] = (xyz, np.full(3, radius))
        if name == "purple":
            solids["link"] = (xyz+[.039, -.036, 0], np.array([.046, .043, .008]))
    return solids


def candidates(solids, aim):
    head, head_half = solids["purple"]
    ram, ram_half = solids["yellow"]
    edge = head[-1, 0] + .20*aim
    low = np.clip(head[0, 2]+head_half[2]+.036, .193, .229)
    high = np.clip(ram[-1, 2]+ram_half[2]+.006, low+.030, .281)
    return {
        "direct": DIRECT,
        "over": (.25*aim, low),
        "left": (np.clip(edge-head_half[0]-.036, -.064, -.032), low+.003),
        "right": (np.clip(edge+head_half[0]+.036, .032, .064), low+.003),
        "high": (.38*aim, high),
    }


def clearance(path, solids):
    """Smallest signed gap between the predicted envelopes along the path (m)."""
    lowest = np.inf
    for xyz, half in solids:
        dx, dy, dz = (path[:, :3]-xyz).T
        # The first envelope includes the front plunger. The second spans
        # the two lateral grasps and represents the lower surface of the wrists.
        for w, length, bottom in ((.111, .090, -.004), (.292, .056, .036)):
            axes = (abs(dx)-w-half[0], abs(dy)-length-half[1], dz+bottom-half[2])
            lowest = min(lowest, np.maximum.reduce(axes).min())
    return lowest


def choose(motion, eye, now, mode, previous):
    start = motion.inp.current_position
    if mode == "direct":
        return "direct", velocity(start, DIRECT)
    solids = forecast(eye, now)
    if not solids:
        return "wait", [0.]*4
    rack = eye.kf["rack"].at(now)
    aim = 0. if rack is None else np.clip(rack[0]+1.25*rack[3], -.065, .065)
    routes = candidates(solids, aim)
    hold = [0.]*4
    if mode != "wait" and start[1] < -.11:
        hold[2] = min(.14, 2.5*max(0., routes["over"][1]-start[2]))
    best = (np.inf, "wait", hold)
    for name, goal in routes.items():
        if mode == "wait" and name != "direct":
            continue
        trial = Motion(start, PERIOD)
        trial.inp.current_velocity = motion.inp.current_velocity
        trial.inp.current_acceleration = motion.inp.current_acceleration
        path = np.array([trial.step(velocity(trial.inp.current_position, goal)) for _ in HORIZON])
        margin = clearance(path, solids.values())
        # Apply the 16 mm cutoff to the rollout's predicted envelopes.
        if margin < .016:
            continue
        x, z = goal
        score = (.38*z + .66*abs(aim-x) + .15*abs(start[0]-x)
                 - .42*min(margin, .055) + .014*(name != previous))
        if score < best[0]:
            best = (score, name, velocity(start, goal))
    _, route, command = best
    # Waiting this close to the ram can leave a wrist in its path.
    if route == "wait" and mode != "wait":
        ram = solids["yellow"][0][0]
        dy = start[1]-ram[1]
        if abs(dy) < .098 and start[2] > .176:
            lift = min(.15, max(0., 3*(.338-start[2])))
            return "clear", [-.85*start[0], .12 if dy > -.018 else -.105, lift, 0.]
    return route, command
