"""MuJoCo plant and its sensor/actuator boundary. Run this file for a live trial."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from pathlib import Path
from datetime import datetime
import time
import argparse
import numpy as np
import mujoco as mj

from kinematics import HOME, top
from vision import Vision
from controller import Controller, STEPS
from lab.metrics import Audit

ROOT = Path(__file__).resolve().parent
JOINT = np.array([np.arange(6), np.arange(8, 14)])
MOTOR = np.array([np.arange(6), np.arange(7, 13)])
FINGER = np.array([[6, 7], [14, 15]])
CARTS = ("cart", "cart_b", "cart_c", "ram_bushing")
CASES = ("plan", "direct", "wait", "mask", "freeze", "push")
FPS = 25


def model():
    return mj.MjModel.from_xml_path(str(ROOT / "scene.xml"))


class Probe:
    """A bounded motor stage. Select new travel and speed at each turnaround."""
    def __init__(self, stream, center, travel, speed):
        self.rng = np.random.default_rng(stream)
        self.center, self.travel = np.array(center), np.array(travel)
        self.speed = speed
        self.goal = self.center + self.travel*self.rng.uniform(-1., 1., 3)
        self.end = self.restart = 0.

    def position(self, t):
        if t >= self.restart:
            r = self.rng
            self.start, self.t0 = self.goal, self.restart
            # A short return sometimes replaces a full stroke. The directions
            # of the three axes and the dwell time are independent of the robot.
            sign = np.where(self.start >= self.center, -1., 1.)
            sign[r.random(3) < .22] *= -1
            self.goal = self.center + self.travel*sign*r.uniform(.20, 1., 3)
            peak_speed = self.speed*r.uniform(.55, 1.)
            duration = max(r.uniform(.60, 1.10), 1.875*np.linalg.norm(self.goal-self.start)/peak_speed)
            self.end = self.t0 + duration
            self.restart = self.end + (r.uniform(.13, .52) if r.random() < .55 else 0.)
        if t >= self.end:
            return self.goal
        u = (t-self.t0)/(self.end-self.t0)
        return self.start + (self.goal-self.start)*u**3*(10-15*u+6*u*u)


class World:
    def __init__(self, m, seed, case="plan"):
        self.m, self.d = m, mj.MjData(m)
        self.case, self.seed = case, seed
        rng = np.random.default_rng(seed)
        u = rng.uniform
        d = self.d

        def place(name, x, y, yaw):
            pose = d.joint(name).qpos
            pose[:2] = x, y
            pose[3:] = [np.cos(yaw/2), 0, 0, np.sin(yaw/2)]

        # Only set initial conditions here. The part, handle, slider and latch
        # subsequently move under forces and contact, with no grasp constraints.
        place("tote_free", u(-.028, .028), u(-.220, -.190), u(-.115, .115))
        place("part_free", u(-.299, -.261), u(-.277, -.247), u(-.19, .19))
        d.joint("part_free").qpos[2] += .0003
        d.qpos[JOINT] = d.ctrl[MOTOR] = [top(i, p) for i, p in enumerate(HOME)]
        d.qpos[FINGER] = d.ctrl[[6, 13]] = .012
        # Keep the same tray draw as Lite for the seed-by-seed comparison.
        self.rack_phase = u(-np.pi, np.pi, 8)[-1]
        self.rack_rate = 2*np.pi*u(.82, 1.18, 8)[-1]*.083
        self.rack_amp = u(.042, .056)
        streams = np.random.SeedSequence([seed, 5058]).spawn(3)
        self.probes = [
            Probe(streams[0], [0, .024, .148], [.049, .017, 0], .137),
            Probe(streams[1], [-.138, .003, .099], [.025, .012, 0], .094),
            Probe(streams[2], [.188, .036, .200], [.024, .012, .175], .298)]
        self.ids = [m.body(n).mocapid[0] for n in CARTS]
        self.rack = m.actuator("receiver_x").id
        self.tote = m.body("tote").id
        self.start = {}
        self.event = ""
        self.drive(1)
        d.joint("receiver_x").qpos[0] = d.ctrl[self.rack]
        mj.mj_forward(m, d)

    def drive(self, step):
        """Environment only. All phase, amplitude and event parameters stay here."""
        d, t = self.d, self.d.time
        self.start.setdefault(step, t)
        for i, probe in zip(self.ids[:3], self.probes):
            d.mocap_pos[i] = probe.position(t)
        d.mocap_pos[self.ids[3], :2] = d.mocap_pos[self.ids[2], :2]
        d.ctrl[self.rack] = self.rack_amp * np.sin(self.rack_rate*t+self.rack_phase)
        pushing = self.case == "push" and 1.30 <= t-self.start.get(6, t) < 1.43
        masked = self.case in ("mask", "freeze") and .48 <= t-self.start.get(7, t) < .88
        d.xfrc_applied[self.tote, 1] = 23. if pushing else 0.
        self.event = "push" if pushing else "mask" if masked else ""

    def encoders(self):
        return self.d.qpos[JOINT], self.d.qpos[FINGER]

    def advance(self, setpoint, hand):
        self.d.ctrl[MOTOR] = setpoint + self.d.qfrc_bias[JOINT]/self.m.actuator_gainprm[MOTOR, 0]
        self.d.ctrl[[6, 13]] = hand
        mj.mj_step(self.m, self.d)


class Cameras:
    """Fixed RGB-D cameras. Geometric segmentation and object IDs are never read."""
    def __init__(self, m, width=512, height=384):
        self.r = mj.Renderer(m, height, width)
        self.opt = mj.MjvOption()
        self.opt.sitegroup[:] = 0
        self.calib = {}
        for name in ("pack", "top", "rear"):
            cam = m.camera(name)
            R = np.empty(9)
            mj.mju_quat2Mat(R, cam.quat)
            focal = .5*height/np.tan(np.deg2rad(cam.fovy[0])/2)
            self.calib[name] = cam.pos.copy(), R.reshape(3, 3), focal

    def read(self, d, name, mask=False):
        r = self.r
        r.update_scene(d, camera=name, scene_option=self.opt)
        r.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
        rgb = r.render()
        r.enable_depth_rendering()
        depth = r.render()
        r.disable_depth_rendering()
        if mask:
            # The rear rail falls near the top of the overhead image and
            # near the bottom of the reverse view. Occlude both sightlines.
            band = slice(0, int(len(rgb)*.24)) if name == "top" else slice(int(len(rgb)*.56), None)
            rgb[band], depth[band] = 55, np.nan
        return rgb, depth, self.calib[name]

    def close(self):
        self.r.close()


class Viewer:
    """Display a separate simulation buffer, so mouse input never drives the arms."""
    def __init__(self, w):
        from copy import copy
        from mujoco.viewer import launch_passive
        self.m = copy(w.m)
        self.d = mj.MjData(self.m)
        mj.mj_copyData(self.d, self.m, w.d)
        self.paused, self.home = False, True
        self.v = launch_passive(self.m, self.d, key_callback=self.key,
                                show_left_ui=False, show_right_ui=False)
        with self.v.lock():
            self.v.opt.sitegroup[:] = 0
        self.clock = time.perf_counter()

    def key(self, code):
        if code == 32:
            self.paused = not self.paused
        if code == ord('H'):
            self.home = True

    def display(self, w, ctl, final=""):
        mj.mj_copyData(self.d, self.m, w.d)
        mj.mj_forward(self.m, self.d)
        time.sleep(max(0., self.clock-time.perf_counter()))
        while self.v.is_running():
            if self.home:
                with self.v.lock():
                    self.v.cam.type = mj.mjtCamera.mjCAMERA_FREE
                    self.v.cam.lookat[:] = [0., -.025, .15]
                    self.v.cam.azimuth, self.v.cam.elevation, self.v.cam.distance = 99., -29., 1.47
                self.home = False
            status = final or ("Paused" if self.paused else ctl.action)
            self.v.set_texts([(None, None, f"{ctl.step}/7   {STEPS[ctl.step]}    {w.d.time:.1f} s\n{status}", ""),
                              (None, mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                               f"{w.case}  Seed {w.seed}    {ctl.route}    {w.event}    Space  pause/resume    H  home", "")])
            self.v.sync()
            if not final and not self.paused:
                self.clock = time.perf_counter()+1/FPS
                return
            time.sleep(.035)
        if not final:
            raise KeyboardInterrupt


def simulate(m, seed, case, folder, live=False, close=False):
    """Camera sampling, control and physics use the simulation clock only."""
    if Path(folder).exists():
        raise FileExistsError(f"Choose a new output directory. Already exists: {folder}")
    w, eye = World(m, seed, case), Vision()
    # Only the experiment selects disturbances. The controller gets the policy
    # variant, with no event schedule, force or randomisation information.
    policy = case if case in ("direct", "wait", "freeze") else "plan"
    ctl = Controller(eye, m.dof_damping[JOINT]/m.actuator_gainprm[MOTOR, 0], policy)
    audit, cam = Audit(w), Cameras(m)
    view = None
    try:
        if live:
            view = Viewer(w)
        for k in range(32000):
            w.drive(ctl.step)
            if k % 4 == 0:
                if ctl.step <= 4:
                    if k % 60 == 0 or (k % 24 == 0 and ctl.action.startswith("Inspect")):
                        eye.survey(w.d.time, cam.read(w.d, "pack"))
                elif k % 20 == 0:
                    eye.track(w.d.time, cam.read(w.d, "top", w.event=="mask"),
                              cam.read(w.d, "rear", w.event=="mask"))
                command, hand = ctl.tick(w.d.time, *w.encoders())
            audit.tick(ctl.step)
            if k % 20 == 0:
                audit.sample(ctl)
                if view:
                    view.display(w, ctl)
            if ctl.done or ctl.failure:
                break
            w.advance(command, hand)
        else:
            ctl.failure = "trial timed out"
        result = audit.finish(ctl, folder)
        print(case, seed, result["failure"] or "PASS", result["xy_mm"], "mm", result["sim_s"], "s", flush=True)
        if view and not close:
            view.display(w, ctl, result["failure"] or "PASS   Close window to exit")
        return result
    finally:
        if view:
            view.v.close()
        cam.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, help="Set a fixed seed to repeat a run. Default is random.")
    parser.add_argument("--case", choices=CASES, default="plan")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--close-on-finish", action="store_true")
    args = parser.parse_args()
    if args.seed is None:
        args.seed = int.from_bytes(os.urandom(4), "little")
    elif args.seed < 0:
        parser.error("--seed must be nonnegative")
    output = args.out or ROOT/"runs"/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    print(f"Seed {args.seed}    Trial folder {output}", flush=True)
    try:
        simulate(model(), args.seed, args.case, output, not args.headless, args.close_on_finish)
    except KeyboardInterrupt:
        print("Viewer closed.")
