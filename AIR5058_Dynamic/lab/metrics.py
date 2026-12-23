"""Score trials from MuJoCo poses and contacts on a separate evaluation path."""
from collections import Counter
import csv
import json
from math import atan2, degrees
from pathlib import Path
import numpy as np
import mujoco as mj
from kinematics import fk

FLAGS = mj.mjtState.mjSTATE_INTEGRATION
PAYLOAD = {"tote", "part", "lid", "bolt"}
PROBES = {"cart": "purple", "cart_b": "red", "cart_c": "yellow", "ram_bushing": "base"}


def save_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def local_part(d):
    box = d.body("tote")
    return box.xmat.reshape(3,3).T @ (d.body("part").xpos-box.xpos)


def errors(d):
    body = d.body("tote")
    diff = body.xpos-d.site("rack_target").xpos
    return np.linalg.norm(diff[:2])*1000, diff[2]*1000, degrees(atan2(body.xmat[3], body.xmat[0]))


def arm(name):
    return name.startswith(("left/", "right/"))


class Audit:
    def __init__(self, world):
        self.world = world
        m = world.m
        self.labels = [m.body(i).name or "world" for i in m.geom_bodyid]
        self.shelf = m.geom("shelf").id
        self.touches = Counter()
        self.rows, self.states = [], []
        self.first, self.unexpected = "", ""
        self.hits, self.both, self.event_steps = 0, 0, 0
        self.opened, self.loaded, self.lifted, self.max_offset = 0., 0., 0., 0.
        self.lost, self.unlocked = False, False
        self.inserted = self.closed = self.latched = False

    def tick(self, step):
        """Check contacts at every physics step, including impacts between camera frames."""
        d = self.world.d
        hands = set()
        touched = False
        self.support = 0.
        for i, c in enumerate(d.contact):
            if c.dist > 0:
                continue
            a, b = [self.labels[g] for g in c.geom]
            if b in PROBES:
                a, b = b, a
            if a in PROBES and (b in PAYLOAD or arm(b)):
                touched = True
                if not self.first:
                    self.first = f"{d.time:.3f}s {PROBES[a]} / {b}"
            if arm(b):
                a, b = b, a
            if arm(a):
                side = a.split("/")[0]
                if b in PAYLOAD:
                    self.touches[step, side, b] += 1
                    if b == "tote" and "finger" in a:
                        hands.add(side)
                if b in ("world", "rack") or (arm(b) and not b.startswith(side+"/")):
                    self.unexpected = self.unexpected or f"{d.time:.3f}s {a} / {b}"
            if self.shelf in c.geom and "tote" in (a, b):
                force = np.empty(6)
                mj.mj_contactForce(self.world.m, d, i, force)
                self.support += force[0]
        self.hits += touched
        self.both += step == 5 and len(hands) == 2
        self.hands = hands
        self.event_steps += bool(self.world.event)
        if step == 1:
            self.opened = max(self.opened, d.qpos[24])
        if step == 2:
            self.loaded = max(self.loaded, d.body("part").xpos[2])
        if step == 3 and not self.inserted:
            p = local_part(d)
            self.inserted = np.linalg.norm(p[:2]-[-.046, 0]) < .024 and abs(p[2]-.068) < .005
        if step == 4:
            self.closed |= d.qpos[24] < .003
        if step >= 5:
            local = local_part(d)
            offset = np.linalg.norm(local[:2]-[-.046, 0])
            self.latched |= d.qpos[25] > .0095
            self.max_offset = max(self.max_offset, offset)
            self.lost |= offset > .024 or abs(local[2]-.068) > .008
            self.unlocked |= d.qpos[24] > .003 or d.qpos[25] < .0095
            if step == 5:
                self.lifted = max(self.lifted, d.body("tote").xpos[2])

    def sample(self, ctl):
        w, d = self.world, self.world.d
        xy, z, yaw = errors(d)
        row = dict(t=round(d.time, 4), step=ctl.step, action=ctl.action, route=ctl.route,
                   event=w.event, xy_mm=xy, z_mm=z, yaw_deg=yaw, hit_steps=self.hits,
                   slide_mm=d.qpos[24]*1000, lock_mm=d.qpos[25]*1000, shelf_N=self.support,
                   part_offset_mm=np.linalg.norm(local_part(d)[:2]-[-.046,0])*1000)
        def point(label, p):
            for axis, value in zip("xyz", p):
                row[label+"_"+axis] = value
        for i, name in enumerate(("left", "right")):
            actual = fk(i, ctl.q[i])[0]
            target = fk(i, ctl.target[i])[0]
            point(name, actual)
            point(name+"_ref", target)
            row[name+"_mm"] = np.linalg.norm(actual-target)*1000
            row[name+"_grip_mm"] = min(ctl.fingers[i])*1000
        point("box", d.body("tote").xpos)
        point("part", d.body("part").xpos)
        point("rack", d.site("rack_target").xpos)
        for body, label in PROBES.items():
            if label != "base":
                point(label, d.body(body).xpos)
        for name, track in ctl.eye.kf.items():
            est = track.at(d.time)
            point("est_"+name, est[:3] if est is not None else [None]*3)
            row[name+"_age"] = d.time-track.last if track.x is not None else None
        if ctl.step <= 4 and ctl.eye.pack.get("box") is not None:
            point("est_box", ctl.eye.pack["box"][:3])
            row["box_age"] = d.time-ctl.eye.last_pack
        self.rows.append({k:round(float(v),6) if isinstance(v, (float,np.floating)) else v for k,v in row.items()})
        state = np.empty(mj.mj_stateSize(w.m, FLAGS))
        mj.mj_getState(w.m, d, state, FLAGS)
        self.states.append(state)

    def finish(self, ctl, folder):
        w, d = self.world, self.world.d
        xy, dz, yaw = errors(d)
        ok = [
            self.touches[1,"right","lid"] and self.opened > .0835,
            self.touches[2,"left","part"] and self.loaded > .18 and self.inserted,
            self.touches[3,"right","lid"] and self.closed,
            self.touches[4,"right","bolt"] and self.latched,
            self.both >= 50 and self.lifted > .079,
            ctl.step == 7 and d.body("tote").xpos[1] > .095 and self.hits == 0,
            ctl.done and xy <= 12 and abs(dz) <= 6 and abs(yaw) <= 5 and self.support > .5 and not self.hands]
        problems = [x for x in (self.first, self.unexpected, ctl.failure,
                    "payload shifted" if self.lost else "", "lock released" if self.unlocked else "") if x]
        if not all(ok):
            problems.append("step "+str(next(i+1 for i, v in enumerate(ok) if not v)))
        result = dict(case=w.case, seed=w.seed, success=not problems, failure=" | ".join(problems),
                      **{f"s{i+1}": bool(v) for i,v in enumerate(ok)}, last_step=ctl.step,
                      xy_mm=round(float(xy),3), z_mm=round(float(dz),3), yaw_deg=round(float(yaw),3),
                      sim_s=round(d.time,3), contacts=self.hits, first_contact=self.first,
                      other_contact=self.unexpected, support_N=round(float(self.support),3),
                      part_max_mm=round(float(self.max_offset)*1000,3), retained=ctl.step>=5 and not bool(self.lost or self.unlocked),
                      event_s=round(self.event_steps*w.m.opt.timestep,3))
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        save_csv(folder/"trace.csv", self.rows)
        np.savez_compressed(folder/"states.npz", states=np.stack(self.states))
        (folder/"result.json").write_text(json.dumps(result, indent=2), encoding="utf8")
        return result
