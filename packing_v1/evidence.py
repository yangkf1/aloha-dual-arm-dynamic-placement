"""Independent physical checks. None of these values are fed to the policy."""
import csv
from collections import Counter
import json
from pathlib import Path
import numpy as np
import mujoco as mj
from .scene import SLIDE, THROW, POCKET_X
from .policy import STEPS
from .case import OPEN_ANGLE, CATCH_TRAVEL
from .flat import STROKE

FLAGS = mj.mjtState.mjSTATE_INTEGRATION


def save_csv(path, rows, fields=()):
    columns = list(dict.fromkeys([*fields, *(k for row in rows for k in row)]))
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=columns)
        out.writeheader()
        out.writerows(rows)


def save_json(path, obj):
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False,
                  default=lambda a: a.tolist() if isinstance(a,np.ndarray) else a.item())
        f.write("\n")


def step_number(phase):
    if phase == "Carry and avoid":
        return 6
    if phase in ("Align and lower","Open grippers","Withdraw","Complete"):
        return 7
    return 5


def tools(cell):
    d = cell.data
    return np.array([d.site_xpos[arm.site] + d.site_xmat[arm.site].reshape(3,3) @ arm.offset
                     for arm in cell.robot.arms])


class Evidence:
    def __init__(self, cell, record):
        self.cell = cell
        m = cell.model
        self.record = record
        self.labels = [m.body(i).name or "world" for i in m.geom_bodyid]
        self.geoms = [m.geom(i).name or self.labels[i] for i in range(m.ngeom)]
        self.rugged = cell.rugged
        def address(name):
            return m.joint(name).qposadr.item()
        self.lid = address("lid_hinge" if self.rugged else "lid_slide")
        self.bolt = address("clasp_right_hinge" if self.rugged else "lock_slide")
        self.left = address("clasp_left_hinge") if self.rugged else self.bolt
        self.limit = np.deg2rad(2.) if self.rugged else .005
        self.latch_min = CATCH_TRAVEL-np.deg2rad(4.) if self.rugged else THROW-.005
        if cell.flat:
            self.latch_min = STROKE-.0025
            self.limit = .003
        self.open_min = OPEN_ANGLE-np.deg2rad(5.) if self.rugged else SLIDE-.0045
        self.cargo = set(cell.cargo)|{"tote"}
        self.steps = list(STEPS)
        if self.rugged:
            self.steps[1:5] = ["Open hinged lid","Load part","Close lid","Engage both clasps"]
        elif cell.flat:
            self.steps[1:5] = ["Slide lid open","Load part","Close lid","Press front lock"]
        self.tote = m.body("tote").id
        self.part = m.body("part").id
        self.events, self.frames, self.states, self.contacts = [], [], [], []
        self.parts = Counter()
        self.unexpected = Counter()
        self.peak = np.zeros(3)
        self.first_collision = None
        self.collision_steps = 0
        self.lost_part = self.unlocked = False
        self.last_step = 1
        self.transfer_start = None
        self.handoff = None
        self.release_time = None
        self.last_mode = ""
        self.min_gap = np.inf
        self.max_in_pocket = 0.
        # The baseline geometry includes the arms and the tote body. Also cover
        # the free part, hatch and bolt for the independent distance log.
        g = self.cell.geometry
        active = np.array([i for i,n in enumerate(self.labels) if n in cell.cargo
                           and m.geom_contype[i]])
        for i in active:
            g.groups[i] = self.labels[i]
        for name in cell.names:
            first, second, radii = g.pairs[name]
            obstacles = np.repeat(g.obstacles[name],len(active))
            check = np.tile(active,len(g.obstacles[name]))
            g.pairs[name] = (np.r_[first,obstacles],np.r_[second,check],
                             np.r_[radii,m.geom_rbound[obstacles]+m.geom_rbound[check]])

    def piece(self):
        d = self.cell.data
        rot = d.xmat[self.tote].reshape(3,3)
        return (d.xpos[self.part]-d.xpos[self.tote]) @ rot

    def mark_packed(self):
        """Freeze pre-transfer evidence. Later slippage is scored separately."""
        d = self.cell.data
        self.closed = d.qpos[self.lid]
        self.locked = min(d.qpos[self.bolt],d.qpos[self.left])
        self.handoff = dict(time_s=round(d.time,5),**self.mechanism(),
                            part_local_mm=(1000*self.piece()).round(4))

    def mechanism(self):
        q = self.cell.data.qpos
        if self.rugged:
            return dict(lid_deg=np.rad2deg(q[self.lid]),left_clasp_deg=np.rad2deg(q[self.left]),
                        right_clasp_deg=np.rad2deg(q[self.bolt]))
        return dict(lid_mm=1000*q[self.lid],bolt_mm=1000*q[self.bolt])

    def tick(self, step, action):
        d = self.cell.data
        if action == "Protected stop":
            step = self.last_step
        self.last_step = step
        q = d.qpos
        self.peak = np.maximum(self.peak, [q[self.lid], q[self.bolt], d.xpos[self.part,2]])
        if self.transfer_start is not None:
            p = self.piece()
            self.max_in_pocket = max(self.max_in_pocket,float(np.linalg.norm(p[:2]-[POCKET_X,0.])))
            self.lost_part |= bool(abs(p[0]-POCKET_X)>.037 or abs(p[1])>.043 or not (.042<p[2]<.122))
            self.unlocked |= bool(q[self.lid]>self.limit or min(q[self.bolt],q[self.left])<self.latch_min)
        collided = False
        for contact in d.contact:
            if contact.dist > 0.:
                continue
            a,b = map(int,contact.geom)
            n,k = self.labels[a],self.labels[b]
            if k in self.cell.names:
                n,k,a,b = k,n,b,a
            if n in self.cell.names and (k in self.cargo or k.startswith(("left/","right/"))):
                collided = True
                item = dict(time_s=round(d.time,5),step=step,action=action,obstacle=n,member=k,
                            depth_mm=round(-1000*float(contact.dist),5))
                if self.first_collision is None:
                    self.first_collision = item
                self.contacts.append(item)
                continue
            if k.startswith(("left/","right/")):
                n,k,a,b = k,n,b,a
            if n.startswith(("left/","right/")):
                side = n.split("/")[0]
                tag = (step, side, k)
                if step<5 and k in self.cargo:
                    self.parts[tag]+=1
                if k in ("world","rack") or (k.startswith(("left/","right/")) and not k.startswith(side+"/")):
                    self.unexpected[(side,self.geoms[b])]+=1
        self.collision_steps += int(collided)

    def frame(self, step, action, camera_ok, safety, mode, ref, **other):
        d,m = self.cell.data,self.cell.model
        t = float(d.time)
        tote = d.body("tote")
        tray = d.body("rack")
        diff = tote.xpos-d.site("rack_target").xpos
        angles = [np.arctan2(obj.xmat[3],obj.xmat[0]) for obj in (tote,tray)]
        yaw = abs(np.rad2deg((angles[0]-angles[1]+np.pi/2)%np.pi-np.pi/2))
        gap = min(self.cell.geometry.nearest(d,n)[0] for n in self.cell.names)*1000.
        self.min_gap = min(self.min_gap,gap)
        piece = self.piece()
        row = dict(time_s=round(t,5),step=step,step_name=self.steps[step],action=action,
                   mode=mode,box_visible=bool(camera_ok),safety_active=bool(safety),
                   rack_yaw_deg=np.rad2deg(angles[1]),**self.mechanism(),
                   pocket_xy_mm=1000*np.linalg.norm(piece[:2]-[POCKET_X,0.]),
                   pocket_z_mm=1000*piece[2],tray_xy_mm=1000*np.linalg.norm(diff[:2]),
                   tray_z_mm=1000*abs(diff[2]),yaw_deg=yaw,clearance_mm=gap,
                   contact_steps=self.collision_steps,**other)
        for n in ("part","tote","rack",*self.cell.names):
            for axis,val in zip("xyz",d.body(n).xpos):
                row[n+"_"+axis] = val
        for side,actual,desired in zip(("left","right"),tools(self.cell),ref):
            for axis,x,y in zip("xyz",actual,desired):
                row[side+"_ee_"+axis] = x
                row[side+"_ref_"+axis] = y
            row[side+"_err_mm"] = 1000*np.linalg.norm(actual-desired)
        if self.last_mode != action:
            self.events.append(dict(time_s=round(t,5),step=step,action=action))
            self.last_mode = action
        self.frames.append(row)
        if self.record:
            state = np.empty(mj.mj_stateSize(m,FLAGS))
            mj.mj_getState(m,d,state,FLAGS)
            self.states.append(state)

    def finish(self, out, pack, ctl, elapsed):
        c = self.cell
        d = c.data
        final = self.frames[-1]
        p = self.piece()
        handoff = self.handoff
        local = p if handoff is None else handoff["part_local_mm"] / 1000.
        closed = d.qpos[self.lid] if handoff is None else self.closed
        locked = min(d.qpos[self.bolt],d.qpos[self.left]) if handoff is None else self.locked
        latched = (self.parts[4,'left','clasp_left'] and self.parts[4,'right','clasp_right']
                   if self.rugged else self.parts[4,'right','bolt'])
        checks = dict(
            open=bool(self.parts[1,'right','lid'] and self.peak[0]>self.open_min and 'open' in pack.checks),
            load=bool(self.parts[2,'left','part'] and self.peak[2]>.18 and 'loaded' in pack.checks
                      and abs(local[2]-.068)<.005 and np.linalg.norm(local[:2]-[POCKET_X,0])<.024),
            close=bool(self.parts[3,'right','lid'] and 'closed' in pack.checks and closed<self.limit),
            lock=bool(latched and 'locked' in pack.checks and locked>self.latch_min),
            retained=bool(self.transfer_start is not None and not self.lost_part and not self.unlocked and abs(p[2]-.068)<.005
                          and np.linalg.norm(p[:2]-[POCKET_X,0])<.024),
            lifted=bool(any(row["step"]>=5 and row["tote_z"]>.079 for row in self.frames)),
            carried=bool(any(row["step"]==6 for row in self.frames) and final["tote_y"]>.095),
            docked=bool(ctl is not None and ctl.phase=="Complete" and ctl.release_s is not None
                        and final["tray_xy_mm"]<=12 and final["tray_z_mm"]<=6 and final["yaw_deg"]<=5
                        and c.robot.shelf().normal_n>.5 and not any(c.robot.wrists().touches)),
            no_obstacle_contact=not self.collision_steps,
            no_arm_or_table_collision=not bool(self.unexpected))
        failure = pack.failure or (ctl.failure if ctl is not None else None)
        if not failure and self.collision_steps:
            failure = "obstacle contact"
        if not failure and ctl is not None and ctl.phase != "Complete":
            failure = "transfer time limit"
        if not failure and ctl is None and pack.done:
            failure = "packing-only run"
        if not failure and not all(checks.values()):
            failure = "failed checks: " + ", ".join(k for k,v in checks.items() if not v)
        guards = [] if ctl is None else ctl.guard_events
        packed = pack.done and handoff is not None and all(checks[k] for k in ("open","load","close","lock"))
        result = dict(trial=c.clip.trial,seed=c.clip.seed,yellow_start=c.clip.yellow_start,
                      legacy_transfer=c.legacy,rail=c.rail,workcell=c.workcell,rugged=c.rugged,flat=c.flat,
                      entry=getattr(ctl,"entry",None),planner=getattr(ctl,"planner",None),
                      original_balls=c.original_balls,bench=c.bench,
                      inverted=getattr(ctl,"inverted",False),
                      tilt_deg=getattr(c,"tilt_deg",0.),
                      grip_drop_m=c.grip_drop,
                      shuttle_started_s=getattr(c.env,"started",None),
                      success=not failure,packing_success=bool(packed),handoff=handoff,
                      failure=failure,checks=checks,sim_time_s=round(d.time,4),
                      transfer_start_s=self.transfer_start,release_s=self.release_time,
                      xy_mm=round(final['tray_xy_mm'],3),z_mm=round(final['tray_z_mm'],3),
                      yaw_deg=round(final['yaw_deg'],3),
                      final_part_local_mm=(1000*p).round(3),max_in_pocket_mm=round(1000*self.max_in_pocket,3),
                      payload_escaped=bool(self.lost_part),lock_lost=bool(self.unlocked),
                      min_sampled_clearance_mm=round(self.min_gap,3),obstacle_contact_steps=self.collision_steps,
                      first_contact=self.first_collision,unexpected_contacts={str(k):v for k,v in self.unexpected.items()},
                      packing_contact_samples={str(k):v for k,v in self.parts.items()},
                      guard_events=sum(g["action"]!="veto" for g in guards),
                      pose_and_feeder={k:v for k,v in c.setup.items() if k.startswith(("pick_","part_"))},
                      visual_and_encoder_checks_s=pack.checks,wall_time_s=round(elapsed,2))
        if getattr(c,"alloy",False):
            result.update(alloy=True,uprights=False,receiver="Carry-Lab",guide_length_mm=1220,receiver_sensing="depth profile")
        result.update({key:round(value,3) for key,value in self.mechanism().items()})
        if self.rugged:
            result["max_open_deg"] = round(np.rad2deg(self.peak[0]),3)
        else:
            result["max_open_mm"] = round(1000*self.peak[0],3)
        if c.workcell:
            pos = np.array([[v["rack_x"],v["rack_y"],v["rack_yaw_deg"]] for v in self.frames])
            ready = result["shuttle_started_s"]
            waiting = [v["rack_x"] for v in self.frames if ready is None or v["time_s"]<ready]
            result.update(rack_travel_mm=round(1000*np.ptp(pos[:,0]),4),
                          rack_wait_motion_mm=round(1000*np.ptp(waiting),4),
                          rack_y_drift_mm=round(1000*np.ptp(pos[:,1]),4),
                          rack_abs_yaw_deg=round(np.max(np.abs(pos[:,2])),4))
        out.mkdir(exist_ok=True,parents=True)
        save_csv(out/"frames.csv",self.frames)
        save_csv(out/"events.csv",self.events)
        save_csv(out/"contacts.csv",self.contacts,["time_s","step","action","obstacle","member","depth_mm"])
        save_csv(out/"safety.csv",[dict(x,time_s=round(x['time_s']+self.transfer_start,5)) for x in guards],
                 ["time_s","phase","action","reason","margin_mm"])
        if self.record:
            np.savez_compressed(out/"states.npz",states=np.stack(self.states))
        save_json(out/"summary.json",result)
        return result

