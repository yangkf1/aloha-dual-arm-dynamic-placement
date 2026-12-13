"""Run one continuous sensor-controlled packing and dispatch trial, or a batch."""
from .bridge import PROJECT, replay, Kinematics, LiveController, RGBDFrame, MotorFrame
from .scene import Cell, CAMERAS, PACK_CAMERA, clip_for
from .policy import PackController, DT
from .case_policy import CasePack
from .flat_policy import FlatPack
from .flat import LOWER_GRIP
from .approach import SideApproach
from .camera_audit import CameraAudit
from .study import Study, Interventions, PROFILES
from .kinematics import TopIK
from .transfer import HandoffKinematics, PackedLive
from .evidence import Evidence, save_csv, save_json, step_number
from concurrent.futures import ProcessPoolExecutor
import argparse
import time
from pathlib import Path
import cv2
import mujoco as mj
import numpy as np

FPS = 30
PACK_LIMIT = 44.
TRANSFER_LIMIT = 42.


def motors(cell, now):
    s = replay.sensors(cell.robot)
    return MotorFrame(now, s.position,s.velocity,s.fingers,s.grip_effort)


def draw_views(renderer,cell,options,names,t):
    return RGBDFrame(t,tuple(replay.render_views(renderer,cell.data,options,names)))


def transfer_frame(audit, ctl, obs, clock, target, fault):
    cell = audit.cell
    step = step_number(ctl.phase) if ctl.phase!="Protected stop" else audit.last_step
    guard = (ctl.guard_blocked or clock<ctl.backup_until or ctl.route_name in
             ("brake","retreat","safety-hold") or ctl.standby_maneuver is not None)
    estimated = {}
    for name in ("box","tray","purple","red","yellow"):
        if name not in obs:
            continue
        pose = obs[name]
        for axis,val in zip("xyz",pose.center):
            estimated[name+"_seen_"+axis] = val
        estimated[name+"_seen_yaw"] = pose.yaw
    audit.frame(step,ctl.phase,"box" in obs,guard,ctl.route_name,target,
                camera_fault=fault,**getattr(audit,'study_fields',{}),**estimated)


def run_one(job):
    (trial,seed,out,record,pack_only,dropout,verbose,legacy,rail,rugged,flat,entry,planner,
     hide_yellow,camera_log,original_balls,inverted,grip_drop,tilt_deg,bench,alloy,*extra) = job
    study = extra[0] if extra else Study()
    cv2.setNumThreads(1)
    start = time.perf_counter()
    kin = Kinematics()
    c = Cell(clip_for(seed,trial),TopIK(kin),workcell=rail,rugged=rugged,flat=flat,
             original_balls=original_balls,grip_drop=grip_drop,bench=bench,alloy=alloy)
    c.legacy = legacy
    c.tilt_deg = tilt_deg
    audit = Evidence(c,record)
    lab = Interventions(c,study) if study != Study() else None
    sensor_log = CameraAudit() if camera_log or hide_yellow else None
    d,m = c.data,c.model
    dt = m.opt.timestep
    options = mj.MjvOption()
    options.sitegroup[:] = 0
    transfer_ctl = None
    stamp = 0
    prior = None
    with mj.Renderer(m,height=replay.HEIGHT,width=replay.WIDTH) as renderer:
        pack_cal = replay.calibrate(renderer,m,d,options,(PACK_CAMERA,))[0]
        if flat:
            pack = FlatPack(kin,pack_cal)
        elif rugged:
            pack = CasePack(kin,pack_cal)
        else:
            pack = PackController(kin,pack_cal,molded=c.workcell)
        for k in range(round(PACK_LIMIT/dt)):
            now = d.time
            if k%32==0:
                pack.observe(draw_views(renderer,c,options,(PACK_CAMERA,),now))
                if lab is not None:
                    lab.pack_sample(c,pack.seen)
            if k%round(DT/dt)==0:
                command, grip = pack.command(motors(c,now))
                if verbose and prior!=pack.action:
                    print(f"{now:6.2f} | {pack.step} | {pack.action}",flush=True)
                    prior = pack.action
            if now+1e-8>=stamp/FPS:
                s = pack.seen
                seen = (dict(lid_seen_deg=None if s.hinge_angle is None else np.rad2deg(s.hinge_angle),
                             left_clasp_seen_deg=None if s.clasps is None else np.rad2deg(s.clasps[0]),
                             right_clasp_seen_deg=None if s.clasps is None else np.rad2deg(s.clasps[1]))
                        if rugged else dict(slide_seen_mm=None if s.slide is None else 1000*s.slide,
                                            bolt_seen_mm=None if s.bolt is None else 1000*s.bolt))
                audit.frame(pack.step,pack.action,s.tote is not None,False,"packing",pack.xyz,
                            supply=s.supply is not None,loaded=s.packed_xy is not None,camera_fault=False,**seen)
                stamp+=1
            if pack.done or pack.failure:
                break
            c.packing_step(command,grip)
            audit.tick(pack.step,pack.action)
        if not pack.done and not pack.failure:
            pack.failure = "packing time limit"
        if pack.done:
            audit.mark_packed()
        if pack.done and not pack_only:
            # Transfer starts on the measured joints. Simulation time, payload,
            # hatch, moving tray and obstacle clocks all continue uninterrupted.
            t0 = float(d.time)
            audit.transfer_start = round(t0,5)
            if dropout:
                # Group 5 is hidden in MuJoCo's default visual options. Reserve
                # it only after packing, and hide it only in the requested interval.
                options.geomgroup[5] = 1
                for b in ("tote",*c.cargo):
                    m.geom_group[m.geom_bodyid==m.body(b).id] = 5
            if hide_yellow:
                options.geomgroup[5] = 1
                m.geom("suspended_ball_cart_c").group[0] = 5
            calibration = replay.calibrate(renderer,m,d,options,CAMERAS)
            if legacy:
                live = LiveController(motors(c,0.),calibration,c.experiment.policy,tracking="kalman",
                                      safety="supervised",planner="docking")
                live.controller.kin = HandoffKinematics()
            else:
                live = PackedLive(motors(c,0.),calibration,study.policy(c.experiment.policy),rail=rail and not original_balls,rugged=rugged,flat=flat,
                                  entry='joint' if study.profile=='joint-entry' else entry,
                                  planner=planner,inverted=inverted,grip_drop=grip_drop,
                                  tilt=np.deg2rad(tilt_deg),bench=bench,alloy=alloy,
                                  rolling_place=study.profile=='rolling-place')
                study.connect(live)
            transfer_ctl = ctl = live.controller
            end = None
            eye = 0
            try:
                for k in range(round(TRANSFER_LIMIT/dt)):
                    clock = k*dt
                    if clock+1.e-8>=eye/FPS:
                        eye+=1
                        since = clock-ctl.carry_started if ctl.carry_started is not None else -1.
                        masked = bool(hide_yellow and .86<=since<1.46)
                        hidden = bool((dropout and (lab.mask(since) if lab else .86<=since<1.31)) or masked)
                        if hidden and lab is not None:
                            lab.blocked.append(round(float(d.time),6))
                        if dropout or hide_yellow:
                            options.geomgroup[5] = not hidden
                        camera = draw_views(renderer,c,options,CAMERAS,clock)
                        obs = live.observe(camera)
                        if sensor_log is not None:
                            sensor_log.record(c,camera,live,obs,since,masked)
                        if "box" in obs:
                            # Protect the mechanism above the visible rim as well.
                            obs["box"].size[2] = .148 if flat else (.156 if rugged else .170)
                    if k%round(.012/dt)==0:
                        f = motors(c,clock)
                        q, c.robot.grip = live.command(f)
                        servo = None
                        if (ctl.phase=="Move to pregrasp" and isinstance(ctl.plan,SideApproach)
                                and not (ctl.guard_blocked or ctl.approach_blocked or ctl.backup_until)):
                            servo = ctl.plan.servo(clock-ctl.phase_start,q,f)
                        if lab is not None:
                            q,servo = lab.driver(q,servo,f,ctl.phase)
                        c.robot.target[c.idx] = q
                        if c.workcell and ctl.phase=="Lift":
                            c.env.start(d.time)
                        if verbose and prior!=ctl.phase:
                            step = audit.last_step if ctl.phase=="Protected stop" else step_number(ctl.phase)
                            print(f"{d.time:6.2f} | {step} | {ctl.phase}",flush=True)
                            prior=ctl.phase
                    if lab is not None:
                        lab.physics(d,clock-ctl.carry_started if ctl.carry_started is not None else -1.)
                        audit.study_fields = dict(push_y_n=float(d.xfrc_applied[lab.tote,1]),
                                                  arm_delay_active=lab.delay_now,
                                                  vision_hold=ctl.visibility_loss_started is not None)
                    if d.time+1.e-8>=stamp/FPS:
                        kin.set_joints(q,f.fingers)
                        transfer_frame(audit,ctl,obs,clock,kin.tool_centers(),hidden)
                        stamp+=1
                    if ctl.phase in ("Complete","Protected stop") and end is None:
                        end = clock + (3. if ctl.phase=="Complete" else 1.35)
                    if end is not None and clock>=end:
                        break
                    if servo is None:
                        c.transfer_step()
                    else:
                        c.packing_step(servo,c.robot.grip)
                    audit.tick(step_number(ctl.phase),ctl.phase)
            finally:
                live.close()
            if ctl.release_s is not None:
                audit.release_time = round(t0+ctl.release_s,5)
    result = audit.finish(out,pack,transfer_ctl,time.perf_counter()-start)
    if lab is not None:
        lab.finish(out,transfer_ctl)
    if sensor_log is not None and sensor_log.records:
        sensor_log.finish(out)
    print(f"[{trial:02d}] seed {seed} | {result['failure'] or 'PASS'} | "
          f"XY {result['xy_mm']:.2f} mm | hits {result['obstacle_contact_steps']} | "
          f"sim {d.time:.2f}s, wall {result['wall_time_s']:.1f}s",flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=PROJECT/"packing_v1"/"runs"/"preview")
    p.add_argument("--trial",type=int,default=1,help="first trial number, starting at one")
    p.add_argument("--trials",type=int,default=1)
    p.add_argument("--jobs",type=int,default=1)
    p.add_argument("--base-seed",type=int,default=505801,help="seed of trial 1")
    p.add_argument("--pack-only",action="store_true")
    faults = p.add_mutually_exclusive_group()
    faults.add_argument("--dropout",action="store_true",help="hide the tote for 450 ms during transfer")
    faults.add_argument("--hide-yellow",action="store_true",help="hide just the yellow tip from all three cameras for 600 ms")
    p.add_argument("--camera-log",action="store_true",help="record measurements, truth and synchronized RGB-D samples")
    p.add_argument("--no-record",action="store_true",help="do not save state frames for rendering")
    p.add_argument("--entry",choices=("compact","joint"),default="compact",
                   help="A step 5, shortened tool path or earlier joint-space approach")
    p.add_argument("--planner",choices=("gate","docking"),default="docking",
                   help="A step 6, retained rolling docking planner or the probe experiment")
    p.add_argument("--rail-probes",action="store_true",help="reproduce the earlier narrow probe lanes, A only")
    p.add_argument("--inverted",action="store_true",help="choose the symmetric grasp with opposite pad orientation")
    p.add_argument("--alloy",action="store_true",help="bench with ALOHA frame, grey Carry-Lab shelf and full-length rails")
    p.add_argument("--bench",action="store_true",help="instrumented XY and XYZ fixtures with the original tip trajectories")
    p.add_argument("--tilt-deg",type=float,help="maximum upward tilt of grippers (bench 16 degrees, reference 0)")
    p.add_argument("--lower-grips",action="store_true",help="use the A side grips 36 mm lower")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--legacy-transfer",action="store_true",help="reproduce initial transfer policy without wrist and docking changes")
    group.add_argument("--spheres",action="store_true",help="use the initial simple hatch and freely moving tray")
    group.add_argument("--rail",action="store_true",help="use the earlier sliding lid with straight shuttle")
    group.add_argument("--case",action="store_true",help="C, rugged case with two working clasps")
    group.add_argument("--flat",action="store_true",help="A, single sliding panel with push lock (default)")
    p.add_argument('--profile',choices=PROFILES,default='full',help='alloy study only, default is unchanged')
    p.add_argument('--push-n',type=float,default=0.,help='lateral force, 130 ms, 920 ms from carry onset')
    p.add_argument('--right-delay',type=float,default=0.,help='hold first right-side approach commands in seconds')
    p.add_argument('--random-faults',action='store_true',help='seeded camera loss and lateral pulse')
    p.add_argument('--telemetry',action='store_true',help='save measurement and planning diagnostics')
    p.add_argument("--verbose",action="store_true")
    a = p.parse_args()
    study = Study(a.profile,a.push_n,a.right_delay,a.random_faults,a.telemetry)
    if study!=Study() and not a.alloy:
        p.error("The paired diagnostic options apply only to --alloy.")
    if not 0. <= a.right_delay <= 1. or not abs(a.push_n) <= 50.:
        p.error("Use delay in [0,1] s and force in [-50,50] N")
    if a.random_faults:
        if a.hide_yellow or a.push_n or a.dropout:
            p.error("Random faults select the pulse and mask together.")
        a.dropout=True
    if a.alloy:
        a.bench=True
    a.flat = not (a.legacy_transfer or a.spheres or a.rail or a.case)
    if a.planner=="gate" and not a.rail_probes:
        p.error("The historical gate planner requires explicit --rail-probes.")
    if a.rail_probes and not a.flat:
        p.error("--rail-probes applies to case A only.")
    a.original_balls = a.flat and not a.rail_probes
    if a.bench and (not a.original_balls or a.inverted or a.entry!="compact"):
        p.error("--bench requires the original trajectories and compact side grasp.")
    if a.tilt_deg is None:
        a.tilt_deg=16. if a.bench else 0.
    if a.tilt_deg and (not 0.<a.tilt_deg<=22. or a.inverted or not a.original_balls or a.entry!="compact"):
        p.error("Use up to 22 degrees with the original spheres, compact approach and standard pads.")
    if a.inverted and (not a.original_balls or a.entry!="compact"):
        p.error("Inverted grasp requires the compact approach with the original balls.")
    a.rail = a.rail or a.case or a.flat
    if min(a.trial,a.trials,a.jobs)<1:
        p.error("trial, trials and jobs must be positive")
    if a.out.exists() and any(a.out.iterdir()):
        p.error("Choose an empty --out directory to preserve existing trial data.")
    jobs=[(i,a.base_seed+i-1,a.out/f"trial_{i:02d}",not a.no_record,a.pack_only,a.dropout,a.verbose,
           a.legacy_transfer,a.rail,a.case,a.flat,a.entry,a.planner,a.hide_yellow,a.camera_log,a.original_balls,
           a.inverted,LOWER_GRIP if a.flat and a.lower_grips else 0.,a.tilt_deg,a.bench,a.alloy,study)
          for i in range(a.trial,a.trial+a.trials)]
    if a.jobs == 1:
        results=[run_one(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=min(a.jobs,len(jobs))) as pool:
            results=list(pool.map(run_one,jobs))
    fields=("trial","seed","yellow_start","success","packing_success","failure","sim_time_s",
            "transfer_start_s","max_open_mm","lid_mm","bolt_mm","xy_mm","z_mm","yaw_deg",
            "obstacle_contact_steps","guard_events","min_sampled_clearance_mm","max_in_pocket_mm",
            "payload_escaped","lock_lost")
    fields += ("max_open_deg","lid_deg","left_clasp_deg","right_clasp_deg","rack_travel_mm",
               "rack_wait_motion_mm","rack_y_drift_mm","rack_abs_yaw_deg")
    save_csv(a.out/"trials.csv",[{k:r[k] for k in fields if k in r} for r in results])
    summary=dict(trials=len(results),passed=sum(r["success"] for r in results),
                 packed=sum(r["packing_success"] for r in results),
                 without_obstacle_contact=sum(not r["obstacle_contact_steps"] for r in results),
                 base_seed=a.base_seed,dropout=a.dropout,pack_only=a.pack_only,legacy_transfer=a.legacy_transfer,
                 rail=a.rail,rugged=a.case,flat=a.flat,entry=a.entry if a.flat else None,planner=a.planner if a.flat else None,
                 hide_yellow=a.hide_yellow,camera_log=a.camera_log or a.hide_yellow,original_balls=a.original_balls,
                 inverted=a.inverted,lower_grips=a.flat and a.lower_grips,tilt_deg=a.tilt_deg,bench=a.bench,alloy=a.alloy)
    if study!=Study():
        from dataclasses import asdict
        summary["study"] = asdict(study)
        if study.profile=="joint-entry":
            summary["entry"] = 'joint'
    save_json(a.out/"batch.json",summary)
    print(summary)


if __name__=="__main__":
    main()

