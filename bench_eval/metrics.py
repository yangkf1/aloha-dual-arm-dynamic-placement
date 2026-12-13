"""Auditable, offline scoring. No function here supplies data to a controller."""
from __future__ import annotations
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import numpy as np
from packing_v1.evidence import save_json, save_csv, FLAGS
from packing_v1.review import read as read_trial, checks, summarize
from packing_v1.render import Film
from .suite import read, EVAL, HOLDOUT, ROBUST
import mujoco as mj

STEPS=("Open the lid","Load the part","Close the lid","Press the lock",
       "Grasp and lift","Avoid the probes","Dock and release")


def table(p):
    with Path(p).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def vector(rows,key):
    return np.array([float(r[key]) if r.get(key) else np.nan for r in rows])


def xyz(rows,key):
    return np.column_stack([vector(rows,key+"_"+axis) for axis in "xyz"])


def stats(vals):
    v=np.array(list(vals),float)
    v=v[np.isfinite(v)]
    if not v.size:
        return {"n":0}
    return dict(n=len(v),mean=float(v.mean()),median=float(np.median(v)),min=float(v.min()),
                max=float(v.max()),p95=float(np.quantile(v,.95)),rmse=float(np.mean(v**2)**.5))


def wilson(k,n):
    if n==0: return (None,None)
    z=1.959963984540054
    p=k/n
    s=z*math.sqrt((p*(1.-p)+z*z/(4*n))/n)/(1+z*z/n)
    c=(p+z*z/(2*n))/(1+z*z/n)
    return max(0.,c-s),min(1.,c+s)


def span(rows):
    return np.ptp(np.asarray(rows),axis=0)


def boolean(r,key):
    return r.get(key)=="True"


def estimate_error(rows,key,truth):
    a=xyz(rows,key)
    b=xyz(rows,truth)
    return stats(1000*np.linalg.norm(a[:,:2]-b[:,:2],axis=1))


def one(folder, *, deep=False):
    meta,rows=read_trial(folder)
    post=checks(folder,meta,rows)
    assert meta["alloy"] and not meta["uprights"] and meta["guide_length_mm"]==1220
    n=meta["trial"]
    assert meta["yellow_start"]==("bottom","middle","top")[(n-1)%3]
    assert meta["success"]==all(meta["checks"].values()),folder
    assert meta["packing_success"]==all(meta["checks"][s] for s in ("open","load","close","lock"))
    assert meta["rack_wait_motion_mm"]<.001 and meta["rack_y_drift_mm"]<.001 and meta["rack_abs_yaw_deg"]<.001
    assert [int(r["step"]) for r in rows]==sorted(int(r["step"]) for r in rows),folder
    assert len(rows)==round((meta["sim_time_s"]-.002)*30+.5) or abs(len(rows)-meta["sim_time_s"]*30)<1.1
    t=vector(rows,"time_s")
    t0=meta["transfer_start_s"] or 1e8
    pack_end=np.searchsorted(t,t0-.0005)
    with np.load(folder/"states.npz") as states:
        a=states["states"]
        raw=hashlib.sha256(np.ascontiguousarray(a[:pack_end]).tobytes()).hexdigest()
    hits=table(folder/"contacts.csv")
    assert len(set(x["time_s"] for x in hits))==meta["obstacle_contact_steps"]
    assert bool(hits)==bool(meta["first_contact"])
    if hits:
        assert abs(float(hits[0]["time_s"])-meta["first_contact"]["time_s"])<1e-6
    for step,side,obj in [(1,"right","lid"),(2,"left","part"),(3,"right","lid"),(4,"right","bolt")]:
        if meta["packing_success"]:
            assert meta["packing_contact_samples"][str((step,side,obj))]>0
    p5=[r for r in rows if r["step"]=="5"]
    a5=[r for r in p5 if r["action"]=="Move to pregrasp"]
    reach=lambda k: float(1000*np.linalg.norm(np.diff(xyz(a5,k+"_ee"),axis=0),axis=1).sum()) if a5 else None
    setup=meta["pose_and_feeder"]
    exc=read(folder/"interventions.json") if (folder/"interventions.json").exists() else {}
    vis=read(folder/"perception.json") if (folder/"perception.json").exists() else {}
    during=[r for r in rows if boolean(r,"camera_fault")]
    seen=[r for r in rows if int(r["step"])>=5]
    guard=[r for r in table(folder/"safety.csv") if r["action"]!="veto"]
    assert len(guard)==meta["guard_events"]
    ctl_log=table(folder/"decisions.csv") if (folder/"decisions.csv").exists() else []
    protected=next((float(r["time_s"]) for r in rows if r["action"]=="Protected stop"),None)
    first_contact=meta["first_contact"] or {}
    missed=[r for r in seen if not r.get("box_seen_x")]
    video_end=next((float(r["time_s"]) for r in rows if r["action"]=="Complete"),None)
    info=dict(group=folder.parent.name,trial=n,seed=meta["seed"],start=meta["yellow_start"],
              passed=meta["success"],packed=meta["packing_success"],failure=meta["failure"] or "",
              has_contact=bool(hits),contact_steps=meta["obstacle_contact_steps"],
              contact_seconds=round(.002*meta["obstacle_contact_steps"],5),
              first_contact_s=first_contact.get("time_s"),obstacle=first_contact.get("obstacle"),
              contact_object=first_contact.get("member"),stop_s=protected,guards=len(guard),
              min_clearance_mm=meta["min_sampled_clearance_mm"],end_xy_mm=meta["xy_mm"],
              end_z_mm=meta["z_mm"],end_yaw_deg=meta["yaw_deg"],stable_3s=post["post_release_stable"],
              peak_hold_xy_mm=post["post_release_peak_xy_mm"],sim_s=meta["sim_time_s"],
              release_s=meta["release_s"],complete_s=video_end,wall_s=meta["wall_time_s"],
              samples=len(rows),fifth_s=len(p5)/30.,approach_s=len(a5)/30.,
              left_approach_path_mm=reach("left"),right_approach_path_mm=reach("right"),
              camera_frames=vis.get("frames",0),hidden_rows=len(during),box_unseen_rows=len(missed),
              yellow_detections=vis.get("yellow",{}).get("detections",0),
              masked_yellow_detections=vis.get("masked_detections",0),
              mask_frames=len(exc.get("mask_times_s",[])),masked_yellow_frames=vis.get("masked",0),
              push_ticks=exc.get("push_ticks",0),impulse_ns=exc.get("push_impulse_ns",0.),
              delay_samples=exc.get("delay_commands",0),n_plans=exc.get("plans"),
              plan_p95_ms=exc.get("plan_p95_ms"),rrt_candidates=sum("rrt" in r["candidate"] for r in ctl_log),
              rrt_selected=sum("rrt" in r["candidate"] and boolean(r,"selected") for r in ctl_log),
              rack_xy_med_mm=estimate_error(seen,"tray_seen","rack").get("median"),
              tote_xy_med_mm=estimate_error(seen,"box_seen","tote").get("median"),
              lock_lost=meta["lock_lost"],escaped=meta["payload_escaped"],
              rack_travel_mm=meta["rack_travel_mm"],rack_wait_mm=meta["rack_wait_motion_mm"],
              rack_y_mm=meta["rack_y_drift_mm"],rack_yaw_deg=meta["rack_abs_yaw_deg"],
              pack_state_sha256=raw,**setup,**{"check_"+k:v for k,v in meta["checks"].items()})
    if deep:
        info["actions"]=Counter(r["mode"] for r in rows if r["step"]=="6")
    return info


def aggregate(label,rows):
    n=len(rows)
    if n==0: raise ValueError(label)
    ok=[r for r in rows if r["passed"]]
    k=len(ok)
    l,h=wilson(k,n)
    d=dict(group=label,n=n,passed=k,rate=k/n,lower95=l,upper95=h,packed=sum(r["packed"] for r in rows),
           contact_free=sum(not r["has_contact"] for r in rows),contact_trials=sum(r["has_contact"] for r in rows),
           protective_stops=sum(r["stop_s"] is not None for r in rows),
           stable_success=sum(r["stable_3s"] for r in ok),
           release_trials=sum(r["release_s"] is not None for r in rows),
           sim_frames=sum(r["samples"] for r in rows),lost_lock=sum(r["lock_lost"] for r in rows),
           guard_trials=sum(bool(r["guards"]) for r in rows),guards=sum(r["guards"] for r in rows),
           min_clearance_mm=min(r["min_clearance_mm"] for r in rows),
           masks=sum(bool(r["mask_frames"]) for r in rows),pushes=sum(bool(r["push_ticks"]) for r in rows),
           delayed=sum(bool(r["delay_samples"]) for r in rows),
           rrt_candidates=sum(r["rrt_candidates"] for r in rows),rrt_selected=sum(r["rrt_selected"] for r in rows))
    for key in ("end_xy_mm","end_z_mm","end_yaw_deg","sim_s","release_s","complete_s"):
        for item in ("mean","median","max"):
            d["pass_"+key+"_"+item]=stats(r[key] for r in ok).get(item)
    for key in ("sim_s","wall_s","plan_p95_ms","left_approach_path_mm","right_approach_path_mm","fifth_s","approach_s"):
        d["all_"+key+"_median"]=stats(r[key] for r in rows).get("median")
    for key in ("bottom","middle","top"):
        group=[r for r in rows if r["start"]==key]
        d[key+"_pass"]=sum(r["passed"] for r in group)
        d[key+"_trials"]=len(group)
    return d


def per_step(folder):
    m,rows=read_trial(folder)
    result=[]
    for i,label in enumerate(STEPS,1):
        samples=[r for r in rows if int(r["step"])==i]
        if not samples: continue
        info=dict(trial=m["trial"],seed=m["seed"],success=m["success"],step=i,name=label,
                  start_s=float(samples[0]["time_s"]),last_frame_s=float(samples[-1]["time_s"]),
                  observed_s=round(len(samples)/30,4),guard_frames=sum(boolean(r,"safety_active") for r in samples),
                  min_clearance_mm=min(float(r["clearance_mm"]) for r in samples))
        for side in ("left","right"):
            vals=vector(samples,side+"_err_mm")
            direct=1000*np.linalg.norm(xyz(samples,side+"_ee")-xyz(samples,side+"_ref"),axis=1)
            np.testing.assert_allclose(vals,direct,atol=1e-7)
            z=stats(vals)
            info.update({side+"_"+k+"_mm":z[k] for k in ("median","max","rmse","p95")})
            info[side+"_path_mm"]=1000*np.linalg.norm(np.diff(xyz(samples,side+"_ee"),axis=0),axis=1).sum()
        for k in ("pocket_xy_mm","lid_mm","bolt_mm","tray_xy_mm","tray_z_mm","yaw_deg"):
            info["last_"+k]=float(samples[-1][k])
        result.append(info)
    return result


def independent_sensors(folder):
    """Retain only valid detections. Keep misses as explicit denominators."""
    raw=table(folder/"perception.csv")
    for color in ("red","purple","yellow"):
        est=np.column_stack([vector(raw,f"{color}_seen_{a}_mm") for a in "xyz"])
        true=np.column_stack([vector(raw,f"{color}_truth_{a}_mm") for a in "xyz"])
        for i,r in enumerate(raw):
            yield dict(color=color,time_s=float(r["time_s"]),detected=bool(np.isfinite(est[i,2])),
                       z_abs_mm=abs(est[i,2]-true[i,2]),xyz_error_mm=np.linalg.norm(est[i]-true[i]),
                       radius_mm=float(r[color+"_radius_mm"]) if r[color+"_radius_mm"] else np.nan)


def evaluate(batch,out):
    batch,out=Path(batch),Path(out)
    out.mkdir(exist_ok=True,parents=True)
    summarize(batch)
    folders=sorted(batch.glob("trial_*"))
    if len(folders)!=10 or [f.name for f in folders]!=[f"trial_{i:02d}" for i in range(1,11)]:
        raise ValueError("Expected ten consecutive trials")
    scores=[one(f) for f in folders]
    assert [r["seed"] for r in scores]==list(range(scores[0]["seed"],scores[0]["seed"]+10))
    save_csv(out/"consecutive10.csv",scores)
    save_csv(out/"steps.csv",[v for f in folders for v in per_step(f)])
    meta=aggregate(batch.name,scores)
    meta["checks"]={k:sum(r[k] for r in scores) for k in scores[0] if k.startswith("check_")}
    meta["physical_steps"]=sum(round(r["sim_s"]/.002) for r in scores)
    meta["sim_total_s"]=sum(r["sim_s"] for r in scores)
    meta["setup_ranges"]={k:stats(r[k] for r in scores) for k in (
        "pick_x_m","pick_y_m","pick_yaw_deg","part_x_m","part_y_m","part_yaw_rad","rack_travel_mm",
        "rack_wait_mm","rack_y_mm","rack_yaw_deg")}
    observations=[o for f in folders for o in independent_sensors(f)]
    meta["camera"]={}
    for color in ("red","purple","yellow"):
        ob=[x for x in observations if x["color"]==color]
        meta["camera"][color]=dict(total=len(ob),seen=sum(r["detected"] for r in ob),
                                     **{k:stats(r[k] for r in ob) for k in ("z_abs_mm","xyz_error_mm","radius_mm")})
    all_views=[r for f in folders for r in table(f/"frames.csv") if int(r["step"])>=5]
    meta["camera"]["tote_xy_mm"]=estimate_error(all_views,"box_seen","tote")
    meta["camera"]["tray_xy_mm"]=estimate_error(all_views,"tray_seen","rack")
    meta["camera"]["transfer_logged_rows"]=len(all_views)
    save_json(out/"consecutive10.json",meta)
    print("Consecutive trials",meta["passed"],"of",meta["n"],"stable successes",meta["stable_success"],flush=True)
    return meta


def validate_group(g,root,ref,*,verify_identity=True):
    out=[]
    location=Path(root)/g.label
    meta=read(location/"batch.json")
    assert meta["trials"]==g.count and meta["base_seed"]==g.seed
    for i in g.indices():
        folder=g.folder(root,i)
        r=one(folder)
        if r["seed"]!=g.seed+i-1 or r["trial"]!=i:
            raise ValueError(folder)
        if g.telemetry:
            data=read(folder/"interventions.json")
            seen=data["probe_samples_in_controller"]
            assert (sum(seen.values())==0)==(g.profile=="ignore"),(folder,seen)
            assert bool(data["resolved_policy"]["detour"])==(g.profile not in ("wait","ignore"))
            if g.mask_yellow:
                assert r["masked_yellow_detections"]==0 and r["mask_frames"]==18,(folder,r["mask_frames"])
            elif g.mask_box:
                assert r["mask_frames"] in (13,14),(folder,r["mask_frames"])
            elif not g.random_faults:
                assert r["mask_frames"]==0
            if g.mask_box or g.random_faults:
                _,frames=read_trial(folder)
                # Check logs on the control clock, distinct from 30 Hz global frame timestamps.
                affected=[x for x in frames if boolean(x,"camera_fault")]
                assert affected and all(not x.get("box_seen_x") for x in affected),folder
            if g.random_faults:
                assert 7<=r["mask_frames"]<=20 and 75<=r["push_ticks"]<=100,(folder,r)
            elif g.force:
                assert r["push_ticks"]==65 and abs(r["impulse_ns"]-g.force*.13)<1e-9
            else:
                assert not r["push_ticks"]
            if g.delay_s:
                assert r["delay_samples"]==round(g.delay_s/.012)
            else:
                assert not r["delay_samples"]
            if g.profile=="rolling-place":
                assert data["controller"]=="RollingPlace"
            if g.profile=="joint-entry":
                assert data["entry"]=="joint"
        if verify_identity:
            k=(r["seed"],r["trial"])
            if k in ref:
                assert ref[k]==r["pack_state_sha256"],(folder,"Packing state mismatch")
            else:
                ref[k]=r["pack_state_sha256"]
        out.append(r)
    assert sum(x["passed"] for x in out)==meta["passed"]
    return out


def report(root,out,*,include_load=True):
    """Keep regression, shuffled comparisons, new scenarios and load testing separate."""
    from .tracking_study import report_tracking
    from .diagnosis import report as diagnose
    root,out=Path(root),Path(out)
    out.mkdir(exist_ok=True,parents=True)
    base=evaluate(root/EVAL.label,out)
    scores=[]
    all_trials=[]
    by_group={}
    ref={}
    for g in (EVAL,*ROBUST,*HOLDOUT):
        rows=validate_group(g,root,ref)
        stats_group=aggregate(g.label,rows)
        print(g.label,stats_group["passed"],"/",len(rows),"free",stats_group["contact_free"],flush=True)
        by_group[g.label]=rows
        scores.append(stats_group)
        all_trials.extend(rows)
    save_csv(out/"all_trials.csv",all_trials)
    save_csv(out/"group_rates.csv",scores)
    matrix={}
    pairs=[("matched",g.label) for g in ROBUST[1:]]+[
        ("eval10","matched"),("box_mask","box_stop"),("both","both_stop"),
        ("push","no_trim"),("new_full","new_rolling")]
    for a,b in pairs:
        values=Counter()
        for u,v in zip(by_group[a],by_group[b],strict=True):
            assert u["pack_state_sha256"]==v["pack_state_sha256"]
            outcome=["both_failed","second_only","first_only","both_passed"][int(u["passed"])*2+int(v["passed"])]
            values[outcome]+=1
        matrix[a+"__"+b]={k:values[k] for k in ("both_failed","first_only","second_only","both_passed")}
    save_json(out/"paired.json",dict(unique_initial_sequences=len(ref),comparisons=matrix))
    scores={x["group"]:x for x in scores}
    green=read(root/"eval10"/"fixture_check.json") if (root/"eval10"/"fixture_check.json").exists() else {}
    sensor=report_tracking(root/"matched",out)
    diagnose(root/"eval10",out)
    extra={}
    if include_load:
        load=read(root/"load"/"pairs.json")
        assert len(load)==6
        save_csv(out/"cpu_pairs.csv",load)
        for name in ("nominal","contended"):
            sample=[r for r in load if r["condition"]==name]
            assert len(sample)==3
            extra[name]=dict(n=len(sample),passed=sum(r["passed"] for r in sample),
                             contact_free=sum(r["contact_steps"]==0 for r in sample),
                             wall_s=stats(r["wall_s"] for r in sample),cpu_s=stats(r["work_cpu_s"] for r in sample),
                             median_plan_p95_ms=stats(r["plan_p95_ms"] for r in sample)["median"])
    checks=dict(matched_packing=True,complete_seed_sets=True,all_interventions_verified=True,
                control_start_count=len(ref),records=len(all_trials),frames=sum(x["samples"] for x in all_trials),
                physics_steps=sum(round(r["sim_s"]/.002) for r in all_trials),
                camera_frames=sum(r["camera_frames"] for r in all_trials))
    save_json(out/"summary.json",dict(groups=scores,load=extra,audits=checks,main=base,
                                       fixture=green,matched=sensor["common_200ms"]))
    return scores


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--no-load",action="store_true")
    opts=p.parse_args()
    report(opts.root,opts.out,include_load=not opts.no_load)

