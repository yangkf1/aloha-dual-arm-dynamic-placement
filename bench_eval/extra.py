"""Supplementary paired analyses. Never change the accepted controller or trial logs."""
from __future__ import annotations
from pathlib import Path
from collections import Counter
import argparse
import math
import numpy as np
from .metrics import one, stats, save_csv, save_json, read, table, aggregate, vector, xyz
from .diagnosis import report as diagnose
from .suite import ROBUST,HOLDOUT
from .wrist import WristGroup


def comparison(a,b):
    assert len(a)==len(b)
    changed=[]
    matrix=Counter()
    for x,y in zip(a,b,strict=True):
        assert x["seed"]==y["seed"] and x["trial"]==y["trial"] and x["pack_state_sha256"]==y["pack_state_sha256"]
        matrix[f'{int(x["passed"])}{int(y["passed"])}']+=1
        if x["passed"]!=y["passed"]:
            changed.append(dict(trial=x["trial"],seed=x["seed"],first=x["passed"],second=y["passed"]))
    flips=matrix["01"]+matrix["10"]
    small=min(matrix["01"],matrix["10"])
    # Exact two-sided sign test for discordant binary outcomes.
    p=min(1.,2*sum(math.comb(flips,i) for i in range(small+1))/(2**flips))
    return dict(n=len(a),both=matrix["11"],neither=matrix["00"],first_only=matrix["10"],
                second_only=matrix["01"],changed=changed,exact_p=p)


def wrist_pairs(root,out):
    items=[]
    results={}
    for g,name,seed,count in (("eval10","wrist10",508001,10),("new_full","new_wrist",526401,12)):
        if not (root/name/"batch.json").exists():continue
        design=WristGroup(name,count,seed,peak_deg=22.)
        assert read(root/name/"plan.json")["group"]["peak_deg"]==22.
        for i in design.indices():
            f=design.folder(root,i)
            assert read(f/"summary.json")["tilt_deg"]==22.
            assert read(f/"interventions.json")["config"]["peak_deg"]==22.
        sources=[[one(f) for f in sorted((root/r).glob("trial_*"))] for r in (g,name)]
        assert len(sources[0])==len(sources[1])==count
        a,b=sources
        block=comparison(a,b)
        block["reference"]=aggregate(g,a)
        block["experiment"]=aggregate(name,b)
        results[name]=block
        for r,rows in zip((g,name),sources,strict=True):
            diagnosed=out if r=="eval10" else out/r
            if not (diagnosed/"diagnosis.json").is_file():
                diagnose(root/r,diagnosed)
            diag=read(diagnosed/"diagnosis.json")
            for score,s in zip(rows,diag,strict=True):
                assert score["seed"]==s["seed"] and score["passed"]==s["success"]
                items.append({k:score[k] for k in ("group","seed","trial","start","passed","failure","has_contact",
                                                    "min_clearance_mm","end_xy_mm","sim_s","pack_state_sha256")}|
                             {k:s[k] for k in ("left_grip_loss_s","tilt_5deg_s","first_missing_cover_s","peak_left_roll_gap",
                                               "peak_left_tcp_error_mm","peak_tilt_deg")})
        print("Wrist study",g,block["reference"]["passed"],name,block["experiment"]["passed"],"out of",count,flush=True)
    if items:
        save_csv(out/"wrist_comparison.csv",items)
        save_json(out/"wrist_comparison.json",results)
    return results


def outcome(r):
    if r["passed"]:return "Pass"
    if r["has_contact"]:return "Probe contact"
    if r["stop_s"] is not None:return "Protective stop"
    if not r["check_retained"]:return "Retention"
    if not r["check_docked"]:return "Docking"
    return "Other"


def compare(root,out):
    root,out=Path(root),Path(out)
    out.mkdir(exist_ok=True,parents=True)
    rows=table(out/"all_trials.csv")
    groups={}
    for x in rows:
        r=dict(x)
        for k in ["trial","seed","contact_steps"]:
            r[k]=int(x[k])
        for k in ["passed","has_contact","check_docked","check_retained","check_carried"]:
            r[k]=x[k]=="True"
        for k in ["left_approach_path_mm","right_approach_path_mm","fifth_s","approach_s","stop_s"]:
            r[k]=float(x[k]) if x[k] else None
        groups.setdefault(x["group"],[]).append(r)
    error=[]
    for k,v in groups.items():
        d=Counter(outcome(q) for q in v)
        error.append(dict(group=k,trials=len(v),**{key:d[key] for key in
                      ("Pass","Probe contact","Protective stop","Retention","Docking","Other")},
                     docked=sum(q["check_docked"] for q in v),
                     retained=sum(q["check_retained"] for q in v),
                     stop_total=sum(q["stop_s"] is not None for q in v),
                     touched_steps=sum(q["contact_steps"] for q in v)))
    save_csv(out/"failure_modes.csv",error)
    def read_rows(label,n):
        return table(root/label/f"trial_{n:02d}"/"frames.csv")
    details=[]
    for n in range(1,11):
        for g in ("matched","joint","right_lag"):
            sample=groups[g][n-1]
            w=read_rows(g,n)
            segment=[r for r in w if r["action"]=="Move to pregrasp"]
            arms=[xyz(segment,q+"_ee") for q in ("left","right")]
            lengths=[float((1000*np.linalg.norm(np.diff(a,axis=0),axis=1)).sum()) for a in arms]
            chords=[1000*float(np.linalg.norm(a[-1]-a[0])) for a in arms]
            details.append(dict(group=g,trial=n,seed=sample["seed"],passed=sample["passed"],
                       approach_s=sample["approach_s"],fifth_s=sample["fifth_s"],
                       left_path_mm=lengths[0],right_path_mm=lengths[1],
                       left_chord_mm=chords[0],right_chord_mm=chords[1],
                       ratio=sum(lengths)/sum(chords),
                       worst_tcp_mm=max(float(r[q+"_err_mm"]) for q in ("left","right") for r in segment),
                       sampled_gap_mm=min(float(r["clearance_mm"]) for r in segment)))
    save_csv(out/"approach.csv",details)
    approach={name:{k:stats(d[k] for d in details if d["group"]==name) for k in details[0]
                    if k not in ("group","trial","seed","passed")} for name in ("matched","joint","right_lag")}
    save_json(out/"approach.json",approach)
    tests={}
    for first,second in (("eval10","matched"),("box_mask","box_stop"),("both","both_stop"),("push","no_trim"),
                         ("matched","wait"),("matched","ignore"),("matched","joint"),("matched","freeze"),
                         ("matched","yellow_mask"),("matched","right_lag"),("new_full","new_rolling")):
        tests[first+"_vs_"+second]=comparison(groups[first],groups[second])
    save_json(out/"exact_pairs.json",tests)
    summaries=[]
    for g in ("matched","joint","box_mask","box_stop","yellow_mask","push","both","both_stop","random_faults",
              "ignore","wait","freeze","no_trim","right_lag","new_full","new_rolling"):
        for r in groups[g]:
            f=root/g/f'trial_{r["trial"]:02d}'
            mask=read(f/"interventions.json")
            rows=table(f/"frames.csv")
            clock=vector(rows,"time_s")
            vis=mask.get("mask_times_s") or []
            s=read(f/"summary.json")
            affected=[q for q in rows if q["camera_fault"]=="True"]
            during=[q for q in rows if q.get("vision_hold")=="True"]
            miss=int(sum(q["box_visible"]!="True" for q in affected))
            recovered=next((float(q["time_s"]) for q in rows if vis and float(q["time_s"])>vis[-1] and
                       q["box_visible"]=="True" and q["action"]!="Protected stop" and q.get("vision_hold")!="True"),None)
            pl=table(f/"decisions.csv") if (f/"decisions.csv").exists() else []
            off=[q for q in pl if q["selected"]=="True"]
            guard=table(f/"safety.csv")
            part=s["final_part_local_mm"]
            summaries.append(dict(group=g,trial=r["trial"],seed=r["seed"],passed=r["passed"],failure=s["failure"],
                         source_profile=mask["config"]["profile"],mask_duration_frames=len(vis),
                         mask_first_s=vis[0] if vis else None,mask_last_s=vis[-1] if vis else None,
                         logged_box_missing_at_mask=miss,active_visual_hold_samples=len(during),
                         time_visible_and_running_again_s=recovered,
                         max_height_mm=max(float(q["tote_z"]) for q in rows)*1000,
                         push_n=mask["push_requested_n"],pulse_ticks=mask["push_ticks"],
                         delivered_impulse_ns=mask["push_impulse_ns"],final_part_xy_mm=float(np.hypot(part[0]+46.,part[1])),
                         lock_lost=s["lock_lost"],escaped=s["payload_escaped"],retained=s["checks"]["retained"],
                         docked=s["checks"]["docked"],passed_no_contact=s["checks"]["no_obstacle_contact"],
                         plans=mask["plans"],candidates=len(pl),selected=len(off),
                         selected_rrt=sum(q["candidate"].startswith("rrt") for q in off),
                         selected_direct=sum(q["candidate"]=="direct" for q in off),
                         guard_checks=sum(mask["guard_checks"].values()),guard_log_entries=len(guard),
                         blocked_reviews=sum(q["action"]=="veto" for q in guard)))
    save_csv(out/"interventions.csv",summaries)
    wrist_pairs(root,out)
    print(f"{len(rows)} samples in final trace, {len(summaries)} instrumented runs checked.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    compare(a.root,a.out)

