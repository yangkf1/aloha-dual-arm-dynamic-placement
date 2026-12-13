"""One record per physical run and per observed operation, never per reused result.

The summary intentionally contains counts instead of an aggregate pass rate.
The cohorts answer different questions and reuse paired start conditions.
"""
from __future__ import annotations
from pathlib import Path
from collections import Counter, defaultdict
from hashlib import sha256
import argparse
import numpy as np
from .metrics import one, per_step, save_csv, save_json, read, table
from .suite import EVAL, ROBUST, HOLDOUT
from .force_study import SWEEP


def groups(root):
    for category, items in (("consecutive", (EVAL,)), ("paired", ROBUST), ("new_cases", HOLDOUT)):
        for group in items:
            yield category, group.label, group.indices()
    if (root/"force_results.json").is_file():
        for g in SWEEP:
            yield "extra_force", g.label, g.indices()
    for name,n in (("wrist10",10),("new_wrist",12)):
        if (root/name).is_dir():
            yield "wrist",name,range(1,n+1)
    if (root/"load/pairs.json").is_file():
        for i in range(1,4):
            for condition in ("nominal","contended"):
                yield "load",f"load/{i:02d}_{condition}",[2]


def digest(path):
    with path.open("rb") as fh:
        return sha256(fh.read()).hexdigest()


def build(root,out):
    root, out=Path(root), Path(out)
    out.mkdir(exist_ok=True,parents=True)
    records=[]
    steps=[]
    cohorts=Counter()
    pack={}
    hashes={}
    matched=defaultdict(list)
    categories=[]
    for cohort,key,indices in groups(root):
        parent=root/key
        batch=read(parent/"batch.json")
        assert sorted(p.name for p in parent.glob("trial_*"))==[f"trial_{i:02d}" for i in indices],parent
        group=[]
        for i in indices:
            p=parent/f"trial_{i:02d}"
            name=p.relative_to(root).as_posix()
            assert name not in hashes
            row=one(p)
            detail=read(p/"summary.json")
            expected=507002 if cohort=="load" else ((526400 if key.startswith("new_") else 508000)+i)
            assert row["trial"]==i and row["seed"]==expected and row["passed"]==detail["success"],name
            if cohort=="wrist":
                assert batch["study"]["peak_deg"]==detail["tilt_deg"]==read(p/"interventions.json")["config"]["peak_deg"]
            else:
                assert detail["tilt_deg"]==16.
            assert detail["flat"] and detail["rail"] and detail["bench"] and detail["receiver"]=="Carry-Lab"
            assert not detail["uprights"]
            s=per_step(p)
            assert sum(round(30*q["observed_s"]) for q in s)==row["samples"]
            assert [q["step"] for q in s]==list(range(1,len(s)+1))
            assert not row["passed"] or len(s)==7
            with np.load(p/"states.npz",allow_pickle=False) as z:
                x=z["states"]
                assert x.shape[0]==row["samples"] and x.ndim==2 and np.isfinite(x).all(),name
                assert np.max(np.abs(x[:,0]-np.arange(len(x))/30))<.0021
                state=sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
            assert pack.setdefault(expected,row["pack_state_sha256"])==row["pack_state_sha256"],name
            matched[expected].append(name)
            hashes[name]=dict(state_array=state,**{f:digest(p/f) for f in (
                "states.npz","frames.csv","events.csv","contacts.csv","safety.csv","perception.csv","summary.json")})
            row["group"]=key
            row["tilt_limit_deg"]=detail["tilt_deg"]
            row["active_profile"]=batch.get("study",{}).get("profile","full")
            row["observed_steps"]=len(s)
            row["physics_steps"]=round(row["sim_s"]/.002)
            row["failed_checks"]=" ".join(k for k,v in detail["checks"].items() if not v)
            row["states_sha256"]=state
            row["pass_xy_mm"]=row["end_xy_mm"] if row["passed"] else None
            a,b,c=detail["final_part_local_mm"]
            row["part_xy_mm"]=round(float(np.hypot(a+46.,b)),6)
            row["part_height_error_mm"]=abs(c-68.)
            row["nominal_push_n"]=batch.get("study",{}).get("push_n",0.)
            if (p/"interventions.json").exists():
                row["actual_push_n"]=read(p/"interventions.json")["push_requested_n"]
            else:
                row["actual_push_n"]=0.
            records.append(dict(run=name,cohort=cohort,**row))
            group.append(row)
            steps.extend(dict(run=name,cohort=cohort,group=key,**q) for q in s)
            cohorts[cohort]+=1
        assert len(group)==batch["trials"] and sum(r["passed"] for r in group)==batch["passed"]
        categories.append(dict(group=key,cohort=cohort,runs=len(group),passed=batch["passed"],
            clean=sum(not r["has_contact"] for r in group),observed_steps=sum(r["observed_steps"] for r in group),
            retained=sum(r["check_retained"] for r in group),docked=sum(r["check_docked"] for r in group),
            stable_passes=sum(r["passed"] and r["stable_3s"] for r in group),
            camera_frames=sum(r["camera_frames"] for r in group),logged_frames=sum(r["samples"] for r in group)))
        print("Verified",key,len(group),flush=True)
    assert len(records)==len(hashes)==sum(cohorts.values())
    for base in ("all_trials.csv","push_trials.csv"):
        if not (out/base).is_file():continue
        lookup={(r["group"],r["trial"]):r for r in records}
        for row in table(out/base):
            r=lookup[row["group"],int(row["trial"])]
            assert all(str(r[k])==row[k] for k in ("seed","passed","samples","pack_state_sha256","contact_steps"))
    status=dict(cohorts=dict(cohorts),records=len(records),observed_operations=len(steps),trial_groups=len(categories),
                unique_seeds=len(pack),unique_packing_prefixes=len(set(pack.values())),all_seed_pairs_match=True,
                logged_frames=sum(q["samples"] for q in records),camera_frames=sum(q["camera_frames"] for q in records),
                physical_ticks=sum(q["physics_steps"] for q in records),
                simulation_seconds=round(sum(q["sim_s"] for q in records),4),
                counts_exclude=["single demo","engineering trials","reproductions","reused force endpoints"],
                unit="One physical rollout. Conditions are paired. Do not pool success rates.")
    save_csv(out/"runs.csv",records)
    save_csv(out/"run_steps.csv",steps)
    save_csv(out/"run_groups.csv",categories)
    save_json(out/"inventory.json",status)
    save_json(out/"run_hashes.json",hashes)
    save_json(out/"matching.json",dict(sequence_digest=pack,reused_seeds=matched))
    print(status,flush=True)
    return status


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("root",type=Path)
    ap.add_argument("out",type=Path)
    a=ap.parse_args()
    build(a.root,a.out)

