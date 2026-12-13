"""Predeclared, supplementary force response. The controller is unchanged."""
from pathlib import Path
import argparse
import numpy as np
from . import suite
from .metrics import read, save_csv, save_json, validate_group, aggregate, stats
from packing_v1.scene import POCKET_X

SWEEP=tuple(suite.Group(f"force_{f:02d}",force=float(f)) for f in (5,10,15,20,25,30))


def run(root,jobs):
    suite.SUITES["force"]=SWEEP
    suite.run(root,"force",jobs)


def evaluate(root,out):
    root,out=Path(root),Path(out)
    out.mkdir(exist_ok=True,parents=True)
    ref={}
    result=[]
    all_trials=[]
    for g in (suite.ROBUST[0],*SWEEP,suite.ROBUST[7]):
        rows=validate_group(g,root,ref)
        assert g.profile=="full" and not g.mask_box and not g.mask_yellow
        for r in rows:
            summary=read(g.folder(root,r["trial"])/"summary.json")
            x,y,z=summary["final_part_local_mm"]
            r["end_part_xy_mm"]=float(np.hypot(x-1000*POCKET_X,y))
            r["end_part_z_err_mm"]=abs(z-68.)
            r["part_max_mm"]=summary["max_in_pocket_mm"]
            r["force_n"]=g.force
            r["retained_only_failure"]=([k for k,v in summary["checks"].items() if not v]==["retained"])
            if abs(r["end_part_xy_mm"]-24)>.002 and abs(r["end_part_z_err_mm"]-5)>.002:
                assert r["check_retained"]==(not r["lock_lost"] and not r["escaped"] and
                     r["end_part_xy_mm"]<24 and r["end_part_z_err_mm"]<5)
        all_trials.extend(rows)
        d=aggregate(g.label,rows)
        d.update(force_n=g.force,impulse_ns=g.force*.13,retained=sum(r["check_retained"] for r in rows),
                 docked=sum(r["check_docked"] for r in rows),
                 docked_but_part_failed=sum(r["check_docked"] and not r["check_retained"] for r in rows),
                 only_retention=sum(r["retained_only_failure"] for r in rows),
                 escaped=sum(r["escaped"] for r in rows),
                 end_part_xy_median_mm=stats(r["end_part_xy_mm"] for r in rows)["median"],
                 end_part_xy_max_mm=max(r["end_part_xy_mm"] for r in rows))
        print(g.label,d["passed"],d["docked"],d["retained"],round(d["end_part_xy_median_mm"],2),flush=True)
        result.append(d)
    assert len(ref)==10
    save_csv(out/"push_trials.csv",all_trials)
    save_csv(out/"push_sweep.csv",result)
    save_json(out/"push_sweep.json",result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--jobs",type=int,default=1)
    p.add_argument("--analyze",type=Path)
    a=p.parse_args()
    if a.analyze:
        evaluate(a.root,a.analyze)
    else:
        run(a.root,a.jobs)

