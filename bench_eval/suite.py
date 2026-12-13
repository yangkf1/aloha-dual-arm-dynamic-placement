"""Fixed-design, matched trials. The program never searches for a successful seed."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter
import traceback
from packing_v1.bridge import PROJECT, CODE
from packing_v1.study import Study
from packing_v1.run import run_one
from packing_v1.evidence import save_json, save_csv
from packing_v1.review import summarize
import numpy as np
import mujoco as mj


@dataclass(frozen=True)
class Group:
    label: str
    count: int = 10
    seed: int = 508001
    profile: str = "full"
    force: float = 0.
    delay_s: float = 0.
    mask_box: bool = False
    mask_yellow: bool = False
    random_faults: bool = False
    first: int = 1
    telemetry: bool = True

    def config(self):
        return Study(self.profile, self.force, self.delay_s, self.random_faults, self.telemetry)

    def indices(self):
        return range(self.first,self.first+self.count)

    def folder(self, root, i):
        return Path(root)/self.label/f"trial_{i:02d}"

    def task(self, root, i):
        assert i in self.indices()
        return (i,self.seed+i-1,self.folder(root,i),True,False,self.mask_box or self.random_faults,
                False,False,True,False,True,"compact","docking",self.mask_yellow,True,True,False,
                0.,16.,True,True,self.config())


EVAL = Group("eval10", telemetry=False)
DEMO = Group("demo", count=1, seed=507001, first=2, telemetry=False)
HOLDOUT = (Group("new_full",count=12,seed=526401),
           Group("new_rolling",count=12,seed=526401,profile="rolling-place"))
ROBUST = (
    Group("matched"),
    Group("ignore",profile="ignore"),
    Group("wait",profile="wait"),
    Group("freeze",profile="freeze"),
    Group("box_mask",mask_box=True),
    Group("box_stop",profile="no-recovery",mask_box=True),
    Group("yellow_mask",mask_yellow=True),
    Group("push",force=35.),
    Group("both",mask_box=True,force=35.),
    Group("both_stop",profile="no-recovery",mask_box=True,force=35.),
    Group("random_faults",random_faults=True),
    Group("no_trim",profile="no-trim",force=35.),
    Group("right_lag",delay_s=.18),
    Group("joint",profile="joint-entry")
)
SUITES={"single":(DEMO,), "eval10":(EVAL,), "robustness":ROBUST, "holdout":HOLDOUT}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fingerprints():
    files=[]
    for path in (PROJECT/"packing_v1", CODE/"improvements"/"controller",CODE/"baseline"):
        for suffix in ("*.py","*.xml"):
            files.extend(path.rglob(suffix))
    files.extend([CODE/"improvements"/"reference.py",CODE/"improvements"/"experiments"/"cases.py",
                  CODE/"baseline"/"stage2_design"/"scenario.json",Path(__file__)])
    return {f.relative_to(PROJECT).as_posix():hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(set(files)) if f.is_file() and "test_" not in f.name}


def finalize(group,root):
    location=root/group.label
    rows=[]
    for i in group.indices():
        folder=group.folder(root,i)
        r=read(folder/"summary.json")
        if r["seed"]!=group.seed+i-1 or r["trial"]!=i or not r.get("alloy") or r["uprights"]:
            raise ValueError(f"Unexpected case in {folder}")
        if group.telemetry and read(folder/"interventions.json")["config"]!=asdict(group.config()):
            raise ValueError(f"Unexpected experimental intervention in {folder}")
        rows.append(r)
    keys=("seed","trial","yellow_start","success","packing_success","failure","sim_time_s",
          "transfer_start_s","release_s","xy_mm","z_mm","yaw_deg","min_sampled_clearance_mm",
          "obstacle_contact_steps","guard_events","max_open_mm","lid_mm","bolt_mm",
          "max_in_pocket_mm","lock_lost","payload_escaped","rack_travel_mm","rack_y_drift_mm",
          "rack_abs_yaw_deg","wall_time_s")
    save_csv(location/"trials.csv",[{k:r[k] for k in keys} for r in rows])
    batch=dict(trials=len(rows),base_seed=group.seed,passed=sum(r["success"] for r in rows),
               packed=sum(r["packing_success"] for r in rows),
               without_obstacle_contact=sum(not r["obstacle_contact_steps"] for r in rows),
               study=asdict(group.config()),dropout=group.mask_box or group.random_faults,
               hide_yellow=group.mask_yellow,camera_log=True,alloy=True,bench=True,rail=True,flat=True,
               original_balls=True,tilt_deg=16.,entry=rows[0]["entry"],planner="docking")
    save_json(location/"batch.json",batch)
    _,score=summarize(location)
    print(f'{group.label} | {score["passed"]}/{score["total"]} | contact free {score["contact_free"]}',flush=True)
    return batch


def _worker(g,root,i):
    return run_one(g.task(root,i))


def run(root,mode,workers=1):
    groups=SUITES[mode]
    root=Path(root).resolve()
    if workers<1 or (mode=="eval10" and workers!=1):
        raise ValueError("Use one worker for the consecutive trials.")
    root.mkdir(parents=True,exist_ok=True)
    if any((root/g.label).exists() for g in groups):
        raise FileExistsError("Choose a new output directory. Completed or partial data are never overwritten.")
    jobs = [(g,i) for g in groups for i in g.indices()]
    if len(groups)>1:
        np.random.default_rng(785113).shuffle(jobs)
    protocol=dict(groups=[asdict(g) for g in groups],order=[(g.label,i) for g,i in jobs],
                  workers=workers,python=platform.python_version(),mujoco=mj.mj_versionString(),
                  numpy=np.__version__,sources=fingerprints())
    save_json(root/(mode+"_protocol.json"),protocol)
    count=0
    votes={}
    errors=[]
    start=perf_counter()
    def report(g,i,result):
        nonlocal count
        count+=1
        votes[g.label]=votes.get(g.label,0)+1
        print(f'[{count:03d}/{len(jobs)}] {g.label} {i} | {result["failure"] or "complete"} | '
              f'{perf_counter()-start:.1f} wall seconds',flush=True)
        if votes[g.label]==g.count:
            finalize(g,root)
    if workers==1:
        for group,i in jobs:
            report(group,i,_worker(group,root,i))
    else:
        with ProcessPoolExecutor(max_workers=min(workers,len(jobs))) as pool:
            futures={pool.submit(_worker,g,root,i):(g,i) for g,i in jobs}
            for f in as_completed(futures):
                group,i=futures[f]
                try:
                    r=f.result()
                except Exception:
                    errors.append(dict(group=group.label,trial=i,exception=traceback.format_exc()))
                    save_json(root/(mode+"_errors.json"),errors)
                    print(errors[-1],flush=True)
                    continue
                report(group,i,r)
    if errors:
        raise RuntimeError(f"{len(errors)} execution errors. The run is incomplete.")
    if protocol["sources"]!=fingerprints():
        raise RuntimeError("Source changed while running. Check the stored protocol.")
    save_json(root/(mode+"_results.json"),{g.label:read(root/g.label/"batch.json") for g in groups})


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=SUITES)
    p.add_argument("root",type=Path)
    p.add_argument("--jobs",type=int,default=1)
    args=p.parse_args()
    run(args.root,args.mode,args.jobs)

