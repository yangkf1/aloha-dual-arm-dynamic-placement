"""Separate wrist experiment. The accepted bench and its results never change.

Bias tool elevation around the lateral handle axis while crossing near either
base. The model, both contact centres, and the sensing/avoidance loop are shared
with the reference. No pose clamp, seed check or object state is used here.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import argparse

from .suite import Group,run_one,finalize,read,save_json,PROJECT
from packing_v1.study import Study
from packing_v1.bench_queries import BenchKinematics
from packing_v1.kinematics import rz,ry,ReachError


def smooth(v):
    v=min(1.,max(0.,v))
    return v*v*(3.-2.*v)


def angle_at(x,y,z,peak):
    # Keep the original 16 degree curve except in the region where a
    # horizontal wrist change makes the roll decomposition ill-conditioned.
    original=np.deg2rad(16.)*smooth((z-.100)/.220)
    central=smooth((.168-abs(y))/.105)
    lateral=smooth((abs(x)-.020)/.055)
    early=peak*smooth((z-.100)/.120)
    return original+(early-original)*central*lateral


class GraspKinematics(BenchKinematics):
    def __init__(self,peak,radii):
        super().__init__(peak,radii)
        self.mid=np.mean(self.ik.base,axis=0)

    def solve(self,pose,handles,backoff=0.):
        rot=rz(pose[3])
        tilt=angle_at(pose[0]-self.mid[0],pose[1]-self.mid[1],pose[2],self.angle)
        values=[]
        for i,(arm,offset) in enumerate(zip(self.arms,handles,strict=True)):
            sign=arm.sign
            axes=np.array([[sign,0.,0.],[0.,0.,-1.],[0.,sign,0.]])
            tool=rot @ ry(-sign*tilt) @ axes
            tcp=pose[:3]+rot@offset-rot[:,0]*sign*backoff
            try:
                values.append(self.ik.solve_rotation(i,tcp,tool,branch=-1))
            except ReachError:
                return None
        target=np.concatenate(values)
        self.data.qpos[self.qpos]=target
        return target


@dataclass(frozen=True)
class WristStudy(Study):
    peak_deg: float = 22.

    def connect(self, live):
        super().connect(live)
        c=live.controller
        for name in ("kin","guard_kin","planning_kin"):
            old=getattr(c,name)
            model=GraspKinematics(np.deg2rad(self.peak_deg),c.measured_radii)
            model.ik_max_iterations=old.ik_max_iterations
            setattr(c,name,model)


@dataclass(frozen=True)
class WristGroup(Group):
    peak_deg: float = 22.

    def config(self):
        return WristStudy(**asdict(super().config()),peak_deg=self.peak_deg)

    def task(self,root,i):
        job=list(super().task(root,i))
        job[18]=self.peak_deg
        return tuple(job)


def launch(g,root,i):
    return run_one(g.task(root,i))


def run(root,seed,indices,jobs=1,peak=22.,label="wrist"):
    root=Path(root).resolve()
    g=WristGroup(label,len(indices),seed,first=indices[0],peak_deg=peak)
    if list(g.indices())!=indices:
        raise ValueError("Select consecutive trial numbers")
    if (root/label).exists():
        raise FileExistsError(root/label)
    (root/label).mkdir(parents=True)
    save_json(root/label/"plan.json",dict(group=asdict(g),indices=indices,workers=jobs))
    if jobs==1:
        for i in indices:
            launch(g,root,i)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futures=[pool.submit(launch,g,root,i) for i in indices]
            for f in futures:
                f.result()
    batch=finalize(g,root)
    # The shared group writer uses the default bench limit. For this variant
    # use the actual setting, checked against every per-trial summary.
    assert all(read(g.folder(root,i)/"summary.json")["tilt_deg"]==g.peak_deg for i in indices)
    batch["tilt_deg"]=g.peak_deg
    save_json(root/label/"batch.json",batch)
    return batch


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--label",default="wrist")
    p.add_argument("--jobs",type=int,default=1)
    p.add_argument("--base-seed",type=int,default=508001)
    p.add_argument("--trial",type=int,default=1)
    p.add_argument("--trials",type=int,default=10)
    p.add_argument("--peak",type=float,default=22.)
    a=p.parse_args()
    if not 16<=a.peak<=27 or min(a.jobs,a.trial,a.trials)<1:
        p.error("Use 16 to 27 degrees, with positive job and trial counts.")
    run(a.root,a.base_seed,list(range(a.trial,a.trial+a.trials)),a.jobs,a.peak,a.label)


if __name__=="__main__":
    main()

