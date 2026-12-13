"""Independent replay checks for physical supports and measured probe motions."""
from itertools import combinations
from pathlib import Path
import argparse
import csv
import json
import numpy as np
import mujoco as mj
from .evidence import FLAGS, save_csv, save_json
from .render import Film
from .scene import clip_for
from .bridge import replay,experiment_for

HEADS={"cart_b":"red","cart":"purple","cart_c":"yellow"}


def physical(m,body):
    return np.flatnonzero((m.geom_bodyid==m.body(body).id)&(m.geom_contype!=0))


def check_trial(folder):
    video=Film(folder)
    if not video.summary.get("bench"):
        raise ValueError("Expected a bench trial")
    meta=video.summary
    m,d=video.m,video.d
    clip=clip_for(meta["seed"],meta["trial"])
    scene=experiment_for(clip).scene
    obstacles=replay.scenario_obstacles(scene)
    setup=replay.sample_trial(clip.seed,clip.trial)
    ref_model=replay.model_for(setup["payload_x_m"],.074,obstacles,clear_view=True)
    ref=replay.TrafficRobot(ref_model,setup,tuple(o.name for o in obstacles))
    tool_z=max(ref.data.site_xpos[arm.site,2] for arm in ref.arms)
    generator=replay.ValidationEnvironment(ref_model,clip,scene,replay.expanded_obstacles(obstacles,tool_z))
    ids=[m.body(b).mocapid.item() for b in HEADS]
    ref_ids=[ref_model.body(b).mocapid.item() for b in HEADS]
    generator.step(ref.data,initialize=True)
    # mocap is updated at the beginning of a physics step. The state logged
    # after integration still has that position, one 2 ms step before d.time.
    dt=m.opt.timestep
    n=0
    error=0.
    items={b:physical(m,b) for b in HEADS}
    pairs=list(combinations(HEADS,2))
    for name,group in items.items():
        if not len(group):
            raise ValueError(name)
    g1=np.concatenate([np.repeat(items[a],len(items[b])) for a,b in pairs])
    g2=np.concatenate([np.tile(items[b],len(items[a])) for a,b in pairs])
    r=m.geom_rbound[g1]+m.geom_rbound[g2]
    limit=.30
    closest=None
    time=0.
    samples=[]
    for row,state in zip(video.rows,video.states,strict=True):
        mj.mj_setState(m,d,state,FLAGS)
        mj.mj_kinematics(m,d)
        wanted=round(d.time/dt)
        while n<wanted:
            ref.data.time=time
            generator.step(ref.data)
            time+=dt
            n+=1
        err=np.max(np.abs(d.mocap_pos[ids]-ref.data.mocap_pos[ref_ids]))
        error=max(error,float(err))
        samples.append(d.mocap_pos[ids].copy())
        np.testing.assert_allclose(d.body("ram_bushing").xpos[:2],d.body("cart_c").xpos[:2],atol=1.e-9)
        # MuJoCo does not generate contacts between two mocap bodies. Query
        # each pair explicitly, including the bent bracket and both feet.
        bounds=np.linalg.norm(d.geom_xpos[g1]-d.geom_xpos[g2],axis=1)-r
        for k in np.flatnonzero(bounds<limit):
            a,b=int(g1[k]),int(g2[k])
            dist=mj.mj_geomDistance(m,d,a,b,limit,None)
            if dist<limit:
                limit=dist
                closest=[m.geom(a).name,m.geom(b).name,round(d.time,4)]
    if closest is None:
        raise ValueError("No fixture pair found")
    if error>1.e-7:
        raise AssertionError(f"{folder} centre trace differs from stage 17 by {error} m")
    motion=np.ptp(samples,axis=0)*1000
    result=dict(trial=meta["trial"],seed=meta["seed"],frames=len(samples),success=meta["success"],
                original_max_error_mm=round(error*1e3,8),nearest_fixture_mm=round(limit*1000,4),
                first=closest[0],second=closest[1],nearest_at_s=closest[2],contact_steps=meta["obstacle_contact_steps"])
    for color,vector in zip(HEADS.values(),motion):
        for axis,val in zip("xyz",vector):
            result[f"{color}_{axis}_range_mm"]=round(float(val),3)
    if (folder/"perception.csv").exists():
        with (folder/"perception.csv").open(encoding="utf8",newline="") as f:
            rows=list(csv.DictReader(f))
        result["camera_frames"]=len(rows)
        for color in HEADS.values():
            valid=[r for r in rows if r[f"{color}_seen_z_mm"]]
            result[color+"_seen"]=len(valid)
            if valid:
                err=[abs(float(r[color+"_seen_z_mm"])-float(r[color+"_truth_z_mm"])) for r in valid]
                result[color+"_mae_z_mm"]=round(float(np.mean(err)),4)
                result[color+"_median_radius_mm"]=round(float(np.median(
                    [float(r[color+"_radius_mm"]) for r in valid])),4)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    args=p.parse_args()
    data=[]
    batch=json.loads((args.root/"batch.json").read_text(encoding="utf8"))
    for trial in sorted(args.root.glob("trial_*")):
        result=check_trial(trial)
        print(result["trial"],result["nearest_fixture_mm"],result["original_max_error_mm"],flush=True)
        data.append(result)
    assert len(data)==batch["trials"]
    summary=dict(trials=len(data),frames=sum(r["frames"] for r in data),
                 max_centre_error_mm=max(r["original_max_error_mm"] for r in data),
                 min_sampled_between_fixtures_mm=min(r["nearest_fixture_mm"] for r in data),
                 without_arm_or_payload_probe_contact=sum(not r["contact_steps"] for r in data),
                 passed=sum(r["success"] for r in data))
    if all("camera_frames" in r for r in data):
        summary["camera_frames"]=sum(r["camera_frames"] for r in data)
        for color in HEADS.values():
            count=sum(r[color+"_seen"] for r in data)
            summary[color+"_seen"]=count
            if count:
                summary[color+"_mean_abs_z_error_mm"]=round(sum(
                    r.get(color+"_mae_z_mm",0.)*r[color+"_seen"] for r in data)/count,4)
    save_csv(args.root/"fixture_check.csv",data)
    save_json(args.root/"fixture_check.json",summary)
    print(summary)
    if summary["min_sampled_between_fixtures_mm"]<=0.:
        raise ValueError("Fixture overlap in replay")


if __name__=="__main__":
    main()

