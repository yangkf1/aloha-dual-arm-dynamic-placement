"""Recompute FK and contact pairs on saved states. Physics-step events take priority."""
from pathlib import Path
from collections import Counter
import numpy as np
import mujoco as mj
from .metrics import Film, FLAGS, table, stats, save_json, save_csv, xyz, vector


def first(rows, predicate, key="time_s"):
    return next((r[key] for r in rows if predicate(r)),None)


def inspect(folder,detail=True):
    f=Film(folder)
    m,d=f.m,f.d
    times=vector(f.rows,"time_s")
    hands=["left","right"]
    wrists=[m.actuator(s+"/forearm_roll").id for s in hands]
    slot=[m.joint(m.actuator(a).trnid[0]).qposadr.item() for a in wrists]
    roll_id=[m.joint(m.actuator(a).trnid[0]).dofadr.item() for a in wrists]
    pose=[m.actuator(s+"/wrist_angle").id for s in hands]
    ids=[m.geom(s+"_handle_bar").id for s in hands]
    names=[m.body(int(m.geom_bodyid[i])).name for i in range(m.ngeom)]
    geom=[m.geom(i).name or f"{names[i]}/{i}" for i in range(m.ngeom)]
    res=[]
    for state,r in zip(f.states,f.rows,strict=True):
        if int(r["step"])<5: continue
        mj.mj_setState(m,d,state,FLAGS)
        mj.mj_forward(m,d)
        angle=np.rad2deg(np.arccos(np.clip(d.body("tote").xmat[-1],-1.,1.)))
        hits=[]
        contact=[0,0]
        for c in d.contact:
            if c.dist>0:continue
            a,b=map(int,c.geom)
            if a in ids:a,b=b,a
            if b in ids:
                i=ids.index(b)
                if names[a].startswith(hands[i]+"/"):
                    contact[i]+=1
            if names[b].startswith("cart"):
                a,b=b,a
            if names[a].startswith("cart") and names[b] in ("tote","lid","part","bolt"):
                hits.append(geom[a]+" / "+geom[b])
        sample=dict(trial=f.summary["trial"],time_s=round(float(d.time),6),step=int(r["step"]),
                    action=r["action"],route=r["mode"],visible=r["box_visible"]=="True",
                    tilt_deg=float(angle),z_mm=d.body("tote").xpos[2]*1000,
                    vertical_mm_s=d.joint("tote_free").qvel[2]*1000,clearance_mm=float(r["clearance_mm"]),
                    contact_pairs=" | ".join(sorted(set(hits))))
        for i,s in enumerate(hands):
            sample.update({s+"_contacts":contact[i],s+"_roll_actual":d.qpos[slot[i]],
                           s+"_roll_input":d.ctrl[wrists[i]],s+"_roll_speed":d.qvel[roll_id[i]],
                           s+"_roll_gap":abs(d.ctrl[wrists[i]]-d.qpos[slot[i]]),
                           s+"_pitch_input":d.ctrl[pose[i]],s+"_tcp_error_mm":float(r[s+"_err_mm"]),
                           s+"_handle_mm":1000*np.linalg.norm(np.array([float(r[s+"_ee_"+a]) for a in "xyz"])
                                                             -d.geom_xpos[ids[i]])})
        res.append(sample)
    event=f.summary["first_contact"]
    carry=[x for x in res if x["step"]==6 and x["action"]=="Carry and avoid" and
           (event is None or x["time_s"]<event["time_s"])]
    losses=[]
    for i,row in enumerate(carry[:-2]):
        if all(not x["left_contacts"] and x["right_contacts"] for x in carry[i:i+3]):
            losses.append(row["time_s"])
    summary=dict(trial=f.summary["trial"],success=f.summary["success"],seed=f.summary["seed"],
                 samples=len(res),first_contact=event,
                 first_visible_contact_pair=first(res,lambda x:x["contact_pairs"],"contact_pairs"),
                 first_reconstructed_contact_s=first(res,lambda x:x["contact_pairs"]),
                 tilt_5deg_s=first(carry,lambda x:x["tilt_deg"]>=5.),
                 left_roll_gap_half_rad_s=first(carry,lambda x:x["left_roll_gap"]>=.5),
                 left_tcp_over_40mm_s=first(carry,lambda x:x["left_tcp_error_mm"]>40.),
                 left_grip_loss_s=losses[0] if losses else None,
                 first_missing_cover_s=first(carry,lambda x:not x["visible"]),
                 protected_stop_s=first(res,lambda x:x["action"]=="Protected stop"))
    for k in ("left_tcp_error_mm","right_tcp_error_mm","left_roll_gap","right_roll_gap","tilt_deg"):
        summary["peak_"+k]=max((r[k] for r in carry),default=None)
    if event and losses:
        summary["loss_lead_ms"]=round(1000*(event["time_s"]-losses[0]),2)
    return res,summary


def report(batch,out):
    batch,out=Path(batch),Path(out)
    out.mkdir(exist_ok=True,parents=True)
    notes=[]
    for folder in sorted(batch.glob("trial_*")):
        seq,n=inspect(folder)
        notes.append(n)
        save_csv(out/(folder.name+"_grasp.csv"),seq)
        print(folder.name,n["left_grip_loss_s"],n.get("loss_lead_ms"),n["first_visible_contact_pair"],flush=True)
    save_json(out/"diagnosis.json",notes)
    save_csv(out/"diagnosis.csv",notes)
    return notes


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("batch",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    report(a.batch,a.out)

