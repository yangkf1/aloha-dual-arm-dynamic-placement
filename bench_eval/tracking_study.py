"""Reconstruct the same three fits and evaluate forecasts on a common time grid."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from .metrics import table, stats, save_json, save_csv, read
from improvements.reference import Measurement
from improvements.controller.multiview import sphere_candidates
from improvements.controller.tracking import MotionTrack
from visual_perception import Track


def point(row,name):
    if not row.get(name+"_z_mm"):
        return None
    return np.array([float(row[f"{name}_{a}_mm"]) for a in "xyz"])/1e3


def value(r,i):
    p=point(r,f"view{i}")
    if p is not None:
        radius=float(r[f"view{i}_radius_mm"])*.001
        return Measurement(p,np.repeat(2*radius,3),radius=radius)


def process(folder):
    obs=table(folder/"perception.csv")
    fil=MotionTrack(ball=True)
    linear=Track()
    solo=Track()
    result=[]
    trial=read(folder/"summary.json")["trial"]
    for index,r in enumerate(obs):
        t=float(r["controller_s"])
        fits=[value(r,i) for i in range(3)]
        candidates=sphere_candidates(fits)
        accepted=fil.update(t,candidates)
        live=point(r,"yellow_seen")
        assert (accepted is None)==(live is None),(folder,index)
        if live is not None:
            np.testing.assert_allclose(live,accepted.center,atol=1e-8)
            # Reuse identical accepted RGB-D points to isolate the predictor.
            linear.add(t,accepted)
        truth=point(r,"yellow_truth")
        if fits[0] is not None:
            solo.add(t,fits[0])
        item={"trial":trial,"time_s":r["time_s"],"camera_s":t,
              "support":next((n for p,n in candidates if p is accepted),0)}
        for k,v in (("top",fits[0]),("front",fits[1]),("rear",fits[2]),
                    ("fusion",candidates[0][0] if candidates else None),("accepted",accepted)):
            item[k+"_err_mm"]=1e3*np.linalg.norm(v.center-truth) if v is not None else None
        if index+6<len(obs):
            future=obs[index+6]
            delta=float(future["controller_s"])-t
            assert abs(delta-.2)<1e-5,delta
            real=point(future,"yellow_truth")
            for name,tr in (("top_linear",solo),("linear",linear),("kalman",fil)):
                if tr.samples and t-tr.samples[-1][0]<=.22:
                    prediction=tr.predict(t,.2)[0]
                    item[name+"_200_mm"]=float(np.linalg.norm(prediction-real)*1e3)
                    if name=="kalman":
                        np.testing.assert_allclose(prediction,point(r,"forecast_200"),atol=1e-7)
            if "linear_200_mm" in item and "kalman_200_mm" in item:
                item["paired_gain_mm"]=item["linear_200_mm"]-item["kalman_200_mm"]
        result.append(item)
    return result


def report_tracking(root,out):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    cases=sorted(Path(root).glob("trial_*"))
    if len(cases)!=10:
        raise ValueError("Expected 10 complete diagnostic trials")
    rows=[item for folder in cases for item in process(folder)]
    fields=("top_err_mm","front_err_mm","rear_err_mm","fusion_err_mm","accepted_err_mm",
            "top_linear_200_mm","linear_200_mm","kalman_200_mm","paired_gain_mm")
    common=[r for r in rows if "paired_gain_mm" in r]
    def summary(rows):
        data={"n":len(rows)}
        for k in fields:
            vals=[r[k] for r in rows if r.get(k) is not None]
            data[k]=stats(vals)
            data[k]["over50"]=sum(int(v>50) for v in vals)
        return data
    z=summary(rows)
    z["common_200ms"]=summary(common)
    z["all_methods_200ms"]=summary([r for r in common if "top_linear_200_mm" in r])
    z["trials"]=[summary([r for r in rows if r["trial"]==i]) for i in range(1,11)]
    z["forecast_opportunities"]=len(rows)-6*len(cases)
    save_json(out/"tracking.json",z)
    save_csv(out/"tracking_frames.csv",rows)
    pack=[r for f in cases for r in table(f/"pack_observations.csv")]
    info={"frames":len(pack)}
    for key in ("tote_xy_error_mm","tote_yaw_error_deg","part_xy_error_mm","part_yaw_error_deg"):
        info[key]=stats(float(r[key]) for r in pack if r.get(key))
    for key in ("lid_slide","lock_slide"):
        info[key+"_absolute_mm"]=stats(abs(float(r[key+"_seen_mm"])-float(r[key+"_truth_mm"]))
                                       for r in pack if r.get(key+"_seen_mm"))
    save_json(out/"pack_tracking.json",info)
    print("200 ms forecasts (paired), n",len(common),"P95 linear vs Kalman",
          z["common_200ms"]["linear_200_mm"]["p95"],z["common_200ms"]["kalman_200_mm"]["p95"])
    return z

