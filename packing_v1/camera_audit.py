"""Read-only camera diagnostics, invoked after the controller ingests RGB-D.

No output of this module is used for motion. Audit images are copied from the
same RGB and depth arrays passed to live.observe, never the spectator camera.
"""
from .evidence import save_csv, save_json
import numpy as np


class CameraAudit:
    def __init__(self):
        self.records = []
        self.frames = {}

    def record(self,cell,frame,live,observed,since,mask):
        t = frame.time_s
        row = dict(time_s=round(cell.data.time,5),controller_s=round(t,5),
                   since_carry_s=round(since,5),phase=live.controller.phase,
                   route=live.controller.route_name,yellow_masked=bool(mask))
        for color,body in (("yellow","cart_c"),("purple","cart"),("red","cart_b")):
            truth = cell.data.body(body).xpos.copy()
            obs = observed.get(color)
            for i,axis in enumerate("xyz"):
                row[f"{color}_truth_{axis}_mm"] = truth[i]*1000.
                row[f"{color}_seen_{axis}_mm"] = None if obs is None else obs.center[i]*1000.
            row[color+"_radius_mm"] = None if obs is None else obs.radius*1000.
            row[color+"_error_mm"] = None if obs is None else 1000*np.linalg.norm(obs.center-truth)
        # Single-view fits are recorded before fusion or temporal gating.
        for i,fit in enumerate(getattr(live.observer, "yellow_fits", ())):
            if fit is not None:
                for axis,val in zip("xyz",fit.center):
                    row[f"view{i}_{axis}_mm"] = val*1000.
                row[f"view{i}_radius_mm"] = fit.radius*1000.
        yellow = live.tracks["yellow"]
        if yellow.samples and t-yellow.samples[-1][0]<=.22:
            point,_,velocity,_ = yellow.predict(t)
            row.update(filtered_z_mm=point[2]*1e3,filtered_vz_mm_s=velocity[2]*1e3)
            for axis,val in zip('xyz',yellow.predict(t,.20)[0]):
                row[f'forecast_200_{axis}_mm'] = val*1000.
        for key,trigger in [("before",.50),("middle",1.20),("after",1.85),("waiting",4.1)]:
            if since>=trigger and key not in self.frames:
                row["snapshot"] = key
                saved = dict(time_s=cell.data.time,masked=mask)
                for i,((rgb,depth),cal) in enumerate(zip(frame.views,live.observer.calibrations)):
                    saved[f"rgb{i}"] = rgb.copy()
                    saved[f"depth{i}"] = depth.copy()
                    for tag,value in zip(("rx","ry","origin","rot"),cal):
                        saved[f"{tag}{i}"] = value.copy()
                    points = live.observer.clouds(rgb,depth,cal)["yellow"]
                    item = live.observer.sphere(points)
                    saved[f"cloud{i}"] = points.copy()
                    if item is not None:
                        saved[f"sphere{i}"] = np.r_[item.center,item.radius]
                self.frames[key] = saved
        self.records.append(row)

    def finish(self,out):
        rows = self.records
        save_csv(out/"perception.csv",rows)
        for name,data in self.frames.items():
            np.savez_compressed(out/f"rgbd_{name}.npz",**data)
        stats = dict(frames=len(rows),masked=sum(r["yellow_masked"] for r in rows),
                     masked_detections=sum(r["yellow_masked"] and r["yellow_seen_z_mm"] is not None for r in rows))
        for color in ("yellow","purple","red"):
            valid = [r for r in rows if r[color+"_seen_z_mm"] is not None]
            if not valid:
                continue
            errors = np.abs([r[color+"_seen_z_mm"]-r[color+"_truth_z_mm"] for r in valid])
            stats[color] = dict(detections=len(valid),median_z_mm=np.median(errors),
                                mean_abs_z_mm=np.mean(errors),p95_abs_z_mm=np.quantile(errors,.95),
                                max_abs_z_mm=np.max(errors),median_fit_radius_mm=np.median(
                                    [r[color+"_radius_mm"] for r in valid]))
        save_json(out/"perception.json",stats)
