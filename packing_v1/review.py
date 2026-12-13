"""Post-run checks and plots. This module never issues robot commands."""
from pathlib import Path
import argparse
import csv
import json
import os
import numpy as np
from .evidence import save_csv,save_json


def read(folder):
    with (folder/"frames.csv").open(encoding="utf8",newline="") as f:
        rows = list(csv.DictReader(f))
    meta = json.loads((folder/"summary.json").read_text(encoding="utf8"))
    if (folder/"states.npz").exists():
        with np.load(folder/"states.npz") as s:
            state = s["states"]
            assert len(state)==len(rows) and np.isfinite(state).all(),folder
            assert np.allclose(state[:,0],[float(r["time_s"]) for r in rows],atol=.00001),folder
    return meta,rows


def checks(folder,meta,rows):
    def peak(key,items,how=max):
        return round(how(float(r[key]) for r in items),5) if items else None
    t = np.array([float(r["time_s"]) for r in rows])
    if len(t)>1:
        assert min(np.diff(t))>.030 and max(np.diff(t))<.036,folder
    steps = sorted(set(int(r["step"]) for r in rows))
    flight = [r for r in rows if int(r["step"])>=5]
    hold = [r for r in rows if r["action"]=="Complete"]
    supported = (len(hold)>=89 and all(float(r["tray_xy_mm"])<=12 and float(r["tray_z_mm"])<=6
                                      and float(r["yaw_deg"])<=5 for r in hold))
    entering = [r for r in rows if r["mode"]=="cross rail"]
    hits = meta["obstacle_contact_steps"]
    flat = meta.get("flat",False)
    first_view = [r for r in rows if r["action"]=="Observe" and r.get("box_seen_x")]
    xy_cam = [np.hypot(float(r["box_seen_x"])-float(r["tote_x"]),
                       float(r["box_seen_y"])-float(r["tote_y"]))*1e3 for r in first_view]
    if meta["success"]:
        assert steps==list(range(1,8)) and all(meta["checks"].values()),folder
        assert not meta["lock_lost"] and not meta["payload_escaped"] and not hits,folder
    pos = meta["pose_and_feeder"]
    return dict(trial=meta["trial"],seed=meta["seed"],success=meta["success"],failure=meta["failure"],
                steps=len(steps),samples=len(rows),duration_s=meta["sim_time_s"],
                start_x_mm=round(pos["pick_x_m"]*1e3,3),start_y_mm=round(pos["pick_y_m"]*1e3,3),
                start_yaw_deg=round(pos["pick_yaw_deg"],3),
                prelift_median_error_mm=round(float(np.median(xy_cam)),3) if xy_cam else None,
                box_detection_pct=round(100*sum(bool(r.get("box_seen_x")) for r in flight)/len(flight),3) if flight else None,
                wait_for_descent_s=round(sum(r["mode"]=="wait for descent" for r in flight)/30.,2),
                yellow_at_entry_mm=round(float(entering[0]["cart_c_z"])*1000.,2) if entering else None,
                contact_steps=hits,closest_mm=meta["min_sampled_clearance_mm"],
                max_lid_gap_mm=peak("lid_mm",flight) if flat else None,
                min_button_mm=peak("bolt_mm",flight,min) if flat else None,
                rest_motion_mm=meta.get("rack_wait_motion_mm"),rail_y_mm=meta.get("rack_y_drift_mm"),
                rail_yaw_deg=meta.get("rack_abs_yaw_deg"),rail_span_mm=meta.get("rack_travel_mm"),
                final_xy_mm=meta["xy_mm"],final_z_mm=meta["z_mm"],final_yaw_deg=meta["yaw_deg"],
                post_release_frames=len(hold),post_release_peak_xy_mm=peak("tray_xy_mm",hold),
                post_release_stable=supported)


def summarize(root):
    data = []
    for folder in sorted(root.glob("trial_*")):
        if (folder/"summary.json").is_file():
            meta,rows = read(folder)
            data.append(checks(folder,meta,rows))
    if not data:
        raise ValueError("No trial logs found")
    batch = json.loads((root/"batch.json").read_text(encoding="utf8"))
    assert len(data)==batch["trials"] and sum(r["success"] for r in data)==batch["passed"]
    assert all(r["seed"]==batch["base_seed"]+r["trial"]-1 for r in data)
    passed = [r for r in data if r["success"]]
    score = dict(total=len(data),passed=len(passed),contact_free=sum(not r["contact_steps"] for r in data),
                 stable_after_withdrawal=sum(r["post_release_stable"] for r in data),
                 missing_frames=0,records=sum(r["samples"] for r in data))
    for key in ["closest_mm","final_xy_mm","final_z_mm","final_yaw_deg","post_release_peak_xy_mm",
                "min_button_mm","max_lid_gap_mm","rail_span_mm","rail_y_mm","rail_yaw_deg",
                "rest_motion_mm","box_detection_pct","wait_for_descent_s","prelift_median_error_mm","duration_s"]:
        valid = [r[key] for r in (passed if key.startswith("final_") else data) if r[key] is not None]
        if valid:
            score[key] = dict(min=min(valid),median=round(float(np.median(valid)),5),max=max(valid))
    save_csv(root/"verification.csv",data)
    save_json(root/"verification.json",score)
    return data,score


def plot(folder):
    # One trace across all seven actions, with the measured and commanded
    # tool-centre positions retained separately in the CSV.
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font = Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"/"msyh.ttc"
    if font.is_file():
        font_manager.fontManager.addfont(str(font))
        mpl.rcParams["font.family"]=font_manager.FontProperties(fname=str(font)).get_name()
    mpl.rcParams.update({"axes.unicode_minus":False,"font.size":10.5,"text.color":"#122f42",
                         "axes.labelcolor":"#526879","xtick.color":"#526879","ytick.color":"#526879"})
    meta,rows = read(folder)
    def f(key):
        return np.array([float(row[key]) for row in rows])
    def xyz(key):
        return np.stack([f(key+"_"+a) for a in "xyz"],axis=1)*1000
    start = f("time_s")
    steps = f("step").astype(int)
    cuts = np.r_[0,np.flatnonzero(np.diff(steps))+1,len(rows)]
    names = ["","开盖","装入工件","合盖","按锁","抬箱","避障","随动放置"]
    colors = ["#147c75","#e0572d"]
    fig=plt.figure(figsize=(15,10),facecolor="#f7f9fa")
    fig.text(.063,.943,"滑盖箱的七步操作与测量记录",size=23,weight="bold")
    flag="通过" if meta["success"] else "未通过"
    fig.text(.063,.905,f"第 {meta['trial']} 轮    ·    随机种子 {meta['seed']}    ·    {flag}    ·    "
             f"仿真 {meta['sim_time_s']:.2f} 秒    ·    最终平面误差 {meta['xy_mm']:.2f} mm    ·    "
             f"障碍接触 {meta['obstacle_contact_steps']} 个物理步",color="#536877",size=13)
    fig.text(.064,.838,"双臂末端的三维轨迹",size=15.5,weight="bold")
    ax=fig.add_axes([.028,.414,.42,.404],projection="3d",facecolor="#f7f9fa")
    ax.set_box_aspect((1.58,1.,.74))
    for j,side in enumerate(("left","right")):
        actual,ref = xyz(side+"_ee"),xyz(side+"_ref")
        ax.plot(*ref.T,color="#91a4af",ls="--",lw=1.)
        ax.plot(*actual.T,label=("左爪","右爪")[j],lw=1.55,color=colors[j])
        ax.scatter(*actual[0],s=25,color=colors[j],marker="o")
        ax.scatter(*actual[-1],s=29,color=colors[j],marker="s")
    ax.plot(*(xyz("tote")-[0.,0.,4.]).T,color="#283d6a",lw=1.7,label="箱底中心")
    ax.view_init(29,-63)
    ax.set(xlabel="X  /  mm",ylabel="Y  /  mm",zlabel="Z  /  mm")
    ax.tick_params(labelsize=8,pad=1)
    ax.legend(frameon=False,ncol=3,loc="upper center",bbox_to_anchor=(.52,1.02))
    fig.text(.51,.838,"越过障碍与对准托盘",size=15.5,weight="bold")
    def style(axis):
        axis.set_axisbelow(True)
        axis.grid(color="#dbe3e8",lw=.8)
        for spine in axis.spines.values():
            spine.set_color("#cdd8de")
        axis.tick_params(length=0,pad=7)
    free = meta.get("original_balls",False)
    for i,keys in enumerate([("cart_c_z","tote_z"),("rack_x","tote_x")]):
        axis=fig.add_axes([.548,.665-.21*i,.391,.123])
        for j,key in enumerate(keys):
            values = f(key)*1e3
            if key=="cart_c_z" and not free:
                values+=20.
            if key=="tote_z":
                values-=4.
            axis.plot(start,values,color=("#c18110","#1d526e")[j] if not i else ("#147c75","#1d526e")[j],lw=1.85,
                      label=(("黄球球心" if free else "黄色杆顶","箱底高度"),("托盘 X","箱体 X"))[i][j])
        axis.legend(loc="lower left",ncol=2,frameon=False,bbox_to_anchor=(.0,.981),borderaxespad=0.)
        axis.set_xlim(max(0.,(meta.get("shuttle_started_s") or 0)-2.),start[-1])
        axis.set_ylabel("毫米")
        if i:
            axis.set_xlabel("仿真时间  /  秒")
        style(axis)
    fig.text(.063,.348,"机械臂末端位置误差",size=15.5,weight="bold")
    axis=fig.add_axes([.082,.102,.858,.176])
    for j,side in enumerate(("left","right")):
        errors=f(side+"_err_mm")
        axis.plot(start,errors,lw=1.25,label=("左爪","右爪")[j],alpha=.88,color=colors[j])
    axis.legend(loc="lower right",ncol=2,frameon=False,bbox_to_anchor=(1.,1.15))
    axis.set(xlim=(0,start[-1]),ylim=(0,None),ylabel="毫米",xlabel="仿真时间  /  秒")
    for a,b in zip(cuts[:-1],cuts[1:]):
        n=steps[a]
        if n%2:
            axis.axvspan(start[a],start[b-1],color="#e8eff1",alpha=.67,zorder=0)
        axis.text(.5*(start[a]+start[b-1]),1.043,f"{n}  {names[n]}",ha="center",va="bottom",
                  transform=axis.get_xaxis_transform(),color="#334c60")
    style(axis)
    fig.text(.063,.022,"末端误差为同一时刻参考位置与编码器正运动学位置的欧氏距离。"
             "  曲线按每秒 30 帧采样，接触按每秒 500 个物理步检查。",color="#526879",size=11)
    fig.savefig(folder/"trace.png",dpi=142)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--plot",type=int,nargs="*",default=[])
    a=p.parse_args()
    data,score=summarize(a.root)
    for i in a.plot:
        plot(a.root/f"trial_{i:02d}")
    print(f"{score['passed']}/{len(data)} passed, {score['contact_free']} contact-free, "
          f"{score['stable_after_withdrawal']} stable after withdrawal")


if __name__=="__main__":
    main()
