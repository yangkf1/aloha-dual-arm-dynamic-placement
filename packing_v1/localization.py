"""Repeatable, isolated initial-pose benchmark for the sliding case.

Only the scoring routine sees the true tote pose. Each trial starts from a
new random setup, settles for 240 ms, then uses one real simulated RGB-D pair.
This benchmark measures localization, not manipulation success.
"""
from .bridge import Kinematics, replay, RGBDFrame, PROJECT
from .scene import Cell, PACK_CAMERA, clip_for, sample
from .kinematics import TopIK, wrap
from .vision import PackVision
from .evidence import save_csv,save_json
from pathlib import Path
from dataclasses import replace
import argparse
import os
import cv2
import mujoco as mj
import numpy as np


def initialize(cell,setup,state):
    m,d = cell.model,cell.data
    mj.mj_resetData(m,d)
    d.qpos[:] = state
    # Each static fixture is initialized BEFORE settling and image acquisition.
    # No poses are changed during or after the observation.
    for key,x,y,theta in (
        ("tote_free",setup["pick_x_m"],setup["pick_y_m"],np.deg2rad(setup["pick_yaw_deg"])),
        ("part_free",setup["part_x_m"],setup["part_y_m"],setup["part_yaw_rad"])):
        pose = d.joint(key).qpos
        pose[:2] = [x,y]
        pose[3:] = [np.cos(theta/2),0.,0.,np.sin(theta/2)]
    mj.mj_forward(m,d)
    for _ in range(round(.24/m.opt.timestep)):
        cell.packing_step(state[cell.qpos],[.012,.012])


def score(d,s,seed,trial):
    box = d.body("tote")
    angle = np.arctan2(box.xmat[3],box.xmat[0])
    record = dict(index=trial,seed=seed,true_x_mm=1000*box.xpos[0],true_y_mm=1000*box.xpos[1],
                  true_yaw_deg=np.rad2deg(angle),found=s.tote is not None,
                  pad_found=s.slide is not None,lock_found=s.bolt is not None,part_found=s.supply is not None)
    if s.tote is not None:
        delta = (s.tote.p-box.xpos)*1000
        record.update(est_x_mm=s.tote.p[0]*1000,est_y_mm=s.tote.p[1]*1000,est_yaw_deg=np.rad2deg(s.tote.yaw),
                      xy_error_mm=np.linalg.norm(delta[:2]),height_error_mm=abs(delta[2]),
                      yaw_error_deg=abs(np.rad2deg(wrap(s.tote.yaw-angle))))
    return record


def measure(count,seed):
    cv2.setNumThreads(1)
    template = clip_for(seed,1)
    cell = Cell(template,TopIK(Kinematics()),flat=True)
    m,d = cell.model,cell.data
    home = d.qpos.copy()
    opt = mj.MjvOption()
    opt.sitegroup[:]=0
    rows = []
    pictures = []
    with mj.Renderer(m,height=replay.HEIGHT,width=replay.WIDTH) as renderer:
        calib = replay.calibrate(renderer,m,d,opt,(PACK_CAMERA,))[0]
        vision = PackVision(calib,flat=True)
        for k in range(count):
            clip = replace(template,trial=k+1,seed=seed+k)
            setup = sample(clip,front_station=True)
            initialize(cell,setup,home)
            views = tuple(replay.render_views(renderer,d,opt,(PACK_CAMERA,)))
            reading = vision.measure(RGBDFrame(float(d.time),views))
            row = score(d,reading,clip.seed,clip.trial)
            rows.append(row)
            if reading.tote is not None:
                pictures.append((row,views[0][0].copy(),reading))
    return rows,pictures,calib


def result(rows):
    output = dict(samples=len(rows),settle_s=.24,kind="single frame, before opening")
    for item in ("found","pad_found","lock_found","part_found"):
        output[item] = sum(x[item] for x in rows)
    for key in ("xy_error_mm","height_error_mm","yaw_error_deg"):
        values = [r[key] for r in rows if r["found"]]
        if values:
            output[key] = dict(median=float(np.median(values)),mean=float(np.mean(values)),
                               p95=float(np.quantile(values,.95)),max=float(np.max(values)))
    return output


def chart(path,rows,pictures,calib,metrics):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font = Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"/"msyh.ttc"
    if font.is_file():
        font_manager.fontManager.addfont(str(font))
        mpl.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    ink,sub,blue,red,bg = "#102d41","#456378","#007773","#dc4b28","#f5f8f9"
    mpl.rcParams.update({"axes.unicode_minus":False,"text.color":ink,"axes.labelcolor":sub,
                         "xtick.color":sub,"ytick.color":sub,"font.size":11.5})
    fig = plt.figure(figsize=(15.6,10.8),facecolor=bg)
    fig.text(.066,.941,"A 款滑盖箱     /     俯视相机随机摆位测试",size=23,weight="bold")
    fig.text(.066,.897,f"共 {len(rows)} 个初始位置，每次静置 0.24 秒后拍一帧。"
             "  上图为传感器原始画面局部，青色轮廓与十字由视觉算法计算。",size=13,color=sub)
    rx,ry,origin,_ = calib
    examples = [min(pictures,key=lambda p:p[0]["true_yaw_deg"]),max(pictures,key=lambda p:p[0]["true_yaw_deg"])]
    for n,(row,img,reading) in enumerate(examples):
        ax=fig.add_axes([.066+.458*n,.605,.409,.263])
        pose=reading.tote
        def project(points):
            world=np.stack([pose.world(x) for x in points])
            rel=world-origin
            return ((rel[:,0]/-rel[:,2]-rx[0])/(rx[1]-rx[0]),
                    (-rel[:,1]/-rel[:,2]-ry[0])/(ry[1]-ry[0]))
        ax.imshow(img,interpolation="none")
        shade="#02f2c6"
        cap=.1413
        rect=[(.102*x,.0675*y,cap) for x,y in [(-1,-1),(1,-1),(1,1),(-1,1),(-1,-1)]]
        for col,w in [("#173248",3.5),(shade,1.8)]:
            ax.plot(*project(rect),color=col,lw=w)
            ax.plot(*project([(-.012,0,cap),(.012,0,cap)]),color=col,lw=w)
            ax.plot(*project([(0,-.012,cap),(0,.012,cap)]),color=col,lw=w)
        ax.set_xlim(185,532)
        ax.set_ylim(305,88)
        ax.axis("off")
        fig.text(.27+.458*n,.568,f"第 {row['index']} 次      实际角度 {row['true_yaw_deg']:+.2f}°      "
                 f"估计 {row['est_yaw_deg']:+.2f}°      中心偏差 {row['xy_error_mm']:.2f} mm",ha="center",size=11.5)
    fig.text(.066,.489,"箱子中心位置",size=16,weight="bold")
    fig.text(.526,.489,"单帧定位误差",size=16,weight="bold")
    data = [row for row in rows if row["found"]]
    def values(key):
        return np.array([row[key] for row in data])
    ax=fig.add_axes([.092,.136,.359,.305])
    ax.set_xlim(-16,16)
    ax.set_ylim(-13,13)
    ax.set_xticks(np.arange(-15,16,5))
    ax.set_yticks(np.arange(-12,13,4))
    ax.set_xlabel("相对工位中心的左右偏移  /  mm")
    ax.set_ylabel("前后偏移  /  mm")
    for kind,col,marker,label in [("true",blue,"o","物理真值"),("est",red,"+","相机估计")]:
        params = dict(edgecolors=col,facecolors="none") if marker=="o" else dict(color=col)
        ax.scatter(values(kind+"_x_mm"),values(kind+"_y_mm")+203,s=61 if marker=="o" else 35,
                   marker=marker,linewidths=1.4,label=label,**params)
    ax.legend(framealpha=.96,loc="lower right",ncols=2,fontsize=10,borderpad=.4,handletextpad=.3)
    def style(a):
        a.set_axisbelow(True)
        a.grid(color="#dce6ea",lw=.8)
        for edge in a.spines.values():
            edge.set_color("#ccdce2")
        a.tick_params(length=0,pad=6,labelsize=10)
    style(ax)
    for i,(key,label,col,unit) in enumerate([("xy_error_mm","平面误差",blue,"mm"),("yaw_error_deg","朝向误差",red,"°")]):
        y=.315-.178*i
        m=metrics[key]
        ax=fig.add_axes([.54,y,.395,.108])
        ax.scatter(values("index"),values(key),s=14,color=col)
        ax.set_ylim(0,max(.02,m["max"]*1.1))
        ax.set_xlim(0,len(rows)+1)
        ax.set_xticks(np.linspace(0,len(rows),6,dtype=int))
        if i:
            ax.set_xlabel("摆位序号")
        else:
            ax.tick_params(labelbottom=False)
        style(ax)
        fig.text(.54,y+.119,f"{label}     中位数 {m['median']:.3f} {unit}      95 分位 {m['p95']:.3f} {unit}"
                 f"      最大 {m['max']:.3f} {unit}",size=11.5,color=col)
    fig.text(.066,.036,f"识别到箱体 {len(data)} / {len(rows)}    ·    标定后的 640 × 360 RGB-D 相机"
             "    ·    固定光照，无额外传感器噪声    ·    本项只测试初始定位，不代表完整任务成功率",size=11.4,color=sub)
    fig.savefig(path,dpi=140)
    plt.close(fig)


def main():
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--count",type=int,default=100)
    cmd.add_argument("--seed",type=int,default=608001)
    cmd.add_argument("--out",type=Path,default=PROJECT/"packing_v1"/"runs"/"localization")
    args=cmd.parse_args()
    if args.count<=0 or (args.out.exists() and any(args.out.iterdir())):
        cmd.error("Specify a positive count and an empty output directory.")
    rows,pictures,calib=measure(args.count,args.seed)
    args.out.mkdir(parents=True,exist_ok=True)
    scores=result(rows)
    save_csv(args.out/"poses.csv",rows)
    save_json(args.out/"accuracy.json",scores)
    print(scores,flush=True)
    if pictures:
        chart(args.out/"poses.png",rows,pictures,calib,scores)


if __name__=="__main__":
    main()
