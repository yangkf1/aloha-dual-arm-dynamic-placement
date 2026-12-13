"""Three synchronized, actual controller views and a measured height comparison."""
import csv
import argparse
import json
import os
from pathlib import Path
import numpy as np
from .evidence import save_json


def load(folder):
    with (folder/"perception.csv").open(encoding="utf8",newline="") as f:
        rows = list(csv.DictReader(f))
    values = {}
    for name in ("time_s","yellow_truth_z_mm","yellow_seen_z_mm","filtered_z_mm","yellow_radius_mm"):
        values[name] = np.array([float(r[name]) if r.get(name) else np.nan for r in rows])
    values["mask"] = np.array([r["yellow_masked"]=="True" for r in rows])
    meta = json.loads((folder/"summary.json").read_text(encoding="utf8"))
    with np.load(folder/"rgbd_middle.npz") as raw:
        images = dict(raw)
    return meta,values,images


def project(data,i):
    i=str(i)
    key="sphere"+i
    if key not in data:
        return None
    sphere=data[key]
    x,y,z=(sphere[:3]-data["origin"+i]) @ data["rot"+i]
    rx,ry=data["rx"+i],data["ry"+i]
    u=(x/-z-rx[0])/(rx[1]-rx[0])
    v=(-y/-z-ry[0])/(ry[1]-ry[0])
    return float(u),float(v)


def figure(a,b,out):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font=Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"/"msyh.ttc"
    if font.is_file():
        font_manager.fontManager.addfont(str(font))
        mpl.rcParams["font.family"]=font_manager.FontProperties(fname=str(font)).get_name()
    ink,sub,bg="#122e42","#416177","#f6f8fa"
    mpl.rcParams.update({"axes.unicode_minus":False,"font.size":11.5,"text.color":ink,"axes.labelcolor":sub,
                         "xtick.color":sub,"ytick.color":sub})
    normal,clear,images=load(a)
    masked,test,absent=load(b)
    if normal["seed"]!=masked["seed"] or not test["mask"].any() or clear["mask"].any():
        raise ValueError("Require a matching unmasked/masked pair")
    k=test["mask"]
    t0,t1=test["time_s"][k][[0,-1]]
    at=images["time_s"]
    assert abs(at-absent["time_s"])<.002
    assert t0<=at<=t1
    ix=np.searchsorted(clear["time_s"],test["time_s"][k])
    np.testing.assert_allclose(clear["yellow_truth_z_mm"][ix],test["yellow_truth_z_mm"][k],atol=1.e-5)
    errs=np.abs(clear["yellow_truth_z_mm"]-clear["yellow_seen_z_mm"])
    detected=np.count_nonzero(np.isfinite(test["yellow_seen_z_mm"][k]))
    fig=plt.figure(figsize=(16,11.4),facecolor=bg)
    fig.text(.057,.943,"三台 RGB-D 相机怎样测量黄球高度",size=23,weight="bold")
    fig.text(.057,.902,f"种子 {normal['seed']}     ·     仿真时刻 {float(at):.2f} 秒     ·     "
             "上排为控制器的彩色图像与拟合标记，下排为同一时刻只遮掉黄球的对照实验。",size=13,color=sub)
    for i,title in enumerate(["俯视相机","右前方斜视相机","左后方斜视相机"]):
        x=.057+.302*i
        center=project(images,i)
        sphere=images.get("sphere"+str(i))
        description=f"球心 Z = {sphere[2]*1e3:.1f} mm" if sphere is not None else "单视角未检出"
        fig.text(x,.852,title,size=14.3,weight="bold")
        fig.text(x+.282,.852,description,size=12.5,color="#027873",ha="right")
        for j,frame in enumerate((images,absent)):
            ax=fig.add_axes([x,.615-j*.235,.282,.223])
            ax.imshow(frame["rgb"+str(i)])
            if center is not None:
                for c,w in [("#13344c",3.2),("#65ffcc" if not j else "#ff9975",1.65)]:
                    ax.add_patch(plt.Circle(center,17,fill=False,color=c,lw=w,ls="--" if j else "-"))
            ax.axis("off")
    fig.text(.057,.342,"正常观测期间的球心高度",size=15,weight="bold")
    fig.text(.551,.342,"遮挡实验的局部放大",size=15,weight="bold")
    for idx,view in enumerate((clear,test)):
        ax=fig.add_axes([.080+idx*.483,.113,.384,.173])
        times=view["time_s"]
        pick = np.ones(len(times),dtype=bool) if not idx else ((times>t0-.85)&(times<t1+.85))
        if idx:
            ax.axvspan(t0-.0167,t1+.0167,color="#f6e0d5",alpha=.95,label="遮挡 0.6 秒")
        ax.plot(times[pick],view["yellow_truth_z_mm"][pick],lw=2.1,color="#273a63",label="仿真真值")
        hop=1 if idx else 11
        ax.scatter(times[pick][::hop],view["yellow_seen_z_mm"][pick][::hop],s=17,facecolors="none",
                   edgecolors="#e66228",label="相机估计",lw=1.3,zorder=3)
        ax.set_xlim(min(times[pick]),max(times[pick]))
        ax.set_ylabel("高度  /  mm")
        ax.set_xlabel("仿真时间  /  秒",labelpad=4)
        ax.set_axisbelow(True)
        ax.grid(color="#dbe4e9",lw=.8)
        for spine in ax.spines.values():
            spine.set_color("#cbd8de")
        ax.tick_params(length=0,pad=6)
        ax.legend(loc="lower left",ncol=3,frameon=False,bbox_to_anchor=(0.,1.),borderaxespad=0.,fontsize=11)
    fig.text(.057,.041,f"正常观测共 {len(errs)} 帧，黄球高度平均绝对误差 {np.nanmean(errs):.2f} mm。"
             f"遮挡期间共 {int(k.sum())} 帧，检出 {detected} 帧。下排虚线圈仅标注原位置，未传给控制器。",color=sub,size=12.1)
    out.parent.mkdir(exist_ok=True,parents=True)
    fig.savefig(out,dpi=140)
    plt.close(fig)
    save_json(out.with_suffix(".json"),dict(seed=normal["seed"],normal=normal["success"],masked=masked["success"],
        normal_frames=len(errs),masked_frames=int(k.sum()),masked_detections=int(detected),
        mean_abs_z_mm=np.nanmean(errs),p95_abs_z_mm=np.nanquantile(errs,.95),max_abs_z_mm=np.nanmax(errs),
        fit_radius_median_mm=np.nanmedian(clear["yellow_radius_mm"]),start_s=t0,end_s=t1))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("clean",type=Path)
    p.add_argument("masked",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    figure(args.clean,args.masked,args.out)
