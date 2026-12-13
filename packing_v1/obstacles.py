"""Plot measured sphere trajectories. Keep the historical probe plot separate."""
from pathlib import Path
import argparse
import csv
import json
import os
import numpy as np
from .evidence import save_csv

FIELDS = ("cart_b_x","cart_x","cart_c_x","cart_c_z")
LABELS = ("红球   /   横向偏移","紫球   /   横向偏移","黄球   /   横向偏移","黄球   /   球心高度")
CENTERS = np.array([-.174,0.,.188,0.])
NAMES = ("red_dx","purple_dx","yellow_dx","yellow_z")
SPHERES = (("cart_b","红球","#c44248"),("cart","紫球","#a32d9e"),("cart_c","黄球","#bc8000"))


def free_motion(root, selected):
    """Read positions only from recorded frames, never from the motion formula."""
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font=Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"/"msyh.ttc"
    if font.is_file():
        font_manager.fontManager.addfont(str(font))
        mpl.rcParams["font.family"]=font_manager.FontProperties(fname=str(font)).get_name()
    ink,sub,bg = "#122f42","#445f71","#f6f9fa"
    mpl.rcParams.update({"axes.unicode_minus":False,"font.size":12,"text.color":ink,
                         "axes.labelcolor":sub,"xtick.color":sub,"ytick.color":sub})
    observed,statistics = {},[]
    for folder in sorted(root.glob("trial_*")):
        meta = json.loads((folder/"summary.json").read_text(encoding="utf8"))
        with (folder/"frames.csv").open(encoding="utf8",newline="") as f:
            rows = list(csv.DictReader(f))
        t = np.array([float(r["time_s"]) for r in rows])
        positions = {}
        for name,title,_ in SPHERES:
            pts = np.array([[float(r[f"{name}_{a}"]) for a in "xyz"] for r in rows])*1000.
            s = dict(trial=meta["trial"],seed=meta["seed"],ball=name,start=meta["yellow_start"])
            for axis,values in zip("xyz",pts.T):
                for measure,fn in [("min",np.min),("max",np.max),("range",np.ptp)]:
                    s[f"{axis}_{measure}_mm"]=round(float(fn(values)),4)
            statistics.append(s)
            positions[name]=pts
        observed[meta["trial"]] = t,positions,meta
    if not 1<=len(selected)<=4 or any(n not in observed for n in selected):
        raise ValueError("Pick one to four trial numbers from the batch.")
    save_csv(root/"sphere_ranges.csv",statistics)
    t,positions,meta = observed[selected[0]]
    fig=plt.figure(figsize=(16,9.8),facecolor=bg)
    fig.text(.063,.923,"三个球在桌面上方怎么运动",size=24,weight="bold")
    fig.text(.063,.874,f"第 {selected[0]} 轮俯视轨迹    ·    X 沿桌子长边，Y 沿桌子前后方向。圆点标出起点，"
             "三幅图的坐标刻度不同。",color=sub,size=13)

    def format_axis(ax):
        ax.set_axisbelow(True)
        ax.grid(color="#dae4e9",lw=.85)
        for line in ax.spines.values():
            line.set_color("#c7d6dc")
        ax.tick_params(length=0,pad=5,labelsize=11)
    for i,(name,title,color) in enumerate(SPHERES):
        x,y,z = positions[name].T
        xx=.085+.308*i
        fig.text(xx-.010,.802,title+"    "+("X、Y、Z" if np.ptp(z)>1. else "X、Y"),size=17,weight="bold",color=color)
        description = f"高度固定在 {z[0]:.0f} mm" if np.ptp(z)<1. else f"高度 {min(z):.0f}–{max(z):.1f} mm"
        fig.text(xx-.010,.764,f"前后移动 {np.ptp(y):.0f} mm    /    {description}",size=12,color=sub)
        ax=fig.add_axes([xx,.515,.241,.216])
        format_axis(ax)
        # A complete horizontal cycle is short for yellow. Plot a single
        # short segment to avoid covering a closed path many times.
        use = t<=min(t[-1],(11.,16.,3.6)[i])
        ax.plot(x[use],y[use],lw=2.4,color=color)
        ax.scatter(x[0],y[0],s=96,color=color,edgecolor="white",lw=1.5,zorder=5)
        ax.set_xlabel("X   /   mm")
        ax.set_ylabel("Y   /   mm")
        for data,make_lim,ticks in ((x,ax.set_xlim,ax.set_xticks),(y,ax.set_ylim,ax.set_yticks)):
            low,high = min(data),max(data)
            gap=max(1.,.09*(high-low))
            make_lim(low-gap,high+gap)
            ticks(np.round(np.linspace(low,high,3),1))
    fig.text(.063,.392,"黄球球心离桌面的高度",size=17,weight="bold")
    ax=fig.add_axes([.085,.144,.856,.203])
    format_axis(ax)
    heights={"bottom":"低","middle":"中","top":"高"}
    duration=min(40.,*[observed[i][0][-1] for i in selected])
    for n,color in zip(selected,["#106a80","#db7123","#7655ae","#658627"]):
        ts,ps,trial=observed[n]
        ax.plot(ts,ps["cart_c"][:,2],color=color,lw=2.1,
                label=f"第 {n} 轮  ·  {heights[trial['yellow_start']]}位起步")
    ax.legend(ncol=len(selected),loc="lower right",frameon=False,bbox_to_anchor=(1.,1.055),fontsize=12)
    ax.set_ylim(0,400)
    ax.set_yticks([25,100,200,300,375])
    ax.set_xlim(0,duration)
    ax.set_xlabel("仿真时间   /   秒")
    ax.set_ylabel("Z   /   mm")
    fig.text(.063,.035,"记录来自原程序的障碍物运动环境，每秒采样 30 次。上图依次截取前 11、16、3.6 秒，"
             "位移范围按整轮计算。控制器通过外部 RGB-D 相机观测。",size=11.8,color=sub)
    fig.savefig(root/"Motion_XYZ.png",dpi=138)
    plt.close(fig)


def records(root):
    records = {}
    summary = []
    for folder in sorted(root.glob("trial_*")):
        with (folder/"frames.csv").open(encoding="utf8",newline="") as f:
            rows = list(csv.DictReader(f))
        meta = json.loads((folder/"summary.json").read_text(encoding="utf8"))
        t = np.asarray([float(r["time_s"]) for r in rows])
        data = 1000*(np.asarray([[float(r[k]) for k in FIELDS] for r in rows])-CENTERS)
        speed = np.diff(data,axis=0)/np.diff(t)[:,None]
        event = next((i for i,r in enumerate(rows) if r["mode"]=="cross rail"),None)
        s = dict(trial=meta["trial"],seed=meta["seed"],start=meta["yellow_start"],
                 first_passage_s=None if event is None else t[event],
                 yellow_height_at_passage_mm=None if event is None else round(data[event,3],3),
                 yellow_rate_at_passage_mm_s=None if event is None else round(speed[event-1,3],3))
        for i,n in enumerate(NAMES):
            for key,value in [("start_mm",data[0,i]),("min_mm",data[:,i].min()),("max_mm",data[:,i].max()),
                              ("peak_speed_mm_s",np.abs(speed[:,i]).max())]:
                s[n+"_"+key] = round(value,3)
        summary.append(s)
        records[meta["trial"]] = (t,data,s)
    save_csv(root/"obstacles.csv",summary)
    return records


def draw(root,observations,selected):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    font=Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"/"msyh.ttc"
    if font.is_file():
        font_manager.fontManager.addfont(str(font))
        mpl.rcParams["font.family"]=font_manager.FontProperties(fname=str(font)).get_name()
    ink,sub,bg = "#112d40","#435e71","#f6f8fa"
    mpl.rcParams.update({"axes.unicode_minus":False,"font.size":12,"text.color":ink,"axes.labelcolor":sub,
                         "xtick.color":sub,"ytick.color":sub})
    colors = ["#096d82","#e06925","#5d52aa","#748229"]
    heights = {"bottom":"低","middle":"中","top":"高"}
    fig=plt.figure(figsize=(15.8,9.6),facecolor=bg)
    fig.text(.063,.925,"三个球的运动轨迹     /     同一工位，不同轮次",size=23,weight="bold")
    fig.text(.063,.875,"每条线来自一轮连续仿真。横向偏移以各自导轨中心为零，负值向左，正值向右。"
             "黄球高度从桌面量到球心。",color=sub,size=13)
    legend = []
    for i,n in enumerate(selected):
        s=observations[n][2]
        label=f"第 {n} 轮    黄球从{heights[s['start']]}位开始"
        legend.append(Line2D([0],[0],color=colors[i],lw=2.7,label=label))
    fig.legend(handles=legend,loc="upper left",ncol=len(selected),frameon=False,
               bbox_to_anchor=(.056,.851),columnspacing=2.6,fontsize=12.8,handlelength=2.5)
    for j,(label,span,lim,yticks) in enumerate(zip(LABELS,(10.,14.,10.,32.),(32.,108.,32.,395.),
                                                     [(-27,0,27),(-94,0,94),(-27,0,27),(25,100,200,300,375)])):
        xx=.079+.463*(j%2)
        yy=.528-.353*(j//2)
        ax=fig.add_axes([xx,yy,.394,.202])
        fig.text(xx-.014,yy+.237,"●",size=20,color=("#c43738","#b72aaa","#c9930c","#c9930c")[j])
        fig.text(xx+.008,yy+.24,label+"    (mm)",size=15,weight="bold")
        for i,n in enumerate(selected):
            t,data,_ = observations[n]
            keep = t<=span+.0001
            ax.plot(t[keep],data[keep,j],lw=2.,color=colors[i],alpha=.94)
            ax.scatter([0],[data[0,j]],marker="o",s=42,color=colors[i],zorder=3,clip_on=False)
        ax.set_xlim(0.,span)
        ax.set_ylim(0. if j==3 else -lim,lim)
        ax.set_yticks(yticks)
        ax.set_xticks(np.arange(0.,span+.02,4. if j==3 else 2.))
        ax.set_axisbelow(True)
        ax.grid(color="#dbe4e9",lw=.88)
        ax.set_xlabel("仿真时间  /  秒",labelpad=4)
        for line in ax.spines.values():
            line.set_color("#ccd8e0")
        ax.tick_params(length=0,pad=6,labelsize=11)
    fig.text(.063,.055,"横向起点、初始运动方向和变速节奏由随机种子决定。黄球的起始高度按低、中、高轮换，"
             "升降速度独立变化。曲线按每秒 30 帧采样。",size=12,color=sub)
    fig.savefig(root/"obstacles.png",dpi=138)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--trials",nargs="+",type=int,default=[1,2,3])
    a=p.parse_args()
    config=json.loads((a.root/"batch.json").read_text(encoding="utf8"))
    if config.get("original_balls"):
        free_motion(a.root,a.trials)
        print("Saved Motion_XYZ.png and sphere_ranges.csv")
        raise SystemExit
    measured=records(a.root)
    if not 1<=len(a.trials)<=4 or any(n not in measured for n in a.trials):
        p.error("Pick one to four trial numbers from the batch.")
    draw(a.root,measured,a.trials)
    print("Read",len(measured),"trials. Compared",a.trials)
