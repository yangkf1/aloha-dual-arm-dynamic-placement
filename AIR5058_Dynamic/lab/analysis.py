"""Plot recorded tool paths, tracking errors, and probe crossings."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lab.experiment import SEEDS
from lab.metrics import save_csv

BLUE, ORANGE, TEAL, INK = "#2662ac", "#d46420", "#007d73", "#172f49"
PINK, RED, GOLD = "#a639a5", "#c6354a", "#c19200"
plt.rcParams.update({"font.size":10, "text.color":INK, "axes.labelcolor":INK,
    "axes.edgecolor":"#bac8d7", "xtick.color":INK, "ytick.color":INK,
    "axes.spines.right":False, "axes.spines.top":False, "legend.frameon":False})


def trace(path):
    with (path/"trace.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {key: np.array([r[key] if key in ("event","route","action") else
                float(r[key] or "nan") for r in rows]) for key in rows[0]}


def finish(fig, out, name):
    fig.savefig(out/(name+".png"), dpi=160, facecolor="white", bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


def paths(d, out, seed):
    fig = plt.figure(figsize=(12.4,6.3))
    fig.subplots_adjust(left=.02,right=.995,top=.87,bottom=.15,wspace=.24)
    ax = fig.add_subplot(121, projection="3d")
    top = fig.add_subplot(122)
    fig.suptitle(f"01   /   Tool and load motion     ·     trial {seed}", fontsize=17, weight="bold")
    for name, color, label in [("left", BLUE, "Left tool"), ("right", ORANGE, "Right tool"),
                              ("box", TEAL, "Tote"), ("red", RED, "Red probe"),
                              ("purple", PINK, "Purple probe"), ("yellow", GOLD, "Yellow probe")]:
        x, y, z = (d[f"{name}_{i}"]*1000 for i in "xyz")
        ax.plot(x,y,z,color=color,lw=1.6, label=label)
        pick = d["step"] >= 5
        top.plot(x[pick], y[pick], color=color, lw=2 if name=="box" else 1.4)
        top.scatter(x[-1],y[-1],s=22,color=color)
    ax.set(xlabel="X (mm)", ylabel="Y (mm)", zlabel="Z (mm)")
    ax.view_init(29,-58)
    ax.set_box_aspect((1.22,1.08,.85))
    ax.set_title("Full cycle", loc="left")
    top.set(title="Grasp to release   /   top view", xlabel="X (mm)", ylabel="Y (mm)")
    top.set_aspect("equal")
    top.grid(alpha=.2)
    top.plot(d["rack_x"]*1000,d["rack_y"]*1000,color=INK,ls="--",lw=1)
    top.text(0,232,"Moving rack",ha="center",fontsize=9)
    top.set_ylim(-422,260)
    fig.legend(*ax.get_legend_handles_labels(),ncol=6,loc="lower center",bbox_to_anchor=(.5,.005))
    finish(fig,out,"01_paths")


def errors(d, out, seed):
    fig, (ax,b) = plt.subplots(2,1,figsize=(11,6.4),layout="constrained")
    fig.suptitle(f"02   /   Tracking and docking     ·     trial {seed}",fontsize=17,weight="bold")
    t = d["t"]
    for s, name in enumerate(["Open","Load","Close","Lock","Lift","Cross","Dock"],1):
        span = t[d["step"]==s]
        if len(span):
            ax.axvspan(span[0],span[-1],color=BLUE,alpha=.055 if s%2 else .012)
            ax.text(span.mean(),.93,f"{s}  {name}", ha="center",transform=ax.get_xaxis_transform(),fontsize=9)
    for key, col, label in [("left_mm",BLUE,"Left tool"),("right_mm",ORANGE,"Right tool")]:
        ax.plot(t,d[key],color=col,lw=1.2,label=label)
    ax.set(xlim=(0,t[-1]),ylim=(0,1.2*max(d["left_mm"].max(),d["right_mm"].max())),
           ylabel="FK to target (mm)",xlabel="Simulation time (s)")
    k = d["step"]==7
    u = t[k]-t[k][0]
    b.plot(u,d["xy_mm"][k],color=TEAL,lw=2,label="Horizontal distance")
    b.plot(u,abs(d["z_mm"][k]),color=BLUE,lw=2,label="Vertical distance")
    b.axhline(12,color=TEAL,ls=":",lw=1)
    b.axhline(6,color=BLUE,ls=":",lw=1)
    b.axvline(u[d["action"][k]=="Release together"][0],color=INK,ls="--",label="Release begins")
    b.set(xlim=(0,u[-1]),ylim=(0,None),ylabel="Tote to rack (mm)",xlabel="Time since step 7 began (s)")
    for a in (ax,b):
        a.legend(loc="upper right",bbox_to_anchor=(1,1.18),ncol=3,fontsize=9)
        a.grid(axis="y",alpha=.22)
    finish(fig,out,"02_errors")


def crossing(d):
    k = d["step"] == 6
    t = d["t"][k]
    return dict(t=t-t[0], x=d["box_x"][k]*1000, y=d["box_y"][k]*1000,
                z=d["box_z"][k]*1000, yellow=d["yellow_z"][k]*1000,
                route=d["route"][k])


def comparison(out, groups):
    fig, axes = plt.subplots(2, len(groups), figsize=(6*len(groups),6.4),
                             layout="constrained",squeeze=False,sharey="row")
    fig.suptitle("03   /   Ten crossings per version", fontsize=17,weight="bold")
    for col,(label,runs) in enumerate(groups.items()):
        top,side = axes[:,col]
        top.set_title(label, weight="bold")
        for i,d in enumerate(runs):
            color = plt.get_cmap("tab10")(i)
            top.plot(d["y"],d["x"],color=color,lw=1.5,alpha=.9)
            side.plot(d["t"],d["yellow"],color=color,lw=1.3,alpha=.86)
        top.set(xlim=(-230,210),ylim=(-80,80),xlabel="Forward position Y (mm)")
        side.set(xlim=(0,max(10,max(a["t"][-1] for r in groups.values() for a in r)+.1)),
                 ylim=(0,400),xlabel="Seconds since start of step 6")
        for ax in (top,side):
            ax.grid(alpha=.18)
        top.axhline(0,color=INK,ls=":",lw=.8)
    axes[0,0].set_ylabel("Lateral tote position X (mm)")
    axes[1,0].set_ylabel("Yellow tip height (mm)")
    finish(fig,out,"03_comparison")


def analyse(out, baseline=None):
    groups = {}
    if baseline:
        groups["Lite"] = [crossing(trace(baseline/"plan"/str(s))) for s in SEEDS]
    groups["Dynamic"] = []
    details, tracking = [], []
    first_success = None
    for i,seed in enumerate(SEEDS):
        folder = out/"plan"/str(seed)
        r = json.loads((folder/"result.json").read_text(encoding="utf8"))
        assert r["seed"]==seed
        d = trace(folder)
        for step in np.unique(d["step"]).astype(int):
            k = d["step"]==step
            rms = [np.sqrt(np.mean(d[a+"_mm"][k]**2)) for a in ["left","right"]]
            tracking.append(dict(seed=seed,step=step,frames=int(k.sum()),
                                 left_rmse_mm=round(rms[0],3),right_rmse_mm=round(rms[1],3)))
        if r["success"] and first_success is None:
            first_success = (seed, d)
        c = crossing(d) if np.any(d["step"]==6) else None
        if c is not None:
            groups["Dynamic"].append(c)
        detail = dict(seed=seed, passed=r["success"], failure=r["failure"],
                      xy_mm=r["xy_mm"], sim_s=r["sim_s"])
        for label,sequence in groups.items():
            item = c if label=="Dynamic" else sequence[i]
            detail[label+"_span_mm"] = round(float(np.ptp(item["x"])),2) if item else None
            detail[label+"_peak_mm"] = round(float(max(abs(item["x"]))),2) if item else None
            detail[label+"_cross_s"] = round(len(item["t"])/25,2) if item else None
        detail["wait_s"] = round(np.sum(c["route"]=="wait")/25,2) if c else None
        detail["clear_s"] = round(np.sum(c["route"]=="clear")/25,2) if c else None
        details.append(detail)
    save_csv(out/"comparison.csv",details)
    save_csv(out/"tracking.csv",tracking)
    if first_success is not None:
        seed, d = first_success
        paths(d,out,seed)
        errors(d,out,seed)
    if groups["Dynamic"]:
        comparison(out,groups)


if __name__ == "__main__":
    analyse(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv)>2 else None)
