"""Plots from actual simulation traces. No generated paths or smoothing."""
from __future__ import annotations
from pathlib import Path
import argparse
import os
import numpy as np
from .metrics import read,table,xyz,vector,STEPS,read_trial,aggregate,one
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator,FormatStrFormatter
from matplotlib import font_manager

NAVY="#102C40"
BLUE="#1465AF"
TEAL="#007F77"
AMBER="#C35C12"
RED="#B73A3C"
DIM="#495F6F"
GRID="#D5DFE5"
PURPLE="#97429F"
GOLD="#CC8D0E"
SOFT="#F2F6F8"
DEFAULT=Path(__file__).resolve().parents[1]/"AIR5058_Bench"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10.5,"axes.labelcolor":DIM,
                     "axes.edgecolor":GRID,"axes.linewidth":.9,"xtick.color":DIM,"ytick.color":DIM,
                     "text.color":NAVY,"axes.titlecolor":NAVY,"axes.titleweight":"bold",
                     "legend.frameon":False,"legend.fontsize":10.4,"grid.color":GRID,
                     "axes.spines.right":False,"axes.spines.top":False,"xtick.major.size":0,
                     "ytick.major.size":0,"axes.axisbelow":True,"pdf.fonttype":42,"ps.fonttype":42,
                     "savefig.facecolor":"white","lines.solid_capstyle":"round"})


def save(f,dest):
    dest=Path(dest)
    dest.parent.mkdir(exist_ok=True,parents=True)
    f.savefig(dest.with_suffix(".png"),dpi=300)
    f.savefig(dest.with_suffix(".pdf"),metadata={"Creator":"AIR5058 bench logging and analysis"})
    plt.close(f)
    print(dest,flush=True)


def head(fig,title,sub,tag):
    fig.text(.056,.958,tag.upper(),fontsize=10.6,fontweight="bold",color=TEAL,va="top")
    fig.text(.055,.914,title,fontsize=20,weight="bold",va="top")
    fig.text(.056,.858,sub,color=DIM,fontsize=11,va="top")


def axis(a,x=False):
    a.grid(axis="both" if x else "y",lw=.7,alpha=.8)
    a.yaxis.set_major_locator(MaxNLocator(5,min_n_ticks=3))
    a.xaxis.set_major_locator(MaxNLocator(5,min_n_ticks=3))
    a.tick_params(pad=6,labelsize=9.8)


def key(col,name,ls="-",lw=2):
    return Line2D([],[],color=col,label=name,ls=ls,lw=lw)


def trajectory(folder,out):
    m,r=read_trial(folder)
    fig=plt.figure(figsize=(14,8.25))
    head(fig,"The two grippers converge on the side handles",
         "Solid lines show measured tool centres. Dashed lines show references computed online. The tote and rack use body origins.",
         f'Motion in table coordinates   /   trial {m["trial"]:02d}   /   seed {m["seed"]}')
    ax=fig.add_axes([.014,.127,.564,.625],projection="3d",computed_zorder=False)
    plan=fig.add_axes([.622,.181,.318,.541])
    for body,col in [("cart_b",RED),("cart",PURPLE),("cart_c",GOLD)]:
        path=xyz(r,body)*100
        ax.plot(*path.T,color=col,alpha=.59,lw=.84,zorder=1)
        plan.plot(*path[:,:2].T,lw=1.2,color=col,alpha=.75)
        plan.scatter(*path[0,:2],c=col,s=22,zorder=5)
    for body,color in [("left",BLUE),("right",AMBER)]:
        wire=xyz(r,body+"_ee")*100
        ref=xyz(r,body+"_ref")*100
        ax.plot(*wire.T,color=color,lw=2.1,zorder=6)
        ax.plot(*ref.T,color=NAVY,lw=.86,ls=(0,(4,4)),alpha=.84,zorder=7)
        plan.plot(*wire[:,:2].T,color=color,lw=1.85)
        plan.plot(*ref[:,:2].T,color=NAVY,lw=.75,ls=(0,(4,4)))
        for end,mark in [(0,"o"),(-1,"s")]:
            ax.scatter(*wire[end],s=36,marker=mark,color=color,edgecolors="white",zorder=9)
            plan.scatter(*wire[end,:2],s=44,marker=mark,color=color,edgecolors="white",zorder=9)
    for name,color in [("rack",DIM),("tote",TEAL)]:
        b=xyz(r,name)*100
        ax.plot(*b.T,lw=3.2 if name=="tote" else 5,color=color,zorder=4)
        plan.plot(*b[:,:2].T,lw=3 if name=="tote" else 5,c=color,zorder=4)
        plan.scatter(*b[0,:2],color=color,s=43,marker="o",edgecolors="white",zorder=5)
        plan.scatter(*b[-1,:2],color=color,s=40,marker="s",edgecolors="white",zorder=5)
    ax.set(xlabel="X (cm)",ylabel="Y (cm)",zlabel="Z (cm)",xlim=(-36,36),ylim=(-34,34),zlim=(0,48))
    ax.set_box_aspect((1.15,1,.75),zoom=1.09)
    ax.view_init(elev=24,azim=-56)
    for a in (ax.xaxis,ax.yaxis,ax.zaxis):
        a.pane.set_facecolor("#F5F9FA")
        a._axinfo["grid"].update({"color":GRID,"linewidth":.6})
        a.set_major_locator(MaxNLocator(5))
    ax.tick_params(labelsize=9,pad=1)
    plan.set(xlabel="X (cm)",ylabel="Y (cm)",aspect="equal",xlim=(-35,35),ylim=(-32,32))
    axis(plan,True)
    plan.set_title("Top view",loc="left",pad=11,fontsize=12)
    plan.text(-21.,-29.8,"Packing station",ha="center",va="center",color=DIM,fontsize=9)
    plan.text(0,.271*100,"Moving receiver",ha="center",va="center",color=DIM,fontsize=9)
    legend=[key(BLUE,"Left tool"),key(AMBER,"Right tool"),key(NAVY,"Reference","--",1.2),
            key(TEAL,"Tote"),key(DIM,"Rack"),key(RED,"Red tip"),key(PURPLE,"Purple tip"),key(GOLD,"Yellow tip")]
    fig.legend(handles=legend,ncol=8,loc="center",bbox_to_anchor=(.5,.791),columnspacing=1.38)
    fig.text(.056,.047,"Circles mark initial positions and squares mark final positions. Obstacle traces cover the full run. The two panels show the same samples.",
             color=DIM,fontsize=10.2)
    save(fig,Path(out)/"robot_trajectories_3d")


def error_plot(folder,out):
    m,r=read_trial(folder)
    guards=table(folder/"safety.csv")
    fig=plt.figure(figsize=(14,11.15))
    fig.text(.05,.965,"CONTROL ERROR   /   TRIAL %02d   /   SEED %s"%(m["trial"],m["seed"]),fontsize=10.5,weight="bold",color=TEAL)
    fig.text(.05,.923,"Tracking error and task progress at each step",fontsize=21,weight="bold")
    fig.text(.05,.893,"Distance from the commanded tool centre and distance from the task goal answer different questions. Each row uses its own scale.",
             color=DIM,fontsize=10.8)
    fig.text(.226,.849,"Tool tracking error (mm)",fontsize=12.5,weight="bold")
    fig.text(.627,.849,"Task measurement (mm)",fontsize=12.5,weight="bold")
    fig.legend(handles=[key(BLUE,"Left"),key(AMBER,"Right")],loc="center",bbox_to_anchor=(.493,.854),ncol=2)
    from .diagnosis import inspect
    diag,_=inspect(folder)
    grasp=[q for q in diag if q["step"]==5]
    title=("Distance to 88 mm opening","Part to pocket centre in XY","Lid gap","Distance to 12 mm stroke",
           "Tool to handle centre","Box to tray in XY  /  clearance","Box to tray in XY  /  Z")
    for i,label in enumerate(STEPS,1):
        a=[q for q in r if int(q["step"])==i]
        if not a:continue
        t=vector(a,"time_s")
        x=t-t[0]
        y=.754-(i-1)*.107
        fig.text(.05,y+.05,f"{i:02d}   {label}",fontsize=11.2,weight="bold",va="center")
        fig.text(.05,y+.024,f"{t[0]:.2f} to {t[-1]:.2f} s",color=DIM,fontsize=9.6,va="center")
        left=fig.add_axes([.227,y,.324,.067])
        right=fig.add_axes([.626,y,.32,.067])
        for ax in [left,right]:
            axis(ax)
            ax.set_xlim(0,max(.05,x[-1]))
            ax.tick_params(labelsize=8.3,pad=3)
            ax.xaxis.set_major_locator(MaxNLocator(6,prune="upper"))
            ax.yaxis.set_major_locator(MaxNLocator(3,min_n_ticks=2))
            ax.set_facecolor("#FBFDFE")
            for hit in guards:
                at=float(hit["time_s"])-t[0]
                if 0<=at<=x[-1] and hit["action"]!="veto":
                    ax.axvline(at,c=RED,ls=(0,(2,2)),lw=1.,alpha=.85)
        lval=vector(a,"left_err_mm")
        rval=vector(a,"right_err_mm")
        left.plot(x,lval,color=BLUE,lw=1.5)
        left.plot(x,rval,color=AMBER,lw=1.45)
        left.set_ylim(0,max(.15,max(lval.max(),rval.max())*1.14))
        val={1:lambda:abs(88-vector(a,"lid_mm")),2:lambda:vector(a,"pocket_xy_mm"),
             3:lambda:abs(vector(a,"lid_mm")),4:lambda:abs(12-vector(a,"bolt_mm")),
             5:lambda:vector(grasp,"left_handle_mm"),6:lambda:vector(a,"tray_xy_mm"),
             7:lambda:vector(a,"tray_xy_mm")}[i]()
        right.plot(x,val,c=BLUE if i==5 else TEAL,lw=1.55)
        if i>=5:
            second={5:lambda:vector(grasp,"right_handle_mm"),6:lambda:vector(a,"clearance_mm"),7:lambda:vector(a,"tray_z_mm")}[i]()
            right.plot(x,second,c=AMBER if i==5 else PURPLE,lw=1.38)
        right.set_ylim(bottom=min(right.get_ylim()[0],0.) if i>=6 else 0.)
        right.text(0.,1.075,title[i-1],transform=right.transAxes,va="bottom",ha="left",fontsize=9.5,color=TEAL if i!=5 else NAVY)
    fig.text(.05,.052,"Each horizontal axis shows seconds since that step began. Red ticks indicate guard interventions. Step 5 uses the two arm colours.",fontsize=10.,color=DIM)
    fig.text(.05,.031,"In steps 6 and 7, teal shows horizontal distance. Purple shows obstacle clearance in step 6 and vertical separation in step 7.",fontsize=10.,color=DIM)
    save(fig,Path(out)/"step_error_evolution")


def docking(folder,out):
    m,r=read_trial(folder)
    if not m["release_s"]: return
    r=[x for x in r if int(x["step"])==7]
    start=float(r[0]["time_s"])
    t=vector(r,"time_s")
    fig=plt.figure(figsize=(13.3,8.0))
    head(fig,"The tote follows the moving receiver after release",
         "The shaded period starts after withdrawal. The dashed limits are offline acceptance thresholds.",
         f'Docking   /   seed {m["seed"]}   /   step 7')
    completed=next((float(x["time_s"]) for x in r if x["action"]=="Complete"),None)
    signals=[("tray_xy_mm","Horizontal error (mm)",12.,TEAL),("tray_z_mm","Height error (mm)",6.,BLUE),("yaw_deg","Yaw error (degrees)",5.,AMBER)]
    for i,(k,label,limit,c) in enumerate(signals):
        ax=fig.add_axes([.1,.581-i*.226,.838,.167])
        axis(ax)
        ax.plot(t,vector(r,k),color=c,lw=2.)
        ax.axhline(limit,color=DIM,lw=1.1,ls=(0,(4,3)))
        ax.axvline(m["release_s"],color=NAVY,ls=":",lw=1.4)
        if completed:
            ax.axvspan(completed,t[-1],facecolor="#E4F4F0",zorder=-1)
        ax.set_ylim(0,max(max(vector(r,k))*1.09,limit*1.25))
        ax.set_xlim(start,t[-1])
        ax.set_title(label,loc="left",fontsize=11.2,pad=7)
        ax.text(1.014,limit/ax.get_ylim()[1],f"{limit:g}",va="center",transform=ax.transAxes,color=DIM)
        if i==0:
            ax.text(m["release_s"],1.045,"Release confirmed",ha="center",va="bottom",transform=ax.get_xaxis_transform(),fontsize=10.)
            if completed:ax.text((completed+t[-1])*.5,1.045,"Observation after withdrawal",color=TEAL,ha="center",va="bottom",transform=ax.get_xaxis_transform(),fontsize=10.)
        if i<2: ax.tick_params(labelbottom=False)
        else:ax.set_xlabel("Simulation time (s)")
    fig.text(.057,.03,"All three errors use the moving rack frame. The controller also checks relative speed and clearance before opening.",color=DIM,fontsize=10.)
    save(fig,Path(out)/"moving_dock")


def trial_charts(batch,out,trial=3):
    batch=Path(batch)
    options=[f for f in sorted(batch.glob("trial_*")) if read(f/"summary.json")["success"]]
    if not options:
        print("No successful run available for a full seven-step illustration.")
        return
    pref=batch/f"trial_{trial:02d}"
    sample=pref if pref in options else options[0]
    trajectory(sample,out)
    error_plot(sample,out)
    docking(sample,out)


def snapshots(out):
    out=Path(out)
    evidence=read(out/"keyframes"/"snapshots.json")
    seq=evidence["frames"]
    # Two rows of packing actions followed by two rows of bimanual actions.
    captions=["Right gripper pushes the sliding cover","Left gripper carries the part to the pocket",
              "Right gripper returns the cover","Right gripper seats the front lock",
              "Both arms lift the loaded tote","The arms steer around the probes",
              "The tote descends with the receiver","The rack carries the released tote"]
    fig=plt.figure(figsize=(13.4,15.2))
    fig.text(.053,.966,f'AUTONOMOUS SEQUENCE   /   SEED {evidence["seed"]}',color=TEAL,fontsize=11,weight="bold")
    fig.text(.052,.929,"Seven physical operations, from opening to release",fontsize=21,weight="bold")
    fig.text(.053,.904,"The same simulated tote, part, cover and latch remain in the world throughout the run.",fontsize=11.4,color=DIM)
    for i,(r,name) in enumerate(zip(seq,captions,strict=True)):
        row,col=divmod(i,2)
        x=.052+col*.459
        y=.711-row*.214
        a=fig.add_axes([x,y,.437,.168])
        a.imshow(plt.imread(out/"keyframes"/r["filename"]))
        a.axis("off")
        extent=a.get_position()
        fig.text(extent.x0,y-.017,f'{r["step"]:02d}   {name}',weight="bold",color=NAVY,fontsize=10.2)
        fig.text(extent.x1,y-.017,f'{r["time_s"]:.2f} s',color=TEAL,ha="right",fontsize=10.5,weight="bold")
    fig.text(.053,.015,"These spectator views show selected saved states. The full three-camera video preserves every frame.",color=DIM,fontsize=10.)
    save(fig,out/"autonomy_snapshots")


def rate_plot(batch,out):
    runs=[one(p) for p in sorted(Path(batch).glob("trial_*"))]
    n=len(runs)
    a=aggregate("",runs)
    count=a["passed"]
    if not count: return
    fig=plt.figure(figsize=(13.5,8.1))
    head(fig,f"{count} of {n} runs passed all ten checks",
         f"Successful runs had a median horizontal placement error of {a['pass_end_xy_mm_median']:.2f} mm. Error summaries exclude failures.",
         f"Consecutive trials   /   seeds {runs[0]['seed']} to {runs[-1]['seed']}")
    x=np.arange(n)
    ax=fig.add_axes([.086,.485,.855,.25])
    axis(ax)
    ax.set_xlim(-.62,n-.38)
    ax.set_ylim(0,13.5)
    ax.axhline(12,ls=(0,(4,3)),c=DIM,lw=1.2)
    ax.text(n-.5,12.38,"12 mm acceptance limit",ha="right",fontsize=10.,color=DIM)
    ax.set_title("Final XY error on successful placements (mm)",loc="left",pad=15,fontsize=12.)
    ax.set_xticks([])
    for i,r in enumerate(runs):
        if r["passed"]:
            ax.bar(i,r["end_xy_mm"],.52,color=TEAL)
            ax.text(i,r["end_xy_mm"]+.46,f'{r["end_xy_mm"]:.2f}',ha="center",va="bottom",fontsize=10.5,weight="bold")
        else:
            ax.text(i,3.6,"×",c=RED,fontsize=25,weight="bold",va="center",ha="center")
            ax.text(i,1.35,"Failed",ha="center",color=RED,fontsize=10.,weight="bold")
    ax=fig.add_axes([.086,.141,.855,.24])
    axis(ax)
    ax.set_xlim(-.62,n-.38)
    vals=np.array([r["min_clearance_mm"] for r in runs])
    ax.set_title("Minimum sampled distance to a probe or its mount (mm)",loc="left",pad=15,fontsize=12.)
    ax.axhline(0,c=NAVY,lw=.9)
    ax.bar(x,vals,color=[TEAL if v>=0 else RED for v in vals],width=.52)
    ax.set_ylim(min(-5.,vals.min()-8.),vals.max()+9)
    for i,v in enumerate(vals):
        ax.text(i,v+(1.4 if v>=0 else -1.4),f'{v:.1f}',ha="center",va="bottom" if v>=0 else "top",fontsize=10.1,
                color=TEAL if v>=0 else RED,weight="bold")
    ax.set_xticks(x,[f'{r["trial"]:02d}\n{r["start"].capitalize()}' for r in runs])
    fig.text(.058,.038,"The second line identifies the yellow tip’s starting height. Clearance is sampled at 30 Hz. Contact checks run at every 2 ms physics step.",color=DIM,fontsize=10.2)
    save(fig,Path(out)/"consecutive_trials")


def failure(out,analysis):
    events=read(Path(analysis)/"diagnosis.json")
    failure_cases=[r for r in events if r["first_contact"]]
    if not failure_cases: return
    groups=[v for v in failure_cases if v.get("loss_lead_ms") is not None][:2]
    if not groups:return
    fig=plt.figure(figsize=(14,9))
    head(fig,"The left gripper loses contact before the tote hits the probe",
         "Time zero is the first contact recorded by the physics engine. The dashed line marks the first sustained loss of the left handle.",
         "Failure analysis   /   original ten trials")
    for j,n in enumerate(groups):
        trial=n["trial"]
        t0=n["first_contact"]["time_s"]
        r=table(Path(analysis)/f"trial_{trial:02d}_grasp.csv")
        t=vector(r,"time_s")-t0
        use=(t>=-.72)&(t<=.23)
        x=.076+.471*j
        title=f'Trial {trial:02d}     {t0:.3f} s     |     grip loss {n["loss_lead_ms"]:.0f} ms earlier'
        fig.text(x,.764,title,weight="bold",fontsize=12.2,color=NAVY)
        for row,(keys,label,cols) in enumerate([(("left_roll_actual","left_roll_input"),"Left forearm roll (rad)",(BLUE,AMBER)),
                                             (("left_tcp_error_mm","right_tcp_error_mm"),"Tool tracking error (mm)",(BLUE,AMBER)),
                                             (("clearance_mm",),"Probe clearance (mm)",(TEAL,))]):
            axis_y=.571-row*.212
            a=fig.add_axes([x,axis_y,.393,.144])
            axis(a)
            a.set_xlim(-.7,.20)
            a.axvline(0,c=RED,lw=1.5)
            a.axvline(-n["loss_lead_ms"]*.001,c=PURPLE,ls="--",lw=1.25)
            a.axvspan(0,.2,facecolor="#F5E7E8",zorder=-1)
            for key0,col in zip(keys,cols):
                a.plot(t[use],vector(r,key0)[use],color=col,lw=1.95,marker=".",ms=4)
            if row==0:
                a.legend(handles=[key(BLUE,"Measured"),key(AMBER,"Motor input")],
                         loc="lower right",fontsize=8.9,ncol=2,columnspacing=1,handlelength=1.2)
            if row==1:
                a.legend(handles=[key(BLUE,"Left"),key(AMBER,"Right")],loc="upper left",fontsize=9.3,handlelength=1.2)
                a.set_ylim(bottom=0)
            if row==2:
                a.axhline(0,c=DIM,ls=":",lw=1.)
                a.set_xlabel("Time relative to first contact (s)")
            a.text(0.,1.059,label,transform=a.transAxes,ha="left",va="bottom",fontsize=10.8,weight="bold")
            if row<2:a.tick_params(labelbottom=False)
    fig.text(.055,.05,"Grasp loss means three or more consecutive saved states without left-handle contact while the right side still held. State sampling limits timing precision to about 33 ms.",fontsize=9.9,color=DIM)
    save(fig,Path(out)/"failure_timeline")


def motion(batch,out):
    path=Path(batch)/"trial_03"
    m,rows=read_trial(path)
    a=table(path/"perception.csv")
    fig=plt.figure(figsize=(13.8,8.25))
    head(fig,"Only the yellow probe changes height",
         "The red and purple tips move in the horizontal plane. Three calibrated RGB-D views provide the sphere observations during transfer.",
         f'Probe motion and sensing   /   trial 03   /   seed {m["seed"]}')
    ax=fig.add_axes([.071,.169,.382,.572],projection="3d")
    for body,c in [("cart_b",RED),("cart",PURPLE),("cart_c",GOLD)]:
        b=xyz(rows,body)*100
        ax.plot(*b.T,lw=1.6,color=c,alpha=.84)
        ax.scatter(*b[0],s=39,color=c,edgecolors="white")
    ax.view_init(elev=22,azim=-55)
    ax.set_box_aspect((1.,.7,.95),zoom=1.)
    ax.set(xlabel="X (cm)",ylabel="Y (cm)",zlabel="Z (cm)")
    for x in [ax.xaxis,ax.yaxis,ax.zaxis]:
        x.pane.set_facecolor("#F6FAFC")
        x.set_major_locator(MaxNLocator(4))
    ax.tick_params(labelsize=9.4)
    t=vector(a,"time_s")
    actual=vector(a,"yellow_truth_z_mm")
    observed=vector(a,"yellow_seen_z_mm")
    ax=fig.add_axes([.558,.484,.38,.241])
    axis(ax)
    ax.plot(t,actual,c=NAVY,lw=1.8,label="Reference")
    ax.plot(t,observed,c=GOLD,ls=(0,(4,2)),lw=1.9,label="Camera")
    ax.set(xlim=(t[0],t[-1]),ylim=(0,405))
    ax.set_title("Yellow tip height (mm)",loc="left",fontsize=12,pad=10)
    ax.legend(loc="lower right",ncol=2,fontsize=9.7,bbox_to_anchor=(1.03,.994))
    ax.tick_params(labelbottom=False)
    a2=fig.add_axes([.558,.174,.38,.21])
    axis(a2)
    a2.plot(t,np.abs(observed-actual),c=TEAL,lw=1.15)
    a2.set(xlabel="Simulation time (s)",xlim=(t[0],t[-1]))
    a2.set_ylim(bottom=0.)
    a2.set_title("Absolute height error (mm)",loc="left",fontsize=12.,pad=11)
    fig.text(.056,.049,"The 3D plot spans the full run. Height and error use synchronized camera timestamps during transfer. Missing observations are left blank.",color=DIM,fontsize=10.)
    save(fig,Path(out)/"probe_motion")


NAMES={"matched":"Instrumented control","ignore":"Ignore probes","wait":"Wait without detours",
       "freeze":"Frozen target estimate","box_mask":"Tote mask with recovery","box_stop":"Tote mask without recovery",
       "yellow_mask":"Yellow tip mask","push":"35 N push","both":"Mask and push","both_stop":"Both without recovery",
       "random_faults":"Random mask and push","no_trim":"Push without trim",
       "right_lag":"Right arm held for 180 ms","joint":"Joint-space approach"}


def bars(out,analysis):
    modes={r["group"]:r for r in table(Path(analysis)/"failure_modes.csv")}
    failures=read(Path(analysis)/"diagnosis.json")
    fig=plt.figure(figsize=(15.0,10.4))
    head(fig,"Which changes affect completion and contact?",
         "Each row uses the same ten starts. A run can fail without touching a probe. The two traces at right use the original consecutive trials.",
         "Paired controls   /   failure analysis")
    x=.223
    ax=fig.add_axes([x,.172,.357,.578])
    order=["matched","ignore","wait","freeze","joint","right_lag","yellow_mask",
           "box_mask","box_stop","push","no_trim","both","both_stop","random_faults"]
    y=np.arange(len(order))
    acc=np.zeros(len(order))
    for label,col in (("Pass",TEAL),("Probe contact",RED),("Other failure","#CDDAE2")):
        if label=="Other failure":
            counts=10-acc
        else:
            counts=np.array([float(modes[g][label]) for g in order])
        assert np.all(counts>=0)
        ax.barh(y,counts,left=acc,height=.68,color=col,label=label)
        for yy,n,a in zip(y,counts,acc,strict=True):
            if n>0:
                ax.text(a+.5*n,yy,str(int(n)),ha="center",va="center",fontsize=10.8,weight="bold",
                        color=NAVY if label=="Other failure" else "white")
        acc+=counts
    ax.set_yticks(y,[NAMES[k] for k in order])
    ax.set(xlim=(0,10),ylim=(len(order)-.35,-.65),xlabel="Runs out of ten")
    ax.tick_params(labelsize=10.2,pad=8)
    ax.set_xticks(np.arange(0,11,2))
    ax.spines["left"].set_visible(False)
    ax.legend(ncol=3,loc="lower center",bbox_to_anchor=(.5,1.014),fontsize=10.2,handlelength=1.35,columnspacing=1.45)
    failed=[r for r in failures if r["first_contact"]][:2]
    for j,f in enumerate(failed):
        r=table(Path(analysis)/f'trial_{f["trial"]:02d}_grasp.csv')
        t0=f["first_contact"]["time_s"]
        t=vector(r,"time_s")-t0
        y=vector(r,"clearance_mm")
        keep=(t>-.68)&(t<.33)
        a=fig.add_axes([.682,.515-j*.337,.264,.206])
        axis(a)
        a.set(xlim=(-.6,.25),ylabel="Probe gap (mm)")
        a.axhline(0,color=DIM,lw=1.,ls=":")
        a.axvspan(0,.27,facecolor="#F4E2DF")
        a.axvline(0,c=RED,lw=1.6)
        a.plot(t[keep],y[keep],lw=2.2,c=NAVY,marker=".",markersize=4)
        if f.get("loss_lead_ms"):
            a.axvline(-.001*f["loss_lead_ms"],lw=1.4,ls="--",color=PURPLE)
        a.set_title(f'Trial {f["trial"]:02d}    /    first contact at {t0:.3f} s',loc="left",fontsize=12,pad=11)
        if j==1:a.set_xlabel("Time from first contact (s)")
    if failed:
        fig.legend(handles=[key(PURPLE,"Left grasp loss","--"),key(RED,"Contact")],
                   loc="center",bbox_to_anchor=(.811,.788),ncol=2,fontsize=10.4)
    else:
        fig.text(.64,.40,"No contacts in the original ten trials.",size=11)
    fig.text(.054,.065,"A red segment counts any run with probe contact, including a subsequent stop. Other failures include protected stops, inaccurate docking and displaced contents.",
             color=DIM,fontsize=10.3)
    fig.text(.054,.040,"Gap traces are sampled at 30 Hz. First contact is timed separately by the 500 Hz physics log. All bars are counts, not independent estimates of a population rate.",
             color=DIM,fontsize=10.3)
    save(fig,Path(out)/"ablation_and_failure")


def camera_images(data,out):
    # camera_audit stores the raw RGB-D images, including the frames in which
    # the simulated sensor cannot see the yellow tip. No spectator re-render.
    folder=Path(data)/"yellow_mask"/"trial_03"
    obs=table(folder/"perception.csv")
    seed=read(folder/"summary.json")["seed"]
    fig=plt.figure(figsize=(14.2,10.9))
    head(fig,"A hidden probe leaves no yellow measurement",
         "These are original RGB inputs to the controller. The same physical probe stays in the simulation during the 0.60 s image mask.",
         f"Perception audit   /   yellow tip mask   /   seed {seed}")
    for j,(kind,name) in enumerate([("before","Before"),("middle","During the mask"),("after","After")]):
        file=folder/f"rgbd_{kind}.npz"
        with np.load(file) as sample:
            assert bool(sample["masked"])==(j==1)
            t=float(sample["time_s"])
            rec=min(obs,key=lambda r:abs(float(r["time_s"])-t))
            assert abs(float(rec["time_s"])-t)<.003
            if j==1:assert not rec["yellow_seen_z_mm"]
            x=.057+.30*j
            fig.text(x,.793,name,weight="bold",fontsize=13.4,color=RED if j==1 else NAVY)
            fig.text(x+.273,.793,f"{t:.3f} s",fontsize=11,color=DIM,ha="right")
            for i in range(3):
                y=.575-i*.219
                a=fig.add_axes([x,y,.283,.202])
                a.imshow(sample[f"rgb{i}"],interpolation="none")
                a.axis("off")
                if j==0:
                    fig.text(.042,y+.101,["Top","Front","Rear"][i],fontsize=10.2,fontweight="bold",
                             ha="center",va="center",rotation=90,color=DIM)
            reported=rec.get("yellow_seen_z_mm")
            text=f"Measured Z   {float(reported):.1f} mm" if reported else "No accepted measurement"
            fig.text(x,.104,text,color=TEAL if reported else RED,fontsize=11.3,weight="bold")
            fig.text(x,.078,f'Logged reference Z   {float(rec["yellow_truth_z_mm"]):.1f} mm',color=DIM,fontsize=10.3)
    fig.text(.057,.033,"The reference height is used only for scoring. A missing measurement and a short-term tracker prediction are different quantities.",color=DIM,fontsize=10.)
    save(fig,Path(out)/"camera_mask")


def forecasting(out,analysis):
    f=read(Path(analysis)/"tracking.json")
    paired=f["common_200ms"]
    raw=table(Path(analysis)/"tracking_frames.csv")
    fig=plt.figure(figsize=(13.8,8.55))
    head(fig,"What does the camera measure, and how far ahead can it predict?",
         f'Yellow tip, ten instrumented trials. The two forecasters use the same accepted 3D positions at {paired["n"]:,} common prediction times.',
         "Observation and prediction   /   matched frames")
    a=fig.add_axes([.08,.211,.357,.49])
    labels=["Top","Front","Rear","Fusion","Accepted"]
    n=f["n"]
    counts=np.array([f[stem+"_err_mm"]["n"] for stem in ("top","front","rear","fusion","accepted")])
    a.bar(range(5),counts/n*100,width=.66,color=[BLUE,BLUE,BLUE,NAVY,TEAL])
    a.set_xticks(range(5),labels)
    a.set_yticks([0,25,50,75,100])
    a.set(ylim=(0,115),ylabel="Frames with a fit (%)")
    a.grid(axis="y",lw=.7)
    a.tick_params(pad=6)
    for j,c in enumerate(counts):a.text(j,c/n*100+3.5,f"{c:,}",ha="center",weight="bold",fontsize=10.)
    a.set_title(f"Observation coverage in {n:,} frames",loc="left",fontsize=12.4,pad=15)
    b=fig.add_axes([.557,.211,.39,.49])
    b.grid(lw=.7)
    b.set_title("3D prediction error at 200 ms",loc="left",fontsize=12.4,pad=15)
    b.set(xlabel="Error (mm)",ylabel="Cumulative share (%)",ylim=(0,104))
    b.set_yticks([0,25,50,75,95,100])
    b.tick_params(pad=6)
    b.axhline(95,lw=1,c=DIM,ls=":")
    common=[r for r in raw if r["linear_200_mm"] and r["kalman_200_mm"]]
    for label,col,method in [("Linear",AMBER,"linear_200_mm"),("Kalman",TEAL,"kalman_200_mm")]:
        data=np.sort(vector(common,method))
        assert data.size==paired["n"]
        p95=paired[method]["p95"]
        b.plot(data,100*np.arange(1,len(data)+1)/data.size,lw=2.4,c=col,label=f"{label}   P95 {p95:.2f} mm")
        b.scatter(p95,95,s=65,c=col,edgecolors="white",zorder=4)
    size=max(paired[k]["p95"] for k in ["linear_200_mm","kalman_200_mm"])*1.52
    b.set_xlim(0,size)
    b.legend(loc="lower right",fontsize=10.8)
    fig.text(.056,.087,"Bar labels count valid fits. A missing detection does not become a zero error. Fusion uses one or more geometrically consistent camera views.",color=DIM,fontsize=10.35)
    fig.text(.056,.051,"The empirical curves are cropped on the right for readability. The P95 values include all paired observations. Adjacent frames are temporally correlated.",color=DIM,fontsize=10.35)
    save(fig,Path(out)/"forecast_accuracy")


def pressure(out,analysis):
    rows=table(Path(analysis)/"push_sweep.csv")
    trials=table(Path(analysis)/"push_trials.csv")
    f=vector(rows,"force_n")
    assert list(f)==list(range(0,36,5))
    fig=plt.figure(figsize=(14,8.9))
    head(fig,"A seated tote can still fail the contents check",
         "Ten matched starts at each force. The pulse acts on the tote along +Y for 130 ms. Only the force amplitude changes.",
         "Lateral disturbance   /   80 runs including two shared controls")
    a=fig.add_axes([.082,.212,.38,.506])
    b=fig.add_axes([.565,.212,.381,.506])
    for ax in (a,b):
        ax.set(xlim=(-2,37),xlabel="Force (N)")
        ax.grid(axis="y",lw=.7)
        ax.tick_params(pad=6)
        ax.set_xticks(f)
    a.set(ylim=(-.38,10.44),ylabel="Trials out of ten")
    a.set_yticks(np.arange(0,11,2))
    a.set_title("Outcome by check",fontsize=12.8,loc="left",pad=18)
    for k,col,label,m in [("docked",BLUE,"Docked","s"),("retained",AMBER,"Retained","^"),("passed",TEAL,"All checks","o")]:
        a.plot(f,vector(rows,k),marker=m,mec="white",mew=.75,ms=9 if k!="passed" else 7,lw=2.1,c=col,label=label)
    fig.legend(handles=a.lines,ncol=3,bbox_to_anchor=(.272,.798),loc="center",columnspacing=1.8,fontsize=10.6)
    for value in f:
        sample=[r for r in trials if float(r["force_n"])==value]
        assert len(sample)==10
        y=vector(sample,"end_part_xy_mm")
        b.scatter(value+np.linspace(-1.13,1.13,len(sample)),y,s=26,edgecolor="white",lw=.45,
                  color=[TEAL if r["check_retained"]=="True" else RED for r in sample],zorder=3)
    b.plot(f,vector(rows,"end_part_xy_median_mm"),color=NAVY,ls="-",lw=2.,zorder=2)
    b.axhline(24.,c=RED,ls=(0,(4,3)),lw=1.25)
    b.set_ylim(bottom=-1.)
    b.set_title("Final part offset inside the tote",fontsize=12.8,loc="left",pad=18)
    b.set_ylabel("XY offset from pocket centre (mm)")
    fig.legend(handles=[key(NAVY,"Median"),key(RED,"24 mm limit","--")],
               ncol=2,bbox_to_anchor=(.756,.798),loc="center",fontsize=10.6)
    fig.text(.056,.088,"Dots show individual runs. Red indicates the contents check failed. It also requires correct height, no escape and a continuously engaged lock.",fontsize=10.25,color=DIM)
    fig.text(.056,.051,"The horizontal spread within each force level separates the ten trials. Lines connect the measured conditions and make no predictions between them.",fontsize=10.25,color=DIM)
    save(fig,Path(out)/"force_response")


def intervention_trace(data,out,trial=1):
    group="both"
    f=Path(data)/group/f"trial_{trial:02d}"
    cfg=read(f/"interventions.json")
    m,frames=read_trial(f)
    first=cfg["mask_times_s"][0]
    push=cfg["first_push_s"]
    events=[r for r in table(f/"safety.csv") if r["action"]!="veto"]
    t=vector(frames,"time_s")
    fig=plt.figure(figsize=(13.8,9.5))
    head(fig,"How the tote and its contents respond to a mask and push",
         f'Combined disturbances, trial {trial:02d}. The final checks are scored independently. Shading follows the recorded mask and applied force.',
         f'Step 6   /   seed {m["seed"]}   /   {"pass" if m["success"] else "failed"}')
    fig.legend(handles=[Patch(facecolor="#D8E9F9",label="Tote mask"),Patch(facecolor="#FFD6AE",label="35 N push"),
                        key(RED,"Guard action","--",1.45)],ncol=3,bbox_to_anchor=(.5,.792),loc="center")
    for i,(k,lab,c) in enumerate([("pocket_xy_mm","Part to pocket (mm)",TEAL),
                                ("clearance_mm","Probe gap (mm)",NAVY),("tray_xy_mm","Tote to rack (mm)",BLUE)]):
        a=fig.add_axes([.14,.573-.212*i,.799,.163])
        axis(a,False)
        a.set(xlim=(first-1.20,t[-1]),ylabel=lab)
        a.axvspan(first,cfg["mask_times_s"][-1]+1/30.,facecolor="#D8E9F9")
        a.axvspan(push,push+cfg["push_ticks"]*.002,facecolor="#FFD6AE")
        for g in events:
            if first-1.20<float(g["time_s"])<t[-1]:
                a.axvline(float(g["time_s"]),c=RED,ls="--",lw=1.1)
        use=t>=first-1.23
        a.plot(t[use],vector(frames,k)[use],color=c,lw=2.0)
        if i==0:
            a.axhline(24,c=DIM,ls=":",lw=1.55)
            a.text(.995,23.4,"24 mm final XY limit",ha="right",va="top",transform=a.get_yaxis_transform(),color=DIM,fontsize=9.4)
        if i==1:a.axhline(0,c=DIM,ls=":",lw=1.05)
        if i<2:a.tick_params(labelbottom=False)
        else:a.set_xlabel("Simulation time (s)")
    checks=m["checks"]
    seq=[f'{label} {"passed" if checks[k] else "failed"}' for k,label in
            (("docked","Docking"),("retained","contents"),("no_obstacle_contact","probe clearance"))]
    fig.text(.058,.042,"  /  ".join(seq)+f'.   Pulse impulse {cfg["push_impulse_ns"]:.2f} N s. The mask changes camera visibility only.',fontsize=10.6,color=DIM)
    save(fig,Path(out)/"perturbation_trace")


def comparison_fifth(data,out):
    def extract(group):
        folder=Path(data)/group/"trial_01"
        _,r=read_trial(folder)
        return [q for q in r if q["action"]=="Move to pregrasp"]
    fig=plt.figure(figsize=(14,8.4))
    head(fig,"Both grippers approach from their measured starting positions",
         "The solid lines show the compact path. The dashed lines use the older joint-space path from the same scene. Dots mark the start and squares mark the end.",
         "Step 5   /   matched seed 508001")
    for j,name in enumerate(("Left arm","Right arm")):
        a=fig.add_axes([.074+j*.477,.205,.378,.482])
        axis(a,True)
        label=["left","right"][j]
        for g,c,ls,s in zip(("joint","matched"),(AMBER,BLUE),("--","-"),("Joint space","Compact"),strict=True):
            r=extract(g)
            pts=xyz(r,label+"_ee")*1000
            length=np.linalg.norm(np.diff(pts,axis=0),axis=1).sum()
            xy=np.cumsum(np.r_[0.,np.linalg.norm(np.diff(pts[:,:2],axis=0),axis=1)])
            a.plot(xy,pts[:,2],c=c,ls=ls,lw=2.4,label=f'{s}    {length:.1f} mm    {len(pts)/30:.2f} s')
            for k,style in ((0,"o"),(-1,"s")):a.scatter(xy[k],pts[k,2],s=58,c=c,marker=style,edgecolor="white",zorder=5)
        a.set(xlabel="Accumulated travel in the horizontal plane (mm)",ylabel="Tool height (mm)")
        a.set_title(name,loc="left",fontsize=12.5,pad=12)
        a.legend(loc="lower right",bbox_to_anchor=(1.,1.03),fontsize=9.9,handlelength=2.5)
    fig.text(.056,.085,"Legend values give total three-dimensional travel and duration for the pregrasp phase. Cumulative horizontal travel is the horizontal axis.",color=DIM,fontsize=10.5)
    fig.text(.056,.048,"This window ends before the side insertion and jaw closure. Both paths are measured in simulation at 30 Hz.",color=DIM,fontsize=10.5)
    save(fig,Path(out)/"pregrasp_paths")


def review_charts(data,out,analysis):
    data,out,analysis=Path(data),Path(out),Path(analysis)
    out.mkdir(parents=True,exist_ok=True)
    batch=data/"eval10"
    trial_charts(batch,out)
    rate_plot(batch,out)
    m=read(batch/"trial_03"/"summary.json")
    if m["success"]:
        from .film import Review
        with Review(batch/"trial_03") as f:
            f.snapshots(out/"keyframes")
        snapshots(out)
    failure(out,analysis)
    motion(batch,out)
    camera_images(data,out)
    intervention_trace(data,out)
    comparison_fifth(data,out)
    bars(out,analysis)
    forecasting(out,analysis)
    if (analysis/"push_sweep.csv").is_file():pressure(out,analysis)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("analysis",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    review_charts(a.data,a.output,a.analysis)

