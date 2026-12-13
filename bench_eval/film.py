"""Fixed cameras for internal review of time-contiguous MuJoCo runs."""
from __future__ import annotations
from pathlib import Path
from contextlib import ExitStack
from functools import lru_cache
from hashlib import sha256
import argparse
import csv
import os
import time
from PIL import Image, ImageDraw, ImageFont
from .metrics import Film, FLAGS, STEPS, table, save_json, read
from packing_v1.alloy import lighting
from packing_v1.alloy_film import movie_stream
from packing_v1.render import look
import numpy as np
import mujoco as mj
import cv2

DARK="#0B1924"
INK="#E9F1F6"
PALE="#A3BCCB"
MINT="#6CE6CE"
ALERT="#FFB261"
RED="#FF897D"
W,H=1920,1080
NAV=["Open lid","Load part","Close lid","Press lock","Grasp and lift","Avoid probes","Dock and release"]
SHOTS=[("Slide open",.58),("Carry to pocket",.58),("Slide closed",.53),("Seat lock",.77),
       ("Lift",.72),("Carry and avoid",.52),("Align and lower",.68),("Complete",.72)]


@lru_cache(None)
def font(n,bold=False,mono=False):
    root=Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"
    choices=[root/("consola.ttf" if mono else ("seguisb.ttf" if bold else "segoeui.ttf")),
             Path("/usr/share/fonts/truetype/dejavu")/("DejaVuSansMono.ttf" if mono else
                      ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")),
             Path("/System/Library/Fonts/Supplemental/Arial.ttf")]
    for f in choices:
        if f.exists():return ImageFont.truetype(str(f),n)
    from matplotlib import font_manager
    return ImageFont.truetype(font_manager.findfont("DejaVu Sans"),n)


def caption(d,x,y,s,n,c=INK,b=False,mono=False,anchor="lm",bound=None):
    ft=font(n,b,mono)
    while bound and ft.getlength(s)>bound and n>16:
        n-=1
        ft=font(n,b,mono)
    box=d.textbbox((x,y),s,font=ft,anchor=anchor)
    if box[0]<0 or box[2]>W or box[1]<0 or box[3]>H or (bound and box[2]-box[0]>bound+4):
        raise ValueError((s,box,bound))
    d.text((x,y),s,font=ft,fill=c,anchor=anchor)


def sample_at(rows,action,fraction):
    found=[i for i,r in enumerate(rows) if r["action"]==action]
    if not found: raise ValueError(action)
    return found[round(fraction*(len(found)-1))]


def digest(path):
    with Path(path).open("rb") as stream:
        h=sha256()
        for block in iter(lambda:stream.read(2**20),b""):
            h.update(block)
    return h.hexdigest()


class Review:
    def __init__(self,folder,quality=2048):
        self.folder=Path(folder)
        model=Film(folder)
        self.m=lighting(model.m,1280,720,quality)
        self.d=model.d
        self.opt=model.opt
        self.opt.geomgroup[1]=1
        self.rows=model.rows
        self.states=model.states
        self.summary=model.summary
        self.meta=read(self.folder/"interventions.json") if (self.folder/"interventions.json").exists() else {}
        self.hidden_tip=(read(self.folder/"perception.json").get("masked",0)>0 if (self.folder/"perception.json").exists() else False)
        self.guard=table(self.folder/"safety.csv")
        self.t=np.array([float(r["time_s"]) for r in self.rows])
        assert len(self.rows)==len(self.states) and np.max(np.abs(self.t-np.arange(len(self.t))/30))<.0021
        assert np.allclose(self.states[:,0],self.t,atol=1.e-5)
        self.setcam("wide",[.18,-1.08,.73],[0.,-.03,.147],38.2)
        self.setcam("pack_detail",[0.,-.001,1.206],[0.,0.,.052],36.5)
        self.setcam("tray_detail",[-.602,.891,.514],[-.02,-.008,.156],38.4)


    def setcam(self,name,eye,target,fovy):
        look(self.m,name,np.asarray(eye,dtype=float),np.asarray(target,dtype=float))
        self.m.cam_fovy[self.m.camera(name).id]=fovy

    def __enter__(self):
        self.ctx=ExitStack()
        self.big=self.ctx.enter_context(mj.Renderer(self.m,height=720,width=1280))
        self.small=self.ctx.enter_context(mj.Renderer(self.m,height=324,width=576))
        return self

    def __exit__(self,*args):
        self.ctx.close()

    def pose(self,i):
        mj.mj_setState(self.m,self.d,self.states[i],FLAGS)
        mj.mj_forward(self.m,self.d)

    def frame(self,renderer,cam):
        renderer.update_scene(self.d,camera=cam,scene_option=self.opt)
        sc=renderer.scene
        sc.flags[mj.mjtRndFlag.mjRND_HAZE]=0
        sc.flags[mj.mjtRndFlag.mjRND_REFLECTION]=0
        sc.flags[mj.mjtRndFlag.mjRND_FOG]=1
        return Image.fromarray(renderer.render())

    def event(self,i):
        r=self.rows[i]
        labels=[]
        if r.get("camera_fault")=="True":
            labels.append("Yellow tip hidden" if self.hidden_tip else "Tote hidden")
        if abs(float(r.get("push_y_n") or 0))>.01:labels.append(f'Push {float(r["push_y_n"]):+.0f} N')
        if r.get("arm_delay_active")=="True":labels.append("Right arm delayed")
        if labels:return "  +  ".join(labels),ALERT
        if r["action"]=="Protected stop":return "Protected stop",RED
        if self.summary["first_contact"] and self.t[i]>=self.summary["first_contact"]["time_s"]:
            return "Obstacle contact recorded",RED
        if int(r["step"])>=5 and r.get("box_visible")=="False":return "Tote out of view",ALERT
        if self.t[i]<1.45:return "Random start poses",MINT
        if self.summary.get("shuttle_started_s") and self.t[i]>=self.summary["shuttle_started_s"]:
            return "Moving rack and probes",MINT
        return "Moving probes",MINT

    def panel(self,i,speed=1):
        self.pose(i)
        r=self.rows[i]
        step=int(r["step"])
        t=self.t[i]
        im=Image.new("RGB",(W,H),DARK)
        d=ImageDraw.Draw(im)
        im.paste(self.frame(self.big,"wide"),(24,92))
        im.paste(self.frame(self.small,"pack_detail"),(1320,126))
        im.paste(self.frame(self.small,"tray_detail"),(1320,488))
        caption(d,26,45,"ALOHA",35,MINT,True)
        caption(d,180,46,"Packing and transfer",32,INK,True)
        caption(d,645,47,f'Seed {self.summary["seed"]}',24,PALE,mono=True,bound=242)
        caption(d,938,46,f'Playback {speed:.1f}x',26,INK,True,bound=290)
        caption(d,1322,45,f'{t:05.2f} / {self.t[-1]:05.2f} s',26,INK,mono=True)
        caption(d,1896,45,"MuJoCo",23,PALE,True,anchor="rm")
        caption(d,1321,106,"Overhead",21,PALE,True)
        caption(d,1321,468,"Rear view",21,PALE,True)
        for j in [92,812]:
            d.line([(24,j),(1304,j)],fill="#405467",width=1)
        # The live injection flag follows the exact frame. The guard column
        # also reports interventions in the last 0.7 s for readability.
        event,colour=self.event(i)
        caption(d,30,853,f'{step:02d}    {STEPS[step-1]}',34,INK,True,bound=445)
        mode=r["action"]
        if mode=="Carry and avoid": mode=r["mode"].capitalize()
        if mode=="Complete":mode="Monitoring after withdrawal"
        if self.summary["success"] and i==len(self.rows)-1:mode="All checks passed"
        failed_part=(r["action"]=="Complete" and self.summary["checks"]["docked"]
                     and not self.summary["checks"]["retained"])
        if failed_part and self.t[-1]-t<1.5:
            mode="Docked but part out of tolerance"
        caption(d,30,904,mode,25,RED if mode=="Protected stop" or failed_part else PALE,bound=430)
        caption(d,497,851,"Uncertainty event",21,PALE,True)
        caption(d,497,902,event,27,colour,True,bound=382)
        caption(d,911,851,"Guard in last 0.7 s",21,PALE,True)
        recent=[x for x in self.guard if 0<=t-float(x["time_s"])<.7]
        status="Active" if r["safety_active"]=="True" else "Monitoring"
        if recent:status=recent[-1]["action"].replace("-"," ").capitalize()
        if self.meta.get("config",{}).get("profile")=="ignore":status="Probe tracking off"
        caption(d,911,902,status,25,ALERT if recent or status!="Monitoring" else INK,True,bound=292)
        if step==1: metric,val="Lid travel",f'{max(0.,float(r["lid_mm"])):.1f} mm'
        elif step==2: metric,val="Part to pocket in XY",f'{float(r["pocket_xy_mm"]):.1f} mm'
        elif step==3: metric,val="Lid gap",f'{abs(float(r["lid_mm"])):.1f} mm'
        elif step==4:metric,val="Latch travel",f'{max(0.,float(r["bolt_mm"])):.1f} mm'
        elif step==5:metric,val="Tote base height",f'{1000*float(r["tote_z"]):.1f} mm'
        elif step==6:metric,val="Probe clearance",f'{float(r["clearance_mm"]):.1f} mm'
        else:metric,val="Tote to rack in XY",f'{float(r["tray_xy_mm"]):.1f} mm'
        caption(d,1245,851,metric,21,PALE,True,bound=252)
        caption(d,1245,902,val,27,INK,mono=True)
        caption(d,1549,851,"Left / right tool error",21,PALE,True,bound=338)
        caption(d,1549,902,f'{float(r["left_err_mm"]):.1f} / {float(r["right_err_mm"]):.1f} mm',
                27,INK,mono=True,bound=340)
        span=(W-48)/7.
        for number,name in enumerate(NAV,1):
            left=round(24+span*(number-1))
            current=step==number
            col=MINT if current else (INK if number<step else PALE)
            d.line((left,960,round(left+span-7),960),fill=MINT if current else ("#418580" if number<step else "#345060"),width=6 if current else 3)
            caption(d,left+2,1003,f'{number}  {name}',23,col,current,bound=int(span-12))
        caption(d,25,1051,"Fixed display cameras   /   Distances and errors are logged for evaluation",20,PALE,bound=1300)
        fault=bool(r.get("camera_fault")=="True" or r.get("arm_delay_active")=="True" or abs(float(r.get("push_y_n") or 0))>.01)
        caption(d,1895,1051,"Fault injection ON" if fault else "Fault injection OFF",20,ALERT if fault else PALE,anchor="rm")
        return im

    def snapshots(self,folder):
        folder=Path(folder)
        folder.mkdir(parents=True,exist_ok=True)
        rows=[]
        cams=[([-.211,-.585,.578],[0.,-.192,.098],33.),
              ([-.21,-.71,.502],[-.136,-.198,.134],37.),
              ([.206,-.646,.585],[.015,-.192,.099],33.),
              ([.057,-.594,.268],[0.,-.220,.104],32.),
              ([.14,-.995,.591],[0.,-.138,.176],35.),
              ([-.58,.87,.61],[0.,0.,.163],35.),
              ([.226,.825,.62],[0.,.133,.17],34.),
              ([.32,.933,.536],[0.,.11,.135],34.)]
        for index,((action,fraction),cfg) in enumerate(zip(SHOTS,cams,strict=True),1):
            i=sample_at(self.rows,action,fraction)
            self.setcam("feed_detail",*cfg)
            self.pose(i)
            image=self.frame(self.big,"feed_detail")
            path=folder/f"key_{index:02d}.png"
            image.save(path)
            rows.append(dict(index=i,step=int(self.rows[i]["step"]),time_s=self.t[i],action=action,
                             filename=path.name,sha256=digest(path)))
        save_json(folder/"snapshots.json",dict(seed=self.summary["seed"],frames=rows))
        return rows


def encode(f,path,speed=1.,preview=False):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    speed=float(speed)
    if preview:
        samples=[.8,3.9,11.2,18,24.5,32.8,37.92,44.9,f.t[-1]]
        for t in sorted(set(np.minimum(f.t[-1],samples))):
            i=int(np.argmin(abs(f.t-t)))
            f.panel(i,speed).save(path.parent/(path.stem+f"_{i:04d}.jpg"),quality=93)
        return
    temp=path.with_suffix(".incomplete.mp4")
    if path.exists() or temp.exists():
        raise FileExistsError(path)
    start=time.perf_counter()
    proc=movie_stream(temp,W,H,round(30*speed))
    try:
        for i in range(len(f.states)):
            picture=f.panel(i,speed)
            proc.stdin.write(picture.tobytes())
            if i%240==0:
                print(path.name,i,len(f.states),round(time.perf_counter()-start,1),flush=True)
    finally:
        proc.stdin.close()
        if proc.wait()!=0:
            raise RuntimeError("Video stream failed")
    cap=cv2.VideoCapture(str(temp))
    count=0
    fps=cap.get(cv2.CAP_PROP_FPS)
    while True:
        ok,frame=cap.read()
        if not ok:break
        assert frame.shape[:2]==(H,W)
        count+=1
    cap.release()
    assert count==len(f.states) and abs(fps-30*speed)<.001
    temp.rename(path)
    record=dict(trial=f.summary["trial"],seed=f.summary["seed"],group=f.folder.parent.name,
                success=f.summary["success"],playback=speed,sim_duration_s=f.summary["sim_time_s"],
                fps=fps,width=W,height=H,frames=count,decoded=count,duration_s=count/fps,
                source_index_first=0,source_index_last=count-1,source_index_step=1,
                display="Three fixed spectator cameras, native MuJoCo, single uninterrupted simulation.",
                video_sha256=digest(path),
                source_hashes={n:digest(f.folder/n) for n in ("states.npz","frames.csv","summary.json","safety.csv","contacts.csv")})
    save_json(path.with_suffix(".json"),record)
    print("Verified",path.name,count,fps,flush=True)


def render(folder,path,speed=1.,preview=False,shots=None):
    with Review(folder) as f:
        if shots and f.summary["success"]:
            f.snapshots(shots)
        encode(f,path,speed,preview)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("movie",type=Path)
    p.add_argument("--speed",type=int,choices=(1,2,3,4),default=1)
    p.add_argument("--preview",action="store_true")
    p.add_argument("--shots",type=Path)
    a=p.parse_args()
    render(a.source,a.movie,a.speed,a.preview,a.shots)

