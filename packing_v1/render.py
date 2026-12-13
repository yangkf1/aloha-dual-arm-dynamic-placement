"""Render a continuous demonstration from the exact 30 Hz trial states."""
from .bridge import replay, experiment_for
from .scene import make_model, clip_for
from .evidence import FLAGS
from pathlib import Path
import argparse
import csv
from functools import lru_cache
import json
import os
import subprocess
import numpy as np
import mujoco as mj
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg

W,H = 1600,900
MW,MH = 1152,648
SW,SH = 384,216
BG = "#0c1823"
FG = "#f1f5f8"
DIM = "#a4b7c7"
ACCENT = "#58e1c2"
ALERT = "#ffb15e"
LABELS = ["", "推开滑盖", "夹取装箱", "合上滑盖", "插销锁紧", "双臂抬箱", "动态避障", "随动放置"]
EN = ["", "Open hatch", "Load part", "Close hatch", "Lock hatch", "Lift tote", "Avoid obstacles", "Dock & release"]
CASE_ZH = ["", "掀开箱盖", "夹取装箱", "合上箱盖", "双扣锁紧", "双臂抬箱", "动态避障", "随动放置"]
CASE_EN = ["", "Open lid", "Load part", "Close lid", "Latch both sides", "Lift case", "Avoid probes", "Dock & release"]
A_ZH = ["", "推开滑盖", "夹取装箱", "合上滑盖", "按锁固定", "双臂抬箱", "动态避障", "随动放置"]
A_EN = ["", "Slide open", "Load part", "Slide closed", "Press lock", "Lift tote", "Avoid obstacles", "Dock & release"]


@lru_cache(None)
def font(size, bold=False, latin=False):
    home=Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"
    choices = [home/(("segoeuib.ttf" if bold else "segoeui.ttf") if latin else ("msyhbd.ttc" if bold else "msyh.ttc")),
               Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
               Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")]
    return ImageFont.truetype(str(next(p for p in choices if p.is_file())),size)


def look(m, name, eye, target):
    index = m.camera(name).id
    z = eye-target
    z /= np.linalg.norm(z)
    x = np.cross([0.,0.,1.],z)
    x /= np.linalg.norm(x)
    rot = np.column_stack((x,np.cross(z,x),z))
    m.cam_pos[index] = eye
    mj.mju_mat2Quat(m.cam_quat[index],rot.ravel())


def xyz(row,key):
    return np.array([float(row[key+"_"+v]) for v in "xyz"])


class Film:
    def __init__(self,folder):
        self.folder=Path(folder)
        self.summary=json.loads((self.folder/"summary.json").read_text(encoding="utf8"))
        with (self.folder/"frames.csv").open(encoding="utf8",newline="") as f:
            self.rows=list(csv.DictReader(f))
        with np.load(self.folder/"states.npz") as a:
            self.states=a["states"]
        if len(self.states)!=len(self.rows):
            raise ValueError("Trace and state counts do not match")
        clip=clip_for(self.summary["seed"],self.summary["trial"])
        self.rugged = self.summary.get("rugged",False)
        self.flat = self.summary.get("flat",False)
        self.free = self.summary.get("original_balls",False)
        self.m=make_model(replay.scenario_obstacles(experiment_for(clip).scene),rail=self.summary.get("rail",False),
                          workcell=self.summary.get("workcell",False),rugged=self.rugged,flat=self.flat,
                          original_balls=self.summary.get("original_balls",False),
                          grip_drop=self.summary.get("grip_drop_m",0.),bench=self.summary.get("bench",False),
                          alloy=self.summary.get("alloy",False),
                          uprights=self.summary.get("alloy",False) and self.summary.get("uprights",True))
        self.d=mj.MjData(self.m)
        self.opt=mj.MjvOption()
        self.opt.sitegroup[:]=0
        self.opt.geomgroup[3]=0
        self.m.light_diffuse[:]*=.46 if self.flat else (.54 if self.rugged else .68)
        self.m.light_specular[:]*=.38 if self.flat else (.50 if self.rugged else .60)
        if self.flat:
            self.m.vis.headlight.ambient[:]=.58
            self.m.vis.headlight.diffuse[:]=.46
        if self.rugged:
            self.m.vis.headlight.ambient[:] = .62
            self.m.vis.headlight.diffuse[:] = .46
        self.m.cam_fovy[self.m.camera("wide").id]=37.
        self.m.cam_fovy[self.m.camera("pack_detail").id]=38.
        self.shots=self.path()

    def path(self):
        # Smooth editorial camera movement only. Each rendered pose comes from
        # one recorded simulation timestamp, in sequence.
        shots=[]
        for r in self.rows:
            t=float(r["time_s"])
            s=int(r["step"])
            tote=xyz(r,"tote")
            part=xyz(r,"part")
            focus=np.array([0.,-.023,.155])
            offset=np.array([.12,-1.15,.645])
            if self.flat and s in (1,3):
                focus=tote+[.014,0.,.112]
                offset=np.array([.106,-.356,.278])
            elif self.flat and s==4:
                focus=tote+[0.,-.052,.114]
                offset=np.array([-.124,-.296,.109])
            elif self.rugged and s in (1,3) and r["action"] not in ("Survey","Inspect hinge"):
                focus=tote+[.015,-.012,.139]
                offset=np.array([.144,-.430,.303])
            elif self.rugged and s==4:
                if r["action"] not in ("Reorient above workbench","Verify both clasps"):
                    focus=tote+[0.,-.05,.117]
                    offset=np.array([.044,-.375,.152])
            elif not self.rugged and s in (1,3,4) and t>.8 and "Verify interlock" not in r["action"]:
                focus=tote+[0.,-.012,.119]
                offset=np.array([-.155,-.34,.335])
                if s==4:
                    focus=tote+[.006,-.031,.135]
                    offset=np.array([-.135,-.243,.247])
            elif s==2:
                focus=.78*part+.22*(tote+[0.,0.,.095])+[0.,0.,.033]
                offset=np.array([.135,-.384,.216])
                if self.rugged or self.flat:
                    focus=.65*part+.35*(tote+[0.,-.022,.117])+[0.,0.,.03]
                    offset=np.array([.097,-.40,.315])
            elif self.flat and s in (5,6,7):
                focus=.50*tote+.50*np.array([0.,.032,.133])+[0.,0.,.028]
                offset=np.array([0.,-.972,.765])
                if s==7:
                    focus=tote+[0.,0.,.064]
                    offset=np.array([0.,-.755,.522])
            elif s==6 and self.rugged:
                focus=.50*tote+.50*np.array([0.,.032,.133])+[0.,0.,.017]
                offset=np.array([.31,-1.00,.621])
            elif s==7:
                focus=tote+[0,0,.082]
                offset=np.array([.08,-.74,.44])
            if s<5:
                second=np.r_[[.12,-1.13,.77],[0.,-.044,.147]]
            elif self.flat:
                second=np.r_[[0.,.004,1.29],[0.,.005,.080]]
            elif self.summary.get("workcell"):
                second=np.r_[[0.,.049,.991],[0.,.050,.080]]
            else:
                second=np.r_[tote+[.001,-.066,.581],tote+[0.,0.,.11]]
            shots.append(np.r_[focus+offset,focus,second])
        a=np.array(shots)
        kernel=np.hanning(55)
        kernel/=kernel.sum()
        return np.stack([np.convolve(np.pad(col,27,mode='edge'),kernel,mode='valid') for col in a.T],axis=1)

    def __enter__(self):
        self.main=mj.Renderer(self.m,height=MH,width=MW)
        self.small=mj.Renderer(self.m,height=SH,width=SW)
        return self

    def __exit__(self,*args):
        self.main.close()
        self.small.close()

    def frame(self,i,speed=2):
        m,d,r=self.m,self.d,self.rows[i]
        mj.mj_setState(m,d,self.states[i],FLAGS)
        if abs(d.time-float(r["time_s"]))>.001:
            raise RuntimeError("Timestamp mismatch")
        a,b,c,e=self.shots[i].reshape(4,3)
        look(m,"wide",a,b)
        look(m,"pack_detail",c,e)
        mj.mj_forward(m,d)
        base=Image.new("RGB",(W,H),BG)
        for renderer,name,pos in [(self.main,"wide",(20,90)),(self.small,"pack_detail",(1196,90))]:
            renderer.update_scene(d,camera=name,scene_option=self.opt)
            base.paste(Image.fromarray(renderer.render()),pos)
        if speed is not None:
            self.overlay(base,r,speed,i)
        return base

    def overlay(self,frame,r,speed,index):
        pen=ImageDraw.Draw(frame)
        def txt(x,y,label,size,color=FG,bold=False,latin=False,anchor="lm"):
            pen.text((x,y),label,font=font(size,bold,latin),fill=color,anchor=anchor)
        step=int(r['step'])
        t=float(r['time_s'])
        s=self.summary
        txt(25,42,"ALOHA",34,ACCENT,True,True)
        title="A 款滑盖箱 · 双臂装箱与导轨交接" if self.flat else ("双臂装箱与导轨交接" if self.rugged else "双臂装箱与动态发运")
        if self.free:
            title = "A 款滑盖箱 · 双臂装箱与动态避障"
        if s.get("bench"):
            title = "动态避障测试台 · 双臂装箱与转运"
        if self.flat and s.get("transfer_start_s") is None:
            title = "A 款滑盖箱 · 装箱近景"
        txt(178,42,title,31,FG,True)
        txt(1172,42,f"SEED  {s['seed']}     /     {speed:.1f}×",23,DIM,True,True,"rm")
        txt(1196,42,"MuJoCo",25,DIM,True,True)
        txt(1574,42,f"{t:05.2f}  /  {s['sim_time_s']:.2f} s",23,FG,True,True,"rm")
        pen.rectangle([20,738,1171,742],fill="#253f51")
        pen.rectangle([20,738,20+int(1151*(index+1)/len(self.rows)),742],fill=ACCENT)
        txt(1196,344,"视觉与仿真测量" if self.free and step>=5 else "仿真测量",23,FG,True)
        txt(1580,344,"RGB-D" if self.free and step>=5 else "SIMULATION",18,DIM,True,True,"rm")
        metrics=[("盖板行程",max(0.,float(r.get("lid_mm",0)))),("插销行程",max(0.,float(r.get("bolt_mm",0)))),
                 ("工件高度",float(r["part_z"])*1000),("障碍净距",float(r["clearance_mm"])),
                 ("箱托平面误差",float(r["tray_xy_mm"]))]
        if self.rugged:
            metrics[0] = ("箱盖角度",f"{max(0.,float(r['lid_deg'])):.1f}°")
            metrics[1] = ("左扣 / 右扣",f"{max(0.,float(r['left_clasp_deg'])):.1f}°  /  {max(0.,float(r['right_clasp_deg'])):.1f}°")
        if s.get("workcell") and step>=5:
            metrics[2] = ("托盘横向位置",1000*float(r["rack_x"]))
        if self.flat:
            metrics[1] = ("前锁行程",metrics[1][1])
        if self.free and step>=5:
            metrics[0] = ("黄球高度 · 视觉",1000*float(r["yellow_seen_z"]) if r.get("yellow_seen_z") else "暂未检出")
            metrics[1] = ("箱底高度",1000*(float(r["tote_z"])-.004))
            if s.get("alloy"):
                table=self.m.geom("bench_table_0")
                surface=table.pos[2]+table.size[2]
                metrics[1]=("箱底离桌高度",max(0.,1000*(float(r["tote_z"])-.004-surface)))
        if self.flat and step<5:
            arm = "left" if step==2 else "right"
            metrics[4] = ("左爪跟踪误差" if step==2 else "右爪跟踪误差",float(r[arm+"_err_mm"]))
        for j,(key,value) in enumerate(metrics):
            y=400+j*52
            pen.line([1196,y-26,1580,y-26],fill="#293d4e",width=1)
            txt(1197,y,key,21,DIM)
            txt(1579,y,value if isinstance(value,str) else f"{value:.1f} mm",24,FG,True,value!="暂未检出","rm")
        guard=r["safety_active"]=="True"
        fault=r.get("camera_fault")=="True"
        warn=guard or fault or int(r["contact_steps"])>0 or r["action"]=="Protected stop"
        label="动态障碍与移动托盘"
        if self.rugged and step<5:
            label = ("","右爪沿铰链开盖","左爪夹取工件","右爪沿铰链合盖","双爪压合前扣")[step]
        elif self.flat and step<5:
            label = ("","右爪推开整片盖板","左爪夹取工件","右爪推回盖板","右爪按下前锁")[step]
        elif s.get("workcell"):
            label = "托盘待机" if t<(s.get("shuttle_started_s") or np.inf) else "沿桌边横移接货"
        if self.free and step==5:
            label = {"Observe":"视觉定位箱体","Move to pregrasp":"同步转腕接近",
                     "Align to visual handles":"对准两侧把手","Confirm grasp from motors":"确认夹持",
                     "Lift":"抬箱 · 托盘启动"}.get(r["action"],label)
        if self.free and step==6:
            label = {"direct":"滚动规划 · 向前","rise":"滚动规划 · 抬高",
                     "left":"滚动规划 · 左移","right":"滚动规划 · 右移",
                     "rise-left":"滚动规划 · 左上","rise-right":"滚动规划 · 右上"}.get(r["mode"],"滚动规划 · 动态避障")
        if int(r["contact_steps"]):label="已发生障碍接触"
        elif fault:label="视觉短暂丢失"
        elif guard:label="避障保护介入"
        elif r["action"]=="Protected stop": label="保护停机"
        elif r["mode"]=="wait for descent": label="等待升降杆下降"
        elif r["mode"]=="cross rail": label="越过导轨障碍"
        elif r["action"]=="Complete" and s["success"]:label="放置完成 · 无障碍接触"
        color=ALERT if warn else ACCENT
        pen.rectangle([1196,658,1201,737],fill=color)
        txt(1217,677,label,22,color,True)
        txt(1217,720,f"障碍接触步数    {r['contact_steps']}",19,DIM)
        for n in range(1,8):
            x=22+(n-1)*224
            active=n==step
            color=ACCENT if n<=step else "#526b7e"
            pen.rectangle([x,772,x+208,776],fill=color)
            txt(x,814,f"{n:02}",21,color,True,True)
            txt(x+44,814,(A_ZH if self.flat else CASE_ZH if self.rugged else LABELS)[n],25,ACCENT if active else FG if n<step else DIM,True)
            txt(x,857,(A_EN if self.flat else CASE_EN if self.rugged else EN)[n],20,FG if active else DIM,False,True)


def render(folder, dest, speeds=(2,)):
    dest=Path(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with Film(folder) as film:
        encoders={}
        try:
            for speed in speeds:
                path=dest.with_name(dest.name+f"_{speed}x.mp4")
                command=[imageio_ffmpeg.get_ffmpeg_exe(),"-y","-loglevel","error","-nostdin",
                         "-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}","-r","30","-i","-",
                         "-an","-c:v","libx264","-threads","4","-crf","18","-preset","veryfast",
                         "-pix_fmt","yuv420p","-movflags","+faststart",str(path)]
                encoders[speed]=subprocess.Popen(command,stdin=subprocess.PIPE)
            for i in range(len(film.rows)):
                needed=[speed for speed in speeds if i%speed==0]
                if not needed:
                    continue
                img=film.frame(i,None)
                for speed in needed:
                    out=img.copy() if speed!=needed[-1] else img
                    film.overlay(out,film.rows[i],speed,i)
                    encoders[speed].stdin.write(out.tobytes())
                if i%300==0:
                    print(f"Frame {i}/{len(film.rows)}",flush=True)
        finally:
            for proc in encoders.values():
                proc.stdin.close()
            if any(code!=0 for code in [p.wait() for p in encoders.values()]):
                raise RuntimeError("Video encoding failed")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("dest",type=Path)
    parser.add_argument("--speeds",type=int,nargs="+",choices=(1,2),default=[2])
    args=parser.parse_args()
    render(args.folder,args.dest,tuple(dict.fromkeys(args.speeds)))

