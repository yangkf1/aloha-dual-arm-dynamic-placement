"""Render synchronised comparisons from recorded simulation states only.

Step 5 compares the two approaches at the same initial pose. Step 6 compares
the crossing policies with a common approach and identical obstacle motions.
The shorter take freezes on its final frame and is labelled as such.
"""
from .render import Film,look,font,FLAGS
from .evidence import save_json
from pathlib import Path
from PIL import Image,ImageDraw
import argparse
import json
import subprocess
import numpy as np
import mujoco as mj
import imageio_ffmpeg

W,H = 1600,1000
CW,CH = 884,420
TEXT,SOFT,BG,PLANE = "#eff5f7","#a9bdca","#0b1722","#132737"
CYAN,AMBER = "#53e5c1","#ffa864"
NAMES = {"Observe":"重新定位","Move to pregrasp":"转腕接近","Descend outside box":"垂直下降",
         "Align to visual handles":"对准把手","Confirm grasp from motors":"确认夹持","Lift":"双臂抬升"}
PHASE = {"raise to clearance":"调整高度","wait for descent":"等待黄球下降","cross rail":"越过导轨",
         "brake":"减速制动","direct":"向目标推进","rise":"抬高","side insertion":"开始搬运",
         "safety-hold":"安全停留"}


def field(rows,name):
    return np.array([float(r[name]) for r in rows])


def array(rows,name):
    return np.column_stack([field(rows,name+"_"+a) for a in "xyz"])


def length(x):
    return np.r_[0.,np.cumsum(np.linalg.norm(np.diff(x,axis=0),axis=1))]


def txt(draw,x,y,label,size=23,color=TEXT,heavy=False,anchor="lm"):
    draw.text((x,y),label,font=font(size,heavy),fill=color,anchor=anchor)


class Take:
    def __init__(self,path,step):
        film = self.film = Film(path)
        self.step = step
        ids = [i for i,r in enumerate(film.rows) if int(r["step"])==step]
        if not ids:
            raise ValueError("Trial does not contain the requested step")
        self.start = min(ids)
        self.rows = film.rows[min(ids):max(ids)+1]
        self.count = len(self.rows)
        self.left,self.right = (array(self.rows,s+"_ee") for s in ("left","right"))
        self.l,self.r = length(self.left),length(self.right)
        self.box = array(self.rows,"tote")
        self.distance = length(self.box)
        self.seed = film.summary["seed"]
        self.old = (film.summary.get("entry","joint")=="joint" if step==5 else
                    film.summary.get("planner")=="docking")
        if step==5:
            self.label = "原关节路径" if self.old else "新侧向路径"
        else:
            self.label = "滚动选路" if self.old else "等待下降"
        self.hue = AMBER if self.old else CYAN
        self.min_gap = np.minimum.accumulate(field(self.rows,"clearance_mm"))
        self.time = field(self.rows,"time_s")
        self.cached = None
        m = film.m
        if step==5:
            look(m,"wide",np.array([.0,-.982,.74]),np.array([0.,-.175,.21]))
            m.cam_fovy[m.camera("wide").id]=34.
        else:
            look(m,"wide",np.array([.34,-.952,.687]),np.array([0.,.012,.191]))
            m.cam_fovy[m.camera("wide").id]=33.
        self.renderer = mj.Renderer(m,height=CH,width=CW)

    def describe(self):
        return dict(seed=self.seed,step=self.step,name=self.label,seconds=self.count/30.,
                    left_m=self.l[-1],right_m=self.r[-1],total_m=self.l[-1]+self.r[-1],
                    frontmost_y_m=min(self.left[:,1].min(),self.right[:,1].min()),
                    tote_path_m=self.distance[-1],minimum_mm=self.min_gap[-1],
                    final_success=self.film.summary["success"])

    def draw(self,out,draw,y,frame):
        f = self.film
        ended = frame>=self.count
        i = min(frame,self.count-1)
        row = self.rows[i]
        if not ended or self.cached is None:
            mj.mj_setState(f.m,f.d,f.states[self.start+i],FLAGS)
            mj.mj_forward(f.m,f.d)
            self.renderer.update_scene(f.d,camera="wide",scene_option=f.opt)
            self.cached = Image.fromarray(self.renderer.render())
        out.paste(self.cached,(23,y))
        draw.rectangle((23,y,27,y+CH-1),fill=self.hue)
        draw.rectangle((924,y,W-23,y+CH-1),fill=PLANE)
        txt(draw,948,y+33,self.label,27,self.hue,True)
        phase=NAMES.get(row["action"],row["action"]) if self.step==5 else PHASE.get(row["mode"],"滚动避障")
        if row["safety_active"]=="True":
            phase="保护介入"
        if ended:
            phase="本段已结束 · 定格"
        txt(draw,1548,y+34,phase,20,SOFT,False,"rm")
        if self.step==5:
            txt(draw,948,y+76,f"两爪总路程   {self.l[i]+self.r[i]:.2f} m",22)
            txt(draw,1548,y+76,f"{min((frame+1)/30,self.count/30):.2f}  /  {self.count/30:.2f} s",21,TEXT,True,"rm")
            self.map(draw,y,i)
        else:
            txt(draw,948,y+76,f"箱体路程   {self.distance[i]:.2f} m",22)
            txt(draw,1548,y+76,f"最小净距   {self.min_gap[i]:.1f} mm",21,TEXT,True,"rm")
            self.profile(draw,y,i)

    def map(self,draw,y,i):
        def project(p):
            return (round(1251+716*p[0]),round(y+65-716*p[1]))
        base = self.film.d.body("tote")
        yaw = np.arctan2(base.xmat[3],base.xmat[0])
        rot = np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
        def rect(cx,w,h,c):
            corners = [project(self.box[i,:2]+rot @ [cx+sx*w,sy*h]) for sx,sy in ((1,1),(-1,1),(-1,-1),(1,-1))]
            draw.polygon(corners,fill=c,outline="#82a8bd",width=2)
        for j in (-1,1):
            rect(.126*j,.024,.043,PLANE)
        rect(0,.105,.070,"#254557")
        for j in range(947,1554,13):
            draw.line([j,y+330,j+6,y+330],fill="#718ba0",width=2)
        txt(draw,1250,y+348,"桌子前沿",16,SOFT,False,"mm")
        for pts,color in [(self.left,CYAN),(self.right,AMBER)]:
            xy = [project(p) for p in pts[:i+1]]
            if len(xy)>1:
                draw.line(xy,fill=color,width=4,joint="curve")
            for k in [0,-1]:
                x0,y0 = xy[k]
                draw.ellipse((x0-6,y0-6,x0+6,y0+6),fill=color if k==-1 else PLANE,outline=color,width=2)
        txt(draw,948,y+393,f"左爪  {self.l[i]*100:.1f} cm",19,CYAN,True)
        txt(draw,1250,y+393,"俯视轨迹",17,SOFT,False,"mm")
        txt(draw,1548,y+393,f"右爪  {self.r[i]*100:.1f} cm",19,AMBER,True,"rm")

    def profile(self,draw,y,i):
        x0,x1,y0,y1 = 961,1545,y+126,y+339
        for v in (0,.1,.2,.3,.4):
            y2=round(y1-(y1-y0)*v/.4)
            draw.line((x0,y2,x1,y2),fill="#305062")
        for series,color in ((self.shared_z,AMBER),(self.box[:,2]-.004,CYAN)):
            xy = [(x0+round((x1-x0)*k/self.longest),y1-round((y1-y0)*v/.4))
                  for k,v in enumerate(series[:i+1])]
            if len(xy)>1:
                draw.line(xy,fill=color,width=3)
            x2,y2=xy[-1]
            draw.ellipse((x2-4,y2-4,x2+4,y2+4),fill=color)
        txt(draw,952,y+378,"黄球顶部",18,AMBER,True)
        txt(draw,1097,y+378,"箱底",18,CYAN,True)
        txt(draw,1548,y+379,f"{(i+1)/30:.2f}  /  {self.count/30:.2f} s",20,TEXT,True,"rm")


def render(a,b,out,step):
    takes = [Take(p,step) for p in (a,b)]
    longest = max(t.count for t in takes)
    if takes[0].seed!=takes[1].seed or max(abs(takes[0].box[0]-takes[1].box[0]))>.0005:
        raise ValueError("Choose a matched pair of trials")
    if step==6:
        n = min(t.count for t in takes)
        for name in ["cart","cart_b","cart_c","rack","tote"]:
            values = [array(t.rows,name) for t in takes]
            keep = n if name!="tote" else 1
            np.testing.assert_allclose(values[0][:keep],values[1][:keep],atol=.0001 if name=="rack" else .000001)
        for take in takes:
            take.shared_z = field(take.rows,"cart_c_z")+.020
            take.longest = longest
    out.parent.mkdir(exist_ok=True,parents=True)
    command = [imageio_ffmpeg.get_ffmpeg_exe(),"-y","-loglevel","error","-nostdin","-f","rawvideo",
               "-pix_fmt","rgb24","-s",f"{W}x{H}","-r","30","-i","-","-an","-c:v","libx264",
               "-threads","3","-crf","18","-preset","veryfast","-pix_fmt","yuv420p","-movflags","+faststart",str(out)]
    encoder = subprocess.Popen(command,stdin=subprocess.PIPE)
    preview = max(t.count for t in takes)//2 if step==6 else int(3.10*30)
    try:
        for i in range(longest+18):
            out_img = Image.new("RGB",(W,H),BG)
            draw = ImageDraw.Draw(out_img)
            title = "转腕与抬箱" if step==5 else "动态避障"
            txt(draw,25,45,f"第 {step} 步    /    {title}",32,TEXT,True)
            txt(draw,1572,46,f"同一起点     ·     SEED {takes[0].seed}     ·     原速   {min(i,longest)/30:05.2f} s",23,SOFT,False,"rm")
            for take,y in zip(takes,(89,528)):
                take.draw(out_img,draw,y,i)
            note = ("右图显示夹爪中心的水平投影，路程按三维位置累计。空心点为起点，实心点为当前位置。" if step==5
                    else "两轮使用相同的第 5 步、托盘和球轨迹。右图是黄球顶部与箱底的高度，水平距离也影响碰撞风险。")
            txt(draw,24,974,note,18,SOFT)
            if i==preview:
                out_img.save(out.with_suffix(".png"))
            encoder.stdin.write(out_img.tobytes())
    finally:
        for take in takes:
            take.renderer.close()
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Video encoding failed")
    save_json(out.with_suffix(".json"),[t.describe() for t in takes])
    print(out,longest+18,"frames")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("a",type=Path)
    p.add_argument("b",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--step",type=int,choices=[5,6],required=True)
    a=p.parse_args()
    render(a.a,a.b,a.out,a.step)
