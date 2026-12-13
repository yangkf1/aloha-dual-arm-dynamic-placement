"""Show the two planar pucks and one ram in a fixed oblique and top view."""
import argparse
from pathlib import Path
import subprocess
import imageio_ffmpeg
from PIL import Image, ImageDraw
import numpy as np
import mujoco as mj
from .render import Film, FLAGS, font, look, xyz, BG, FG, DIM, ACCENT


def film(folder,destination,start=0.,duration=13.):
    src=Film(folder)
    if not src.summary.get("bench"):
        raise ValueError("Use a trial with the physical test bench.")
    m,d=src.m,src.d
    frames=[i for i,r in enumerate(src.rows) if start<=float(r["time_s"])<start+duration]
    if not frames:
        raise ValueError("Selected interval is empty.")
    # Looking back from the receiver keeps the stems visible above the box.
    look(m,"wide",np.array([.185,.749,.487]),np.array([.002,-.010,.154]))
    m.cam_fovy[m.camera("wide").id]=34.
    look(m,"pack_detail",np.array([.006,.0001,1.20]),np.array([.006,0.,.115]))
    m.cam_fovy[m.camera("pack_detail").id]=21.
    command=[imageio_ffmpeg.get_ffmpeg_exe(),"-y","-loglevel","error","-nostdin",
             "-f","rawvideo","-pix_fmt","rgb24","-s","1600x900","-r","30","-i","-",
             "-an","-c:v","libx264","-threads","3","-crf","17","-preset","veryfast",
             "-pix_fmt","yuv420p","-movflags","+faststart",str(destination)]
    objects=(("cart_b","红色固定高度探头","XY","#ff7c77"),("cart","紫色偏置探头","XY","#f79aec"),
             ("cart_c","黄色升降探头","XYZ","#ffdc61"))
    with mj.Renderer(m,height=704,width=1088) as main,mj.Renderer(m,height=352,width=444) as top:
        proc=subprocess.Popen(command,stdin=subprocess.PIPE)
        try:
            for frame,i in enumerate(frames):
                row=src.rows[i]
                mj.mj_setState(m,d,src.states[i],FLAGS)
                mj.mj_forward(m,d)
                out=Image.new("RGB",(1600,900),BG)
                for renderer,key,p in [(main,"wide",(22,105)),(top,"pack_detail",(1134,105))]:
                    renderer.update_scene(d,camera=key,scene_option=src.opt)
                    out.paste(Image.fromarray(renderer.render()),p)
                pen=ImageDraw.Draw(out)
                def text(x,y,s,size,c=FG,b=False,latin=False,anchor="lm"):
                    pen.text((x,y),s,font=font(size,b,latin),fill=c,anchor=anchor)
                text(23,51,"动态避障测试台",35,FG,True)
                text(316,55,"两套平面滑台和一套带升降杆的滑台",23,DIM)
                text(1135,55,"俯视",24,FG,True)
                text(1577,55,f"{d.time:05.2f}  s    /    1.0×",24,ACCENT,True,True,"rm")
                for j,(key,label,axis,col) in enumerate(objects):
                    x,y,z=1000*xyz(row,key)
                    h=500+112*j
                    pen.ellipse([1137,h-8,1153,h+8],fill=col)
                    text(1169,h,label,24,FG,True)
                    text(1577,h,axis,21,col,True,True,"rm")
                    for k,(letter,value) in enumerate(zip("XYZ",(x,y,z))):
                        q=1136+151*k
                        text(q,h+44,letter,19,DIM,True,True)
                        text(q+126,h+44,f"{value:6.1f}",24,FG if k<2 or j==2 else DIM,True,True,"rm")
                    if j<2:
                        pen.line([1135,h+76,1578,h+76],fill="#2e4454",width=1)
                text(23,854,"固定机位  ·  画面取自连续仿真。三色球头用于视觉识别，升降杆收回桌面下方。",21,DIM)
                text(1577,854,"球心坐标    /    仿真记录    /    mm",20,DIM,anchor="rm")
                if frame==min(36,len(frames)-1):
                    out.save(destination.with_suffix(".png"))
                proc.stdin.write(out.tobytes())
        finally:
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Encoder failed")
    print(f"{destination}: {len(frames)} frames")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--start",type=float,default=0.)
    p.add_argument("--duration",type=float,default=13.)
    a=p.parse_args()
    film(a.folder,a.dest,a.start,a.duration)

