"""Native MuJoCo film of the grey U-shaped shelf and open ALOHA workbench."""
import argparse
from contextlib import ExitStack
import subprocess
from pathlib import Path
from time import perf_counter
from hashlib import sha256

import imageio_ffmpeg
from PIL import Image
import numpy as np
import mujoco as mj
from .alloy import TRIAL, PREVIEWS, Playback, PROJECT
from .evidence import save_json
from .render import xyz, BG, look

OUT = PROJECT/"AIR5058_Bench_Alloy"
KEYS = ("Slide open", "Grip part", "Carry to pocket", "Inspect cover",
        "Seat lock", "Move to pregrasp", "Lift", "Carry and avoid",
        "Align and lower", "Open grippers", "Withdraw", "Complete")


def ramp(t,a,b):
    x=min(1.,max(0.,(t-a)/(b-a)))
    return x*x*x*(10.+x*(-15.+6.*x))


class Director:
    """Only the camera is animated. The order of the simulation frames is fixed."""
    def __init__(self,film):
        self.events={k:next(float(r["time_s"]) for r in film.rows if r["action"]==k) for k in KEYS}
        self.origin=xyz(film.rows[0],"tote")
        self.part=xyz(film.rows[0],"part")
        self.end=float(film.rows[-1]["time_s"])

    def camera(self,row):
        t=float(row["time_s"])
        box=self.origin
        hub=self.part
        events=self.events
        lift=events["Lift"]
        carry=events["Carry and avoid"]
        dock=events["Align and lower"]
        opening=events["Open grippers"]
        withdraw=events["Withdraw"]
        if t<2.23:
            u=ramp(t,-1.7,3.8)
            return ([.545-.234*u,1.663-.136*u,.958-.049*u],[0.,.012,.171],32.6)
        if t<6.67:
            u=ramp(t,1.55,7.42)
            return (box+[-.136+.083*u,-.414,.466+.026*u],box+[.014+.009*u,.0,.113],34.4)
        if t<9.90:
            u=ramp(t,8.55,10.48)
            return (hub+[.102,-.415,.268+.153*u],hub+[.042,.039,.043+.101*u],32.8)
        if t<15.47:
            u=ramp(t,9.45,12.32)
            return ([-.234+.163*u,-.519,.642-.029*u],[-.167+.145*u,-.206,.145-.026*u],34.5)
        if t<21.30:
            u=ramp(t,14.86,22.4)
            return (box+[.128-.11*u,-.419,.476],box+[.02,.005,.116],34.5)
        if t<26.31:
            u=ramp(t,20.74,26.97)
            return (box+[-.139+.083*u,-.409,.253-.031*u],box+[0.,-.061,.100],31.2)
        if t<lift-1.46:
            u=ramp(t,25.67,lift-.67)
            return ([.238-.303*u,-1.562+.168*u,.942-.108*u],[0.,-.024,.158],34.8)
        if t<carry-.12:
            u=ramp(t,lift-.75,carry+.65)
            return ([-.218+.112*u,-.906,.655],[0.,-.084,.135+.056*u],35.2)
        if t<dock+.03:
            u=ramp(t,carry-.66,dock+.41)
            return ([-.624+.064*u,1.023-.09*u,.732-.041*u],[-.015,-.021+.09*u,.178+.022*u],34.0)
        if t<withdraw+.71:
            u=ramp(t,dock-.70,withdraw+1.1)
            v=ramp(t,dock-.45,opening+.29)
            return ([.297-.081*u,.862-.026*u,.663],[-.038+.058*u,.149,.198-.055*v],34.7)
        u=ramp(t,withdraw-.55,self.end+.95)
        return ([.240+.21*u,1.295+.255*u,.788+.163*u],[0.,.02,.165],34.6)


def movie_stream(path,w,h,rate):
    return subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),"-nostdin","-loglevel","error","-y",
              "-f","rawvideo","-pix_fmt","rgb24","-s",f"{w}x{h}","-r",str(rate),"-i","-","-an",
              "-vf","scale=out_color_matrix=bt709:out_range=tv","-colorspace","bt709",
              "-color_primaries","bt709","-color_trc","bt709","-c:v","libx264","-threads","4",
              "-crf","16","-preset","veryfast","-pix_fmt","yuv420p","-movflags","+faststart",
              str(path)],stdin=subprocess.PIPE)


def with_steps(src,dest,samples,shadow,check=False):
    """Retain the seven-step instrument panel in a second, separate replay."""
    dest.parent.mkdir(parents=True,exist_ok=True)
    final=dest.with_name(dest.name+"_Steps_2x.mp4")
    temp=dest.with_name(dest.name+"_Steps_2x.partial.mp4")
    with Playback(src,1152,648,shadow) as f, mj.Renderer(f.m,height=216,width=384) as small:
        path=Director(f)
        if not check:
            proc=movie_stream(temp,1600,900,30)
        try:
            for i,row in enumerate(f.rows):
                if i%2 or check and i not in (18,352,736,930,1070,1242,1400):
                    continue
                out=Image.new("RGB",(1600,900),BG)
                out.paste(Image.fromarray(f.draw(i,path.camera(row),samples)),(20,90))
                if int(row["step"])<5:
                    eye=np.array([.105,-1.492,.936])
                    aim=np.array([0.,-.009,.167])
                else:
                    eye=np.array([0.,.001,1.218])
                    aim=np.array([0.,.002,.055])
                look(f.m,"pack_detail",eye,aim)
                f.m.cam_fovy[f.m.camera("pack_detail").id]=37.
                mj.mj_camlight(f.m,f.d)
                small.update_scene(f.d,camera="pack_detail",scene_option=f.opt)
                small.scene.flags[mj.mjtRndFlag.mjRND_HAZE]=0
                small.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION]=0
                small.scene.flags[mj.mjtRndFlag.mjRND_FOG]=1
                out.paste(Image.fromarray(small.render()),(1196,90))
                f.film.overlay(out,row,2,i)
                if check:
                    PREVIEWS.mkdir(exist_ok=True,parents=True)
                    out.save(PREVIEWS/f"panel_{i}.jpg",quality=94)
                else:
                    proc.stdin.write(out.tobytes())
                    if i%200==0:
                        print(i,len(f.rows),flush=True)
        finally:
            if not check:
                proc.stdin.close()
                if proc.wait():
                    raise RuntimeError("Step film encode failed")
        if not check:temp.replace(final)
    print("Checked" if check else "Saved",final)


def export(src,dest,width,samples,shadow,check=False,speeds=(1,2),excerpt=False):
    t=perf_counter()
    h=width*9//16
    target=dest.parent
    target.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        f=stack.enter_context(Playback(src,width,h,shadow))
        path=Director(f)
        times=np.array([float(r["time_s"]) for r in f.rows])
        if len(times)!=len(f.states) or np.max(np.abs(times-np.arange(len(times))/30))>.0021:
            raise RuntimeError("Unexpected sample interval")
        i0=(np.flatnonzero(times>=path.events["Lift"]-2.)[0] if excerpt else 0)
        frames=list(range(i0,len(times)))
        chapter=[.57,3.99,8.78,12.42,18.17,24.52,path.events["Lift"]+.87,
                 path.events["Carry and avoid"]+2.73,path.events["Align and lower"]+1.94,
                 path.events["Complete"]+1.61]
        stills={int(np.abs(times-t).argmin()):n for n,t in enumerate(chapter)}
        writers={}
        if check:
            PREVIEWS.mkdir(exist_ok=True,parents=True)
            frames=sorted({0,*stills,len(times)-1,*range(i0,len(times),56)})
        else:
            for speed in speeds:
                temp=target/f"{dest.name}_{speed}x.partial.mp4"
                writers[speed]=(movie_stream(temp,width,h,30*speed),temp)
        print("frames",len(frames),"dimensions",width,h,"samples",samples,flush=True)
        try:
            for j,i in enumerate(frames):
                image=f.draw(i,path.camera(f.rows[i]),samples)
                if check:
                    Image.fromarray(image).save(PREVIEWS/f"take_{i:04d}.jpg",quality=94)
                    continue
                if i in stills and not excerpt:
                    Image.fromarray(image).save(PREVIEWS/f"shot_{stills[i]:02d}.png")
                    if stills[i]==7:
                        Image.fromarray(image).save(dest.with_suffix(".png"))
                data=image.tobytes()
                for proc,_ in writers.values():
                    proc.stdin.write(data)
                if j%100==0:
                    print(j,len(frames),round(perf_counter()-t,1),flush=True)
        finally:
            for proc,_ in writers.values():
                proc.stdin.close()
            if any(code!=0 for code in [p.wait() for p,_ in writers.values()]):
                raise RuntimeError("Movie export failed")
        for speed,(_,temp) in writers.items():
            temp.replace(target/f"{dest.name}_{speed}x.mp4")
        if not check:
            save_json(dest.with_suffix(".json"),dict(
                source=src.relative_to(PROJECT).as_posix() if src.is_relative_to(PROJECT) else str(src),
                source_states_sha256=sha256((src/"states.npz").read_bytes()).hexdigest(),
                seed=f.summary["seed"],trial=f.summary["trial"],renderer=f"MuJoCo {mj.__version__}",
                size=[width,h],msaa=4,shadow_size=shadow,light_samples=samples,overlay=False,
                fps=[30*v for v in speeds],frames=len(frames),start_s=times[i0],end_s=times[-1],
                first_frame=int(i0),last_frame=int(frames[-1]),elapsed_s=round(perf_counter()-t,2)))
        print("Complete",len(frames),round(perf_counter()-t,1),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",type=Path,default=TRIAL)
    ap.add_argument("--dest",type=Path,default=OUT)
    ap.add_argument("--width",type=int,default=1920)
    ap.add_argument("--samples",type=int,default=21)
    ap.add_argument("--shadow",type=int,default=4096)
    ap.add_argument("--speeds",nargs="+",type=int,choices=(1,2),default=[1,2])
    ap.add_argument("--check",action="store_true")
    ap.add_argument("--excerpt",action="store_true")
    ap.add_argument("--steps",action="store_true",help="render the 2x companion with readings and overview")
    a=ap.parse_args()
    if a.width%32 or a.width<320 or not 1<=a.samples<=128 or len(set(a.speeds))!=len(a.speeds):
        ap.error("Use a width divisible by 32, 1–128 light samples, and unique speeds.")
    if a.excerpt and a.dest==OUT:
        a.dest=OUT.with_name(OUT.name+"_Transfer")
    if a.steps:
        with_steps(a.source,a.dest,a.samples,a.shadow,a.check)
    else:
        export(a.source,a.dest,a.width,a.samples,a.shadow,a.check,a.speeds,a.excerpt)

