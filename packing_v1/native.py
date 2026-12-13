"""Clean, full-frame MuJoCo replay of the archived test-bench trial."""
from pathlib import Path
import argparse
import subprocess
import time
from PIL import Image
import numpy as np
import mujoco as mj
import imageio_ffmpeg
from .studio import setup,paint,material_table
from .render import Film,xyz
from .bridge import PROJECT
from .evidence import save_json

SOURCE=PROJECT/"packing_v1"/"runs"/"bench_test"/"trial_02"
OUT=PROJECT/"AIR5058_Bench_MuJoCo"
FRAMES=(12,84,128,227,308,365,412,500,560,689,738,787,860,945,990,1024,1063,1115,1157,1191,1243,1310,1399)


def blend(x,a,b):
    y=min(1.,max(0.,(x-a)/(b-a)))
    return y*y*y*(10.-15.*y+6.*y*y)


def camera(row):
    t=float(row["time_s"])
    box=xyz(row,"tote")
    a=np.array([-.01,-.193,.003])
    if t<2.0:
        u=blend(t,-1.,3.2)
        return ([.594-.17*u,-1.29+.08*u,.806-.06*u],[.0,-.022,.174],33.)
    if t<6.7:
        u=blend(t,1.4,7.1)
        return ([-.15+.10*u,-.586,.459+.037*u],a+[.018,0.,.122],33.)
    if t<10.06:
        u=blend(t,8.65,10.8)
        return ([-.202,-.694,.308+.158*u],[-.245,-.227,.081+.084*u],32.)
    if t<15.46:
        u=blend(t,9.35,12.05)
        return ([-.227+.19*u,-.504,.610],[-.181+.146*u,-.205,.129],33.)
    if t<21.36:
        u=blend(t,15.,22.)
        return ([.144-.129*u,-.580,.479],a+[.02,.003,.114],33.)
    if t<26.28:
        u=blend(t,21.0,26.88)
        return ([-.129+.095*u,-.604,.243-.034*u],a+[0.,-.059,.109],30.)
    if t<31.12:
        u=blend(t,25.66,32.1)
        return ([.346-.36*u,-1.23+.114*u,.810-.058*u],[0.,-.051,.177],37.2)
    if t<34.10:
        u=blend(t,31.6,34.6)
        return ([-.265+.123*u,-.806-.096*u,.656],[0.,-.065,.129+.045*u],36.)
    if t<39.10:
        u=blend(t,33.6,39.8)
        return ([-.514+.676*u,-1.037,.59+.163*u],[0.,-.082+.166*u,.211],31.)
    if t<44.1:
        u=blend(t,38.6,44.6)
        v=blend(t,39.,42.5)
        return ([-.362-.074*u,-.770-.070*u,.563],[.015,.123+.035*u,.203-.074*v],35.)
    u=blend(t,43.71,47.83)
    return ([.394+.132*u,-.977-.31*u,.709+.109*u],[.0,.051-.07*u,.125],37.)


def encoder(dest,width,height):
    return subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),"-y","-loglevel","error","-nostdin",
               "-f","rawvideo","-pix_fmt","rgb24","-s",f"{width}x{height}","-r","30","-i","-",
               "-an","-c:v","libx264","-threads","4","-crf","16","-preset","veryfast",
               "-pix_fmt","yuv420p","-movflags","+faststart",str(dest)],stdin=subprocess.PIPE)


def export(src=SOURCE,dest=OUT,width=1920,samples=21,preview=False,finish="studio"):
    display=Film(src)
    if not display.summary.get("bench") or not display.summary["success"]:
        raise ValueError("Select a complete test-bench run.")
    height=width*9//16
    tick=time.perf_counter()
    m=setup(display.m,width,height,4096,finish)
    params=material_table(m)
    dest.parent.mkdir(exist_ok=True,parents=True)
    indices=FRAMES if preview else range(len(display.rows))
    if preview:
        dest.mkdir(exist_ok=True,parents=True)
    with mj.Renderer(m,width=width,height=height) as renderer:
        outputs={} if preview else {n:encoder(dest.with_name(f"{dest.name}_{n}x.mp4"),width,height) for n in (1,2)}
        try:
            for i in indices:
                shot=camera(display.rows[i])
                img=paint(renderer,display,i,shot,params,samples)
                if preview:
                    Image.fromarray(img).save(dest/f"{i:04}.jpg",quality=95)
                    continue
                if i in (12,371,729,999,1096,1280):
                    Image.fromarray(img).save(dest.with_name(f"{dest.name}_{i:04}.png"))
                for speed,proc in outputs.items():
                    if i%speed==0:
                        proc.stdin.write(img.tobytes())
                if i%100==0:
                    print(f"{i}/{len(indices)}  {time.perf_counter()-tick:.1f}s",flush=True)
        finally:
            for proc in outputs.values():
                proc.stdin.close()
            if any(x!=0 for x in [proc.wait() for proc in outputs.values()]):
                raise RuntimeError("Encoding failed.")
    if not preview:
        save_json(dest.with_suffix(".json"),dict(
            renderer=f"MuJoCo {mj.__version__}",trial=display.summary["trial"],seed=display.summary["seed"],
            path=str(src.relative_to(PROJECT)) if src.is_relative_to(PROJECT) else str(src),width=width,height=height,
            fps=30,original_frames=len(indices),shadowsize=4096,msaa=4,light_samples=samples,finish=finish,
            seconds=round(time.perf_counter()-tick,3),overlay=False))
    print("Done",dest)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=SOURCE)
    p.add_argument("--dest",type=Path,default=OUT)
    p.add_argument("--width",type=int,default=1920)
    p.add_argument("--samples",type=int,default=21)
    p.add_argument("--finish",choices=["studio","ash"],default="studio")
    p.add_argument("--preview",action="store_true")
    opt=p.parse_args()
    if opt.samples<1 or opt.samples>128 or opt.width%32:
        p.error("Choose 1-128 lighting samples and a width divisible by 32.")
    export(opt.source,opt.dest,opt.width,opt.samples,opt.preview,opt.finish)

