"""Two synchronized displays and a full-run outcome strip for selected examples."""
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
import argparse
import cv2
import numpy as np
from PIL import Image,ImageDraw
from .film import (DARK,INK,MINT,RED,ALERT,PALE,W,H,caption,Review,digest,
                   movie_stream,save_json,read)


@dataclass
class Case:
    tag: str
    title: str
    note: str
    a: tuple
    b: tuple
    start: float
    end: float
    fps: int=30


CASES={
    "mask": Case("TOTE MASK   /   SEED 508006","What changes when the tote disappears for 0.45 s?",
          "The display cameras keep showing the tote. The visibility flag follows the policy camera stream.",
          ("box_stop",6,"Recovery disabled"),("box_mask",6,"Recovery enabled"),33.,41.,15),
    "avoid": Case("MOVING PROBES   /   SEED 508001","The same probes with and without obstacle tracking",
          "Only the left controller ignores the probe tracks. The moving collision geometry stays active in both runs.",
          ("ignore",1,"Probe tracks disconnected"),("matched",1,"Tracked detours and guard"),33.,45.,30),
    "loss": Case("FAILURE ANALYSIS   /   TWO SEPARATE TRIALS","The left grasp fails before the tote hits the purple probe",
          "Loss marks the first of three consecutive 30 Hz samples without left contact while right contact persists.",
          ("eval10",5,"Trial 05   /   Seed 508005"),("eval10",10,"Trial 10   /   Seed 508010"),35.,40.5,15),
    "approach": Case("BIMANUAL APPROACH   /   SEED 508001","How do both arms reach the side handles?",
          "Both paths start at the measured joint positions after locking. The lower strip gives the full-run result.",
          ("joint",1,"Joint-space approach"),("matched",1,"Compact approach"),27.5,35.5,30)
}


def source(folder,details):
    return folder/details[0]/f"trial_{details[1]:02d}"


def status(f,i,ended,loss):
    r=f.rows[i]
    t=f.t[i]
    hit=f.summary["first_contact"]
    if ended: return ("End of log  /  final frame held",PALE)
    if hit and t>=hit["time_s"]:
        return (f'Contact since {hit["time_s"]:.3f} s',RED)
    if loss and t>=loss: return ("Left grasp lost",RED)
    if r["action"]=="Protected stop": return ("Protected stop",RED)
    if r.get("vision_hold")=="True": return ("Waiting for visual recovery",ALERT)
    if r["action"]=="Carry and avoid":
        return ("Route  /  "+r["mode"],MINT)
    return (r["action"],MINT)


def result(f,loss):
    r=f.summary
    hit=r["first_contact"]
    if hit and loss:
        return f'Loss at {loss:.3f} s, then contact {round((hit["time_s"]-loss)*1000)} ms later'
    if hit: return f'Contact at {hit["time_s"]:.3f} s, task failed'
    if r["success"]:return f'Pass, final XY error {r["xy_mm"]:.2f} mm at {r["sim_time_s"]:.2f} s'
    stop=next((q["time_s"] for q in f.rows if q["action"]=="Protected stop"),None)
    if stop: return f'Stopped at {float(stop):.3f} s, task failed'
    return "Task failed, see the trial log"


def frame(cfg,runs,index,losses):
    board=Image.new("RGB",(W,H),DARK)
    d=ImageDraw.Draw(board)
    caption(d,30,45,cfg.tag,23,MINT,True)
    caption(d,1891,45,f"Synchronized excerpts    /    {cfg.fps/30:.1f}x    /    {index/30:05.2f} s",26,INK,mono=True,anchor="rm")
    caption(d,28,111,cfg.title,44,INK,True,bound=1840)
    for side,(f,info,loss) in enumerate(zip(runs,(cfg.a,cfg.b),losses,strict=True)):
        x=30+side*944
        end=index>=len(f.rows)
        i=min(index,len(f.rows)-1)
        q=f.rows[i]
        caption(d,x,184,info[2],30,INK,True)
        if end:
            still=f.last_frame
        else:
            f.pose(i)
            still=f.frame(f.big,"wide").resize((916,515),Image.Resampling.LANCZOS)
            if index==len(f.rows)-1:
                f.last_frame=still
        board.paste(still,(x,219))
        label,col=status(f,i,end,loss)
        if end:
            d.rectangle((x,219,x+915,259),fill="#143146")
            caption(d,x+14,239,f"Final frame at {f.t[-1]:.2f} s",22,PALE,True)
        caption(d,x,776,label,30,col,True,bound=505)
        if end:
            detail,dc="Last sample",PALE
        elif q["camera_fault"]=="True":
            detail,dc="Tote mask ON",ALERT
        elif cfg is CASES["loss"]:
            detail,dc=f'Left tool error {float(q["left_err_mm"]):.1f} mm',PALE
        elif cfg is CASES["approach"]:
            detail,dc=f'Base height {float(q["tote_z"])*1000:.0f} mm',PALE
        elif cfg is CASES["mask"]:
            detail,dc=("Tote seen",MINT) if q["box_visible"]=="True" else ("Tote unseen",ALERT)
        else:
            detail,dc=f'Gap {float(q["clearance_mm"]):.1f} mm',PALE
        caption(d,x+915,777,detail,24,dc,mono=True,anchor="rm",bound=391)
        d.line((x,840,x+916,840),fill="#435968",width=2)
        caption(d,x,877,"FULL RUN",21,PALE,True)
        caption(d,x,921,result(f,loss),29,MINT if f.summary["success"] else RED,True,bound=912)
    caption(d,30,1002,cfg.note,25,INK,bound=1835)
    d.line((30,1052,1889,1052),fill="#2B4353",width=6)
    d.line((30,1052,30+round((index/30-cfg.start)/(cfg.end-cfg.start)*1859),1052),fill=MINT,width=6)
    return board


def build(base,analysis,out,name,preview=False):
    out=Path(out)
    out.mkdir(exist_ok=True,parents=True)
    cfg=CASES[name]
    start,end=round(cfg.start*30),round(cfg.end*30)
    video=out/f"Compare_{name}.mp4"
    paths=[source(base,s) for s in (cfg.a,cfg.b)]
    losses=[None,None]
    if name=="loss":
        scores=read(analysis/"diagnosis.json")
        losses=[scores[k[1]-1]["left_grip_loss_s"] for k in (cfg.a,cfg.b)]
        if not all(losses):
            raise RuntimeError("Both selected runs must have a reconstructed loss. Inspect the new diagnosis.")
    with ExitStack() as stack:
        runs=[stack.enter_context(Review(p)) for p in paths]
        if name!="loss":
            assert runs[0].summary["seed"]==runs[1].summary["seed"]
        for f in runs:
            if name=="loss":
                f.setcam("wide",[-.52,-.714,.453],[-.031,-.010,.164],36)
            else:
                f.setcam("wide",[.15,-1.05,.81],[0.,-.03,.150],37.5)
            f.pose(len(f.rows)-1)
            f.last_frame=f.frame(f.big,"wide").resize((916,515),Image.Resampling.LANCZOS)
        if preview:
            for idx in (start+54,(start+end)//2,end-1):
                frame(cfg,runs,idx,losses).save(out/f"sample_{name}_{idx}.jpg",quality=92)
            return
        temp=video.with_suffix(".pending.mp4")
        if video.exists() or temp.exists(): raise FileExistsError(video)
        proc=movie_stream(temp,W,H,cfg.fps)
        try:
            for idx in range(start,end):
                proc.stdin.write(frame(cfg,runs,idx,losses).tobytes())
        finally:
            proc.stdin.close()
            if proc.wait()!=0:raise ValueError("Encoder failed")
        stream=cv2.VideoCapture(str(temp))
        decoded=0
        while True:
            ok,m=stream.read()
            if not ok:break
            assert m.shape[:2]==(H,W)
            decoded+=1
        assert decoded==end-start and abs(stream.get(cv2.CAP_PROP_FPS)-cfg.fps)<.001
        stream.release()
        temp.rename(video)
        save_json(video.with_suffix(".json"),dict(title=cfg.title,clip=video.name,first_frame=start,
            stop_exclusive=end,fps=cfg.fps,speed=cfg.fps/30,decoded=decoded,video_sha256=digest(video),
            sources=[dict(group=p.parent.name,seed=f.summary["seed"],trial=f.summary["trial"],
                            sha256=digest(p/"states.npz"),final_logged_index=len(f.rows)-1,
                            last_frame_hold=max(0,end-len(f.rows))) for p,f in zip(paths,runs,strict=True)]))
        print(name,video,decoded,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("analysis",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--case",choices=CASES)
    p.add_argument("--preview",action="store_true")
    a=p.parse_args()
    for name in [a.case] if a.case else CASES:
        build(a.data,a.analysis,a.output,name,a.preview)

