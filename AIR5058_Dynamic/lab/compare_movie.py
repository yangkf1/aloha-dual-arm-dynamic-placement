"""Side-by-side playback of Lite and Dynamic for seed 620101, aligned at step 6."""
from pathlib import Path
import csv
import sys
import cv2
import imageio_ffmpeg
import numpy as np

FPS = 25
WHITE, GREY = (241, 246, 251), (171, 188, 207)
COLORS = [(124, 184, 255), (66, 227, 189)]


def clip(folder):
    with (folder/"plan/620101/trace.csv").open(encoding="utf-8") as src:
        rows = list(csv.DictReader(src))
    start = next(i for i, r in enumerate(rows) if r["step"] == "6")
    cap = cv2.VideoCapture(str(folder/"demo.mp4"))
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == len(rows) and cap.get(cv2.CAP_PROP_FPS) == FPS
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    return cap, rows[start:]


def label(frame, x, y, value, color=WHITE, size=.61, weight=1):
    cv2.putText(frame, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, weight, cv2.LINE_AA)


def compare(lite, dynamic):
    clips = [clip(p) for p in (lite, dynamic)]
    out = imageio_ffmpeg.write_frames(str(dynamic/"crossing.mp4"), (1536, 720), fps=FPS,
                codec="libx264", quality=8, output_params=["-preset","veryfast","-movflags","+faststart"])
    out.send(None)
    base = np.full((720, 1536, 3), (16, 29, 43), np.uint8)
    label(base, 22, 34, "Step 6    /    Crossing the probes", WHITE, .78, 2)
    curves = []
    for j, (name, (_, rows), color) in enumerate(zip(["Lite", "Dynamic"], clips, COLORS)):
        label(base, 768*j+22, 78, name, color, .83, 2)
        for k, (key, title, lo, hi) in enumerate([("box_x", "Tote X  (mm)", -80, 80),
                                                  ("yellow_z", "Yellow tip Z  (mm)", 0, 400)]):
            x = 45 + 768*k
            if j == 0:
                label(base, x+16, 556, title, WHITE, .63, 2)
                for v in (lo, (lo+hi)//2, hi):
                    y = 676 - int(102*(v-lo)/(hi-lo))
                    cv2.line(base, (x+10, y), (x+692, y), (49, 69, 88), 1)
                    label(base, x-32, y+5, str(v), GREY, .46)
                for t in range(0, 11, 2):
                    label(base, x+4+int(68.2*t), 701, str(t)+"s", GREY, .46)
            xy = np.array([(x+10+round(68.2*i/FPS), 676-round(102*(float(r[key])*1000-lo)/(hi-lo)))
                           for i,r in enumerate(rows[:10*FPS])], np.int32)
            curves.append((xy,color))
    try:
        for i in range(10*FPS):
            a = base.copy()
            label(a, 968, 32, f"Seed 620101     /     1x     /     elapsed   {i/FPS:4.2f} s", GREY)
            for j, (cap, rows) in enumerate(clips):
                ok, img = cap.read()
                if not ok:
                    raise ValueError("Incomplete input movie")
                off, r = j*768, rows[i]
                a[95:519,off+4:off+764] = cv2.resize(img[40:754, :, ::-1],(760,424),interpolation=cv2.INTER_AREA)
                title = "Step 6   /   "+r["route"] if r["step"]=="6" else "Step 7   /   docking"
                label(a, off+175, 77, title)
                label(a, off+562, 77, "sim "+r["t"]+" s", GREY)
                for k,key in enumerate(("box_x","yellow_z")):
                    label(a, 390+768*k+188*j, 556, f"{float(r[key])*1000:+.1f} mm", COLORS[j], .61, 2)
            for xy,color in curves:
                cv2.polylines(a, [xy[:i+1]], False, color, 2, cv2.LINE_AA)
                cv2.circle(a, tuple(xy[i]), 5, color, -1, cv2.LINE_AA)
            out.send(a)
    finally:
        out.close()
        for cap,_ in clips:
            cap.release()


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]))
