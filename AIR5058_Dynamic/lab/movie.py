"""Render the recorded 25 Hz states as a video and a grid of step highlights."""
from pathlib import Path
import argparse
import csv
import cv2
import numpy as np
import imageio_ffmpeg as ffmpeg
import mujoco as mj

from scene import FPS, STEPS, model
from lab.metrics import FLAGS


def export(trial, out):
    out.mkdir(exist_ok=True, parents=True)
    with open(trial/"trace.csv", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    states = np.load(trial/"states.npz")["states"]
    assert len(rows) == len(states) and np.allclose(states[:,0], np.arange(len(rows))/FPS)
    m = model()
    d = mj.MjData(m)
    cam = mj.MjvCamera()
    cam.lookat[:] = [0., -.024, .159]
    cam.azimuth, cam.elevation, cam.distance = 100., -29., 1.30
    opt = mj.MjvOption()
    opt.sitegroup[:] = 0
    writer = ffmpeg.write_frames(str(out/"demo.mp4"), (1280, 800), fps=FPS, codec="libx264",
                                 quality=8, macro_block_size=16, output_params=["-preset","veryfast","-movflags","+faststart"])
    writer.send(None)
    grid = np.full((2*312, 4*520, 3), (17,31,44), np.uint8)
    steps = np.array([int(r["step"]) for r in rows])
    picks = {}
    for step, fraction in enumerate([.55, .48, .54, .47, .96, .61, .56], 1):
        indices = np.flatnonzero(steps == step)
        if len(indices):
            picks[indices[int(fraction*len(indices))]] = (step-1, STEPS[step])
    picks[len(rows)-1] = (7, "Final state")
    white, mint, grey = (246,250,252), (90,228,192), (188,204,218)

    def label(img, x, y, text, color=white, size=.62, weight=1):
        cv2.putText(img, text, (x,y), cv2.FONT_HERSHEY_SIMPLEX, size, color, weight, cv2.LINE_AA)

    try:
        with mj.Renderer(m, 720, 1280) as r:
            for i, (row, state) in enumerate(zip(rows, states)):
                mj.mj_setState(m, d, state, FLAGS)
                mj.mj_forward(m, d)
                r.update_scene(d, camera=cam, scene_option=opt)
                frame = np.full((800,1280,3), (17,31,44), np.uint8)
                frame[40:760] = r.render()
                step = int(row["step"])
                t = float(row["t"])
                label(frame, 22, 28, f"{step}/7   {STEPS[step]}", mint, .72, 2)
                label(frame, 360, 27, row["action"], grey)
                label(frame, 915, 27, f"{trial.name}   /   1x   /   {t:05.2f} s")
                for j in range(7):
                    frame[754:760, j*183:j*183+179] = mint if j < step else (75,98,113)
                label(frame, 22, 787, f"TCP L/R   {float(row['left_mm']):.1f} / {float(row['right_mm']):.1f} mm")
                label(frame, 355, 787, f"Dock XY   {float(row['xy_mm']):.1f} mm")
                label(frame, 660, 787, "Route   "+(row["route"] or "-"))
                label(frame, 926, 787, "Event   "+(row["event"] or "none"))
                label(frame, 1112, 787, "Hit   "+("yes" if int(row["hit_steps"]) else "no"))
                writer.send(frame)
                if i in picks:
                    idx, title = picks[i]
                    x, y = idx%4*520, idx//4*312
                    grid[y:y+274, x+2:x+518] = cv2.resize(frame[40:754], (516,274), interpolation=cv2.INTER_AREA)
                    label(grid, x+14, y+300, f"{idx+1 if idx<7 else '-'}   {title}", mint)
                    label(grid, x+410, y+300, f"{t:.2f} s", grey, .53)
                if i % 250 == 0:
                    print("frame", i, "of", len(states), flush=True)
    finally:
        writer.close()
    cv2.imwrite(str(out/"steps.png"), grid[:,:,::-1])
    print(len(rows), "frames at", FPS, "fps")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trial", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    export(args.trial, args.out)
