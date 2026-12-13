"""Export and verify each trial at native speed without replacing any earlier movie."""
from pathlib import Path
import argparse
from .film import render, read, digest, save_json

def export(data,out,include_faults=False):
    data, out=Path(data),Path(out)
    jobs=[("eval10",n,"Trial%02d_ThreeViews_1x"%n) for n in range(1,11)]
    if include_faults:
        jobs.extend([("box_mask",6,"Trial06_Occlusion_1x"),("push",3,"Trial03_Push35N_1x"),
                     ("yellow_mask",3,"Trial03_TipMask_1x")])
    clips=[]
    for key,n,stem in jobs:
        folder=data/key/("trial_%02d"%n)
        meta=read(folder/"summary.json")
        video=out/(stem+".mp4")
        if not video.is_file():
            render(folder, video, speed=1)
        m=read(video.with_suffix(".json"))
        assert m["group"]==key and m["trial"]==n and m["seed"]==meta["seed"]
        assert m["success"]==meta["success"] and m["fps"]==30 and m["playback"]==1.
        assert digest(video)==m["video_sha256"]
        for filename,value in m["source_hashes"].items():
            assert digest(folder/filename)==value, (folder,filename)
        assert m["frames"]==m["decoded"] and m["source_index_first"]==0
        assert m["source_index_last"]==m["frames"]-1 and m["source_index_step"]==1
        clips.append(dict(filename=video.name,**m))
        print("Confirmed",key,n,meta["success"],m["frames"],flush=True)
    save_json(out/"native_clips.json",clips)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("data",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--faults",action="store_true")
    a=parser.parse_args()
    export(a.data,a.out,a.faults)

