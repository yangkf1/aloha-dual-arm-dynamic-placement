"""Run the six existing v4 cases from initial state, one subprocess per seed and case."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import argparse, json, os, subprocess, sys, time

HERE = Path(__file__).resolve().parent.parent
DEFAULT_PROJECT = HERE.parent/"AIR5058_Dynamic"
CASES = ("plan","wait","direct","mask","freeze","push")
def target(root, case, seed):
    return root/("消融实验" if case in CASES[:3] else "鲁棒性测试")/case/str(seed)

def one(job):
    case,seed=job
    folder=target(out,case,seed)
    if folder.exists():
        if not all((folder/f).is_file() for f in ("result.json","trace.csv","states.npz")):
            raise RuntimeError(f"Incomplete directory: {folder}")
        r=json.loads((folder/"result.json").read_text(encoding="utf8"))
        assert r['seed']==seed and r['case']==case
        return f"existing {case} {seed}"
    cmd=[sys.executable,"-B","scene.py","--headless","--case",case,"--seed",str(seed),"--out",str(folder)]
    ts=time.monotonic()
    p=subprocess.run(cmd,cwd=project,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace")
    (logs/f"{case}_{seed}.log").write_text(p.stdout,encoding="utf8")
    if p.returncode: raise RuntimeError(f"{case} {seed}: {p.stdout[-1200:]}")
    return f"{p.stdout.strip().splitlines()[-1]} wall={time.monotonic()-ts:.1f}s"

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",type=Path,default=DEFAULT_PROJECT)
    parser.add_argument("--out",type=Path,required=True,help="New directory, or resume a partial batch")
    parser.add_argument("--workers",type=int,default=3)
    a=parser.parse_args()
    project=a.project.resolve()
    out=a.out.resolve()
    logs=out/"复现"/"logs"
    logs.mkdir(exist_ok=True,parents=True)
    if sys.platform.startswith("linux"): os.environ.setdefault("MUJOCO_GL","egl")
    os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    start=time.monotonic()
    errors=[]
    with ThreadPoolExecutor(a.workers) as pool:
        fs=[pool.submit(one,(case,s)) for s in range(620101,620111) for case in CASES]
        for i,f in enumerate(as_completed(fs),1):
            try: print(f"{i:02d}/60 {time.monotonic()-start:.1f}s",f.result(),flush=True)
            except Exception as ex: errors.append(str(ex));print('ERROR',ex,flush=True)
    if errors: sys.exit(1)
