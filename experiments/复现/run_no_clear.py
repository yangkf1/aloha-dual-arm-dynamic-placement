"""One-factor ablation in a disposable copy. Disable only the emergency clear override."""
from run_batch import DEFAULT_PROJECT
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse, subprocess, difflib, tempfile, shutil, sys, os, json

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project',type=Path,default=DEFAULT_PROJECT)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=2)
    args=ap.parse_args()
    root=args.out.resolve()
    project=args.project.resolve()
    logs=root/'复现'/'logs'
    logs.mkdir(parents=True,exist_ok=True)
    if sys.platform.startswith("linux"):os.environ.setdefault("MUJOCO_GL","egl")
    os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    with tempfile.TemporaryDirectory() as temp:
        src=Path(temp)/'variant'
        shutil.copytree(project,src,ignore=shutil.ignore_patterns('runs','results','.venv','__pycache__'))
        p=src/'planner.py'
        old=p.read_text(encoding='utf8')
        guard='    if route == "wait" and mode != "wait":'
        assert old.count(guard)==1
        new=old.replace(guard,'    if False:  # ablation: keep the original wait command; disable clear override only')
        p.write_text(new,encoding='utf8')
        (root/'复现'/'no_clear.diff').write_text(''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='a/planner.py',tofile='b/planner.py')),encoding='utf8')
        def one(seed):
            folder=root/'消融实验'/'no_clear'/str(seed)
            if (folder/'result.json').exists():
                assert (folder/'variant.json').is_file()
                return
            cmd=[sys.executable,'-B','scene.py','--headless','--case','plan','--seed',str(seed),'--out',str(folder)]
            run=subprocess.run(cmd,cwd=src,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf8',errors='replace')
            (logs/f'no_clear_{seed}.log').write_text(run.stdout,encoding='utf8')
            run.check_returncode()
            (folder/'variant.json').write_text(json.dumps(dict(case='no_clear',source_case='plan',seed=seed,diff='no_clear.diff'),indent=2),encoding='utf8')
            print('no_clear',run.stdout.strip().splitlines()[-1],flush=True)
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(one,range(620101,620111)))
