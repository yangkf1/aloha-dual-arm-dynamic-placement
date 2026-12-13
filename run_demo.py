"""Local ALOHA bench test runner. No online tools or pretrained model needed."""
from pathlib import Path
from datetime import datetime
import argparse
import os
import sys
import subprocess

ROOT = Path(__file__).resolve().parent


def check(out):
    out.mkdir(exist_ok=True,parents=True)
    calls=[
        ("controller",ROOT/"aloha_code",["discover","-s","improvements/evaluation","-p","test_*.py","-v"]),
        ("bench",ROOT,["-v","packing_v1.test_flat","packing_v1.test_alloy","bench_eval.test_suite"])
    ]
    failed=[]
    for key,where,args in calls:
        result=subprocess.run([sys.executable,"-B","-m","unittest",*args],cwd=where,text=True,
                              stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              env={**os.environ,"PYTHONIOENCODING":"utf-8"},encoding="utf-8",errors="replace")
        print(result.stdout)
        (out/(key+"_tests.log")).write_text(result.stdout,encoding="utf-8")
        if result.returncode:
            failed.append(key)
    if failed:
        raise SystemExit("Test failures: "+", ".join(failed))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("single","eval10","tests","robustness","holdout","force","load","wrist","analysis","all"),default="single")
    p.add_argument("--jobs",type=int,default=1,help="workers for robustness, holdout and force sweeps")
    p.add_argument("--out",type=Path)
    p.add_argument("--no-video",action="store_true",help="skip offline rendering, keep all state logs")
    a=p.parse_args()
    if a.jobs<1:
        p.error("--jobs must be positive")
    out=(a.out or (ROOT/"results"/datetime.now().strftime("%Y%m%d-%H%M%S-%f"))).resolve()
    print("Results in",out,flush=True)
    modes=["tests","single","eval10","robustness","holdout","force","wrist","load","analysis"] if a.mode=="all" else [a.mode]
    for mode in modes:
        if mode=="tests":
            check(out/"checks")
            continue
        if mode=="analysis":
            from bench_eval.metrics import report
            from bench_eval.force_study import evaluate as force_report
            from bench_eval.figures import review_charts
            from bench_eval.extra import compare
            report(out,out/"analysis")
            if (out/"force_results.json").is_file():
                force_report(out,out/"analysis")
            compare(out,out/"analysis")
            from bench_eval.catalog import build
            build(out,out/"analysis")
            review_charts(out,out/"figures",out/"analysis")
            continue
        if mode=="force":
            from bench_eval.force_study import run as run_force
            run_force(out,a.jobs)
            continue
        if mode=="wrist":
            from bench_eval.wrist import run as run_wrist
            run_wrist(out,508001,list(range(1,11)),label="wrist10")
            run_wrist(out,526401,list(range(1,13)),label="new_wrist")
            continue
        if mode=="load":
            from bench_eval.load_test import run_load
            run_load(out)
            continue
        from bench_eval.suite import run
        run(out,mode,a.jobs if mode in ("robustness","holdout") else 1)
        if mode=="single":
            from packing_v1.review import plot
            folder=out/"demo"/"trial_02"
            plot(folder)
            if not a.no_video:
                from bench_eval.film import render
                render(folder,out/"demo.mp4",speed=1)
        if mode=="eval10":
            from bench_eval.metrics import evaluate
            evaluate(out/"eval10",out/"analysis")
            from bench_eval.figures import trial_charts,rate_plot
            trial_charts(out/"eval10",out/"figures")
            rate_plot(out/"eval10",out/"figures")
            from bench_eval.diagnosis import report as diagnose
            diagnose(out/"eval10",out/"analysis")
            subprocess.run([sys.executable,"-B","-m","packing_v1.bench_audit",str(out/"eval10")],
                           check=True,cwd=ROOT)
    print("Completed",out,flush=True)


if __name__=="__main__":
    main()

