"""Three matched repetitions, each on the same pair of worker CPUs.

Only simulation subprocesses are pinned. No system-wide load or power settings
are changed. One bounded numerical worker competes on a single logical CPU.
"""
import hashlib
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from .suite import Group, _worker, finalize, read
from packing_v1.evidence import save_json, save_csv


def cpus(selected=None):
    if sys.platform=="win32":
        import ctypes
        api=ctypes.WinDLL("kernel32",use_last_error=True)
        mask=ctypes.c_size_t()
        system=ctypes.c_size_t()
        handle=ctypes.c_void_p(-1)
        if selected is not None:
            if not api.SetProcessAffinityMask(handle,ctypes.c_size_t(sum(1<<i for i in selected))):
                raise ctypes.WinError(ctypes.get_last_error())
        if not api.GetProcessAffinityMask(handle,ctypes.byref(mask),ctypes.byref(system)):
            raise ctypes.WinError(ctypes.get_last_error())
        return [i for i in range(8*ctypes.sizeof(mask)) if mask.value & (1<<i)]
    if hasattr(os,"sched_getaffinity"):
        if selected is not None:
            os.sched_setaffinity(0,set(selected))
        return sorted(os.sched_getaffinity(0))
    return []


def work(cpu,stop,ready,out):
    if cpu is not None:
        cpus([cpu])
    start=time.process_time()
    deadline=time.perf_counter()+360.
    ready.set()
    buffer=bytes(256*1024)
    while not stop.is_set() and time.perf_counter()<deadline:
        hashlib.sha256(buffer).digest()
    out.put(time.process_time()-start)


def experiment(job):
    root,n,cores=job
    if cores:
        assert cpus(cores)==cores
    order=("nominal","contended") if n%2 else ("contended","nominal")
    rows=[]
    for j,condition in enumerate(order):
        g=Group(f"load/{n:02d}_{condition}",count=1,seed=507001,first=2)
        ctx=mp.get_context("spawn")
        process=None
        cpu=0.
        if condition=="contended":
            stop,ready,out=ctx.Event(),ctx.Event(),ctx.Queue()
            process=ctx.Process(target=work,args=(cores[0] if cores else None,stop,ready,out),daemon=True)
            process.start()
            if not ready.wait(30.):
                stop.set()
                raise RuntimeError("Competing CPU worker did not start")
        try:
            result=_worker(g,root,2)
        finally:
            if process is not None:
                stop.set()
                process.join(timeout=25.)
                if process.exitcode!=0:
                    raise ValueError("Competing worker did not exit normally")
                cpu=out.get(timeout=5.)
                out.close()
        finalize(g,root)
        data=read(g.folder(root,2)/"interventions.json")
        rows.append(dict(repetition=n,order=j+1,condition=condition,cpus=" ".join(map(str,cores)),
                         seed=result["seed"],passed=result["success"],failure=result["failure"],
                         work_cpu_s=round(cpu,3),wall_s=result["wall_time_s"],sim_s=result["sim_time_s"],
                         contact_steps=result["obstacle_contact_steps"],xy_mm=result["xy_mm"],
                         plan_p95_ms=data.get("plan_p95_ms"),plan_median_ms=data.get("plan_median_ms")))
    return rows


def run_load(root):
    root=Path(root).resolve()
    ids=cpus()
    jobs=[(root,n,ids[-2*n:len(ids)-2*n+2] if len(ids)>=6 else ids[:2]) for n in range(1,4)]
    (root/"load").mkdir(parents=True,exist_ok=False)
    save_json(root/"load"/"protocol.json",dict(seed=507002,trial=2,replicates=3,cores=[c for _,_,c in jobs],
                                             order=["nominal first","contended first","nominal first"]))
    with ProcessPoolExecutor(max_workers=3 if len(ids)>=6 else 1,mp_context=mp.get_context("spawn")) as pool:
        result=[v for pair in pool.map(experiment,jobs) for v in pair]
    save_csv(root/"load"/"pairs.csv",result)
    save_json(root/"load"/"pairs.json",result)
    assert len(result)==6 and all(r["work_cpu_s"]>0. for r in result if r["condition"]=="contended")
    return result

