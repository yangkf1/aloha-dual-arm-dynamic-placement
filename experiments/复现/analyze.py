"""Rebuild summary tables from the 70 result/trace/state triples. No new simulation."""
from run_batch import CASES, target, HERE, DEFAULT_PROJECT
CASES=CASES[:3]+('no_clear',)+CASES[3:]
from pathlib import Path
import csv, json, numpy as np, sys, argparse, statistics, hashlib
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out',type=Path,default=HERE)
parser.add_argument('--project',type=Path,default=DEFAULT_PROJECT)
a=parser.parse_args()
root=a.out.resolve()
project=a.project.resolve()
sys.path.insert(0,str(project))
import mujoco as mj
from lab.metrics import FLAGS
m=mj.MjModel.from_xml_path(str(project/'scene.xml'))
d=mj.MjData(m)
tote=m.body('tote').id
dest=root/'统计'
dest.mkdir(exist_ok=True)
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(name,data):
    with (dest/name).open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(data[0]));wr.writeheader();wr.writerows(data)
def med(seq):
    v=[x for x in seq if x is not None]
    return round(statistics.median(v),6) if v else None
def t(row):return float(row['t'])
def delta(x,y):return round(x-y,6) if x is not None and y is not None else None
def get(seed,case):
    folder=(root/'消融实验'/'no_clear'/str(seed)) if case=='no_clear' else target(root,case,seed)
    r=json.loads((folder/'result.json').read_text(encoding='utf8'))
    if case=='no_clear':
        v=json.loads((folder/'variant.json').read_text(encoding='utf8'))
        assert v['seed']==seed and v['case']==case and r['case']==v['source_case']=='plan'
        r['case']=case
    assert (r['seed'],r['case'])==(seed,case)
    assert r['success']==(not r['failure'])
    assert not r['success'] or (all(r['s'+str(i)] for i in range(1,8)) and not r['contacts'] and r['retained'])
    rows=read(folder/'trace.csv')
    with np.load(folder/'states.npz') as f: states=f['states']
    assert states.shape==(len(rows),mj.mj_stateSize(m,FLAGS)) and np.isfinite(states).all()
    assert np.allclose(states[:,0],np.arange(len(rows))/25,atol=1e-7)
    assert np.allclose(states[:,0],[t(h) for h in rows],atol=1e-7)
    assert 0<=r['sim_s']-t(rows[-1])<.04001
    assert int(rows[-1]['hit_steps'])<=r['contacts'] and bool(r['contacts'])==bool(r['first_contact'])
    cross=[h for h in rows if h['step']=='6']
    if case=='no_clear':assert all(h['route']!='clear' for h in cross)
    dock=[h for h in rows if h['step']=='7']
    ids=[i for i,h in enumerate(rows) if h['event']]
    ev=[rows[i] for i in ids]
    expected={'mask':'mask','freeze':'mask','push':'push'}.get(case,'')
    assert {h['event'] for h in ev}==({expected} if expected else set())
    assert abs(r['event_s']-{'mask':.4,'push':.13,'':0}[expected])<.0021
    assert all(h['step']==('6' if case=='push' else '7') for h in ev)
    assert len(ev)==0 or ids==list(range(ids[0],ids[-1]+1))
    if expected=='mask':
        assert len(ev)==10 and min(float(h['rack_age']) for h in ev)>=.03999
        assert float(ev[-1]['rack_age'])>=.3999 and float(rows[ids[-1]+1]['rack_age'])<.001
    if expected=='push':
        for i in [ids[0]-1,*ids,ids[-1]+1]:
            mj.mj_setState(m,d,states[i],FLAGS)
            assert np.allclose(d.xfrc_applied[tote],[0,23 if i in ids else 0,0,0,0,0])
    release=next((t(h) for h in dock if h['action']=='Release together'),None)
    ma=expected=='mask'
    x6=round(len(cross)/25,4)
    r.update(trace_n=len(rows),clear_frames=sum(h['route']=='clear' for h in cross),step6_start_s=t(cross[0]) if cross else None,
             step6_observed_s=x6,step6_to_dock_s=x6 if dock else None,
             step6_span_mm=round(1000*np.ptp([float(h['box_x']) for h in cross]).item(),4) if cross else None,
             docked_xy_mm=r['xy_mm'] if r['s7'] else None,
             dock_start_s=t(dock[0]) if dock else None,release_s=release,
             dock_to_release_s=delta(release,t(dock[0])) if dock else None,
             event=expected,event_frames=len(ev),first_event_frame_s=t(ev[0]) if ev else None,
             last_event_frame_s=t(ev[-1]) if ev else None,
             hit_before_event=bool(int(ev[0]['hit_steps'])) if ev else None,
             last_masked_xy_mm=float(ev[-1]['xy_mm']) if ma else None,
             reacquired_xy_mm=float(rows[ids[-1]+1]['xy_mm']) if ma else None,
             reacquired_to_release_s=delta(release,t(rows[ids[-1]+1])) if ma else None,
             rack_age_last_mask_s=float(ev[-1]['rack_age']) if ma else None,
             timeout='timed out' in r['failure'])
    return r,states,rows
data=[];pairs=[];archive=[];checks=[]
baseline={int(h['seed']):h for h in read(project/'results/runs.csv')}
for seed in range(620101,620111):
    bycase={};base=None
    for case in CASES:
        r,states,rows=get(seed,case);data.append(r);bycase[case]=r
        if case=='plan':
            base=states; base_rows=rows
            old=baseline[seed]
            archive.append(dict(seed=seed,archive_pass=old['success'],local_pass=r['success'],archive_xy_mm=old['xy_mm'],local_xy_mm=r['xy_mm'],archive_sim_s=old['sim_s'],local_sim_s=r['sim_s'],archive_failure=old['failure'],local_failure=r['failure']))
            continue
        start=r['first_event_frame_s'] if r['event'] else r['step6_start_s']
        n=round(start*25)
        assert n>0 and np.array_equal(base[:n],states[:n]),(seed,case,'different state before treatment')
        if case=='no_clear':
            # Only the clear override can change a command. Check identity up to its first use.
            first=next((j for j,h in enumerate(base_rows) if h['route']=='clear'),len(base_rows))
            assert np.array_equal(base[:first],states[:first])
            if first==len(base_rows):assert np.array_equal(base,states)
        checks.append(dict(seed=seed,case=case,identical_pre_frames=n,before_s=start,event_s=r['event_s'],event_frames=r['event_frames'],verified=True))
    for treatment,reference in [('plan','no_clear'),('plan','wait'),('plan','direct'),('mask','freeze'),('mask','plan'),('push','plan')]:
        x,y=bycase[treatment],bycase[reference]
        e=dict(seed=seed,case=treatment,reference=reference,case_pass=x['success'],ref_pass=y['success'],case_hit=bool(x['contacts']),ref_hit=bool(y['contacts']),case_dock=x['s7'],ref_dock=y['s7'])
        for k in ('docked_xy_mm','step6_to_dock_s','part_max_mm','reacquired_xy_mm','reacquired_to_release_s','dock_to_release_s','sim_s'):
            e['delta_'+k]=delta(x[k],y[k])
        pairs.append(e)
summary=[]
for case in CASES:
    g=[r for r in data if r['case']==case]
    item=dict(case=case,n=len(g),full_pass=sum(r['success'] for r in g),probe_hit_trials=sum(r['contacts']>0 for r in g),dock_vision_timeouts=sum('docking vision timeout' in r['failure'] for r in g),cross_timeouts=sum(r['timeout'] for r in g),reached_docking=sum(r['last_step']==7 for r in g),docked=sum(r['s7'] for r in g),retained=sum(r['retained'] for r in g),event_trials=sum(bool(r['event_s']) for r in g))
    for k in ('step6_to_dock_s','docked_xy_mm','part_max_mm','step6_span_mm','sim_s','dock_to_release_s','last_masked_xy_mm','reacquired_xy_mm','reacquired_to_release_s'):
        item['median_'+k]=med(r[k] for r in g)
    summary.append(item)
save('trials.csv',data);save('summary.csv',summary);save('pairs.csv',pairs);save('baseline_vs_archive.csv',archive);save('checks.csv',checks)
print('70 validated trials, 60 matched state prefixes, 30 event checks.')
for s in summary:print(s)
