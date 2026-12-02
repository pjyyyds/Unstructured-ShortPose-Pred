"""Separate history-time and evaluation-time effects, fixing the five-point velocity model."""
import json
from pathlib import Path
import numpy as np
from evaluate import paired

HERE=Path(__file__).resolve().parent

def errors(history,truth,observed_times,query):
    centered=observed_times-observed_times.mean(1,keepdims=True)
    velocity=(history*centered[...,None]).sum(1)/(centered**2).sum(1)[:,None]
    return np.linalg.norm(query[...,None]*velocity[:,None]-truth,axis=-1).mean(1)

def main():
    cache=HERE.parent.parent.parent/'work/dec01-crosswalk'
    report={}
    for name in ('crosswalk','shared3066','beijing54','beijing47','pinns','imptc564'):
        with np.load(cache/(name+'.npz')) as d:
            xy,t,g=d['xy'],d['t'],d['clip']
            site=d['site'] if 'site' in d else np.zeros(len(xy),int)
        nom=np.broadcast_to(np.arange(-4,31)/10,t.shape)
        h=xy[:,:5]-xy[:,4:5]; truth=xy[:,5:]-xy[:,4:5]
        e={}
        for hn,ht in [('nominal',nom),('native',t)]:
            for qn,qt in [('nominal',nom),('native',t)]:
                e[f'{hn}_history__{qn}_query']=errors(h,truth,ht[:,:5],qt[:,5:]-qt[:,4:5])
        diff=e['native_history__native_query']-e['nominal_history__native_query']
        future=e['nominal_history__native_query']-e['nominal_history__nominal_query']
        report[name]=dict(n=len(t),ade_m={k:float(v.mean()) for k,v in e.items()},
            change_only_history_at_identical_native_queries=dict(delta_m=float(diff.mean()),ci95_m=paired(diff,site,g)),
            change_only_query_at_identical_nominal_history=dict(delta_m=float(future.mean()),ci95_m=paired(future,site,g)))
    (HERE/'clock-ablation.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(report['crosswalk'])
if __name__=='__main__':main()
