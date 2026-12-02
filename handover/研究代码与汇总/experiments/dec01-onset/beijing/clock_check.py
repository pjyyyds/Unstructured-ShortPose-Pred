"""Sensitivity of the 36 retained Beijing labels to the recorded exposure intervals.

Keep panel membership, all cutoffs and the source speed-filter order fixed. Express each
velocity as displacement divided by the observed interval, plus a duration-weighted
version of the same trailing filter. The original nominal 10 Hz rule is reproduced first.
"""
import argparse
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent

def measurements(xy,times,weighted):
    dt=np.diff(times,axis=1)
    disp=np.diff(xy,axis=1)
    speed_vectors=disp/dt[:,:,None]
    def trailing(a):
        sums=a.copy()
        sums[:,1:]+=a[:,:-1]
        sums[:,2:]+=a[:,:-2]
        return sums
    if weighted:
        filtered=trailing(disp)/trailing(dt)[:,:,None]
    else:
        filtered=trailing(speed_vectors)/np.minimum(np.arange(1,35),3)[None,:,None]
    speeds=np.linalg.norm(filtered,axis=2)
    ref=speeds[:,1:4].mean(1)
    runs=np.lib.stride_tricks.sliding_window_view(speeds[:,4:]>=.6,3,axis=1).all(-1)
    onset=np.where(runs.any(1),runs.argmax(1),-1)
    return ref, onset

def main(census):
    with np.load(HERE.parents[2]/"work/dec01-beijing-onset/inputs.npz") as d:
        d=dict(d)
    xy=d["xy"];times=d["dt_us"]*1e-6
    grid=np.tile(np.arange(35)*.1,(len(xy),1))
    ref,base=measurements(xy,grid,False)
    low=ref<=.2
    np.testing.assert_array_equal(low,d["eligible"])
    np.testing.assert_array_equal(base,d["on"])
    result={}
    for mode,weighted in [("native_velocity",False),("native_duration_weighted",True)]:
        ref,on=measurements(xy,times,weighted)
        low=ref<=.2
        out={}
        for name in ("primary","case","control"):
            ii=np.flatnonzero(d[name]);now=low[ii]&(on[ii]>=0)
            old=d["event"][ii]
            out[name]={"n":len(ii),"eligible":int(low[ii].sum()),"starts":int(now.sum()),
                       "eligibility_changed":int((low[ii]!=d["eligible"][ii]).sum()),
                       "start_label_changed":int((now!=old).sum()),
                       "both_start_onset_shift_samples":(on[ii][now&old]-base[ii][now&old]).tolist()}
        result[mode]=out
        if census:
            import stage
            def measure(x, us):
                refs, starts=measurements(x[None],us[None]*1e-6,weighted)
                return float(refs[0]), int(starts[0])
            items,prim,pos,neg,stat=stage.collect(event_measure=measure)
            keys=json.loads((stage.CACHE/"mapping.json").read_text())
            old={k:{tuple(keys[i]) for i in np.flatnonzero(d[k])} for k in ("primary","case","control")}
            lookup={stage.key(w):w for w in items}
            out["recensus"]={"clock_valid_candidates":stat["counts"]["complete_clock_valid_windows"],
                "case_unique_people":len({(s,p) for s,p,t in pos}),"primary_eligible":sum(lookup[k]["eligible"] for k in prim),
                "primary_starts":sum(lookup[k]["event"] for k in prim),"panels":{
                name:{"n":len(group),"same_original_decision_keys":len(group&old[name])}
                for name,group in (("primary",prim),("case",pos),("control",neg))}}
    (HERE/("clock-sensitivity.json" if census else "clock-sensitivity-selected.json")).write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--census",action="store_true")
    main(parser.parse_args().census)
