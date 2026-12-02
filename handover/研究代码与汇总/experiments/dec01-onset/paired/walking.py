import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment
D=Path(__file__).resolve().parent
import prepare
from prepare import original
import importlib.util
spec=importlib.util.spec_from_file_location('onset_challenge',D/'run.py')
study=importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)

def main():
    d=original()
    h,y=d['history'],d['truth']
    delta=np.diff(np.concatenate([h,y],axis=1),axis=1)/.1
    smooth=delta.copy()
    smooth[:,1]=(delta[:,0]+delta[:,1])/2
    smooth[:,2:]=(delta[:,2:]+delta[:,1:-1]+delta[:,:-2])/3
    speed=np.linalg.norm(smooth,axis=-1)
    ref=speed[:,1:4].mean(1)
    walking=(ref>=.6)&(speed[:,4:]>=.6).all(1)
    valid,truth=prepare.event_flags(h,y)
    assert not (walking&valid[:,0]).any()
    with np.load(D/'features.npz') as z:src=dict(z)
    y=truth[:,0]
    selected=np.flatnonzero(walking|y)
    site=d['site'][selected];clip=d['clip'][selected];actor=d['person_id'][selected];t=d['t0'][selected]
    gait=np.zeros((len(t),10));j=d['joints'][selected];heights=d['bbox'][selected,:,3]
    qual=np.column_stack([j[...,2].clip(0,1).mean((1,2)),np.log1p(heights.mean(1))])
    readable=((j[:,:,5:,2]>=.2).sum(2)>=6).sum(1)>=3
    for s in np.unique(site):
        r=site==s
        obs=prepare.rank.proposals(prepare.RANK/'bundle',s,h[selected][r],j[r],heights[r])
        gait[r]=obs[4]
    meta=dict(clip=clip,actor=actor,t=t)
    rows=[];detail={}
    for s in np.unique(site):
        test=site==s;sr=src['site']!=s
        p,a=study.earliest(meta,test&y[selected])
        q,_=study.earliest(meta,test&walking[selected],a)
        before=[len(p),len(q)]
        p=p[readable[p]];q=q[readable[q]]
        if not len(p) or not len(q):
            detail[str(s)]=dict(case_people=before[0],walking_people=before[1],paired=0)
            continue
        ds=[]
        for x,xs in [(gait,src['pose'][:,-10:]),(qual,src['match_quality'])]:
            sd=np.maximum(.05,xs[sr].std(0))
            ds.append(np.sqrt((((x[p,None]-x[None,q])/sd)**2).mean(2)))
        dist=np.sqrt((ds[0]**2+ds[1]**2)/2)
        cost=np.column_stack([np.where(dist<=1,dist,1e7),np.full((len(p),len(p)),len(p)+1.)])
        left,right=linear_sum_assignment(cost);good=right<len(q)
        assert (dist[left[good],right[good]]<=1).all()
        for i,jj in zip(left[good],right[good]):
            rows.append((int(selected[p[i]]),int(selected[q[jj]]),dist[i,jj],ds[0][i,jj],ds[1][i,jj]))
        detail[str(s)]=dict(case_people=before[0],walking_people=before[1],paired=int(good.sum()))
    a=np.array(rows)
    p=a[:,0].astype(int);q=a[:,1].astype(int)
    assert len(q)==len(set(zip(d['clip'][q],d['person_id'][q])))
    report=dict(whole_windows=len(smooth),start_cases=int(y.sum()),persistent_walkers=int(walking.sum()),
        walking_eligible_for_start=int((walking&valid[:,0]).sum()),pairs=len(p),
        walking_pairs_eligible_for_start=int(valid[q,0].sum()),numerator_correctly_excluded=len(q),
        distance_average_total_gait_quality=a[:,2:].mean(axis=0).tolist(),distance_max_total_gait_quality=a[:,2:].max(axis=0).tolist(),
        mean_reference_speed_m_s_start=float(ref[p].mean()),mean_reference_speed_m_s_walk=float(ref[q].mean()),
        by_site=detail,pairs_source_indices=a.tolist())
    (D/'walking-results.json').write_text(json.dumps(report,indent=2)+'\n')
    print({k:v for k,v in report.items() if k not in ('pairs_source_indices','by_site')})
if __name__=='__main__':main()
