"""Apply the source-frozen action trigger to independent panels of real Beijing observations."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def match_distance(a,b,ha,hb):
    # Body coordinates in image height units, centered independently at the observed hips.
    qa=a[...,2]>=.2;qb=b[...,2]>=.2
    mask=qa&qb
    frames=mask[:,11]&mask[:,12]&(mask.sum(1)>=8)
    if frames.sum()<3: return np.inf
    norm=lambda x,h:(x[...,:2]-x[:,11:13,:2].mean(1)[:,None])/h[:,None,None]
    delta=np.linalg.norm(norm(a,ha)-norm(b,hb),axis=2)
    return float(np.mean([delta[k,mask[k]].mean() for k in np.flatnonzero(frames)]))

def matches(data,speed):
    cases=np.flatnonzero(data['case']); controls=np.flatnonzero(data['control'])
    m,n=len(cases),len(controls)
    if not m or not n:return []
    cost=np.full((m,n+m),1e8)
    dist=np.full((m,n),np.inf)
    for r,i in enumerate(cases):
        cost[r,n+r]=1e6
        for c,j in enumerate(controls):
            if data['site'][i]!=data['site'][j] or data['actor'][i]==data['actor'][j]:continue
            v=match_distance(data['joints'][i],data['joints'][j],data['height'][i],data['height'][j])
            if np.isfinite(v):
                dist[r,c]=v
                cost[r,c]=1000*float(data['seq'][i]!=data['seq'][j])+v+1e-9*abs(speed[i]-speed[j])+1e-13*(r+1)*(c+1)
    rows,cols=linear_sum_assignment(cost)
    return [(int(cases[r]),int(controls[c]),float(dist[r,c])) for r,c in zip(rows,cols) if c<n and np.isfinite(dist[r,c])]


def direction_summary(mask,xy,t,on,event):
    err=[]; target=0;ref=0; lengths=[]; skipped=0
    for i in np.flatnonzero(mask&event):
        j=int(on[i])
        if j<0 or j+14>=35:skipped+=1;continue
        observed=xy[i,14+j]-xy[i,4+j]
        if np.linalg.norm(observed)<.30:continue
        target+=1;lengths.append(float(np.linalg.norm(observed)))
        h=xy[i,:5]; ht=t[i,:5]/1e6;tc=ht-ht.mean()
        velocity=(h*tc[:,None]).sum(0)/(tc@tc)
        if np.linalg.norm(h[4]-h[0])<.03 or np.linalg.norm(velocity)<1e-12:continue
        ref+=1
        e=np.degrees(np.arctan2(abs(velocity[0]*observed[1]-velocity[1]*observed[0]),velocity@observed))
        err.append(float(e))
    return dict(targets=target,covered=ref,abstained=target-ref,late_start_without_1s=skipped,
                median_deg=float(np.median(err)) if err else None,reversed_gt90=sum(e>90 for e in err),within45=sum(e<=45 for e in err),
                heading_errors_deg=err,net_displacements_m=lengths)


def run(inputs,package,out):
    np.seterr(invalid='raise')
    sys.path.insert(0,str(package))
    sys.path.insert(0,str(package/'bundle'))
    import run as rank
    from fit_actions import event_flags, score
    torch.set_num_threads(1)
    rank.check_bundle(package/'bundle')
    with np.load(inputs) as d: data={k:d[k] for k in d}
    xy=data['xy'];h=xy[:,:5];f=xy[:,5:]
    n=len(h);eligible=data['eligible'];event=data['event']
    official,labels=event_flags(h,f)
    np.testing.assert_array_equal(official[:,0],eligible);np.testing.assert_array_equal(labels[:,0],event)
    hspeed=np.diff(h,axis=1)/.1
    smooth=hspeed.copy()
    smooth[:,1]=hspeed[:,:2].mean(1);smooth[:,2:]=(hspeed[:,:-2]+hspeed[:,1:-1]+hspeed[:,2:])/3
    speed=np.linalg.norm(smooth[:,1:],axis=2).mean(1)
    scores={}; flags={}
    with np.load(package/'coefficients.npz') as coef:
        for arm,j in [('motion_quality',3),('pose',4)]:
            folds=[];votes=[]
            for site in rank.SITES:
                obs=rank.proposals(package/'bundle',site,h,data['joints'],data['height'])
                x=np.column_stack((obs[2][:,:-6],obs[j]))
                params=[coef[f'{site}_{arm}_0_{i}'] for i in range(6)]
                prob=score(params[:5],x);folds.append(prob);votes.append(prob>=params[5])
            scores[arm]=np.mean(folds,axis=0)
            flags[arm]=eligible&(np.sum(votes,axis=0)>=3)
    matched=matches(data,speed)
    steady=np.linalg.norm(f,axis=2).max(1)<=.2
    hist_low=np.linalg.norm(np.diff(h,axis=1),axis=2).sum(1)<.5
    result={}
    for tag,mask in [('primary',data['primary']),('primary_low',data['primary']&hist_low),('secondary',data['case']|data['control']),
                     ('secondary_no_prior_overlap',(data['case']|data['control'])&~data['prior_overlap'])]:
        g={'windows':int(mask.sum()),'start_eligible':int((eligible&mask).sum()),
           'positive':int((mask&event).sum()),'negative':int((mask&eligible&~event).sum()),
           'negative_stays_within_20cm':int((mask&eligible&~event&steady).sum()),'direction':direction_summary(mask,xy,data['dt_us'],data['on'],event)}
        for a,flag in flags.items():
            g[a]=dict(tp=int((flag&event&mask).sum()),fp=int((flag&eligible&~event&mask).sum()))
        result[tag]=g
        print('BEIJING_ONSET',tag,json.dumps(g,allow_nan=False),flush=True)
    pairs=[]
    for i,j,dist in matched:
        pairs.append(dict(case=i,control=j,pose_distance=dist,same_sequence=bool(data['seq'][i]==data['seq'][j]),
                          control_stays_within_20cm=bool(steady[j]),**{a+'_case_minus_control':float(v[i]-v[j]) for a,v in scores.items()}))
    result['pairs']=pairs
    result['pair_summary']={}
    for tag,pp in [('all',pairs),('tight',[p for p in pairs if p['pose_distance']<=.1])]:
        r={'n':len(pp),'same_sequence':sum(p['same_sequence'] for p in pp),'stationary_controls':sum(p['control_stays_within_20cm'] for p in pp)}
        for arm in scores:
            diff=np.asarray([p[arm+'_case_minus_control'] for p in pp])
            r[arm]=dict(case_above=int((diff>0).sum()),equal=int((diff==0).sum()))
        result['pair_summary'][tag]=r
        print('BEIJING_MATCH',tag,json.dumps(r,allow_nan=False))
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'scores.npz',**scores,**{'flag_'+a:j for a,j in flags.items()})
    (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('inputs','package','out'):p.add_argument(name,type=Path)
    a=p.parse_args();run(a.inputs,a.package,a.out)
