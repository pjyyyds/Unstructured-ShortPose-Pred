"""Fit on three source locations; classify onset and predict conditional initial direction."""
import argparse
import json
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment

ARMS=('motion','pose')

def fit(x,y,site):
    y=y.astype(float)
    if len(np.unique(y))<2:
        return (np.zeros(x.shape[1]),np.ones(x.shape[1]),np.zeros(x.shape[1]),float(y.mean() if len(y) else 0.),True)
    w=np.zeros(len(y))
    for c in (0,1):
        keep=y==c
        _,idx,counts=np.unique(site[keep],return_inverse=True,return_counts=True)
        w[keep]=.5/(len(counts)*counts[idx])
    mu=w@x
    sd=np.sqrt(w@((x-mu)**2));sd[sd<1e-8]=1.
    X=np.column_stack([np.ones(len(x)),np.clip((x-mu)/sd,-3,3)])
    R=np.diag(np.r_[0.,np.full(x.shape[1],.1)])
    beta=np.zeros(X.shape[1])
    for _ in range(80):
        p=np.exp(-np.logaddexp(0.,-(X@beta)))
        grad=X.T@(w*(p-y))+R@beta
        step=np.linalg.solve(X.T@((w*p*(1-p))[:,None]*X)+R,grad)
        beta-=step
        if np.linalg.norm(step)<1e-11:break
    assert np.linalg.norm(grad)<1e-7
    return mu,sd,beta[1:],float(beta[0]),False

def score(par,x):
    mu,sd,b,b0,const=par
    if const:return np.full(len(x),b0)
    return np.exp(-np.logaddexp(0.,-(b0+np.clip((x-mu)/sd,-3,3)@b)))

def train(d):
    site=d['site']; sites=np.unique(site); y=d['y']; out={}
    for held in sites:
        base=site!=held; model={}
        for arm in ARMS:
            x=d[arm]; inner=np.full(len(x),np.nan)
            def estimate(mask):
                r=mask&(y|d['still'])
                return fit(x[r],y[r],site[r])
            for s in sites[sites!=held]:
                valid=site==s
                inner[valid]=score(estimate(base&~valid),x[valid])
            neg=np.sort(inner[base&~y])[::-1]
            assert len(neg) and np.isfinite(neg).all()
            threshold=np.nextafter(neg[len(neg)//20],np.inf)
            nvec=2 if arm=='motion' else 4
            keep=base&d['direction_valid']
            X=d['vectors'][keep,:nvec]
            _,ix,cnt=np.unique(site[keep],return_inverse=True,return_counts=True)
            w=1/(len(cnt)*cnt[ix])
            A=np.einsum('n,nid,njd->ij',w,X,X)
            b=np.einsum('n,nid,nd->i',w,X,d['direction'][keep])
            model[arm]=(estimate(base),threshold,np.linalg.solve(A+np.eye(nvec)*.1,b))
        out[held]=model
    return out

def apply(d,models):
    n=len(d['y']); scores={k:np.zeros(n) for k in ARMS}; alarms={k:np.zeros(n,bool) for k in ARMS}
    headings={k:np.zeros((n,2)) for k in ('slope',)+ARMS}
    headings['slope']=d['vectors'][:,0].copy()
    for s,model in models.items():
        r=d['site']==s
        for arm,(par,cut,b) in model.items():
            scores[arm][r]=score(par,d[arm][r]);alarms[arm][r]=scores[arm][r]>=cut
            v=d['vectors'][r,:len(b)].transpose(0,2,1)@b; z=np.linalg.norm(v,axis=1,keepdims=True)
            headings[arm][r]=np.divide(v,z,out=np.zeros_like(v),where=z>=.1)
    return scores,alarms,headings

def earliest(d,mask,excluded=()):
    seen=set(excluded);pairs=[]
    for i in sorted(np.flatnonzero(mask),key=lambda i:(str(d['clip'][i]),int(d['actor'][i]),int(d['t'][i]))):
        key=(str(d['clip'][i]),int(d['actor'][i]))
        if key not in seen:seen.add(key);pairs.append(i)
    return np.array(pairs,int),seen

def blocks(d):
    return [d['pose'][:,-10:],d['match_motion'],d['match_quality']]

def matches(d,source,mask):
    parts=[]; sites={}
    for s in np.unique(d['site']):
        r=mask&(d['site']==s); tr=source['site']!=s
        # Choose the earliest event even when its pose is insufficient; no search for a better later event.
        p,case_actors=earliest(d,r&d['y'])
        q,_=earliest(d,r&d['still'],case_actors)
        info={'case_actors':len(p),'control_actors':len(q)}
        p=p[d['posture_ok'][p]];q=q[d['posture_ok'][q]]
        info.update(usable_cases=len(p),usable_controls=len(q));sites[str(s)]=info
        if not len(p) or not len(q):info['paired']=0;continue
        ds=[]
        for x,xtr in zip(blocks(d),blocks(source)):
            sd=np.maximum(.05,xtr[tr].std(0))
            ds.append(np.sqrt((((x[p,None]-x[None,q])/sd)**2).mean(2)))
        dist=np.sqrt(np.mean(np.array(ds)**2,axis=0))
        cost=np.concatenate((np.where(dist<=1.,dist,1e7),np.full((len(p),len(p)),len(p)+1.)),axis=1)
        rows,cols=linear_sum_assignment(cost)
        ok=cols<len(q); rows,cols=rows[ok],cols[ok]
        assert (dist[rows,cols]<=1.).all()
        parts.extend([(int(p[i]),int(q[j]),float(dist[i,j]),*[float(a[i,j]) for a in ds]) for i,j in zip(rows,cols)])
        info['paired']=len(rows)
    return parts,sites

def AUC(y,p):
    dif=p[y,None]-p[None,~y]
    return float((np.sum(dif>0)+.5*np.sum(dif==0))/dif.size) if dif.size else None

def angle_stats(mask,valid,heading,truth,alarm=None):
    r=mask&valid
    use=r&(np.linalg.norm(heading,axis=1)>.5)
    dot=(heading[use]*truth[use]).sum(1)
    ang=np.degrees(np.arccos(dot.clip(-1,1)))
    ok=ang<=45
    return dict(evaluable=int(r.sum()),answered=int(use.sum()),mean_deg=float(ang.mean()) if len(ang) else None,
                median_deg=float(np.median(ang)) if len(ang) else None,within45=int(ok.sum()),over90=int((ang>90).sum()),
                near_reverse135=int((ang>=135).sum()),trigger_and_within45=int((ok&alarm[use]).sum()) if alarm is not None else None)

def summarize(d,m,scores,alarms,headings):
    y=d['y']; r=m
    msg={'eligible':int(r.sum()),'starts':int((r&y).sum()),'eligible_neg':int((r&~y).sum()),
         'still':int((r&d['still']).sum()),'eligible_directions':int((r&d['direction_valid']).sum()),
         'classification':{},'heading':{}}
    for arm in ARMS:
        a=alarms[arm]
        msg['classification'][arm]=dict(tp=int((r&y&a).sum()),fp=int((r&~y&a).sum()),
                            strict_fp=int((r&d['still']&a).sum()),auc=AUC(y[r],scores[arm][r]))
    common=(np.linalg.norm(headings['motion'],axis=1)>.5)&(np.linalg.norm(headings['pose'],axis=1)>.5)
    zero=(np.linalg.norm(d['vectors'][:,:2],axis=2)==0).all(1)
    for name,sub in [('all',r),('shared_support',r&common),('all_three_shared',r&common&(np.linalg.norm(headings['slope'],axis=1)>.5)),('no_ground_velocity_direction',r&zero),('exactly_still_history',r&d['exact_stationary'])]:
        msg['heading'][name]={a:angle_stats(sub,d['direction_valid'],h,d['direction'],alarms.get(a)) for a,h in headings.items()}
    return msg

def evaluate(d,source,models,masks):
    sc,al,hd=apply(d,models);summ={}
    for name,r in masks.items():
        stats=summarize(d,r,sc,al,hd)
        pairs,sites=matches(d,source,r)
        score_pairs={}
        for a,p in sc.items():
            diff=np.array([p[u]-p[v] for u,v,*_ in pairs])
            score_pairs[a]=dict(wins=int((diff>0).sum()),ties=int((diff==0).sum()),losses=int((diff<0).sum()),
                                fraction=float(((diff>0).sum()+.5*(diff==0).sum())/len(diff)) if len(diff) else None)
        ds=np.array([row[2:] for row in pairs])
        stats['match']={'n':len(pairs),'ranking':score_pairs,'by_site':sites,
                        'distance_mean_total_gait_motion_quality':ds.mean(0).tolist() if len(ds) else [],
                        'distance_max_total_gait_motion_quality':ds.max(0).tolist() if len(ds) else [],
                        'pairs_eligible_row_indices':[list(row) for row in pairs]}
        stats['by_site']={str(s):summarize(d,r&(d['site']==s),sc,al,hd) for s in np.unique(d['site'])}
        summ[name]=stats
        print('ONSET',name,stats['eligible'],stats['starts'],stats['eligible_neg'],stats['still'],stats['match']['n'],
              json.dumps(stats['classification']),json.dumps(stats['match']['ranking']),flush=True)
        print('DIRECTION',name,stats['eligible_directions'],json.dumps(stats['heading']['all']),flush=True)
    arrays={**{'score_'+k:v for k,v in sc.items()},**{'alarm_'+k:v for k,v in al.items()},**{'heading_'+k:v for k,v in hd.items()}}
    return summ,arrays

def main():
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('output',type=Path);p.add_argument('--transfer',type=Path);p.add_argument('--phase',type=Path)
    args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True)
    with np.load(args.source) as z:src=dict(z)
    models=train(src);weights={}
    for s,byarm in models.items():
        for arm,(cl,th,b) in byarm.items():
            for j,v in enumerate((*cl,th,b)):weights[f'{s}_{arm}_{j}']=v
    np.savez_compressed(args.output/'weights.npz',**weights)
    jobs=[('original',src,{'all':np.ones(len(src['y']),bool),'core':src['core']})]
    if args.transfer:
        with np.load(args.transfer) as z:d=dict(z)
        prim=d['mask_first_stationary']
        groups=dict(episode=prim,episode_new_keys=prim&~d['mask_legacy'],event_aligned=d['mask_case'],
            physical_visual=d['mask_visual'],physical_core=d['core'])
        jobs.append(('transfer',d,groups))
    if args.phase:
        with np.load(args.phase) as z:phase=dict(z)
        affected=phase['ambiguous_frame_origin']; main=phase['mask_first_stationary']
        jobs.append(('phase',phase,{'episode_plus_one':main,'affected_episodes_plus_one':main&affected}))
    for name,d,groups in jobs:
        res,arr=evaluate(d,src,models,groups)
        (args.output/(name+'.json')).write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
        np.savez_compressed(args.output/(name+'.npz'),**arr)
    print('ONSET_DIRECTION_COMPLETE')
if __name__=='__main__':main()
