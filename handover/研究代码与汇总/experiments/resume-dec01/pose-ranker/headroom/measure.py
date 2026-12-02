"""Exhaust fixed seven-trajectory banks without refitting or changing deployed decisions."""
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np


HERE=Path(__file__).resolve().parent
R=HERE.parent
sys.path.insert(0,str(R.parent/'pose-ranker-action'))
from evaluate import verify_official


def ade(paths, truth):
    return np.linalg.norm(paths-truth,axis=-1).mean(axis=-1)


def independent_minimum(bank,truth):
    """A distinct enumeration: build two fold-pairs, sweep the first pair, reduce over the second."""
    if len(bank)==1:
        dx,dy=(bank[0]-truth).transpose(2,0,1)
        errs=np.hypot(dx,dy).mean(-1)
        return errs.min(),errs.min()
    left=(bank[0][:,None]+bank[1][None,:]).reshape(49,30,2)*.25
    right=(bank[2][:,None]+bank[3][None,:]).reshape(49,30,2)*.25
    lo=np.inf
    for a in left:
        dx,dy=(a+right-truth).transpose(2,0,1)
        lo=min(lo,np.hypot(dx,dy).mean(-1).min())
    same=np.inf
    for k in range(7):
        t=left[k*8]+right[k*8]-truth
        same=min(same,np.hypot(t[:,0],t[:,1]).mean())
    return lo,same


def score(path):
    with np.load(path,allow_pickle=False) as d:
        banks,truth,history=d['candidates'],d['truth'],d['history']
        pose,cv2,cv5=(d['p_'+k] for k in ('pose','last_two','five_point'))
        idx=d['idx_pose']
        masks={'all':np.ones(len(truth),bool)}
        if 'core' in d and banks.shape[0]==1:
            masks['visual_low_motion_core']=d['core']
        elif banks.shape[0]==4:
            low=np.linalg.norm(np.diff(history,axis=1),axis=-1).sum(1)<.5
            masks['low_motion']=low
            if 'occlusion' in d:
                oc=d['occlusion']
                cross=np.isin(oc,[0,1,2]).all(1)&np.isin(oc[:,:3],[1,2]).any(1)&(oc[:,3:]==0).all(1)
                masks['low_motion_occluded_to_clear']=low&cross
    f,n,k,nt,nxy=banks.shape
    assert (f in (1,4)) and (k,nt,nxy)==(7,30,2)
    comb=np.array(list(itertools.product(range(7),repeat=f)))
    aligned=(comb==comb[:,0:1]).all(1)
    assert len(comb)==7**f and aligned.sum()==7
    deploy=banks[np.arange(f)[:,None],np.arange(n)[None,:],idx].mean(0)
    np.testing.assert_array_equal(deploy,pose)
    np.testing.assert_allclose(banks[:,:,0].mean(0),cv2,rtol=0,atol=1e-12)
    np.testing.assert_allclose(banks[:,:,6].mean(0),cv5,rtol=0,atol=1e-12)
    truth_errors={j:ade(p,truth) for j,p in [('pose',pose),('last_two_cv',cv2),('five_point_cv',cv5)]}
    best=np.empty(n)
    tied_idx=np.empty(n)
    verified=0.
    for i,y in enumerate(truth):
        bank=banks[:,i]
        paths=bank[np.arange(f)[:,None],comb.T].mean(0)
        e=ade(paths,y)
        best[i],tied_idx[i]=e.min(),e[aligned].min()
        qa=independent_minimum(bank,y)
        verified=max(verified,float(np.max(np.abs([best[i]-qa[0],tied_idx[i]-qa[1]]))))
    assert verified<1e-12 and (best<=tied_idx+1e-12).all()
    assert (best<=truth_errors['pose']+1e-12).all()
    truth_errors['same_index_oracle']=tied_idx
    truth_errors['all_combinations_oracle']=best
    r=dict(input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),combination_count=len(comb),
           max_abs_verification_difference_m=verified,subsets={})
    for tag,mask in masks.items():
        m={arm:float(e[mask].mean()) for arm,e in truth_errors.items()}
        best_fixed='last_two_cv' if m['last_two_cv']<=m['five_point_cv'] else 'five_point_cv'
        comparator=truth_errors[best_fixed][mask]
        eachline=np.minimum(truth_errors['last_two_cv'][mask],truth_errors['five_point_cv'][mask])
        gap=comparator-best[mask]
        r['subsets'][tag]=dict(n=int(mask.sum()),ade_m=m,stronger_fixed_baseline=best_fixed,
            hindsight_reduction_vs_stronger_fixed_m=float(gap.mean()),
            wins_at_least_10cm_vs_fixed=int((gap>=.1).sum()),
            wins_at_least_10cm_vs_both_lines=int(((eachline-best[mask])>=.1).sum()),
            actual_pose_wins_at_least_10cm_vs_fixed=int(((comparator-truth_errors['pose'][mask])>=.1).sum()))
    if 'visual_low_motion_core' in masks:
        m=masks['visual_low_motion_core']
        full=verify_official(history[m],truth[m])[0][:,1].astype(bool)
        assert full.sum()==5 and f==1
        selected=np.flatnonzero(m)[full]
        out=[]
        for i in selected:
            b=banks[0,i]
            fits=verify_official(np.repeat(history[i:i+1],7,axis=0),b)[0][:,1].astype(bool)
            e=ade(b,truth[i])
            assert fits.any()
            out.append(dict(stop_candidates=int(fits.sum()),unrestricted_oracle_ade_m=float(e.min()),
                            event_oracle_ade_m=float(e[fits].min()),pose_ade_m=float(truth_errors['pose'][i]),
                            last_two_ade_m=float(truth_errors['last_two_cv'][i])))
        r['core_true_stops']={'per_case':out,'mean':{k:float(np.mean([v[k] for v in out])) for k in out[0]}}
    return r


def main():
    cohorts={'pinns':R/'core-validation/full_predictions.npz','beijing_previous':R/'local/beijing_predictions.npz',
             'beijing_new':R/'new-validation/local/forecasts.npz'}
    result={k:score(v) for k,v in cohorts.items()}
    (HERE/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for c,r in result.items():
        for s,b in r['subsets'].items(): print(c,s,b)
        if 'core_true_stops' in r: print('true stops',r['core_true_stops'])


if __name__=='__main__':
    main()
