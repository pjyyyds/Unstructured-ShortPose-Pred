"""Apply frozen PINNS event selector to new DAIR, using each fold's source clock and threshold."""
import json
import numpy as np
import torch

from evaluate import HERE, WORK, PHYSICAL, EVENTS, eligibility_scores, verify_official, count_events, paired, sha
from select_events import RANK, load_ranker, adjust, apply_coefficients


def main():
    rank=load_ranker()
    torch.set_num_threads(1)
    coeff=HERE/'event_selection_coefficients.npz'
    source=HERE/'event_selection.json'
    assert sha(source)=='b1b467d8816be2558adae31895a76d16ea6322ff54c91b981b8afd70374030d7'
    cuts=json.loads(source.read_text())['fold_thresholds']
    archive=RANK/'new-validation/local/forecasts.npz'
    cohort=WORK/'dair-validation-cache/validation-derived.npz'
    with np.load(cohort) as d,np.load(archive) as r:
        h=d['history']
        np.testing.assert_array_equal(r['history'],h)
        joints,height=d['joints'],d['height']
        bank=r['candidates']
        original=r['idx_original']
    ii=np.arange(len(h))
    arms=('motion_quality','pose')
    paths={arm:[] for arm in arms}
    with np.load(coeff) as learned:
        for fold,site in enumerate(rank.SITES):
            obs=rank.proposals(RANK/'bundle',site,h,joints,height)
            np.testing.assert_allclose(bank[fold],obs[0],atol=1e-9,rtol=0)
            np.testing.assert_array_equal(original[fold],obs[1])
            feasible=[]
            for p in bank[fold].transpose(1,0,2,3):
                valid,score=eligibility_scores(h,p)
                feasible.append((score>=PHYSICAL)&valid)
            feasible=np.stack(feasible,axis=1)
            for arm,extra in zip(arms,obs[3:5]):
                x=np.column_stack([obs[2][:,:-6],extra])
                cut=np.array(cuts[site][arm]['thresholds'])
                scores=[]
                for c in range(2):
                    weights=[learned[f'{site}_{arm}_{c}_{k}'] for k in range(5)]
                    scores.append(apply_coefficients(weights,x))
                chosen=adjust(h,bank[fold],feasible,original[fold],np.column_stack(scores),valid,cut,ii)
                paths[arm].append(bank[fold,ii,chosen])
    frozen={a:np.stack(v).mean(axis=0) for a,v in paths.items()}
    with np.load(cohort) as d:
        truth=d['truth']; occ=d['occlusion']
    y,valid,_=verify_official(h,truth)
    low=np.linalg.norm(np.diff(h,axis=1),axis=-1).sum(1)<.5
    trans=np.isin(occ,[0,1,2]).all(1)&(occ[:,:3]>0).any(1)&(occ[:,-2:]==0).all(1)
    pred={a:verify_official(h,p)[0] for a,p in frozen.items()}
    out=dict(source_thresholds_sha256=sha(source),source_coefficients_sha256=sha(coeff),
             reproduced_source_selection_sha256=sha(HERE/'event_selection_indices.npz'),
             protocol_sha256=sha(HERE/'validation47_protocol.md'), external_inputs_sha256=sha(cohort),
             source_initialization=42,subsets={})
    for group,mask in [('all',np.ones(len(h),bool)),('low_displacement',low),('grade_transition_low',low & trans)]:
        result=out['subsets'][group]={'n':int(mask.sum())}
        if mask.any():
            result['ade_m']={a:float(np.linalg.norm(p[mask]-truth[mask],axis=-1).mean()) for a,p in frozen.items()}
        for c,name in enumerate(EVENTS):
            ok=valid[:,c]&mask
            result[name]={a:count_events(p[:,c],y[:,c],ok) for a,p in pred.items()}
            result[name]['paired']={n:paired(pred[arms[0]][:,c],pred[arms[1]][:,c], ok & flag)
                                     for n,flag in [('positives',y[:,c]),('negatives',~y[:,c])]}
    (HERE/'event_selection_validation47.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps(out['subsets']['all']))
if __name__=='__main__':
    main()
