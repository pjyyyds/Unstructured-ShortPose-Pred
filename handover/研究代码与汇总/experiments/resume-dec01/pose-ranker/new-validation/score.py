"""Score a held-out DAIR validation cohort with source-frozen seven-candidate rankers."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch


def run(bundle, inputs, output):
    sys.path.insert(0,str(bundle))
    from run import check_bundle, predict_external, paired_ci, sha
    torch.set_num_threads(1)
    check_bundle(bundle)
    with np.load(inputs,allow_pickle=False) as d:
        h,joints,height=(d[k] for k in ('history','joints','height'))
        truth,site,seq,actor=(d[k] for k in ('truth','site','seq','actor'))
        occ=d['occlusion']
        clocks=d['timestamps_us'] if 'timestamps_us' in d else None
    n=len(h)
    assert n and h.shape==(n,5,2) and height.shape==(n,5)
    assert joints.shape==(n,5,17,3) and truth.shape==(n,30,2) and occ.shape==(n,5)
    assert all(len(x)==n and x.ndim==1 for x in (site,seq,actor))
    for v in [h,truth,joints,height]:
        assert np.isfinite(v).all()
    assert (height>0).all()
    strata_len=np.linalg.norm(np.diff(h,axis=1),axis=-1).sum(1)
    # No test outcomes or subgroup membership enter any prediction or score model.
    paths,choice=predict_external(bundle,bundle/'source_coefficients.npz',h,joints,height)
    yhat={k:paths[np.arange(4)[:,None],np.arange(n)[None,:],v].mean(0) for k,v in choice.items()}
    scores={k:np.linalg.norm(y-truth,axis=2) for k,y in yhat.items()}
    def grouped(v,grp):
        return float(np.mean([v[grp==g].mean() for g in np.unique(grp)]))
    person=np.array([f'{s}/{c}/{a}' for s,c,a in zip(site,seq,actor)])
    seq=np.array([f'{s}/{c}' for s,c in zip(site,seq)])
    known=np.isin(occ,[0,1,2]).all(1)
    visible_occ=((occ==1)|(occ==2)).any(1)
    unknown=set(np.unique(occ).tolist())-{0,1,2}
    clears=known&((occ[:,:3]>0).any(1))&(occ[:,3:]==0).all(1)
    strata={'source_occluded_to_clear':clears,'low_path_and_clears':(strata_len<.5)&clears,'all':np.ones(n,bool),'low_path_lt0p5m':strata_len<.5,'observed_occlusion':visible_occ,
            'low_path_and_occlusion':(strata_len<.5)&visible_occ}
    report=dict(n=n,source_coefficients_sha256=sha((bundle/'source_coefficients.npz').read_bytes()),
                cohort_sha256=sha(inputs.read_bytes()),protocol_sha256=sha((bundle/'new-protocol.md').read_bytes()),
                fully_known_occlusion=int(known.sum()),other_occlusion_values=sorted(unknown),
                historical_occlusion_counts={str(k):int(v) for k,v in zip(*np.unique(occ,return_counts=True))},subsets={})
    if clocks is not None:
        assert clocks.shape==(n,35) and (np.diff(clocks,axis=1)>0).all()
        report['elapsed_s']={'historical_first_to_decision':np.quantile((clocks[:,4]-clocks[:,0])/1e6,[0,.5,1]).tolist(),
                             'decision_to_last_future':np.quantile((clocks[:,-1]-clocks[:,4])/1e6,[0,.5,1]).tolist()}
    for name,m in strata.items():
        gs,ss,ps=site[m],seq[m],person[m]
        groups=dict(n=int(m.sum()),sites=len(np.unique(gs)),seqs=len(np.unique(ss)),actors=len(np.unique(ps)))
        report['subsets'][name]=groups
        if not m.any():
            continue
        groups['metrics']={}
        for arm,S in scores.items():
            e=S[m].mean(1)
            groups['metrics'][arm]=dict(ade_m=float(e.mean()),fde_m=float(S[m,-1].mean()),person_equal_ade=grouped(e,ps),
                                       site_equal_ade=grouped(e,gs),seq_equal_ade=grouped(e,ss),
                                       per_site={str(s):dict(n=int((gs==s).sum()),ade_m=float(e[gs==s].mean())) for s in np.unique(gs)})
        groups['pose_minus']={}
        for arm in ('motion_quality','common','shuffled','five_point','last_two','original'):
            delta=(scores['pose'][m]-scores[arm][m]).mean(1)
            # When every stratum contains a single sequence, stratified bootstrap has no variability.
            resample=any(len(np.unique(ss[gs==s]))>1 for s in np.unique(gs))
            groups['pose_minus'][arm]=paired_ci(delta,gs,ss) if resample else dict(delta_m=float(delta.mean()),ci95_m=None)
        groups['folds_selecting_ols']={a:(j[:,m]==6).sum(1).tolist() for a,j in choice.items()}
    output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output/'forecasts.npz',history=h,truth=truth,site=site,clip=seq,actor=actor,occlusion=occ,
                        candidates=paths,**{'p_'+k:y for k,y in yhat.items()},**{'idx_'+k:j for k,j in choice.items()})
    (output/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for name,g in report['subsets'].items():
        print(name,g['n'],json.dumps({k:v['ade_m'] for k,v in g.get('metrics',{}).items()}),json.dumps(g.get('pose_minus',{})))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('bundle','inputs','out'):
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    run(a.bundle,a.inputs,a.out)
