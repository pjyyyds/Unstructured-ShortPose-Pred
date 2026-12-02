"""Source-calibrated start/stop candidate selection in held-out PINNS sites."""
import importlib.util
import io
import json
import zipfile

import numpy as np
import torch

from evaluate import HERE, WORK, PHYSICAL, EVENTS, eligibility_scores, identifiers, count_events, paired, sha

RANK = HERE.parent / 'pose-ranker'


def load_ranker():
    spec = importlib.util.spec_from_file_location('frozen_ade_rank',RANK/'run.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def model(x, y, site, use, target, mod):
    train = np.flatnonzero(use)
    fit = mod.fit_score(x[train], y[train, None].astype(float), site[train])
    return apply_coefficients(fit, x[target])


def apply_coefficients(fit, target):
    mu, sd, clipmean, intercept, beta = fit
    return (intercept + (np.clip((target-mu)/sd,-3,3)-clipmean) @ beta)[:, 0]


def adjust(history, paths, bank_events, initial, scores, valid, threshold, indices):
    # Start/stop eligibility regimes are mutually exclusive by definition.
    out = initial[indices].copy()
    for j, i in enumerate(indices):
        cls = np.flatnonzero(valid[i])
        if not len(cls):
            continue
        c, = cls
        desired = scores[j,c] >= threshold[c]
        ok = bank_events[i,:,c] == desired
        if ok.any():
            distance = np.linalg.norm(paths[i] - paths[i,out[j]],axis=2).mean(axis=1)
            out[j] = np.where(ok, distance, np.inf).argmin()
    return out


def main():
    rank = load_ranker()
    torch.set_num_threads(1)
    with np.load(RANK/'core-validation/full_predictions.npz') as a:
        r = dict(a)
    site, h, truth = r['site'],r['history'],r['truth']
    ids=identifiers(r)
    with np.load(RANK/'local/pinns_predictions.npz') as p:
        ref=set(identifiers(p))
    inc=np.array([k in ref for k in ids])
    assert inc.sum() == 623 and not np.any(inc & r['core'])
    pose_path=WORK/'loso_artifacts/pose.npz'
    with np.load(pose_path) as p:
        lookup={k:i for i,k in enumerate(identifiers(p))}
        ix=np.array([lookup[k] for k in ids])
        pts=p['hist_kpts'][ix]
        height=p['hist_bbox'][ix,:,3]
        np.testing.assert_allclose(h,p['hist_pos_relative'][ix],rtol=0,atol=5e-8)
    # Extract fixed observables. Discard all six trained network logits and all forward paths.
    obs=rank.proposals(RANK/'bundle',rank.SITES[0],h,pts,height)
    x={a:np.column_stack((obs[2][:,:-6],v)) for a,v in [('motion_quality',obs[3]),('pose',obs[4])]}
    bank=r['candidates'][0]
    init=r['idx_original'][0]
    valid,ys=eligibility_scores(h,truth)
    y=valid & (ys >= PHYSICAL)
    events=np.stack([eligibility_scores(h,p)[1]>=PHYSICAL for p in bank.transpose(1,0,2,3)],axis=1) & valid[:,None,:]
    selected={k:np.full(len(h),-1,int) for k in x}
    fits={}
    frozen_coefficients={}
    for held in rank.SITES:
        tr=(site!=held) & inc
        ii=np.flatnonzero(site==held)
        byarm=fits[held]={}
        for arm,xx in x.items():
            thresholds=[]
            eval_scores=np.full((len(ii),2),np.nan)
            for c in range(2):
                train=tr & valid[:,c]
                scores=np.full(len(h),np.nan)
                for inner in np.unique(site[tr]):
                    ins=train & (site!=inner)
                    out=train & (site==inner)
                    scores[out]=model(xx,y[:,c],site,ins,out,rank)
                negatives=np.sort(scores[train & ~y[:,c]])[::-1]
                assert np.isfinite(negatives).all() and len(negatives)
                ntarget=int(len(negatives)*.05)
                t=np.nextafter(negatives[ntarget],np.inf)
                thresholds.append(float(t))
                fit=rank.fit_score(xx[train], y[train,c:c+1].astype(float), site[train])
                eval_scores[:,c]=apply_coefficients(fit,xx[ii])
                for component, val in enumerate(fit):
                    frozen_coefficients[f'{held}_{arm}_{c}_{component}']=val
            byarm[arm]={'thresholds':thresholds}
            selected[arm][ii]=adjust(h,bank,events,init,eval_scores,valid,thresholds,ii)
    data={'protocol_sha256':sha(HERE/'event_selection_protocol.md'), 'score_source_sha256':sha(RANK/'run.py'),
          'input_prediction_sha256':sha(RANK/'core-validation/full_predictions.npz'),
          'obs_sha256':sha(pose_path),'fold_thresholds':fits,'groups':{}}
    est={}
    err={}
    for arm,chosen in dict(selected,original=init).items():
        assert np.all(chosen>=0)
        pp=bank[np.arange(len(h)),chosen]
        est[arm]=valid & (eligibility_scores(h,pp)[1] >= PHYSICAL)
        err[arm]=np.linalg.norm(pp-truth,axis=2)
    for name,mask in [('all',np.ones(len(h),bool)),('matched_623',inc),('core_74',r['core'])]:
        group=data['groups'][name]={'n':int(mask.sum()),'ade_m':{a:float(v[mask].mean()) for a,v in err.items()}}
        for c,event in enumerate(EVENTS):
            ok=valid[:,c] & mask
            true=y[:,c]
            group[event]={a:count_events(v[:,c],true,ok) for a,v in est.items()}
            group[event]['paired']={nm:paired(est['motion_quality'][:,c],est['pose'][:,c],ok & cond)
                                 for nm,cond in [('positives',true),('negatives',~true)]}
        print(name,'ADE',group['ade_m'],[(event,[(a,group[event][a]['tp'],group[event][a]['fp']) for a in x]) for event in EVENTS])
    np.savez_compressed(HERE/'event_selection_coefficients.npz',**frozen_coefficients)
    (HERE/'event_selection.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(HERE/'event_selection_indices.npz',clip=r['clip'],person_id=r['person_id'],t0=r['t0'],**selected)


if __name__=='__main__':
    main()
