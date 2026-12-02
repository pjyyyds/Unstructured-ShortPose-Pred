"""Fit site-calibrated corrections to a fixed constant-velocity anchor."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch


ARMS = ('motion', 'gait', 'placebo')
ANCHORS = {'five_point': 6, 'last_two': 0}
SHRINKAGE = (0., .125, .25, .5)
THRESHOLDS = (.20, .10, .05, 0.)


def observation_features(obs, arm, rows, donors=None):
    motion = np.column_stack((obs[2][rows], obs[3][rows]))
    if arm == 'motion':
        return motion
    gait = obs[4][rows]
    if donors is not None:
        gait = gait[donors]
    return np.column_stack((motion, gait))


def scorer_output(x, fitted, anchor):
    mean, scale, center, intercept, weights = fitted
    costs = intercept + (np.clip((x - mean) / scale, -3., 3.) - center) @ weights
    best = costs.argmin(axis=1)
    gain = costs[:, anchor] - costs[np.arange(len(x)), best]
    return best, gain


def correct(paths, anchor, best, gain, fraction, threshold):
    accepted = (gain > threshold) & (best != anchor) & (fraction > 0)
    base = paths[:, anchor]
    proposal = paths[np.arange(len(paths)), best]
    return base + (fraction * accepted)[:, None, None] * (proposal - base), accepted


def calibrate(rank, data, obs, training, costs, anchor):
    sites = data['site']
    targets = data['truth']
    inner = {}
    for held in np.unique(sites[training]):
        train = training[sites[training] != held]
        val = training[sites[training] == held]
        fitted = rank.fit_score(observation_features(obs, 'motion', train), costs[train], sites[train])
        best, gains = scorer_output(observation_features(obs, 'motion', val), fitted, anchor)
        paths = obs[0][val]
        base_errors = np.linalg.norm(paths[:, anchor] - targets[val], axis=-1).mean(1)
        inner[held] = (paths, val, best, gains, base_errors)
    eligible = []
    details = []
    for fraction in SHRINKAGE:
        for threshold in THRESHOLDS:
            deltas = {}
            for held, (paths, val, best, gains, base_errors) in inner.items():
                pred, _ = correct(paths, anchor, best, gains, fraction, threshold)
                errors = np.linalg.norm(pred - targets[val], axis=-1).mean(1)
                deltas[str(held)] = float((errors - base_errors).mean())
            mean_delta = float(np.mean(list(deltas.values())))
            details.append(dict(fraction=fraction, threshold=threshold, site_deltas_m=deltas, mean_delta_m=mean_delta))
            if max(deltas.values()) <= 1e-10:
                eligible.append((round(mean_delta, 12), fraction, -threshold))
    _, fraction, neg_threshold = min(eligible)
    return fraction, -neg_threshold, details


def scores(rank, data, preds, gates):
    result = {}
    for group, mask in [('all', np.ones(len(data['truth']),bool)), ('core_or_low',data['core'])]:
        errors = {k:np.linalg.norm(p[mask]-data['truth'][mask], axis=2) for k,p in preds.items()}
        site, clip = data['site'][mask], data['clip'][mask]
        out = {'n':int(mask.sum()), 'metrics':{}, 'contrasts':{}, 'acceptance':{}}
        for k,e in errors.items():
            out['metrics'][k] = dict(ade_m=float(e.mean()), fde_m=float(e[:,-1].mean()),
                                     point_500ms_m=float(e[:,4].mean()), point_1s_m=float(e[:,9].mean()))
        for anchor in ANCHORS:
            for arm in ARMS:
                k = anchor + '_' + arm
                delta = (errors[k] - errors[anchor]).mean(1)
                out['acceptance'][k] = dict(accepted_fold_windows=int(gates[k][:,mask].sum()),
                    available_fold_windows=int(gates[k][:,mask].size), improved_windows=int((delta < -1e-9).sum()),
                    worsened_windows=int((delta > 1e-9).sum()))
                out['contrasts'][k + '_minus_anchor'] = rank.paired_ci(delta, site, clip)
            for control in ('motion','placebo'):
                delta = (errors[anchor+'_gait'] - errors[anchor+'_'+control]).mean(1)
                out['contrasts'][anchor+'_gait_minus_'+control] = rank.paired_ci(delta,site,clip)
        result[group] = out
    return result


def main():
    parser=argparse.ArgumentParser()
    for opt in ('rankdir','heldout','joint','dair','fresh','out'):
        parser.add_argument('--'+opt,type=Path,required=True)
    args=parser.parse_args()
    sys.path.insert(0, str(args.rankdir / 'source-coverage'))
    sys.path.insert(0, str(args.rankdir))
    import run as rank
    from compare import full_source
    torch.set_num_threads(1)
    bundle=args.rankdir/'bundle'
    rank.check_bundle(bundle)
    source=full_source(bundle,args.heldout,args.joint)
    _, old = rank.load_data(bundle,args.heldout,args.joint,args.dair)
    with np.load(args.fresh) as f:
        new={k:f[k] for k in ('history','joints','height','truth','site')}
        new['clip']=np.array([f'{s}/{q}' for s,q in zip(f['site'],f['seq'])])
        new['core']=np.linalg.norm(np.diff(f['history'],axis=1),axis=-1).sum(1)<.5
    data={'pinns':source,'beijing54':old,'beijing47':new}
    assert [len(d['history']) for d in data.values()]==[1482,54,47]
    assert source['core'].sum()==74
    names=[anchor+'_'+arm for anchor in ANCHORS for arm in ARMS]
    store={}
    for label,d in data.items():
        n=len(d['truth'])
        folds=1 if label=='pinns' else len(rank.SITES)
        store[label]={
            'p':{k:np.full((folds,n,30,2),np.nan) for k in [*ANCHORS,*names]},
            'accept':{k:np.zeros((folds,n),bool) for k in names},
            'index':{k:np.full((folds,n),-1,int) for k in names},
            'gain':{k:np.full((folds,n),np.nan) for k in names}}
    args.out.mkdir(parents=True,exist_ok=True)
    report={'protocol_sha256':rank.sha(Path(__file__).with_name('protocol.md').read_bytes()),'folds':{}}
    models={}
    for i,site in enumerate(rank.SITES):
        src_site=source['site']
        train=np.flatnonzero(src_site!=site)
        test=np.flatnonzero(src_site==site)
        assert not set(source['clip'][train]) & set(source['clip'][test])
        obs={k:rank.proposals(bundle,site,d['history'],d['joints'],d['height']) for k,d in data.items()}
        paths=obs['pinns'][0]
        # Costs of outer-test rows are never calculated during fitting or calibration.
        abs_cost=np.full(paths.shape[:2],np.nan)
        abs_cost[train]=np.linalg.norm(paths[train]-source['truth'][train,None],axis=-1).mean(2)
        report['folds'][site]={'source_n':len(train),'held_n':len(test),'anchors':{}}
        for anchor,idx in ANCHORS.items():
            costs=abs_cost-abs_cost[:,idx,None]
            fraction,threshold,detail=calibrate(rank,source,obs['pinns'],train,costs,idx)
            report['folds'][site]['anchors'][anchor]=dict(fraction=fraction,threshold=threshold,calibration=detail)
            donors=rank.shuffled_donors(source['clip'][train],obs['pinns'][-1][train])
            for arm in ARMS:
                feat=observation_features(obs['pinns'],arm,train,donors if arm=='placebo' else None)
                fit=rank.fit_score(feat,costs[train],src_site[train])
                method=anchor+'_'+arm
                for j,x in enumerate(fit): models[f'{site}_{method}_{j}']=x
                for label,d in data.items():
                    src=label=='pinns'
                    rows=test if src else np.arange(len(d['truth']))
                    fold=0 if src else i
                    target=obs[label]
                    best,gain=scorer_output(observation_features(target,arm,rows),fit,idx)
                    candidates=target[0][rows]
                    corrected,accepted=correct(candidates,idx,best,gain,fraction,threshold)
                    target_store=store[label]
                    target_store['p'][anchor][fold,rows]=candidates[:,idx]
                    target_store['p'][method][fold,rows]=corrected
                    target_store['accept'][method][fold,rows]=accepted
                    target_store['index'][method][fold,rows]=best
                    target_store['gain'][method][fold,rows]=gain
    np.savez_compressed(args.out/'weights.npz',**models)
    for label,d in data.items():
        saved=store[label]
        preds={k:v.mean(0) for k,v in saved['p'].items()}
        assert all(np.isfinite(p).all() for p in preds.values())
        assert all((v>=0).all() for v in saved['index'].values())
        report[label]=scores(rank,d,preds,saved['accept'])
        arrays={f'p_{k}':v for k,v in preds.items()}
        for key in ('index','accept','gain'):
            arrays.update({key+'_'+k:v for k,v in saved[key].items()})
        np.savez_compressed(args.out/(label+'.npz'),**arrays,truth=d['truth'],core=d['core'],site=d['site'],clip=d['clip'])
        for g,stats in report[label].items():
            print('METRICS',label,g,stats['n'],json.dumps({k:round(v['ade_m'],9) for k,v in stats['metrics'].items()},sort_keys=True))
    for site,fold in report['folds'].items():
        print('GATES',site,{a:(g['fraction'],g['threshold']) for a,g in fold['anchors'].items()})
    (args.out/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
