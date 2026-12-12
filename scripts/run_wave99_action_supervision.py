"""PINNS action supervision ablation, matched to the saved Wave 93 held-out folds.

Use the Wave 93 staged inputs and weights as positional arguments followed by
a scratch directory. Run --seed SEED for each Wave 93 seed, then --merge.
Disabling labels removes both the action BCE and label-directed slot loss.
The unlabelled alternatives still have a best-of-five regression loss, and
the trajectory-derived mode classification and all inputs are unchanged.
"""
from pathlib import Path
import argparse
import json
import time
from functools import partial
from unittest.mock import patch
import scripts.run_wave42_tnt_bodyparts_and_kooij_5seed as fitlib
import numpy as np
import torch

from scripts.run_wave93_observation_boundary import (
    ROOT, SEEDS, CPU, pose_stats, load_data, load_model, _fit_matched_rimm_variant,
    _fwd_rimm, summarize, paired_ci,
)

def without_action_labels(gd):
    return {**gd, **{k: torch.zeros_like(gd[k]) for k in ('valid_act', 'y_act')}}

def fold_predictions(b, checkpoints, seed, scratch):
    gd=b['gd']
    neutral=without_action_labels(gd)
    groups=b['grp']
    stats=pose_stats(gd,b['kpts'],b['bbox'])
    errors=np.full((3,len(groups),2),np.nan)
    scores=np.full((2,len(groups),5),np.nan)
    change=0.
    started=time.monotonic()
    for fold in np.unique(groups):
        train=np.flatnonzero(groups!=fold)
        ids=np.flatnonzero(groups==fold)
        ix=torch.from_numpy(ids)
        full=load_model(checkpoints/f'{seed}_{fold}_full.pt',True)
        motion=load_model(checkpoints/f'{seed}_{fold}_motion.pt',False)
        off=_fit_matched_rimm_variant(seed,True,True,True,full.rimm_cfg,groups,
                                      neutral,stats,b['jac'],train,128,30,1.8e-3,CPU)
        # Disable the auxiliary classifier only. Keep the action-guided slot targets.
        with patch.object(fitlib, 'rimm_ah_scpa_loss', partial(fitlib.rimm_ah_scpa_loss, act_weight=0.)):
            slots=_fit_matched_rimm_variant(seed,True,True,True,full.rimm_cfg,groups,
                                            gd,stats,b['jac'],train,128,30,1.8e-3,CPU)
        # Replay a paired positive control for each seed on the first fold.
        if fold == np.unique(groups)[0]:
            replica=_fit_matched_rimm_variant(seed,True,True,True,full.rimm_cfg,groups,
                                               gd,stats,b['jac'],train,128,30,1.8e-3,CPU)
            for k,v in full.state_dict().items():
                torch.testing.assert_close(replica.state_dict()[k],v,atol=0,rtol=0)
        with torch.inference_mode():
            original=_fwd_rimm(full,gd,stats,b['jac'],ix)
            ablated=_fwd_rimm(off,gd,stats,b['jac'],ix)
            motion_out=_fwd_rimm(motion,gd,None,None,ix)
            slots_out=_fwd_rimm(slots,gd,stats,b['jac'],ix)
            for j,r in enumerate([original,ablated,slots_out]):
                d=torch.linalg.vector_norm(r['paths'][:,0]-gd['truth'][ix],dim=-1)
                errors[j,ids]=torch.stack([d.mean(1),d[:,-1]],-1).numpy()
            for j,r in enumerate([original,motion_out]):
                scores[j,ids]=r['act_logits'].numpy()
            for head in [full.act_even,full.act_turn]:
                for p in head.parameters():
                    p.zero_()
            muted=_fwd_rimm(full,gd,stats,b['jac'],ix)
            assert torch.count_nonzero(muted['act_logits'])==0
            change=max(change,float((muted['paths']-original['paths']).abs().max()))
        print(seed,fold,round(time.monotonic()-started,1),flush=True)
    assert change==0. and np.isfinite(errors).all() and np.isfinite(scores).all()
    np.savez_compressed(scratch/f'supervision_{seed}.npz',errors=errors,scores=scores,
                        change=change,seed=seed,truth=b['truth'])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('staged','checkpoints','scratch'):
        p.add_argument(arg,type=Path)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--seed',type=int,choices=SEEDS)
    group.add_argument('--merge',action='store_true')
    args=p.parse_args()
    args.scratch.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    b=load_data(args.staged)
    if args.merge:
        merge(b,args.scratch)
    else:
        fold_predictions(b,args.checkpoints,args.seed,args.scratch)

def average_precision(y,score):
    """Rank-based AP, scoring tied thresholds together."""
    y=np.asarray(y,dtype=int)
    score=np.asarray(score)
    if not y.sum():
        return None
    order=np.argsort(-score,kind='stable')
    last=np.r_[np.flatnonzero(np.diff(score[order])!=0),len(y)-1]
    tp=y[order].cumsum()[last]
    return float((np.diff(np.r_[0,tp])*(tp/(last+1))).sum()/tp[-1])

def direction_known_turns(left,right,scores,m):
    use=(left^right)&m
    assert not np.any(left&right)
    pred=scores[:,use,2]>scores[:,use,3]
    l=left[use]
    return dict(n=int(use.sum()),left=int(l.sum()),right=int((~l).sum()),
                balanced_accuracy=float(.5*(pred[:,l].mean()+(~pred[:,~l]).mean())),
                accuracy=float((pred==l[None]).mean()))

def diagnostics(b,scores):
    ya,va=b['ya'],b['va']
    out={}
    for i,name in enumerate(['start','stop','left','right','none_of_four']):
        m=va[:,i]
        y=ya[m,i]
        row=dict(eligible=int(m.sum()),positive=int(y.sum()),pooled_fraction=float(y.mean()))
        for j,arm in enumerate(['full','motion_only']):
            x=scores[:,j,:,i][:,m]
            ap=[average_precision(y,s) for s in x]
            row[arm]=dict(mean_pooled_ap=round(float(np.mean(ap)),5))
        out[name]=row
    # A fixed, uncalibrated turn score. Evaluate every eligible window, including non-turns.
    out['turn_detection']={}
    for k in ['all_1482','explicit_118']:
        m=b['masks'][k] & va[:,2] & va[:,3]
        turn=ya[m,2]|ya[m,3]
        row=dict(n=int(m.sum()),positive=int(turn.sum()),positive_fraction=float(turn.mean()),
                 rule='maximum of left and right logits, average precision, no threshold')
        for j,arm in enumerate(['full','motion_only']):
            score=scores[:,j][:,m,2:4].max(axis=-1)
            row[arm]=float(np.mean([average_precision(turn,s) for s in score]))
        out['turn_detection'][k]=row
    out['known_turn_direction']={k:{a:direction_known_turns(ya[:,2],ya[:,3],scores[:,j],b['masks'][k])
                          for j,a in enumerate(['full','motion_only'])} for k in ['all_1482','turn_55']}
    return out

def merge(b,scratch):
    from scripts.run_wave97_context_boundaries import deltas
    errors=[]
    scores=[]
    for seed in SEEDS:
        with np.load(scratch/f'supervision_{seed}.npz') as z:
            assert z['change']==0. and z['seed']==seed
            np.testing.assert_array_equal(b['truth'],z['truth'])
            assert z['errors'].shape==(3,len(b['grp']),2)
            errors.append(z['errors'])
            scores.append(z['scores'])
    errors=np.stack(errors)
    scores=np.stack(scores)
    ref=json.loads((ROOT/'results/wave97_context_boundaries.json').read_text())['groups']
    masks=dict(b['masks'])
    ya,va=b['ya'],b['va']
    masks.update(all_turns=ya[:,2]|ya[:,3],start=ya[:,0],stop=ya[:,1],
                 none_of_four=ya[:,4],start_eligible=va[:,0],stop_eligible=va[:,1])
    out=dict(seeds=list(SEEDS),protocol='Wave93 5-frame PINNS 4-site LOSO, 30 epochs. '
        'Default direct Slot0, three-second horizon. Full = original. No labels = remove both label-guided '
        'slot assignment and action classification, with all trajectory losses and inputs retained. '
        'Slots only = retain label-guided slots without action BCE. First fold replay matched weights '
        'exactly per seed. Full action heads zeroed at inference, all six paths compared. '
        'Errors averaged across seeds, then windows within site, then observed sites. '
        'Paired 95% intervals resample whole clips within sites, 5000 draws. '
        'Exploratory subgroups can overlap, actions are retrospective motion rules. '
        'Pooled AP averages within-seed AP over eligible windows without cross-site score calibration. '
        'Known-turn direction assumes a turn occurs, excluding non-turn windows.',
        max_inference_change_m=0., groups={},action_diagnostics=diagnostics(b,scores))
    for name,m in masks.items():
        g,u=b['grp'],b['unit']
        models={a:summarize(errors[:,j].mean(0),m,g) for j,a in enumerate(['full','no_labels','slots_only'])}
        if name in b['masks']:
            assert models['full']==ref[name]['models']['all']
        comparisons={}
        for key,l,r in [('full_minus_no_labels',0,1),('full_minus_slots_only',0,2),('slots_only_minus_no_labels',2,1)]:
            row=deltas(errors[:,l],errors[:,r],m,g,u)
            dif=(errors[:,l,m,1]-errors[:,r,m,1]).mean(0)
            row['fde_cm']=round(100*float(np.mean([dif[g[m]==s].mean() for s in np.unique(g[m])])),4)
            row['fde_ci95_cm']=paired_ci(dif,g[m],u[m])
            comparisons[key]=row
        out['groups'][name]=dict(n=int(m.sum()),n_clips=len(set(u[m])),n_sites=len(set(g[m])),
                                    models=models,contrasts=comparisons)
        print(name, [x['ade_cm'] for x in models.values()],[(r['ade_cm'],r['ci95_cm']) for r in comparisons.values()])
    print(out['action_diagnostics']['turn_detection'])
    (ROOT/'results/wave99_action_supervision.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    main()
