"""Test the primary trajectory readout's reflection constraint, retaining auxiliary heads.
Run with the Wave 93 staged dir, its weights dir, a scratch dir, then --seed for
each seed, then --merge. All numerical transforms start at supplied 2D keypoints,
boxes and calibrated geometry. No image detector is rerun.
"""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

import scripts.run_wave42_tnt_bodyparts_and_kooij_5seed as trainer
from scripts.run_wave93_observation_boundary import (ROOT, CPU, SEEDS, load_data, pose_stats,
    _fwd_rimm, load_model, paired_ci, summarize, _load_pinns_raw_camera_aux)
from scripts.run_wave45_same_path_o2_and_cache_5seed import _build_state_from_raw_keypoints, O2_TRANSFORMS
from scripts.run_wave97_context_boundaries import deltas


class DirectReadout(trainer.O2RIMMAdaptiveHorizonSCPA6SlotNet):
    """Feed c_pos to both control-point heads, preserving parameters and auxiliary losses.

    The first act_turn call receives [c_pos, pose, risk] before any control-point
    prediction. Capture only c_pos, with gradients. Leave shared encoders, geometric
    steering, local frame, attention, auxiliary mode/action branches and labels intact.
    """
    def forward(self,*args,**kw):
        streams=[]
        def remember(module, inputs):
            streams.append(inputs[0][:,:self.slot0_dx.in_features])
        def direct(module, inputs):
            assert len(streams)==2 and streams[0].shape==inputs[0].shape
            return (streams[0],)
        hooks=[self.act_turn.register_forward_pre_hook(remember),
               self.slot0_dx.register_forward_pre_hook(direct),
               self.slot0_dy.register_forward_pre_hook(direct)]
        try:
            return super().forward(*args,**kw)
        finally:
            for h in hooks:
                h.remove()


def one(b,args):
    seed=args.seed
    groups,gd=b['grp'],b['gd']
    stats=pose_stats(gd,b['kpts'],b['bbox'])
    n=len(groups)
    camera=_load_pinns_raw_camera_aux(args.staged/'pinns_meta',args.staged/'pose.npz')
    transformed={name:_build_state_from_raw_keypoints(b,camera,q,CPU)
                 for name,q in O2_TRANSFORMS.items()}
    errors=np.full((2,n,2),np.nan)
    discrepancy=np.full((2,len(transformed),n,30),np.nan)
    counts=set()
    for k,site in enumerate(np.unique(groups)):
        ids=np.flatnonzero(groups==site)
        train=np.flatnonzero(groups!=site)
        ix=torch.from_numpy(ids)
        orig=load_model(args.checkpoints/f'{seed}_{site}_full.pt',True)
        fit_args=(seed,True,True,True,orig.rimm_cfg,groups,gd,stats,b['jac'],train,128,30,1.8e-3,CPU)
        if k==0:
            replay=trainer._fit_matched_rimm_variant(*fit_args)
            for key,w in orig.state_dict().items():
                torch.testing.assert_close(w,replay.state_dict()[key],atol=0,rtol=0)
        with patch.object(trainer,'O2RIMMAdaptiveHorizonSCPA6SlotNet',DirectReadout):
            free=trainer._fit_matched_rimm_variant(*fit_args)
        with torch.inference_mode():
            for j,model in enumerate([orig,free]):
                counts.add(sum(p.numel() for p in model.parameters()))
                y=_fwd_rimm(model,gd,stats,b['jac'],ix)['paths'][:,0].numpy()
                dist=np.linalg.norm(y-b['truth'][ids],axis=2)
                errors[j,ids]=np.stack([dist.mean(1),dist[:,-1]],axis=1)
                for i,(name,st) in enumerate(transformed.items()):
                    z=_fwd_rimm(model,st['gd'],st['sc'],st['jac'],ix)['paths'][:,0].numpy()
                    discrepancy[j,i,ids]=np.linalg.norm(z@O2_TRANSFORMS[name]-y,axis=2)
        print(seed,site,flush=True)
    assert len(counts)==1 and np.isfinite(errors).all() and np.isfinite(discrepancy).all()
    np.savez_compressed(args.scratch/f'mirror_{seed}.npz',seed=seed,errors=errors,discrepancy=discrepancy,
                        count=counts.pop(),truth=b['truth'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['staged','checkpoints','scratch']:
        p.add_argument(name,type=Path)
    opts=p.add_mutually_exclusive_group(required=True)
    opts.add_argument('--seed',type=int,choices=SEEDS)
    opts.add_argument('--merge',action='store_true')
    a=p.parse_args()
    a.scratch.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    b=load_data(a.staged)
    if a.merge:
        merge(b,a)
    else:
        one(b,a)


def merge(b,a):
    groups,units=b['grp'],b['unit']
    refs=json.loads((ROOT/'results/wave100_inference_switches.json').read_text())['groups']
    errs,devs=[],[]
    counts=set()
    for seed in SEEDS:
        with np.load(a.scratch/f'mirror_{seed}.npz') as f:
            np.testing.assert_array_equal(f['truth'],b['truth'])
            assert f['seed']==seed
            counts.add(int(f['count']))
            errs.append(f['errors'])
            devs.append(f['discrepancy'])
    assert len(counts)==1
    errs,devs=np.stack(errs),np.stack(devs)
    names=['mirror_readout','direct_readout']
    report=dict(protocol='PINNS 10 Hz, 5 observations, 3 s, four held-out sites. Wave 93 full '
       'direct trajectory with original mirrored half-sum / half-difference vs a matched from-scratch '
       'readout that feeds the unreflected hidden state to both control point heads. Local canonical '
       'basis, auxiliary reflection-aware heads, losses, inputs, physical constraints, 30 epochs, '
       'seed, batch order and parameter count unchanged. First fold positive replay bitwise checked '
       'for each seed. Not a comparison to an unconstrained GRU. Negative error differences favor '
       'mirror readout. Seed-average errors before 5000 paired within-site video clip resamples. '
       'Subgroups overlap. Geometry checks transform the keypoints, boxes, calibration, tracks, '
       'edges and pose features, not raw RGB. Discrepancy measures Euclidean distance between '
       'original and inverse-transformed forecasts per predicted point, not error against future truth.',
       seeds=list(SEEDS),parameters_per_arm=counts.pop(),transforms={},groups={})
    for i,key in enumerate(O2_TRANSFORMS):
        d=devs[:,:,i]
        report['transforms'][key]={name:dict(mean_point_m=float(d[:,j].mean()),
                    max_point_m=float(d[:,j].max()),mean_endpoint_m=float(d[:,j,:,-1].mean()),
                    max_path_mean_m=float(d[:,j].mean(-1).max())) for j,name in enumerate(names)}
        print(key,[(k,t['mean_point_m'],t['max_point_m']) for k,t in report['transforms'][key].items()])
    masks=b['masks'].copy()
    masks.update(all_turns=b['ya'][:,2]|b['ya'][:,3])
    for key,m in masks.items():
        scores={label:summarize(errs[:,j].mean(0),m,groups) for j,label in enumerate(names)}
        if key in refs:
            assert scores[names[0]]==refs[key]['models']['full']
        d=deltas(errs[:,0],errs[:,1],m,groups,units)
        fde=(errs[:,0,m,1]-errs[:,1,m,1]).mean(0)
        d['fde_cm']=round(100*float(np.mean([fde[groups[m]==s].mean() for s in np.unique(groups[m])])),4)
        d['fde_ci95_cm']=paired_ci(fde,groups[m],units[m])
        report['groups'][key]=dict(n=int(m.sum()),n_clips=len(set(units[m])),
            site_counts={s:int((m&(groups==s)).sum()) for s in np.unique(groups)},models=scores,
            mirror_minus_direct=d)
        print(key,[v['ade_cm'] for v in scores.values()],d['ade_cm'],d['ci95_cm'],d['pooled_ade_cm'],d['fde_cm'])
    (ROOT/'results/wave103_mirror_readout.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
