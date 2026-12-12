"""Trace PINNS Wave 93 direct path from CV to raw kinematics, basis fallback and residual.
Usage: PYTHONPATH=.:../pydeps python scripts/run_wave101_kinematics_vs_correction.py STAGED CHECKPOINTS
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from scripts.run_wave93_observation_boundary import (
    ROOT, SEEDS, load_data, load_model, pose_stats, _fwd_rimm, paired_ci, summarize)
from scripts.run_wave100_inference_switches import zero_correction
from src.models.rimm_ah_scpa import compute_von_neumann_rimm_anchor
from src.models.observation_boundary import linear_controls


def mean_cm(x, sites):
    return np.round(100*np.stack([x[sites == s].mean(axis=0) for s in np.unique(sites)]).mean(axis=0), 5)


def contrast(delta, groups, unit):
    avg = delta.mean(axis=0)
    def metric(d):
        return dict(site_cm=float(mean_cm(d,groups)), ci95=paired_ci(d,groups,unit),
                    pooled_cm=round(100*float(d.mean()),5),
                    pooled_ci95=paired_ci(d,np.zeros(len(groups)),unit))
    ade=avg.mean(1)
    return dict(ade=metric(ade),fde=metric(avg[:,-1]),
                improved_over_1cm=int((ade < -.01).sum()),
                worsened_over_1cm=int((ade > .01).sum()),
                within_1cm=int((np.abs(ade)<=.01).sum()))


@torch.inference_mode()
def run(staged,checkpoints):
    b=load_data(staged)
    gd,g=b['gd'],b['grp']
    stats=pose_stats(gd,b['kpts'],b['bbox'])
    errors={k:np.full((len(SEEDS),len(g),30),np.nan) for k in
            ('cv','kinematic','no_residual','full')}
    errors['cv'][:]=np.linalg.norm(linear_controls(b['hist'])['cv']-b['truth'],axis=-1)
    configs={}
    flags={k:np.zeros(len(g),bool) for k in ('basis_missing','velocity_mix_active','acceleration_effect','shrinkage_effect','nonzero_raw_but_no_axis')}
    for s in np.unique(g):
        ids=np.flatnonzero(g==s)
        ix=torch.from_numpy(ids)
        hist,dt,t=[gd[key][ix] for key in ('history','obs_dt','fut_s')]
        for j,seed in enumerate(SEEDS):
            model=load_model(checkpoints/f'{seed}_{s}_full.pt',True)
            cfg=model.rimm_cfg
            assert configs.setdefault(s,cfg)==cfg
            if j==0:
                def base(**overrides):
                    return compute_von_neumann_rimm_anchor(hist,dt,t,**{**cfg,**overrides})
                raw=base()
                disp=raw['disp_world']
                for name,ab in [('acceleration_effect',base(g_acc=0.)),('shrinkage_effect',base(sigma_js=0.))]:
                    flags[name][ids]=((disp-ab['disp_world']).abs().amax((1,2))>1e-7).numpy()
                flags['velocity_mix_active'][ids]=(raw['r_rough']>cfg['tau_rough']).numpy()
                paths=(hist[:,-1:]+disp).numpy()
                errors['kinematic'][:,ids]=np.linalg.norm(paths-b['truth'][ids],axis=-1)
            out=_fwd_rimm(model,gd,stats,b['jac'],ix)
            hook=model.register_forward_pre_hook(zero_correction,with_kwargs=True)
            try:
                off=_fwd_rimm(model,gd,stats,b['jac'],ix)
            finally:
                hook.remove()
            valid=off['valid'].numpy()
            if j==0:
                flags['basis_missing'][ids]=~valid
                flags['nonzero_raw_but_no_axis'][ids]=(~valid)&(disp.abs().amax((1,2)).numpy()>1e-7)
            np.testing.assert_array_equal(~valid,flags['basis_missing'][ids])
            nores=off['paths'][:,0].numpy()
            np.testing.assert_allclose(nores,np.where(valid[:,None,None],paths,hist[:,-1:].numpy()),rtol=0,atol=2e-6)
            np.testing.assert_allclose(out['paths'][~off['valid'],0].numpy(),nores[~valid],rtol=0,atol=1e-9)
            for name,r in [('full',out),('no_residual',off)]:
                errors[name][j,ids]=np.linalg.norm(r['paths'][:,0].numpy()-b['truth'][ids],axis=-1)
    assert all(np.isfinite(e).all() for e in errors.values())
    ref=json.loads((ROOT/'results/wave100_inference_switches.json').read_text())['groups']
    w97=json.loads((ROOT/'results/wave97_context_boundaries.json').read_text())['groups']
    result=dict(protocol='PINNS 10 Hz, observations -0.4 to 0 seconds, ground positions at +0.1 to +3.0 seconds. '
               'Same Wave 93 direct Slot 0 five seeds and held-out sites. CV is last two points. Kinematic is raw world RIMM, '
               'no_residual keeps basis and stationarity fallback, full enables learned residual. All errors calculated before averaging seeds. '
               'Differences are later minus earlier, negative is better. Intervals from 5000 paired clip resamples within observed sites '
               'or across clips for pooled. Counts use seed-averaged per-window ADE. Flags for acceleration and shrinkage mean '
               'changing that parameter alone alters the raw path by more than 1e-7 m on any coordinate. Exploratory overlapping subgroups.',
               seeds=list(SEEDS),anchor_by_site=configs,groups={})
    for name,m in b['masks'].items():
        groups,u=g[m],b['unit'][m]
        models={}
        for k,x in errors.items():
            avg=x.mean(0)
            scores=summarize(np.stack([avg.mean(1),avg[:,-1]],axis=-1),m,g)
            if k=='cv':
                assert scores==w97[name]['models']['cv']
            if k in ('no_residual','full'):
                assert scores==ref[name]['models'][k]
            scores.update(site_curve_cm=mean_cm(avg[m],groups).tolist(),
                          pooled_curve_cm=np.round(avg[m].mean(0)*100,5).tolist())
            models[k]=scores
        pairs=[('kinematic','cv'),('no_residual','kinematic'),('no_residual','cv'),
               ('full','no_residual'),('full','cv'),('full','kinematic')]
        contrasts={a+'_minus_'+c:contrast(errors[a][:,m]-errors[c][:,m],groups,u) for a,c in pairs}
        d=contrasts['full_minus_no_residual']['ade']
        assert d['ci95']==ref[name]['full_minus_ablation']['no_residual']['ci95_cm']
        result['groups'][name]=dict(n=int(m.sum()),sites=ref[name]['site_counts'],clips=len(set(u)),
            diagnostics={key:int(f[m].sum()) for key,f in flags.items()},models=models,contrasts=contrasts)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('staged',type=Path)
    p.add_argument('checkpoints',type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    result=run(args.staged,args.checkpoints)
    (ROOT/'results/wave101_kinematics_vs_correction.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for k,g in result['groups'].items():
        print(k,g['diagnostics'])
        print([(m,x['ade_cm']) for m,x in g['models'].items()])
        for c in ['kinematic_minus_cv','full_minus_no_residual','full_minus_cv']:
            r=g['contrasts'][c]
            print(c,r['ade'],r['improved_over_1cm'],r['worsened_over_1cm'])
