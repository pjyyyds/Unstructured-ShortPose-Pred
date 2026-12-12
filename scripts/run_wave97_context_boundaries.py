"""Paired PINNS context audit: remove only observed graph tokens, retaining all other inputs.
Run after training the full 5-frame models in run_wave93_observation_boundary.py.
The TTC strata are retrospective diagnostics. No choice of model uses future actions.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from scripts.run_wave93_observation_boundary import (
    ROOT, SEEDS, load_data, load_model, paired_ci, pose_stats, predict, summarize,
)
from src.models.cephalocaudal_and_car_gaze import mask_neighbors_by_type
from src.models.observation_boundary import linear_controls


def strata(gd):
    edges = gd["edges"].cpu().numpy().astype(float)
    valid = gd["nbr_mask"].numpy() > .5
    car = valid & (gd["is_car"].numpy() > .5)
    ped = valid & ~car
    dp, dv = edges[:,:,:2], edges[:,:,2:4]
    distance = np.linalg.norm(dp, axis=2)
    closing = -(dp*dv).sum(2)/np.maximum(distance,1e-4)
    car_t = np.where(car & (closing>0),distance/np.maximum(closing,1e-6),np.inf).min(1)
    cars, people = car.any(1), ped.any(1)
    return dict(none=~cars&~people, people_only=~cars&people, car_only=cars&~people,
            both=cars&people, car_present=cars, person_present=people,
            car_0_to_2=car_t<=2, car_2_to_4=(car_t>2)&(car_t<=4),
            car_over_4_closing=(car_t>4)&np.isfinite(car_t),
            car_no_observed_closing=cars&~np.isfinite(car_t))


def deltas(x, y, m, grp, unit):
    # Per-seed errors are averaged within each window before clip resampling.
    diff=(x-y)[:,m,0]
    g,u=grp[m],unit[m]
    d=diff.mean(0)
    v=np.stack([diff[:,g==s].mean(1) for s in np.unique(g)]).mean(0)
    return dict(ade_cm=round(100*v.mean(),4),ci95_cm=paired_ci(d,g,u),
           pooled_ade_cm=round(100*d.mean(),4),pooled_ci95_cm=paired_ci(d,np.zeros(len(g)),u),
           seed_delta_cm=np.round(100*v,4).tolist(), better_over_1cm=int((d<-.01).sum()),
           worse_over_1cm=int((d>.01).sum()),site_delta_cm={
               s:round(100*d[g==s].mean(),4) for s in np.unique(g)})


def group_difference(delta, a, b, clips, draws=5000):
    """Difference of window-weighted changes with the same clip resample for both groups."""
    if (a&b).any() or not a.any() or not b.any():
        raise ValueError("Two nonempty, disjoint groups required")
    data = delta.mean(0)[:,0] * 100
    labels, idx = np.unique(clips[a|b],return_inverse=True)
    rng = np.random.default_rng(97)
    take = rng.integers(len(labels),size=(draws,len(labels)))
    def draw(m):
        counts = np.bincount(idx,weights=m[a|b].astype(float))[take].sum(1)
        sums = np.bincount(idx,weights=(data*m)[a|b])[take].sum(1)
        return np.divide(sums,counts,out=np.full(draws,np.nan),where=counts>0)
    effects=draw(a)-draw(b)
    return dict(delta_a_minus_delta_b_cm=round(float(data[a].mean()-data[b].mean()),4),
                ci95_cm=np.round(np.nanquantile(effects,[.025,.975]),4).tolist(),
                usable_draws=int(np.isfinite(effects).sum()),clips=len(labels),
                n_a=int(a.sum()),n_b=int(b.sum()))


def measure(pred,truth):
    dist=np.linalg.norm(pred-truth,axis=-1)
    return np.stack((dist.mean(-1),dist[:,:,-1]),axis=-1)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('staged',type=Path)
    parser.add_argument('checkpoints',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    b=load_data(args.staged)
    gd=b["gd"]
    s=strata(gd)
    groups=b["grp"]
    masks=b["masks"].copy()
    np.testing.assert_array_equal(s["car_0_to_2"]|s["car_2_to_4"],masks["car_99"])
    assert np.all(~masks["turn_55"]|masks["explicit_118"])
    masks.update(s)
    masks['emergence_without_turn']=masks['explicit_118']&~masks['turn_55']
    masks['emergence_no_cars']=masks['explicit_118']&~s['car_present']
    masks['emergence_with_cars']=masks['explicit_118']&s['car_present']
    masks['car_99_with_people']=masks['car_99']&s['person_present']
    masks['car_99_no_people']=masks['car_99']&~s['person_present']
    stats=pose_stats(gd,b['kpts'],b['bbox'])
    models={g:[load_model(args.checkpoints / f"{seed}_{g}_full.pt", True)
               for seed in SEEDS] for g in np.unique(groups)}
    err={}
    with torch.inference_mode():
        for mode in ('none','ped_only','vehicle_only','all'):
            new=mask_neighbors_by_type(gd,mode)
            prediction,_=predict(b,models,new,stats,b['jac'])
            err[mode]=measure(prediction,b['truth'])
    for a,b0,keep in [('all','ped_only',~s["car_present"]), ('all','vehicle_only',~s["person_present"]),
                      ('all','none',s["none"])]:
        np.testing.assert_allclose(err[a][:,keep],err[b0][:,keep],rtol=0,atol=1e-7)
    err['cv']=np.broadcast_to(measure(linear_controls(b['hist'])['cv'][None],b['truth']),err['all'].shape)
    wave93=json.loads((ROOT/'results/wave93_observation_boundary.json').read_text())['spatial']['bottom']['0']
    out=dict(seeds=list(SEEDS),protocol="Wave 93 full Slot0, 30 epochs, PINNS 5 positions, 3s, 10 Hz. "
      "Same held-out-site weights and pose on every arm, no retraining or selection. Remove agents only from the 12 closest observations within 10m. "
      "Negative ADE difference favors first arm. TTC is range / observed radial closing speed, not actual time to collision. "
      "Sites with samples have equal weights. Pooled quantities give each window equal weight. 5000 paired clip resamples. "
      "Exploratory, conditional on existing sites. Future turns only for retrospective analysis. Overlapping cohorts.",groups={})
    for k,m in masks.items():
        if not m.any(): continue
        r=dict(n=int(m.sum()),n_clips=int(len(set(b['unit'][m]))),n_person_present=int((m&s['person_present']).sum()),
               n_car_present=int((m&s['car_present']).sum()),n_ttc4=int((m&masks['car_99']).sum()),
               site_n={g:int((m&(groups==g)).sum()) for g in np.unique(groups[m])},
               models={name:summarize(x.mean(0),m,groups) for name,x in err.items()})
        if k in b['masks']:
            assert abs(r['models']['all']['ade_cm']-wave93[k]['with_pose']['ade_cm'])<.0002
        if r['n']>=10 and r['n_clips']>=3:
            r['contrasts']={a+'_minus_'+ref:deltas(err[a],err[ref],m,groups,b['unit']) for a,ref in [
                ('all','none'),('all','ped_only'),('all','vehicle_only'),('vehicle_only','none'),('ped_only','none'),('all','cv')]}
        out['groups'][k]=r
    delta=err['all']-err['none']
    row=delta.mean(0)[:,0]
    us=groups=="america_crossroad"
    out['pooled_diagnostics']=dict(
        note="Share is of the net sum of paired ADE reductions across windows, not a causal share or fraction of people. "
             "Exploratory A-minus-B comparisons resample whole clips for both groups together. Negative means more benefit for A.",
        turn_share_of_emergence_net_reduction_pct=round(100*row[masks["turn_55"]].sum()/row[masks["explicit_118"]].sum(),4),
        turn_vs_other_emergence=group_difference(delta,masks["turn_55"],masks["emergence_without_turn"],b["unit"]),
        america_turn_vs_other_emergence=group_difference(delta,masks["turn_55"]&us,masks["emergence_without_turn"]&us,b["unit"]),
        ttc_le2_vs_2to4=group_difference(delta,masks["car_0_to_2"],masks["car_2_to_4"],b["unit"]))
    dest=ROOT/'results/wave97_context_boundaries.json'
    dest.with_suffix('.tmp').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    dest.with_suffix('.tmp').replace(dest)


if __name__=='__main__':
    main()
