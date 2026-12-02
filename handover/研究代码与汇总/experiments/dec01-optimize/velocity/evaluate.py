"""Evaluate the predeclared five-frame velocity rule on anonymous ground tracks."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


COHORTS = ('crosswalk','pinns','beijing54','beijing47','shared3066','imptc564')
METHODS = ('last_pair','five_point','adaptive')
CUT = 2*(np.sqrt(20)-1)
FLOOR = 1e-12


def velocities(observed, times):
    """Use only historical times and relative metre coordinates, returning m/s."""
    assert observed.shape[1:]==(5,2) and times.shape==observed.shape[:2]
    assert np.isfinite(observed).all() and np.isfinite(times).all() and (np.diff(times)>0).all()
    z=times-times.mean(axis=1,keepdims=True)
    h=observed-observed.mean(axis=1,keepdims=True)
    zz=(z*z).sum(1)
    five=(h*z[...,None]).sum(1)/zz[:,None]
    last=(observed[:,-1]-observed[:,-2])/(times[:,-1]-times[:,-2])[:,None]
    linear_residual=h-z[...,None]*five[:,None]
    # Residualize the quadratic term against the intercept and time slope.
    quadratic=z*z
    quadratic-=quadratic.mean(1,keepdims=True)
    quadratic-=z*((z*quadratic).sum(1)/zz)[:,None]
    accel=(linear_residual*quadratic[...,None]).sum(1)/(quadratic*quadratic).sum(1)[:,None]
    quad_residual=linear_residual-accel[:,None]*quadratic[...,None]
    s1=(linear_residual**2).sum((1,2))
    s2=(quad_residual**2).sum((1,2))
    use_pair=2*(s1-s2)>CUT*np.maximum(s2,FLOOR)
    return dict(last_pair=last,five_point=five,adaptive=np.where(use_pair[:,None],last,five)),use_pair


def paired(delta,site,clip):
    rng=np.random.default_rng(20261201)
    total=np.zeros(10000); count=np.zeros(10000)
    for s in np.unique(site):
        rows=site==s
        groups=np.unique(clip[rows])
        counts=np.array([(rows&(clip==c)).sum() for c in groups])
        sums=np.array([delta[rows&(clip==c)].sum() for c in groups])
        draw=rng.integers(len(groups),size=(len(total),len(groups)))
        total+=sums[draw].sum(1);count+=counts[draw].sum(1)
    return np.quantile(total/count,[.025,.975]).tolist()


def score(xy,clock,site,clip,core):
    # The future clock queries an already fixed velocity and is never used to select it.
    vs,choose=velocities(xy[:,:5],clock[:,:5])
    dt=clock[:,5:]-clock[:,4:5]
    truth=xy[:,5:]-xy[:,4:5]
    err={k:np.linalg.norm(v[:,None]*dt[...,None]-truth,axis=-1) for k,v in vs.items()}
    groups={'all':np.ones(len(xy),bool)}
    if core.any():groups['core74']=core
    result={}
    for group,mask in groups.items():
        cs,ss=clip[mask],site[mask]
        diff={k:(err['adaptive'][mask]-err[k][mask]).mean(1) for k in METHODS[:2]}
        metrics={}
        for k,e in err.items():
            sub=e[mask]
            metrics[k]=dict(ade_m=float(sub.mean()),fde_m=float(sub[:,-1].mean()),
                            clip_equal_ade_m=float(np.mean([sub[cs==c].mean() for c in np.unique(cs)])))
        result[group]=dict(n=int(mask.sum()),clips=len(np.unique(cs)),selected_last=int(choose[mask].sum()),
                           metrics=metrics,delta_vs={k:dict(mean_m=float(d.mean()),ci95_m=paired(d,ss,cs)) for k,d in diff.items()})
    return result


def run(inputs,output,cohorts=COHORTS):
    results={}
    for cohort in cohorts:
        f=inputs/(cohort+'.npz')
        with np.load(f,allow_pickle=False) as p:
            xy,t,clip=(p[k] for k in ('xy','t','clip'))
            site=p['site'] if 'site' in p else np.zeros(len(xy),int)
            core=p['core'] if 'core' in p else np.zeros(len(xy),bool)
        nom=np.broadcast_to(np.arange(-4,31)/10,t.shape)
        results[cohort]=dict(native=score(xy,t,site,clip,core),nominal=score(xy,nom,site,clip,core),
                             sha256=hashlib.sha256(f.read_bytes()).hexdigest())
        for sub,g in results[cohort]['native'].items():
            print('VELOCITY',cohort,sub,g['n'],g['selected_last'],json.dumps({k:v['ade_m'] for k,v in g['metrics'].items()}))
    output.parent.mkdir(exist_ok=True,parents=True)
    output.write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('inputs',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--cohorts',nargs='+',choices=COHORTS,default=COHORTS)
    a=p.parse_args();run(a.inputs,a.output,a.cohorts)
