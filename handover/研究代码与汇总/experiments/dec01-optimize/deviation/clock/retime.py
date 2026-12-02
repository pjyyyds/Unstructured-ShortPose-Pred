"""Retime an already selected anchored residual using only the observation and query clocks."""
import argparse
import json
from pathlib import Path

import numpy as np


def retime(history, past_time, query_time, nominal_path, nominal_anchor, kind):
    h=np.asarray(history,dtype=np.float64)
    past=np.asarray(past_time,dtype=np.float64)
    future=np.asarray(query_time,dtype=np.float64)
    path=np.asarray(nominal_path,dtype=np.float64)
    line=np.asarray(nominal_anchor,dtype=np.float64)
    n=len(h)
    assert h.shape==(n,5,2) and past.shape==(n,5) and future.shape==(n,30)
    assert line.shape==path.shape==(n,30,2)
    assert np.isfinite(h).all() and np.isfinite(past).all() and np.isfinite(future).all()
    assert np.isfinite(line).all() and np.isfinite(path).all()
    future=future-past[:,-1:]
    past=past-past[:,-1:]
    assert (np.diff(past,axis=1)>0).all() and (future>=0).all()
    if kind=='last_two':
        velocity=(h[:,-1]-h[:,-2])/(past[:,-1:]-past[:,-2:-1])
    elif kind=='five_point':
        centered=past-past.mean(1,keepdims=True)
        velocity=np.einsum('nt,ntd->nd',centered,h-h.mean(1,keepdims=True))/np.sum(centered**2,axis=1,keepdims=True)
    else:
        raise ValueError(kind)
    true_anchor=future[:,:,None]*velocity[:,None]
    residual=np.concatenate((np.zeros((n,1,2)),path-line),axis=1)
    t=future*10
    left=np.minimum(np.floor(t).astype(int),29)
    rows=np.arange(n)[:,None]
    low=residual[rows,left]
    interp=low+(t-left)[:,:,None]*(residual[rows,left+1]-low)
    new_path=true_anchor+interp
    regular=(np.abs(past-np.arange(-4,1)/10).max(1)<=1e-12) & (np.abs(future-np.arange(1,31)/10).max(1)<=1e-12)
    new_path[regular]=path[regular]
    return new_path


def paired(diff,site,clip):
    rng=np.random.default_rng(20261201)
    num=np.zeros(10000)
    den=np.zeros(10000)
    for s in np.unique(site):
        keep=site==s
        c=np.unique(clip[keep])
        sizes=np.array([(keep & (clip==v)).sum() for v in c])
        totals=np.array([diff[keep & (clip==v)].sum() for v in c])
        sampled=rng.integers(len(c),size=(10000,len(c)))
        num+=totals[sampled].sum(1)
        den+=sizes[sampled].sum(1)
    return dict(delta_m=float(diff.mean()),ci95_m=np.quantile(num/den,[.025,.975]).tolist())


def apply(input_file,predictions,output_dir,label):
    with np.load(input_file) as d:
        xy,t,clip=d['xy'],d['t'],d['clip']
        site=d['site'] if 'site' in d else np.zeros(len(xy),int)
        core=d['core'] if 'core' in d else np.zeros(len(xy),bool)
    y=xy[:,5:]-xy[:,4:5]
    nominal={}
    with np.load(predictions) as bank:
        if 'truth' in bank:
            np.testing.assert_allclose(bank['truth'],y,atol=1e-8,rtol=0)
        for k in bank.files:
            if k.startswith('p_'):
                nominal[k[2:]]=bank[k]
    h=xy[:,:5]-xy[:,4:5]
    step=np.arange(1,31)[None,:,None]
    np.testing.assert_allclose(nominal['five_point'],np.einsum('t,ntd->nd',np.arange(-2,3)/10,h)[:,None]*step,atol=1e-7,rtol=0)
    np.testing.assert_allclose(nominal['last_two'],(h[:,-1:]-h[:,-2:-1])*step,atol=1e-7,rtol=0)
    assert len(nominal)==8
    corrected={}
    for k,path in nominal.items():
        anchor='five_point' if k.startswith('five_point') else 'last_two'
        corrected[k]=retime(h,t[:,:5],t[:,5:],path,nominal[anchor],anchor)
    reg=(np.abs((t-t[:,4:5])-np.arange(-4,31)/10)<1e-12).all(1)
    for k in nominal:
        np.testing.assert_array_equal(nominal[k][reg],corrected[k][reg])
    out={'n':len(y),'regular_n':int(reg.sum()),'groups':{}}
    for labelg,mask in [('all',np.ones(len(y),bool)),('core',core)]:
        if not mask.any():
            continue
        def measure(store):
            errors={k:np.linalg.norm(p[mask]-y[mask],axis=-1) for k,p in store.items()}
            return {k:{'ade':v.mean(1),'fde':v[:,-1]} for k,v in errors.items()}
        old,new=measure(nominal),measure(corrected)
        g={'n':int(mask.sum()),'clips':len(np.unique(clip[mask])),'metrics':{},'deltas':{}}
        for k in nominal:
            g['metrics'][k]={'nominal_'+m+'_m':float(old[k][m].mean()) for m in ('ade','fde')}
            for m in ('ade','fde'):
                g['metrics'][k]['retimed_'+m+'_m']=float(new[k][m].mean())
                for name,ref in [('nominal_self',old[k]),('retimed_five_point',new['five_point']),('retimed_last_two',new['last_two'])]:
                    g['deltas'][k+'_minus_'+name+'_'+m]=paired(new[k][m]-ref[m],site[mask],clip[mask])
        out['groups'][labelg]=g
        print('RETIMED_ALL',label,labelg,g['n'],json.dumps({k:round(v['retimed_ade_m'],9) for k,v in g['metrics'].items()},sort_keys=True))
    output_dir=Path(output_dir)
    output_dir.mkdir(exist_ok=True,parents=True)
    (output_dir/(label+'_timing.json')).write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(output_dir/(label+'_timing_predictions.npz'),**{'p_'+k:v for k,v in corrected.items()})
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ('input','predictions','output','label'):
        parser.add_argument(k)
    args=parser.parse_args()
    apply(args.input,args.predictions,args.output,args.label)
