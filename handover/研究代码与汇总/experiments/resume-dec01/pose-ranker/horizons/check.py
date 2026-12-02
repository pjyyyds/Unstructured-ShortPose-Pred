"""Post-hoc horizon audit of frozen five-frame pose rankers, no fitting or selection."""
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
RANK = HERE.parent
WORK = RANK.parents[2] / 'work'
ARMS = ('pose','motion_quality','common','five_point','last_two')
STEPS = (5,10,20,30)
NBOOT = 10000


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def clip_bootstrap_values(delta, site, clip):
    """Paired mean over windows, resampling whole sequences within each fixed site."""
    rng = np.random.default_rng(20261201)
    numer=np.zeros((NBOOT, delta.shape[1]), dtype=float)
    denom=np.zeros(NBOOT,dtype=int)
    free=False
    for s in np.unique(site):
        idx=site==s
        units=np.unique(clip[idx])
        free |= len(units)>1
        sums=np.stack([delta[idx & (clip==u)].sum(axis=0) for u in units])
        n=np.array([(idx & (clip==u)).sum() for u in units])
        draw=rng.integers(len(units),size=(NBOOT,len(units)))
        numer+=sums[draw].sum(axis=1)
        denom+=n[draw].sum(axis=1)
    if not free:
        return [None]*delta.shape[1]
    return np.quantile(numer/denom[:,None],[.025,.975],axis=0).T.tolist()


def clock_info(tag,archive):
    if tag=='pinns_core74':
        return None
    if tag=='beijing_new47':
        with np.load(WORK/'dair-validation-cache/validation-derived.npz') as x:
            np.testing.assert_array_equal(x['truth'], archive['truth'])
            return x['timestamps_us']
    with zipfile.ZipFile(WORK/'dair_roadside_third_cohort.zip') as z:
        with np.load(io.BytesIO(z.read('private.npz'))) as x:
            assert json.loads(x['keys_json'].item())==json.loads(archive['keys_json'].item())
            np.testing.assert_array_equal(x['gt_relative'], archive['truth'])
            return x['timestamps_us']


def one(tag,forecast,report_path,group_keys):
    ref=json.loads(report_path.read_text())
    for k in group_keys: ref=ref[k]
    with np.load(forecast,allow_pickle=False) as arrays:
        mask=arrays['core'].astype(bool) if tag=='pinns_core74' else np.ones(len(arrays['truth']),bool)
        y=arrays['truth'][mask]
        clocks=clock_info(tag,arrays)
        site=arrays['site'][mask]
        clip=arrays['clip'][mask]
        predictions={name:arrays['p_'+name][mask] for name in ARMS}
    errors={a:np.linalg.norm(p-y,axis=2) for a,p in predictions.items()}
    n=len(y)
    assert n==ref['n'] and y.shape==(n,30,2)
    output=dict(windows=n,sites=len(set(site)),sequences=len(set(zip(site,clip))),
                forecast_sha256=sha(forecast),ref_sha256=sha(report_path),per_horizon={},
                original_FDE_ADE_max_diff_m=0.,
                sites_and_sequence_support={str(s):dict(n=int((site==s).sum()),sequences=len(set(clip[site==s]))) for s in set(site.tolist())})
    for a, p in predictions.items():
        # Independent scalar terminal calculation on the original xy pairs.
        terminal = math.fsum(math.dist(p[i,-1],y[i,-1]) for i in range(n))/n
        np.testing.assert_allclose(terminal,errors[a][:,-1].mean(),atol=1e-12,rtol=0)
        diffs=[abs(terminal-ref['metrics'][a]['fde_m']),abs(errors[a].mean()-ref['metrics'][a]['ade_m'])]
        np.testing.assert_allclose(diffs,0.,atol=1e-12,rtol=0)
        output['original_FDE_ADE_max_diff_m']=max(output['original_FDE_ADE_max_diff_m'],*diffs)
    for step in STEPS:
        actual = None
        if clocks is not None:
            rel=(clocks[:,4+step]-clocks[:,4])/1e6
            actual=dict(zip(('min','median','max'),np.quantile(rel,[0,.5,1]).tolist()))
        hres=output['per_horizon'][str(step/10.)]=dict(actual_camera_elapsed_s=actual)
        for name,data in [('point_error_m',{a:e[:,step-1] for a,e in errors.items()}),
                          ('cumulative_ADE_m',{a:e[:,:step].mean(axis=1) for a,e in errors.items()})]:
            grade=hres[name]={'mean':{a:float(v.mean()) for a,v in data.items()}}
            contrasts = {f'pose_minus_{a}':data['pose']-data[a] for a in ARMS if a!='pose'}
            intervals=clip_bootstrap_values(np.column_stack(list(contrasts.values())),site,clip)
            grade['paired']={a:dict(mean_m=float(d.mean()),ci95_m=ci)
                             for (a,d),ci in zip(contrasts.items(),intervals)}
    return output


def main():
    groups=[('beijing_new47',RANK/'new-validation/local/forecasts.npz',RANK/'new-validation/local/results.json',('subsets','all')),
            ('beijing_seen54',RANK/'local/beijing_predictions.npz',RANK/'local/results.json',('beijing','all')),
            ('pinns_core74',RANK/'core-validation/full_predictions.npz',RANK/'core-validation/results.json',('full','core'))]
    data={k:one(k,forecast,report,keys) for k,forecast,report,keys in groups}
    data['scope']='Post-hoc on frozen top-1 predictions. Paired means in meters, positive means higher pose error. Percentile CIs are pointwise, not corrected across horizons; fixed topology of sites and fits. Nominal frame times use 10 Hz.'
    data['bootstrap_draws']=NBOOT
    (HERE/'results.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    for k in (g[0] for g in groups):
        print(k,data[k]['sites_and_sequence_support'])
        for h,row in data[k]['per_horizon'].items():
            v=row['point_error_m']
            print(h, {a:round(score,4) for a,score in v['mean'].items()},'pose minus five-point',v['paired']['pose_minus_five_point'],'pose minus two-point',v['paired']['pose_minus_last_two'],'pose minus motion',v['paired']['pose_minus_motion_quality'])
if __name__=='__main__':
    main()
