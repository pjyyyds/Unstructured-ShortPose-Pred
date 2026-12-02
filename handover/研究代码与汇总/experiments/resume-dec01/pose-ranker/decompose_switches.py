"""Descriptive attribution of the matched ranking contrast to changes involving five-point CV."""
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent


def effect(data):
    paths=data['candidates']
    a=data['idx_motion_quality']
    b=data['idx_pose']
    masks=[np.ones(len(data['truth']),bool),data['core']]
    touches=((a==6)|(b==6)) & (a!=b)
    def loss(ix):
        pred=paths[np.arange(len(paths))[:,None],np.arange(ix.shape[1])[None],ix].mean(0)
        return np.linalg.norm(pred-data['truth'],axis=-1).mean(1)
    ref,full=loss(a),loss(b)
    only_ols=loss(np.where(touches,b,a))
    other=loss(np.where(touches,a,b))
    # Average marginal contributions in the two possible group orders to allow for nonlinear ADE.
    ols=.5*((only_ols-ref)+(full-other))
    rest=.5*((other-ref)+(full-only_ols))
    np.testing.assert_allclose(ols+rest,full-ref,atol=1e-12)
    return {k:{'n':int(m.sum()),'total_pose_minus_matched_m':float(np.mean((full-ref)[m])),
               'switches_with_ols_contribution_m':float(ols[m].mean()),
               'other_switches_contribution_m':float(rest[m].mean()),
               'motion_to_ols_count':int(((a[:,m]!=6)&(b[:,m]==6)).sum()),
               'ols_to_neural_count':int(((a[:,m]==6)&(b[:,m]!=6)).sum()),
               'between_neural_modes_count':int(((~touches[:,m])&(b[:,m]!=a[:,m])).sum())}
            for k,m in zip(['all','low_or_core'],masks) if m.any()}


if __name__=='__main__':
    r={}
    for cohort,path in [('PINNS_623',ROOT/'local/pinns_predictions.npz'),('PINNS_1482',ROOT/'core-validation/full_predictions.npz'),
                        ('Beijing_54',ROOT/'local/beijing_predictions.npz')]:
        with np.load(path,allow_pickle=False) as data:
            r[cohort]=effect(data)
    print(json.dumps(r,indent=2))
    (ROOT/'switch_decomposition.json').write_text(json.dumps(r,indent=2)+'\n')
