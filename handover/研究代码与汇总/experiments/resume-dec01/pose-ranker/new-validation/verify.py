"""Verify anonymous original acquisition arrays against selected paths and independent subgroup metrics."""
import hashlib
import json
from pathlib import Path
import numpy as np


D=Path(__file__).resolve().parent
src=D.parents[3]/'work/dair-validation-cache/validation-derived.npz'
report=json.loads((D/'local/results.json').read_text())
assert hashlib.sha256(src.read_bytes()).hexdigest()=='648b55cfbdb08bcdfcb6be687f87f4b7a687b460f3369eaec09b9071c4aced87'
with np.load(src,allow_pickle=False) as d,np.load(D/'local/forecasts.npz',allow_pickle=False) as p:
    h,y,occ=d['history'],d['truth'],d['occlusion']
    np.testing.assert_array_equal(h,p['history'])
    np.testing.assert_array_equal(y,p['truth'])
    np.testing.assert_array_equal(occ,p['occlusion'])
    low=np.hypot(*np.diff(h,axis=1).transpose(2,0,1)).sum(1)<.5
    seen=np.isin(occ,[1,2]).any(1)
    clear=np.isin(occ,[0,1,2]).all(1)&np.isin(occ[:,:3],[1,2]).any(1)&(occ[:,3:]==0).all(1)
    masks=dict(all=np.ones(len(y),bool),low_path_lt0p5m=low,observed_occlusion=seen,low_path_and_occlusion=low&seen,
               source_occluded_to_clear=clear,low_path_and_clears=low&clear)
    paths=p['candidates']
    assert paths.shape==(4,47,7,30,2)
    forecast={}
    count=0
    for name in p:
        if not name.startswith('p_'):
            continue
        arm=name[2:]
        idx=p['idx_'+arm]
        pred=np.stack([paths[f,np.arange(47),idx[f]] for f in range(4)]).mean(0)
        np.testing.assert_array_equal(pred,p[name])
        forecast[arm]=pred
        for tag,mask in masks.items():
            expected=report['subsets'][tag]['metrics'][arm]
            dist=np.hypot(*(pred[mask]-y[mask]).transpose(2,0,1))
            np.testing.assert_allclose([dist.mean(),dist[:,-1].mean()],[expected['ade_m'],expected['fde_m']],atol=1e-12,rtol=0)
            count+=2
    compare={}
    for tag,m in masks.items():
        compare[tag]={b:int((p['idx_'+b][:,m]!=p['idx_pose'][:,m]).sum()) for b in ('common','shuffled','motion_quality')}
    assert count==84
result={'reconstructed_ade_fde':count,'maximum_allowed_numeric_difference_m':1e-12,'n':len(y),'source_sequence_rows':report['subsets']['all']['seqs'],
        'fold_choices_changed_relative_to_pose':compare,'cohort_original_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),
        'cohort_sanitized_archive_sha256':report['cohort_sha256'],'frozen_scoring_coefficients_sha256':report['source_coefficients_sha256']}
(D/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
