"""Audit labels/scores/heading, intervals for fixed matched pairs and held-out thresholds."""
import json
from pathlib import Path
import numpy as np
from math import sqrt

D=Path(__file__).resolve().parent

def wilson(win,n):
    if not n:return None
    z=1.95996398454;p=win/n;a=1+z*z/n
    center=(p+z*z/(2*n))/a;half=z*sqrt(p*(1-p)/n+z*z/(4*n*n))/a
    return [max(0.,center-half),min(1.,center+half)]

def main():
    out={'results':{},'thresholds':{}}
    with np.load(D/'local/weights.npz') as z:
        for s in ('america_crossroad','italy_park','japan_crossroad','thailand_street'):
            out['thresholds'][s]={a:float(z[f'{s}_{a}_5']) for a in ('motion','pose')}
    with np.load(D.parent/'cohort/cohort-uniform.npz') as c,np.load(D/'new-features.npz') as f:
        np.testing.assert_array_equal(np.flatnonzero(c['eligible']),f['rows'])
        np.testing.assert_array_equal(c['is_start'][f['rows']],f['y'])
    for study,file in [('original','features'),('transfer','new-features'),('phase','phase-features')]:
        report=json.loads((D/'local'/(study+'.json')).read_bytes())
        with np.load(D/(file+'.npz')) as f, np.load(D/'local'/(study+'.npz')) as pred:
            for name,g in report.items():
                pairs=np.array(g['match']['pairs_eligible_row_indices'],int).reshape(-1,6)[:,:2]
                if not len(pairs):continue
                pc,nc=pairs.T
                assert f['y'][pc].all() and f['still'][nc].all() and (f['site'][pc]==f['site'][nc]).all()
                actor=np.array([str(c)+'/'+str(a) for c,a in zip(f['clip'],f['actor'])])
                assert len(set(actor[pairs].flatten()))==2*len(pairs)
                out['results'][name]={};wins={}
                for a in ('motion','pose'):
                    pred_score=pred['score_'+a];w=pred_score[pc]>pred_score[nc]
                    assert (pred_score[pc]!=pred_score[nc]).all()
                    assert int(w.sum())==g['match']['ranking'][a]['wins']
                    vals=[];site_scores=[]
                    for clip in np.unique(f['clip'][pairs]):
                        kept=(f['clip'][pc]!=clip)&(f['clip'][nc]!=clip)
                        if kept.any():vals.append(float(w[kept].mean()))
                    for s in np.unique(f['site'][pc]):
                        kept=f['site'][pc]!=s
                        if kept.any():site_scores.append(float(w[kept].mean()))
                    out['results'][name][a]=dict(wins=int(w.sum()),n=len(w),wilson95=wilson(int(w.sum()),len(w)),
                           drop_one_incident_video_range=[min(vals),max(vals)] if vals else None,
                           drop_one_site_range=[min(site_scores),max(site_scores)] if site_scores else None)
                    wins[a]=w
                out['results'][name]['switches']=dict(pose_only=int((wins['pose']&~wins['motion']).sum()),motion_only=int((wins['motion']&~wins['pose']).sum()))
            # Independent cross-product angle and counts for naturally selected onset windows.
            for key in ('all','core') if study=='original' else (('episode',) if study=='transfer' else ('episode_plus_one',)):
                sel=(np.ones(len(f['y']),bool) if key=='all' else f['core'] if key=='core' else f['mask_first_stationary'])
                for arm in ('slope','motion','pose'):
                    estimate=pred['heading_'+arm]
                    mask=sel&f['direction_valid']&(np.linalg.norm(estimate,axis=1)>.5)
                    truth=f['direction'][mask];guess=estimate[mask]
                    cross=truth[:,0]*guess[:,1]-truth[:,1]*guess[:,0]
                    angle=np.degrees(np.arctan2(abs(cross),np.sum(truth*guess,axis=1)))
                    a=report[key]['heading']['all'][arm]
                    assert a['answered']==len(angle)
                    if angle.size:np.testing.assert_allclose(angle.mean(),a['mean_deg'],atol=2e-10,rtol=0)
    (D/'pair-sensitivity.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
