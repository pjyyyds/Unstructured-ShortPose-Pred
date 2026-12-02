"""Test exact-missing fallback against the same gait-ranked paths on identical clocks."""
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

HERE=Path(__file__).resolve().parent
RUN=HERE.parent
WORK=HERE.parents[2]/'work'
sys.path.insert(0,str(RUN/'velocity'))
from evaluate import paired
from predict import forecast_with_pose_fallback

def load_conf(name):
    if name=='crosswalk':
        return np.zeros((1350,5,17),float)
    if name=='beijing47':
        with np.load(WORK/'dair-validation-cache/validation-derived.npz') as d:return d['joints'][...,2]
    archive,key,member={'pinns':('shortpose_heldout.zip','hist_kpts','pose.npz'),
        'beijing54':('dair_roadside_third_cohort.zip','rtmpose_kpts','private.npz')}[name]
    with ZipFile(WORK/archive) as z,np.load(io.BytesIO(z.read(member))) as d:return d[key][...,2]

def main():
    results={}
    for name in ('pinns','beijing54','beijing47','crosswalk'):
        q=load_conf(name)
        with np.load(WORK/'dec01-crosswalk'/(name+'.npz')) as d:
            xy,t,c=d['xy'],d['t'],d['clip']
            s=d['site'] if 'site' in d else np.zeros(len(c),int)
            core=d['core'] if 'core' in d else np.zeros(len(c),bool)
        missing=~(np.isfinite(q)&(q>0)).any(axis=(1,2))
        group={'n':len(t),'missing':int(missing.sum()),'missing_core':int((missing&core).sum()),'anchors':{}}
        with np.load(RUN/'deviation/clock/local'/(name+'_timing_predictions.npz')) as p:
            for storage,method in [('five_point','five_point'),('last_two','last_pair')]:
                old=p['p_'+storage+'_gait']; ref=p['p_'+storage]
                new=[]
                for i in range(len(xy)):
                    ans=forecast_with_pose_fallback(xy[i,:5],t[i,:5],t[i,5:]-t[i,4],q[i],old[i],method)
                    assert (ans['source']=='velocity_fallback')==missing[i]
                    new.append(ans['forecast_xy_m'])
                new=np.stack(new)
                np.testing.assert_array_equal(new[~missing],old[~missing])
                np.testing.assert_allclose(new[missing],ref[missing],atol=1e-9,rtol=0)
                tgt=xy[:,5:]-xy[:,4:5]
                eold=np.linalg.norm(old-tgt,axis=-1)
                enew=np.linalg.norm(new-tgt,axis=-1)
                diff=(enew-eold).mean(1)
                group['anchors'][storage]=dict(old_ade_m=float(eold.mean()),new_ade_m=float(enew.mean()),
                    old_fde_m=float(eold[:,-1].mean()),new_fde_m=float(enew[:,-1].mean()),
                    delta_m=float(diff.mean()),ci95_m=paired(diff,s,c))
        results[name]=group
        print(name,group['missing'],group['anchors']['five_point'])
    (HERE/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
