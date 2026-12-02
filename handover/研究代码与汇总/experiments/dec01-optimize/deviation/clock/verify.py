"""Verify re-timed trajectories with independent per-window interpolation and ordinary least squares."""
from pathlib import Path
import hashlib
import json

import numpy as np

ROOT=Path(__file__).resolve().parent
DATA=ROOT.parents[3]/'work/dec01-crosswalk'


def main():
    checks={}
    for label in ('pinns','beijing54','beijing47','crosswalk'):
        source=ROOT.parent/'local'/('crosswalk_predictions.npz' if label=='crosswalk' else label+'.npz')
        with np.load(DATA/(label+'.npz')) as d,np.load(source) as old,np.load(ROOT/'local'/(label+'_timing_predictions.npz')) as new:
            xy=d['xy']; t=d['t']-d['t'][:,4:5]
            maxdiff=0.
            for anchor in ('last_two','five_point'):
                q=t[:,5:]
                v=[]
                for h,clock in zip(xy[:,:5],t[:,:5]):
                    if anchor=='last_two':
                        v.append(np.diff(h[-2:],axis=0)[0]/np.diff(clock[-2:])[0])
                    else:
                        design=np.column_stack((np.ones(5),clock))
                        v.append(np.linalg.lstsq(design,h,rcond=None)[0][1])
                baseline=q[:,:,None]*np.array(v)[:,None]
                for suffix in ('','_gait','_motion','_placebo'):
                    key='p_'+anchor+suffix
                    res=old[key]-old['p_'+anchor]
                    interp=np.zeros_like(res)
                    times=np.arange(31)/10
                    for i,r in enumerate(res):
                        for axis in range(2):
                            vals=np.r_[0.,r[:,axis]]
                            interp[i,:,axis]=np.interp(q[i],times,vals)+np.maximum(q[i]-3.,0.)*(vals[-1]-vals[-2])/.1
                    diff=np.abs((baseline+interp)-new[key])
                    maxdiff=max(maxdiff,float(diff.max()))
                    assert diff.max()<1e-7
                    if label=='pinns':
                        np.testing.assert_array_equal(new[key],old[key])
            checks[label]={'all_paths_checked':len(xy)*8,'max_abs_m':maxdiff,'query_points_beyond_three_seconds':int((t[:,5:]>3).sum())}
    checks['script_sha256']=hashlib.sha256((ROOT/'retime.py').read_bytes()).hexdigest()
    (ROOT/'verification.json').write_text(json.dumps(checks,indent=2)+'\n')


if __name__=='__main__':
    main()
