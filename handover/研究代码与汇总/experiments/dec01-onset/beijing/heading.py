"""Compare historical motion and geometrically calibrated body-facing bearings."""
import argparse
import json
from pathlib import Path
import numpy as np

def pose_bearing(joints,rays,decision_world):
    vectors=[];weights=[];frames=set()
    for i,(frame,A) in enumerate(zip(joints,rays)):
        for left,right in [(5,6),(11,12)]:
            pair=frame[[left,right]]
            if min(pair[:,2])<.3 or np.linalg.norm(pair[1,:2]-pair[0,:2])<3:continue
            line=(A@np.column_stack((pair[:,:2],np.ones(2))).T).T
            if (line[:,2]>=-1e-12).any():continue
            horizontal=line[:,:2]/(-line[:,2:])
            axis=horizontal[1]-horizontal[0]
            if np.linalg.norm(axis)<1e-12:continue
            axis=axis/np.linalg.norm(axis)
            ahead=np.array([-axis[1],axis[0],0.])
            unit=np.linalg.solve(decision_world,ahead)[:2]
            vectors.append(unit/np.linalg.norm(unit))
            weights.append(min(pair[:,2]));frames.add(i)
    if len(frames)<3:return None
    avg=np.average(vectors,axis=0,weights=weights)
    return avg/np.linalg.norm(avg) if np.linalg.norm(avg)>=.6 else None

def angle(v,y):
    return float(np.degrees(np.arctan2(abs(v[0]*y[1]-v[1]*y[0]),v@y)))

def summarize(values):
    a=[p for p in values if p is not None]
    return dict(targets=len(values),covered=len(a),abstain=len(values)-len(a),within45=sum(i<=45 for i in a),
                reversed=sum(i>90 for i in a),median_deg=float(np.median(a)) if a else None,errors_deg=values)

def main(inputs,calib,out):
    with np.load(inputs) as a,np.load(calib) as c:
        xy=a['xy'];dt=a['dt_us']/1e6;j=a['joints'];on=a['on']
        masks={'secondary':a['case'],'no_prior_overlap':a['case']&~a['prior_overlap']}
        rays=c['rays'];frame=c['decision_to_world']
    result={}
    for name,rows in masks.items():
        vals={k:[] for k in ('motion','pose','motion_then_pose','matched_motion','matched_pose')}
        for i in np.flatnonzero(rows):
            k=int(on[i]);y=xy[i,14+k]-xy[i,4+k]
            if np.linalg.norm(y)<.3:continue
            h=xy[i,:5];ct=dt[i,:5]-dt[i,:5].mean()
            v=ct@h/(ct@ct)
            m=None if np.linalg.norm(h[4]-h[0])<.03 or np.linalg.norm(v)<1e-12 else angle(v,y)
            p=pose_bearing(j[i],rays[i],frame[i]);p=angle(p,y) if p is not None else None
            vals['motion'].append(m);vals['pose'].append(p);vals['motion_then_pose'].append(p if m is None else m)
            if m is not None and p is not None:vals['matched_motion'].append(m);vals['matched_pose'].append(p)
        result[name]={k:summarize(v) for k,v in vals.items()}
        print('CALIBRATED_DIRECTION',name,json.dumps(result[name],allow_nan=False))
    out.mkdir(parents=True,exist_ok=True)
    (out/'heading.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('inputs','calib','out'):p.add_argument(n,type=Path)
    a=p.parse_args();main(a.inputs,a.calib,a.out)
