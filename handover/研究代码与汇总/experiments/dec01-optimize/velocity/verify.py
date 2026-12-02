"""Rebuild crosswalk admission from source tracks; independently fit both polynomials."""
from collections import defaultdict
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from evaluate import COHORTS, CUT, FLOOR, paired

HERE=Path(__file__).resolve().parent
CACHE=HERE.parents[2]/'work/dec01-crosswalk'

def audit_source():
    manifest=json.loads((HERE/'crosswalk_enrollment.json').read_text())
    rebuilt=[]; keys=[]; clocks=[]
    for clip,meta in manifest['clips'].items():
        assert meta['fps_clock']=='1/23976; [1000] ticks'
        with (CACHE/'data/trajectories'/f'{clip}_traj_ped.csv').open() as f:
            targets=defaultdict(list)
            for r in csv.DictReader(f):
                targets[int(r['id'])].append((int(r['frame']),float(r['x']),float(r['y'])))
        offsets=(np.arange(35)*23976+4999)//10000
        tile_length=int(offsets[-1])+1
        for actor,points in sorted(targets.items()):
            for _,rows in itertools.groupby(enumerate(sorted(points)),lambda j:j[1][0]-j[0]):
                block=np.array([r for _,r in rows])
                for i in range(0,len(block)-tile_length+1,tile_length):
                    a=block[i+offsets]
                    keys.append((clip,actor,int(a[4,0])))
                    rebuilt.append((a[:,1:]-a[4,1:])/meta['scale'])
                    clocks.append((a[:,0]-a[4,0])*1000/23976)
    assert hashlib.sha256(json.dumps(keys,separators=(',',':')).encode()).hexdigest()==manifest['keys_sha256']
    with np.load(CACHE/'crosswalk.npz') as a:
        spatial=float(np.max(np.abs(a['xy']-rebuilt)))
        temporal=float(np.max(np.abs(a['t']-clocks)))
        assert spatial<1e-11 and temporal<1e-11
    return dict(rebuilt_windows=len(keys),max_coordinate_error_m=spatial,max_timestamp_error_s=temporal)


def reconstruct(xy,t):
    out={a:[] for a in ('last_pair','five_point','adaptive')}
    selected=[]
    for track,clock in zip(xy,t):
        ht=clock[:5]-clock[4]
        design=np.column_stack((np.ones(5),ht,ht*ht))
        h=track[:5]-track[4]
        c1=np.linalg.lstsq(design[:,:2],h,rcond=None)[0]
        c2=np.linalg.lstsq(design,h,rcond=None)[0]
        rss1=np.linalg.norm(h-design[:,:2]@c1)**2
        rss2=np.linalg.norm(h-design@c2)**2
        flag=((rss1-rss2)/2)/(max(rss2,FLOOR)/4)>CUT
        selected.append(flag)
        last=(h[4]-h[3])/(ht[4]-ht[3]); fit=c1[1]
        for k,v in zip(out,(last,fit,last if flag else fit)):
            residual=(clock[5:]-clock[4])[:,None]*v+track[4]-track[5:]
            out[k].append(np.hypot(residual[:,0],residual[:,1]).mean())
    return {k:np.array(v) for k,v in out.items()},np.array(selected)


def main():
    out={'raw_sources':audit_source(),'cohorts':{}}
    rec=json.loads((HERE/'results.json').read_text())
    for name in COHORTS:
        with np.load(CACHE/(name+'.npz')) as a:
            xy,t,clip=a['xy'],a['t'],a['clip']
            site=a['site'] if 'site' in a else np.zeros(len(xy),int)
            core=a['core'] if 'core' in a else np.zeros(len(xy),bool)
        native,choose_native=reconstruct(xy,t)
        nominal,choose_nom=reconstruct(xy,np.broadcast_to(np.arange(-4,31)/10,t.shape))
        m=0.
        for key,mask in [('all',np.ones(len(xy),bool)),('core74',core)]:
            if not mask.any():continue
            for label,errs,choose in [('native',native,choose_native),('nominal',nominal,choose_nom)]:
                actual=rec[name][label][key]
                assert actual['selected_last']==int(choose[mask].sum())
                for k,err in errs.items():
                    m=max(m,abs(err[mask].mean()-actual['metrics'][k]['ade_m']))
        assert m<1e-9
        c={}
        for k in native:
            d=native[k]-nominal[k]
            c[k]=dict(delta_m=float(d.mean()),ci95_m=paired(d,site,clip))
        out['cohorts'][name]=dict(n=len(xy),max_reconstructed_ade_difference_m=m,native_minus_nominal=c)
    (HERE/'verification.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(out['raw_sources'],out['cohorts']['crosswalk'])
if __name__=='__main__':main()
