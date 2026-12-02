"""Load the public release's framewise transforms for the five observed camera exposures."""
import json
from pathlib import Path
import numpy as np
import stage as st

def main():
    file=st.read_json(st.CACHE/'mapping.json')
    records=st.read_json(st.old/st.M/'data_info.json')
    table={(r['sequence_id'],int(r['frame_id'])):r for r in records}
    fields=['calib_camera_intrinsic_path','calib_virtuallidar_to_camera_path','calib_virtuallidar_to_world_path']
    obs=[[table[s,k] for k in range(t-4,t+1)] for s,_,t in file]
    resolved=st.resolve((st.M+r[k] for history in obs for r in history for k in fields),'label')
    A=[];R=[];max_back=0.;projected=[]
    for history in obs:
        trans=[];rig=[]
        for r in history:
            ki,ex,world=[st.read_json(resolved[st.M+r[k]]) for k in fields]
            K=np.array(ki['cam_K']).reshape(3,3)
            C=np.array(ex['rotation']);W=np.array(world['rotation'])
            assert np.linalg.det(W)>0 and np.linalg.det(C)>0
            rays=W@np.linalg.inv(C)@np.linalg.inv(K)
            # Independent forward projection of a virtual point on each ray.
            probes=np.array([[310.,780.,1430.],[280.,600.,860.],[1.,1.,1.]])
            forward=K@C@np.linalg.solve(W,rays@probes)
            max_back=max(max_back,float(abs(forward/forward[2]-probes).max()))
            trans.append(rays);rig.append(W)
            projected.append(sorted(ki.keys()))
        A.append(trans);R.append(rig[-1])
    np.savez_compressed(st.CACHE/'direction-calibration.npz',rays=A,decision_to_world=R)
    info=dict(n=len(obs),camera_exposures=len(obs)*5,unique_file_members=len(resolved),max_ray_reprojection_difference_px=max_back)
    (st.HERE/'calibration-verification.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info)
if __name__=='__main__':main()
