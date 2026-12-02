"""Transfer the previously fixed PINNS five-position heading reference to the new site."""
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent

def main():
    with np.load(HERE.parent/"sind-inputs.npz") as d:
        h=d["history"];f=d["future"];delay=d["delay_ticks"];events=d["start"].astype(bool)
        published_valid=d["direction_valid"].astype(bool)
    v=np.einsum("t,ntd->nd",np.arange(-2,3),h)
    sequence=np.concatenate((h[:,-1:],f),axis=1)
    idx=delay.astype(int)-1
    valid=events&(idx>=0)&(idx+6<=30)
    delta=np.zeros((len(h),2))
    rows=np.flatnonzero(valid)
    delta[rows]=sequence[rows,idx[rows]+6]-sequence[rows,idx[rows]]
    valid &= np.linalg.norm(delta,axis=1)>=.30
    np.testing.assert_array_equal(valid,published_valid)
    covered=valid&(np.linalg.norm(v,axis=1)>=.05)
    h1=v[covered];target=delta[covered]
    angles=np.degrees(np.arctan2(abs(h1[:,0]*target[:,1]-h1[:,1]*target[:,0]),(h1*target).sum(1)))
    r={"positive":int(events.sum()),"true_bearing_available":int(valid.sum()),"covered":int(covered.sum()),
       "abstentions":int((valid&~covered).sum()),"within45":int((angles<=45).sum()),"over90":int((angles>90).sum()),
       "mean_deg":float(angles.mean()) if len(angles) else None,"median_deg":float(np.median(angles)) if len(angles) else None,
       "absolute_errors_deg":angles.tolist()}
    (HERE/"bearing.json").write_text(json.dumps(r,indent=2)+"\n");print(r)
if __name__=="__main__":
    main()
