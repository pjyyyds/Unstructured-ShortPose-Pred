"""Evaluate frozen source-site pure motion models on the released Tianjin ground tracks."""
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ONSET=HERE.parents[1]
sys.path.insert(0,str(ONSET/"episode-training"))
from evaluate import load_rows, merge, PAIRED
from run import fit, score, AUC

def geometry(history):
    h=np.asarray(history,dtype=float)
    h=h-h[:,-1:]
    d=np.diff(h,axis=1)
    speed=np.linalg.norm(d,axis=2)
    v=np.einsum("t,ntd->nd",np.arange(-2,3)/10,h)
    unit=v/np.maximum(1e-8,np.linalg.norm(v,axis=1)[:,None])
    along=(d*unit[:,None]).sum(2)
    lateral=d[:,:,1]*unit[:,None,0]-d[:,:,0]*unit[:,None,1]
    features=np.column_stack([speed,along,abs(lateral),speed.sum(1),np.linalg.norm(h[:,0],axis=1),
        np.linalg.norm(np.diff(d,axis=1),axis=2),np.diff(speed,axis=1),speed.std(1),
        lateral.std(1),np.linalg.norm(v-d[:,-1],axis=1)])
    return features,np.linalg.norm(v,axis=1)

def from_saved(rows):
    x=rows["motion"][:,np.r_[0:14,19:28]].copy()
    x[:,8:12]=abs(x[:,8:12])
    # Least-squares slope equals a positive weighted sum of the four displacements.
    # Its norm equals that same weighted sum of the displacements' projections on it.
    vnorm=x[:,4:8]@np.array([.2,.3,.3,.2])
    return x,vnorm

def census(rows,destination,y):
    X,slope=from_saved(rows)
    target,target_slope=destination
    calls={"speed":[],"motion":[]};rawscores={"speed":[],"motion":[]};source={}
    sites=rows["site"]
    for held in np.unique(sites):
        train=sites!=held
        negative=train&~rows["y"]
        def estimate(mask):
            use=mask&(rows["y"]|rows["still"])
            return fit(X[use],rows["y"][use],sites[use])
        oof=np.full(len(X),np.nan)
        for inner in np.unique(sites[train]):
            group=sites==inner
            oof[group]=score(estimate(train&~group),X[group])
        assert np.isfinite(oof[negative]).all() and np.isnan(oof[~train]).all()
        source[str(held)]={}
        for name,neg,values in (("speed",slope[negative],target_slope),("motion",oof[negative],score(estimate(train),target))):
            ordered=np.sort(neg)[::-1]
            threshold=np.nextafter(ordered[len(ordered)//20],np.inf)
            calls[name].append(values>=threshold)
            rawscores[name].append(values)
            source[str(held)][name]=float(threshold)
    summary={}
    bits={}
    for name in calls:
        votes=np.sum(calls[name],axis=0)
        bits[name]=votes>=3
        pred=bits[name]
        summary[name]={"tp":int((pred&y).sum()),"fp":int((pred&~y).sum()),
                       "score_auc":AUC(y,np.mean(rawscores[name],axis=0)) if y.any() and (~y).any() else None}
    summary["different_alarms"]=int((bits["motion"]!=bits["speed"]).sum())
    return {"target":summary,"source_thresholds":source}

def main():
    old=load_rows(ONSET/"episode-training/old-uniform-features.npz")
    natural=load_rows(PAIRED/"new-features.npz","mask_first_stationary")
    new,_=merge(old,natural)
    with np.load(PAIRED/"new-features.npz") as ready,np.load(ONSET/"cohort/cohort-uniform.npz") as raw:
        h=raw["history"][ready["rows"][ready["mask_first_stationary"]]]
    X,v=geometry(h);oldX,oldv=from_saved(natural)
    np.testing.assert_allclose(oldX,X,atol=1e-8,rtol=0)
    np.testing.assert_allclose(oldv,v,atol=1e-8,rtol=0)
    with np.load(HERE.parent/"sind-inputs.npz") as d:
        h=d["history"]; future=d["future"]; y=d["start"].astype(bool)
    assert h.shape==(len(y),5,2) and future.shape==(len(y),30,2)
    assert np.isfinite(h).all() and np.isfinite(future).all()
    X,v=geometry(h)
    for T in [np.array([[0,1],[-1,0]]),np.diag([-1,1])]:
        alt,_=geometry(h@T)
        np.testing.assert_allclose(alt,X,rtol=0,atol=1e-9)
    result={"windows":len(y),"starts":int(y.sum()),"nonstarts":int((~y).sum()),
            "original":census(old,(X,v),y),"extended":census(new,(X,v),y)}
    (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for method in ("original","extended"):
        print(method,result[method]["target"])
if __name__=="__main__":
    main()
