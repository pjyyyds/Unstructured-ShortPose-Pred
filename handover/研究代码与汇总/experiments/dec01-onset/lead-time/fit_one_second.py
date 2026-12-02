"""Compare one-second training with three-second training on the same one-second endpoint."""
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
PANEL = HERE.parent / "paired"
sys.path.insert(0, str(PANEL))
from run import fit, score

def first_second(data):
    return data["y"] & (data["onset"] + 1 <= 10)

def fit_variant(src, dst, features, dedicated):
    sites=src["site"]; y1=first_second(src)
    yfit=y1 if dedicated else src["y"]
    original_fit_pool=src["y"] | src["still"]
    alarms=np.zeros(len(dst["y"]),bool)
    calibration={}
    def estimate(rows):
        keep=rows & original_fit_pool
        return fit(src[features][keep], yfit[keep], sites[keep])
    for held in np.unique(sites):
        outer=sites!=held
        inner_scores=np.full(len(sites),np.nan)
        for val in np.unique(sites[outer]):
            group=sites==val
            inner_scores[group]=score(estimate(outer & ~group),src[features][group])
        assert np.isfinite(inner_scores[outer]).all() and np.isnan(inner_scores[~outer]).all()
        neg=np.sort(inner_scores[outer & ~y1])[::-1]
        threshold=np.nextafter(neg[len(neg)//20],np.inf)
        assert (neg>=threshold).sum()<=len(neg)//20
        calibration[str(held)]={"threshold":float(threshold),"one_second_training_cases":int((outer&y1).sum()),
                                "source_calibration_negatives":len(neg),"source_false_alarms":int((neg>=threshold).sum())}
        test=dst["site"]==held
        alarms[test]=score(estimate(outer),dst[features][test])>=threshold
    return alarms,calibration

def summarize(data, mask, alarms):
    y1=first_second(data)
    return {"positive":int((mask&y1).sum()),"negative":int((mask&~y1).sum()),
            "tp":int((mask&y1&alarms).sum()),"fp":int((mask&~y1&alarms).sum()),
            "fp_later_start":int((mask&~y1&data["y"]&alarms).sum()),
            "fp_no_three_second_start":int((mask&~data["y"]&alarms).sum())}

def main():
    with np.load(PANEL/"features.npz") as f, np.load(PANEL/"new-features.npz") as d:
        src=dict(f);dst=dict(d)
    natural=dst["mask_first_stationary"]
    groups={"all":natural,"without_US":natural&(dst["site"]!="america_crossroad")}
    groups.update({str(s):natural&(dst["site"]==s) for s in np.unique(dst["site"])})
    assert (first_second(dst)&natural).sum()==40
    results={}
    for arm in ("motion","pose"):
        for label,dedicated in (("3s_training",False),("1s_training",True)):
            alarms,folds=fit_variant(src,dst,arm,dedicated)
            results[arm+"_"+label]={"test":{name:summarize(dst,m,alarms) for name,m in groups.items()},"folds":folds}
    (HERE/"one-second.json").write_text(json.dumps(results,indent=2)+"\n")
    print({k:(v["test"]["all"],v["test"]["without_US"]) for k,v in results.items()})
if __name__=="__main__":
    main()
