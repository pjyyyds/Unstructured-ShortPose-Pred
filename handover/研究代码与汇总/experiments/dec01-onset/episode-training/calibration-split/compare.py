"""Keep fit rows and threshold-calibration rows independent in nested held-site evaluation."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ONSET = EXP.parent
sys.path.insert(0, str(EXP))
from evaluate import PAIRED, groups, load_rows, merge
from run import ARMS, fit, score

def fit_on(pool, keep, arm):
    rows=keep & (pool["y"] | pool["still"])
    return fit(pool[arm][rows],pool["y"][rows],pool["site"][rows])

def predictions(fitting, calibration, panel, beijing, arm):
    site=fitting["site"]; cal_site=calibration["site"]
    indiv=np.zeros(len(panel["y"]),bool);votes=[];thresholds={}
    for held in np.unique(site):
        inner_scores=[]
        for inner in np.unique(site[site!=held]):
            train=(site!=inner)&(site!=held)
            neg=(cal_site==inner)&~calibration["y"]
            assert not np.any(np.isin(site[train],[inner,held]))
            inner_scores.extend(score(fit_on(fitting,train,arm),calibration[arm][neg]))
        neg=np.sort(inner_scores)[::-1]
        cut=np.nextafter(neg[len(neg)//20],np.inf)
        assert (neg>=cut).sum()<=len(neg)//20
        thresholds[str(held)]=float(cut)
        final=fit_on(fitting,site!=held,arm)
        hold_rows=panel["site"]==held
        indiv[hold_rows]=score(final,panel[arm][hold_rows])>=cut
        votes.append(score(final,beijing[arm])>=cut)
    return indiv,beijing["eligible"]&(np.sum(votes,axis=0)>=3),thresholds

def counts(mask, y, pred):
    return {"starts":int((mask&y).sum()),"nonstarts":int((mask&~y).sum()),
            "tp":int((mask&y&pred).sum()),"fp":int((mask&~y&pred).sum())}

def main():
    old=load_rows(EXP/"old-uniform-features.npz")
    panel=load_rows(PAIRED/"new-features.npz","mask_first_stationary")
    new,_=merge(old,panel)
    pools={"original":old,"extended":new}
    with np.load(HERE/"beijing-29.npz") as raw:
        b=dict(raw)
    beijing_groups={"visibility":b["primary"]&b["eligible"],"case_control":b["case"]|b["control"],
                    "no_prior_overlap":(b["case"]|b["control"])&~b["prior_overlap"]}
    reference=json.loads((EXP/"results.json").read_text())["evaluations"]["uniform"]
    results={}
    for fit_name, fitting in pools.items():
        for cal_name, calibration in pools.items():
            result={}
            for arm in ARMS:
                local, external, cuts=predictions(fitting,calibration,panel,b,arm)
                pnl={k:counts(mask,panel["y"],local) for k,mask in groups(panel).items()}
                if fit_name==cal_name:
                    test=reference[fit_name]["transfer"]
                    for name,r in pnl.items():
                        assert (r["tp"],r["fp"])==(test[name][arm]["tp"],test[name][arm]["fp"])
                    for site,cut in cuts.items():
                        np.testing.assert_allclose(cut,reference[fit_name]["thresholds"][site][arm],rtol=0,atol=2e-14)
                result[arm]={"PINNS":pnl,"Beijing":{k:counts(m,b["event"],external) for k,m in beijing_groups.items()},"source_cuts":cuts}
            results[f"fit_{fit_name}_cal_{cal_name}"]=result
    out={"protocol_sha256":hashlib.sha256((HERE/"protocol.md").read_bytes()).hexdigest(),"results":results}
    (HERE/"results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    for k,r in results.items():
        print(k,[(a,r[a]["PINNS"]["all"],r[a]["Beijing"]["case_control"]) for a in ARMS])

if __name__=="__main__":
    main()
