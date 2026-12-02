"""Compare the same cross-site onset model before and after changing source window enrollment."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PAIRED = HERE.parent / "paired"
sys.path.insert(0, str(PAIRED))
import run

FIELDS = ("site", "clip", "actor", "t", "y", "still", "motion", "pose", "vectors", "direction", "direction_valid")
PROTOCOL = "020646070187b8c0d919c0857076f732f6ae7124d4e3864dce97f9922fe3d80d"

def load_rows(path, mask_name=None):
    with np.load(path) as data:
        mask = data[mask_name] if mask_name else slice(None)
        return {k:data[k][mask] for k in FIELDS}

def merge(old, episodes):
    times = defaultdict(list)
    for clip, actor, tick in zip(episodes["clip"], episodes["actor"], episodes["t"]):
        times[(clip, actor)].append(int(tick))
    assert all(all(np.diff(sorted(v)) >= 35) for v in times.values())
    chosen = []
    order = np.lexsort((old["t"], old["actor"], old["clip"], old["site"]))
    for i in order:
        used = times[(old["clip"][i], old["actor"][i])]
        tick = int(old["t"][i])
        if all(abs(tick-v)>=35 for v in used):
            chosen.append(i)
            used.append(tick)
    assert all(all(np.diff(sorted(v)) >= 35) for v in times.values())
    return {k:np.concatenate((episodes[k],old[k][chosen])) for k in FIELDS}, chosen

def groups(panel):
    site=panel["site"]
    return {"all":np.ones(len(site),bool),"without_america":site!="america_crossroad",
            **{str(s):site==s for s in np.unique(site)}}

def positives(d):
    return {name:{"windows":int(mask.sum()),"starts":int(d["y"][mask].sum()),"strict_negative":int(d["still"][mask].sum())}
            for name,mask in groups(d).items()}

def outcomes(d,scores,alarms):
    result={}
    for label,mask in groups(d).items():
        y=d["y"][mask]
        result[label]={"n":len(y),"starts":int(y.sum()),"negatives":int((~y).sum())}
        for arm in run.ARMS:
            a=alarms[arm][mask]
            result[label][arm]={"tp":int((a&y).sum()),"fp":int((a&~y).sum()),"auc":run.AUC(y,scores[arm][mask])}
    return result

def check_archive(scores, alarms, panel):
    path = PAIRED / "local" / (panel + ".npz")
    with np.load(PAIRED/"new-features.npz") as transfer:
        mask=transfer["mask_first_stationary"] if panel=="transfer" else slice(None)
    with np.load(path) as reference:
        for arm in run.ARMS:
            np.testing.assert_array_equal(reference["alarm_"+arm][mask], alarms[arm])
            np.testing.assert_allclose(reference["score_"+arm][mask], scores[arm],rtol=0,atol=1e-12)

def main():
    assert sha256((HERE/"protocol.md").read_bytes()).hexdigest()==PROTOCOL
    old=load_rows(PAIRED/"features.npz")
    old_uniform=load_rows(HERE/"old-uniform-features.npz")
    natural=load_rows(PAIRED/"new-features.npz","mask_first_stationary")
    for k in ("site","clip","actor","t","y","still","direction_valid"):
        np.testing.assert_array_equal(old[k],old_uniform[k])
    result={"protocol_sha256":PROTOCOL,"evaluations":{},"source_counts":{}}
    for origin,archive in [("archived",old),("uniform",old_uniform)]:
        extended,chosen=merge(archive,natural)
        assert len(natural["y"])==192 and len(archive["y"])==178
        result["source_counts"][origin]={"original":positives(archive),"extended":positives(extended),
                                         "retained_original_rows":len(chosen)}
        by_origin={}
        for method,source in [("original",archive),("extended",extended)]:
            models=run.train(source)
            evaluation={}
            for panel,data in [("transfer",natural),("original",archive)]:
                sc,al,_=run.apply(data,models)
                if origin=="archived" and method=="original":
                    check_archive(sc,al,panel)
                evaluation[panel]=outcomes(data,sc,al)
            evaluation["thresholds"]={str(s):{k:float(v[1]) for k,v in model.items()} for s,model in models.items()}
            by_origin[method]=evaluation
        result["evaluations"][origin]=by_origin
    path=HERE/"results.json"
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for origin,by_method in result["evaluations"].items():
        for method,values in by_method.items():
            print("EPISODE_TRAIN",origin,method,values["transfer"]["all"],values["transfer"]["without_america"],flush=True)
    print("EPISODE_TRAIN_COMPLETE",flush=True)

if __name__=="__main__":
    main()
