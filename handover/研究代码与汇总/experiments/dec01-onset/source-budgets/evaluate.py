"""Apply training-site-only false-positive budgets to immutable outer-fold scores."""
import hashlib
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
PAIRED = HERE.parent / "paired"
sys.path.insert(0, str(PAIRED))
from run import ARMS, fit, score

BUDGETS = (1, 3, 5)
PROTOCOL = "045746aa731816f1d0d1c9f7eb62a7a24f36beed458f6cf1a113911cc4cd9a2b"

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_npz(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)

def inner_predictions(train_site, x, y, still):
    """Each supplied row belongs to the outer training set. Predict each inner site once."""
    result = np.full(len(x), np.nan)
    for valid_site in np.unique(train_site):
        inner_eval = train_site == valid_site
        fit_rows = ~inner_eval & (y | still)
        assert len(np.unique(train_site[fit_rows])) == 2
        assert np.intersect1d(train_site[fit_rows], train_site[inner_eval]).size == 0
        fitted = fit(x[fit_rows], y[fit_rows], train_site[fit_rows])
        result[inner_eval] = score(fitted, x[inner_eval])
    assert np.isfinite(result).all()
    return result

def calibrate(source):
    sites, y, still = source["site"], source["y"], source["still"]
    thresholds, folds, store = {}, {}, {}
    with np.load(PAIRED / "local/weights.npz") as saved:
        for held in np.unique(sites):
            source_rows = sites != held
            sy = y[source_rows]
            source_sites = sites[source_rows]
            assert held not in set(source_sites) and len(np.unique(source_sites)) == 3
            folds[held] = {"source_sites":sorted(set(source_sites)), "neg":int((~sy).sum()), "models":{}}
            thresholds[held] = {}
            for arm in ARMS:
                src_pred = inner_predictions(source_sites, source[arm][source_rows], sy, still[source_rows])
                aligned = np.full(len(sites), np.nan)
                aligned[source_rows] = src_pred
                store[f"{held}_{arm}"] = aligned
                negatives = np.sort(src_pred[~sy])[::-1]
                record, values = {}, {}
                for budget in BUDGETS:
                    cap = len(negatives) * budget // 100
                    threshold = float(np.nextafter(negatives[cap], np.inf))
                    selected = src_pred >= threshold
                    fp = int((selected & ~sy).sum())
                    assert fp <= cap and np.array_equal(selected, src_pred > negatives[cap])
                    values[budget] = threshold
                    record[budget] = {"max_false":cap, "false":fp, "threshold":threshold,
                                      "inner_tp":int((selected & sy).sum()), "inner_positive":int(sy.sum())}
                np.testing.assert_allclose(values[5], saved[f"{held}_{arm}_5"].item(), rtol=0, atol=2e-14)
                thresholds[held][arm] = values
                folds[held]["models"][arm] = record
    return thresholds, folds, store

def count(y, mask):
    return int(np.sum(y & mask))

def confusion(y, alarms, use):
    starts = count(y,use)
    negatives = count(~y,use)
    r = {"starts":starts, "nonstarts":negatives}
    for arm in ARMS:
        r[arm] = {"tp":count(y, use & alarms[arm]), "fp":count(~y,use & alarms[arm])}
    patterns = {}
    for name, firing in [("both", alarms["motion"] & alarms["pose"]),
                         ("motion_only", alarms["motion"] & ~alarms["pose"]),
                         ("pose_only", ~alarms["motion"] & alarms["pose"]),
                         ("neither", ~alarms["motion"] & ~alarms["pose"])]:
        patterns[name] = {"starts":count(y, use & firing), "nonstarts":count(~y,use & firing)}
    for name, total in (("starts",starts),("nonstarts",negatives)):
        assert sum(d[name] for d in patterns.values()) == total
    r["paired_alert_patterns"] = patterns
    return r

def main():
    assert digest(HERE / "protocol.md") == PROTOCOL
    paths = ["features.npz", "new-features.npz", "run.py", "local/original.npz", "local/transfer.npz", "local/weights.npz"]
    source = read_npz(PAIRED / "features.npz")
    budgets, info, oof = calibrate(source)
    np.savez_compressed(HERE/"inner-scores.npz", **oof)
    result = {"protocol_sha256":PROTOCOL, "input_sha256":{f:digest(PAIRED/f) for f in paths}, "official_archive_sha256":digest(HERE.parent / "kaggle-receipts/paired-direction-v10-376576927.zip"), "source_calibration":info, "evaluation":{}}
    checks = {}
    for group, x in (("original",source),("transfer",read_npz(PAIRED / "new-features.npz"))):
        p = read_npz(PAIRED / "local" / (group+".npz"))
        official_zip = HERE.parent / "kaggle-receipts/paired-direction-v10-376576927.zip"
        with ZipFile(official_zip) as z, np.load(io.BytesIO(z.read(f"onset-direction/{group}.npz"))) as arr:
            official = {arm:arr["score_"+arm] for arm in ARMS}
        y, sites = x["y"], x["site"]
        if group == "original":
            panels = {"eligible_178":np.ones(len(y),bool)}
        else:
            panels = {"history_192":x["mask_first_stationary"], "decision_141":x["mask_first_stationary"] & ~x["mask_legacy"]}
        for panel, keep in panels.items():
            assert int(keep.sum()) == int(panel.split("_")[-1])
            result["evaluation"][panel] = {}
            sub = {"all":keep, "without_america":keep & (sites!="america_crossroad")}
            sub.update({s:keep & (sites==s) for s in np.unique(sites)})
            for budget in BUDGETS:
                alerts = {arm:p["score_"+arm] >= np.array([budgets[s][arm][budget] for s in sites]) for arm in ARMS}
                for arm in ARMS:
                    cuts = np.array([budgets[s][arm][budget] for s in sites])
                    np.testing.assert_array_equal(alerts[arm], official[arm] >= cuts)
                    checks[f"{group}_{arm}_{budget}pct_official_scores_checked"] = len(sites)
                if budget == 5:
                    for arm in ARMS:
                        np.testing.assert_array_equal(alerts[arm],p["alarm_"+arm])
                        checks[f"{group}_{arm}_alarms_checked"] = len(sites)
                result["evaluation"][panel][budget] = {k:confusion(y,alerts,r) for k,r in sub.items()}
    result["verification"] = checks
    (HERE / "results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for panel, records in result["evaluation"].items():
        for b, groups in records.items():
            r=groups["all"];n=groups["without_america"]
            print(panel, b, "all", r["motion"], r["pose"], "no-US", n["motion"], n["pose"])
            if b==3:
                for s,row in groups.items():print(s,row["starts"],row["nonstarts"],row["motion"],row["pose"],row["paired_alert_patterns"])
if __name__ == "__main__":
    main()
