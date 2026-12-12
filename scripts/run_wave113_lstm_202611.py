"""Transfer https://arxiv.org/abs/2611.23198 last-five setting to short pedestrian forecasts.

Pass --upstream for a clean checkout of nleaxy/learned-vs-kinematic-trajectory-prediction.
The data arguments match run_wave112_forecastlite.py. Use pandas, sklearn and PyYAML.
"""
import argparse
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch
import yaml

from scripts.run_wave93_observation_boundary import SEEDS, ROOT, load_data, load_vrut, errors
from scripts.run_wave106_module_boundaries import average_by_site, condition_intervals, rounded
from scripts.run_wave112_forecastlite import references

REV = "7e19daf49a9eb61fb3195341078f1f8ca20720c9"


def load_authors(repo):
    def git(*suffix):
        return subprocess.check_output(["git","-C",str(repo),*suffix],text=True).strip()
    assert git("rev-parse", "HEAD") == REV and not git("status", "--porcelain", "--", "src", "configs")
    sys.path.insert(0, str(repo / "src"))
    import train
    import prepare_data
    import kinematic
    # The authors' LAST_OBS is the zero-based index of the final observed position.
    train.LAST_OBS = prepare_data.LAST_OBS = kinematic.LAST_OBS = 4
    kinematic.T = np.arange(1,31)*.1
    np.testing.assert_array_equal(train.history_index(10,"last5"), np.arange(5))
    cfg = yaml.safe_load((repo/"configs/train.yaml").read_text())
    cfg["data"].update(history_points=5, future_points=30)
    cfg["model"]["output_points"] = 30
    return train, prepare_data, kinematic, cfg


def validation(sites, units):
    # One whole calibration group per source site. Count alone is used for splitting.
    hold = np.zeros(len(sites), bool)
    for s in np.unique(sites):
        m = sites == s
        groups, n = np.unique(units[m],return_counts=True)
        assert len(groups) > 1
        group = groups[np.argmin(abs(n - m.sum()/11.))]
        hold |= m & (units == group)
    assert not set(units[hold]).intersection(units[~hold])
    return hold


def heading(x, step):
    v = x[:,-1]-x[:,-1-step]
    return np.arctan2(v[:,1],v[:,0])


def fit(train, prep, cfg, x, y, va, test_hist, step):
    # Use the author's training entry point, model, ADE, z-scoring and early stopping.
    # Only source observations and labels are serialized in a temporary directory.
    output = []
    epochs = []
    with tempfile.TemporaryDirectory(prefix="wave113_lstm_") as folder, contextlib.chdir(folder):
        Path("configs").mkdir()
        Path("configs/train.yaml").write_text(yaml.safe_dump(cfg))
        train.PROC.mkdir(parents=True)
        for split, m in [("train", ~va), ("val", va)]:
            np.savez(train.PROC / f"{split}.npz", xy=np.concatenate([x[m],y[m]],axis=1),
                     heading=heading(x[m],step))
        angle = heading(test_hist,step)
        observed = prep.to_agent_frame(test_hist, angle)
        features = train.features(observed)
        c, s = np.cos(angle)[:,None], np.sin(angle)[:,None]
        for seed in SEEDS:
            arglist = ["train.py","--freq","10","--mode","last5","--hidden","128",
                       "--lr","0.001","--seed",str(seed),"--name","benchmark"]
            old = sys.argv
            try:
                sys.argv = arglist
                with contextlib.redirect_stdout(io.StringIO()):
                    train.main()
            finally:
                sys.argv = old
            checkpoint = torch.load("runs/benchmark.pt", map_location="cpu", weights_only=True)
            summary = json.loads(Path("results/runs/benchmark.json").read_text())
            epochs.append([summary["best_epoch"],summary["epochs_run"]])
            model = train.Model(4,128,30)
            model.load_state_dict(checkpoint["state"])
            model.eval()
            with torch.inference_mode():
                stats = {k:np.array(v) for k,v in checkpoint["stats"].items()}
                pred = model(train.to_tensor(features,stats)).numpy()
            def to_world(p):
                return test_hist[:,-1:] + np.stack(
                    [c*p[...,0]-s*p[...,1],s*p[...,0]+c*p[...,1]],axis=-1)
            np.testing.assert_allclose(to_world(observed),test_hist,atol=1e-7,rtol=0)
            output.append(to_world(pred))
    return np.stack(output), epochs


def summarize(scores, g, unit, mask, seed_scores):
    sites, units = g[mask], unit[mask]
    models = {k:dict(macro=rounded(average_by_site(x[mask],sites)), pooled=rounded(x[mask].mean(0)))
              for k,x in scores.items()}
    contrasts = {}
    for arm in ("pure_motion","ip","tuned_cv","cv"):
        for other in ("lstm_last", "lstm_span"):
            delta = (scores[arm]-scores[other])[mask]
            macro, pooled = condition_intervals(delta, sites, units)
            contrasts[arm+"_minus_"+other] = dict(
                macro=rounded(average_by_site(delta,sites)), pooled=rounded(delta.mean(0)),
                macro95=rounded(macro),pooled95=rounded(pooled),
                by_site={s:rounded(delta[sites==s].mean(0)) for s in np.unique(sites)})
    per_seed = {k:[rounded(average_by_site(x[mask],sites)) for x in rows]
                for k,rows in seed_scores.items()}
    return dict(n=int(mask.sum()),n_groups=len(set(units)),n_sites=len(set(sites)),
                scores_cm=models,differences_cm=contrasts,lstm_by_seed_cm=per_seed)


def run(args):
    train, prep, kin, cfg = load_authors(args.upstream)
    b, v = load_data(args.staged), load_vrut(args.vrut)
    ref = json.loads((ROOT/"results/wave108_speed_control.json").read_text())
    scores = references(args,b,v,ref)
    audit = json.loads((ROOT/"results/wave112_forecastlite.json").read_text())
    out = dict(paper="https://arxiv.org/abs/2611.23198",
               source="https://github.com/nleaxy/learned-vs-kinematic-trajectory-prediction/tree/"+REV,
               version="November 2026 preprint, no claim of peer review or SOTA",
               seeds=SEEDS, torch=torch.__version__,
               protocol=("Author training code, LSTM hidden 128, 4 features x,y,dx,dy, linear output. "
                  "Adapted last5 at 10Hz from Argoverse2 to PINNS: 5 positions over 0.4 s, 30 future "
                  "positions (3 s instead of 6 s). Heading absent: estimate from last step (primary) "
                  "and separately whole observed span (sensitivity), zero angle for zero displacement. "
                  "Five project seeds instead of three. No tuning. Adam lr=.001, batch=256, max 50 "
                  "epochs, ADE, patience=5 after epoch 10. Source-only z-score and best validation "
                  "checkpoint. Per source site one whole calibration folder nearest 1/11 of its "
                  "window count for validation. PINNS leave-site-out; VRUT external head positions "
                  "use all four PINNS sources only. Epoch records [best,run]. CV and CA use author "
                  "kinematics. pure_motion and LSTM see target XY only. IP has extra cues on PINNS. "
                  "Tuned CV and ShortPose fits from Waves 107-109 use all training-site data. "
                  "[ADE,FDE] in cm, mean over seeds before site averaging. 10000 paired resamples "
                  "of calibration groups within each fixed site or recording prefixes on VRUT. "
                  "Pointwise intervals; reused test sets and small subgroups are exploratory."),
               splits={})
    units = np.array([c.rsplit("_",1)[0] for c in b["unit"]])
    preds = [{},{}]
    for name, step in (("lstm_last",1),("lstm_span",4)):
        for r,d in zip(preds,(b,v)):
            r[name] = np.full((len(SEEDS),*d["truth"].shape),np.nan)
        for fold in [*np.unique(b["grp"]), "external"]:
            ext = fold=="external"
            tr = b["grp"] != fold
            te = np.ones(len(v["hist"]),bool) if ext else ~tr
            test_hist = v["hist"] if ext else b["hist"][te]
            va = validation(b["grp"][tr],units[tr])
            pred, epochs = fit(train,prep,cfg,b["hist"][tr],b["truth"][tr],va,test_hist,step)
            preds[int(ext)][name][:,te] = pred
            log = out["splits"].setdefault(fold,dict(n_train=int((~va).sum()),
                                                      n_val=int(va.sum()),n_test=int(te.sum())))
            log[name] = epochs
            print(name,fold,log,flush=True)
    for idx,(key,d) in enumerate((("pinns",b),("vrut",v))):
        vals = scores[idx]
        per_seed = {}
        for name,z in preds[idx].items():
            assert np.isfinite(z).all()
            per_seed[name] = np.stack([100*errors(p,d["truth"]) for p in z])
            vals[name] = per_seed[name].mean(0)
        for name, fn in (("cv",kin.cv),("ca",kin.ca)):
            vals[name] = 100*errors(fn(d["hist"],1),d["truth"])
        rows = {}
        for group, mask in d["masks"].items():
            item = summarize(vals,d["grp"],units if idx==0 else d["unit"],mask,per_seed)
            for a in ("cv","tuned_cv","ip","pure_motion"):
                orig = "last_step_cv" if a=="cv" else a
                assert item["scores_cm"][a]==audit[key][group]["scores_cm"][orig]
            print(key,group,{k:x["macro"][0] for k,x in item["scores_cm"].items()},flush=True)
            rows[group] = item
        out[key] = rows
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("upstream", "staged", "saved", "scratch", "vrut"):
        parser.add_argument("--"+name, required=True, type=Path)
    torch.set_num_threads(1)
    result = run(parser.parse_args())
    (ROOT/"results/wave113_lstm_202611.json").write_text(json.dumps(
        result,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
