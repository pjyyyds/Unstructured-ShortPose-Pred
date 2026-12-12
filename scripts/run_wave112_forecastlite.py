"""Run the published ForecastLite repository on the Wave 107/109 splits.

Use --forecastlite for an unmodified checkout of 2XUID/ForecastLite at REV.
Additional dependencies: pandas 2.3.3, scikit-learn 1.7.2, PyYAML.
Use Wave 93's --saved and the common --scratch for Waves 107/109's five seeds.
No target label or target ADE enters a forecasting or training call.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import sklearn
import torch

from scripts.run_wave93_observation_boundary import (
    SEEDS, CPU, ROOT, load_data, load_vrut, load_model, predict, errors,
)
from scripts.run_wave79_crossroad_interaction_and_turn_ranking import _ext_gd
from scripts.run_wave106_module_boundaries import average_by_site, condition_intervals, rounded
from scripts.run_wave108_speed_control import controlled

REV = "3e03e13258631639e18c5c660016c4f3968406d6"
BASE = ("stationary", "last_step_cv", "ols_4", "ols_8", "kalman_cv")
POLICIES = ("fl_fixed", "fl_threshold", "fl_tree")


def observed_and_paths(hist):
    from forecastlite.selector import observed_features
    from forecastlite.config import KalmanConfig
    from forecastlite.predictors import build_predictors

    assert hist.shape[1:] == (5, 2) and np.isfinite(hist).all()
    obs, fut = np.arange(5) / 10., np.arange(5, 35) / 10.
    features = pd.DataFrame([observed_features(
        str(k), row, obs, noise_sigma_m=0., noise_seed=0) for k, row in enumerate(hist)])
    paths = {p.name: np.stack([p.predict(row, obs, fut) for row in hist])
             for p in build_predictors(BASE, KalmanConfig())}
    assert np.isfinite(np.stack(list(paths.values()))).all()
    np.testing.assert_allclose(paths["last_step_cv"], controlled(hist, None, 1.), atol=1e-7, rtol=0)
    return features, paths


def select(features, paths, source_truth, source_sites):
    """Official functions with zero placeholders for the evaluation fold.

    Mask all validation scores before the official code attaches labels.
    Only choices from the matching held-out fold are retained.
    """
    from forecastlite.selector import (selector_metrics, tree_selector_metrics,
                                         loso_threshold_selector_metrics)
    n = len(features)
    ns = len(source_sites)
    sites = np.concatenate((source_sites, np.full(n - ns, "external")))
    assert "external" not in source_sites and ns == len(source_truth)
    choices = {k: np.full(n, "", dtype="<U16") for k in POLICIES}
    rules = {}
    for target in sorted(set(sites)):
        tr = np.flatnonzero(source_sites != target)
        te = np.flatnonzero(sites == target)
        assert not set(tr).intersection(te)
        ids = np.r_[tr, te]
        feats = features.iloc[ids].copy()
        feats["scene"] = sites[ids]
        rows = []
        for key in BASE:
            tab = feats[["sample_id", "noise_sigma_m", "noise_seed", "scene"]].copy()
            tab["model_name"] = key
            e = np.zeros((len(ids), 2))
            e[:len(tr)] = errors(paths[key][tr], source_truth[tr])
            tab["ade_m"], tab["fde_m"] = e.T
            rows.append(tab)
        metrics = pd.concat(rows, ignore_index=True)
        fixed = selector_metrics(metrics, feats)
        thr, fitted = loso_threshold_selector_metrics(metrics, feats)
        tree, _ = tree_selector_metrics(metrics, feats)
        rules[target] = fitted.loc[fitted.heldout_scene == target].to_dict("records")[0]
        for key, selected in zip(POLICIES, (fixed, thr, tree)):
            part = selected[selected.scene == target]
            idx = part.sample_id.to_numpy(dtype=int)
            np.testing.assert_array_equal(np.sort(idx), te)
            choices[key][idx] = part.base_model_name.to_numpy()
    np.testing.assert_array_equal(choices["fl_fixed"], features.selected_model_name.to_numpy())
    for name, choice in choices.items():
        assert np.isin(choice, BASE).all()
        pred = np.empty_like(paths["last_step_cv"])
        for key in BASE:
            pred[choice == key] = paths[key][choice == key]
        paths[name] = pred
    return choices, rules


@torch.inference_mode()
def references(args, b, v, settings):
    motion, ip, ext_ip = [], [], []
    for seed in SEEDS:
        with np.load(args.scratch / f"ip_{seed}.npz") as z:
            assert seed == z["seed"]
            np.testing.assert_array_equal(z["observed"], b["hist"])
            np.testing.assert_array_equal(z["truth"], b["truth"])
            motion.append(100 * z["pure_motion"][:, -1])
            ip.append(100 * z["ip"][:, -1])
        with np.load(args.scratch / f"vrut_{seed}.npz") as z:
            assert seed == z["seed"]
            ext_ip.append(z["err"])
    n = len(v["hist"])
    gd = _ext_gd(v["hist"], np.zeros_like(v["truth"]), np.full((n,4), .1),
                 np.tile(np.arange(1,31)/10, (n,1)), np.zeros((n,12,9)),
                 np.zeros((n,12)), np.zeros((n,12)), CPU)
    nets = {"external": [load_model(args.saved/f"{s}_external_motion.pt", False) for s in SEEDS]}
    ext_motion = 100 * errors(predict(v, nets, gd)[0], v["truth"])
    cv = np.full_like(b["truth"], np.nan, dtype=float)
    for s in np.unique(b["grp"]):
        m = b["grp"] == s
        cv[m] = controlled(b["hist"][m], *settings["settings"]["tuned"][s])
    ext_cv = controlled(v["hist"], *settings["vrut_settings"])
    return (dict(pure_motion=np.mean(motion, 0), ip=np.mean(ip, 0),
                 tuned_cv=100*errors(cv, b["truth"])),
            dict(pure_motion=ext_motion, ip=np.mean(ext_ip, 0),
                 tuned_cv=100*errors(ext_cv, v["truth"])))


def summarize(values, sites, units, choices):
    assert all(np.isfinite(x).all() for x in values.values())
    scores = {k: dict(macro=rounded(average_by_site(x, sites)), pooled=rounded(np.mean(x, axis=0)))
              for k, x in values.items()}
    pairs = {(a + "_minus_" + c): values[a]-values[c]
             for a in ("pure_motion", "ip") for c in (*BASE, *POLICIES, "tuned_cv")}
    diffs = np.column_stack(list(pairs.values()))
    macro, pooled = condition_intervals(diffs, sites, units)
    contrasts = {}
    for i, (key, delta) in enumerate(pairs.items()):
        contrasts[key] = dict(macro=rounded(average_by_site(delta, sites)),
                              macro95=rounded(macro[2*i:2*i+2]),
                              pooled=rounded(delta.mean(0)), pooled95=rounded(pooled[2*i:2*i+2]),
                              site_ade={s: rounded(delta[sites==s, 0].mean()) for s in np.unique(sites)})
    return dict(n=len(sites), n_groups=len(set(units)), n_sites=len(set(sites)),
                scores_cm=scores, differences_cm=contrasts,
                selector_choices={k:{a:int((c == a).sum()) for a in BASE}
                                  for k,c in choices.items()})


def run(args):
    def git(*suffix):
        return subprocess.check_output(["git","-C",str(args.forecastlite),*suffix],text=True).strip()
    assert git("rev-parse", "HEAD") == REV and not git("status", "--porcelain", "--", "src")
    sys.path.insert(0, str(args.forecastlite / "src"))
    b, v = load_data(args.staged), load_vrut(args.vrut)
    np.testing.assert_allclose(b["gd"]["obs_dt"], .1)
    np.testing.assert_allclose(b["gd"]["fut_s"], np.tile(np.arange(1,31)/10,(len(b["hist"]),1)))
    features, paths = observed_and_paths(np.concatenate([b["hist"], v["hist"]]))
    choices, rules = select(features, paths, b["truth"], b["grp"])
    ref = json.loads((ROOT/"results/wave108_speed_control.json").read_text())
    ipref = json.loads((ROOT/"results/wave109_boundary_sensitivity.json").read_text())
    pinref = json.loads((ROOT/"results/wave107_ip_boundary.json").read_text())
    bp, vp = references(args, b, v, ref)
    output = dict(
        source="https://github.com/2XUID/ForecastLite/tree/"+REV,
        status="Public June 2026 research draft and code. Peer review not established.",
        versions=dict(numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__),
        protocol=("Unmodified ForecastLite predictors and selector functions on clean five-frame 10Hz "
                  "tracks, 30-step single path, adapting the original ETH/UCY 8-to-12 clock. "
                  "ols_8 automatically uses all 5 available observations. fl_fixed = observed features, "
                  "fl_threshold = LOSO threshold search, fl_tree = depth-3 tree. Only PINNS source "
                  "folds are used for fitting. Each PINNS test site is excluded, VRUT uses all PINNS "
                  "and no VRUT labels. Target scores are masked with zeros during model selection. "
                  "pure_motion and ForecastLite see only target XY. IP has richer inputs for PINNS, "
                  "absent on VRUT (head positions). tuned_cv from Wave 108. [ADE, FDE] in cm, seed "
                  "errors averaged before within-site means. Unadjusted paired 95% percentile intervals, "
                  "10,000 resamples of calibration groups within fixed PINNS sites or recording prefixes "
                  "in VRUT. Reused datasets, exploratory comparisons, small subgroups can be unstable."),
        seeds=SEEDS, threshold_settings=rules)
    for key, dataset, scores, sl in [("pinns",b,bp,slice(0,len(b["hist"]))),
                                      ("vrut",v,vp,slice(len(b["hist"]),None))]:
        scores.update({m:100*errors(x[sl], dataset["truth"]) for m,x in paths.items()})
        units = (np.array([c.rsplit("_",1)[0] for c in b["unit"]]) if key=="pinns" else v["unit"])
        report = {}
        for group, mask in dataset["masks"].items():
            item = summarize({m:e[mask] for m,e in scores.items()},dataset["grp"][mask],units[mask],
                             {k:x[sl][mask] for k,x in choices.items()})
            summary = {k:row["macro"] for k,row in item["scores_cm"].items()}
            if key == "pinns":
                for arm in ("ip", "pure_motion"):
                    assert summary[arm] == pinref["groups"][group]["models"][arm]["site_equal"][-1]
                assert summary["tuned_cv"] == ref["groups"][group]["errors_cm"]["tuned"]["macro"]
            else:
                assert summary["ip"] == ipref["vrut"][group]["ip"]
                assert summary["pure_motion"] == ref["vrut"][group]["errors_cm"]["motion"]
                assert summary["tuned_cv"] == ref["vrut"][group]["errors_cm"]["tuned"]
            print(key, group, {k:s[0] for k,s in summary.items()},flush=True)
            report[group] = item
        output[key] = report
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("forecastlite", "staged", "saved", "scratch", "vrut"):
        parser.add_argument("--"+name, required=True, type=Path)
    torch.set_num_threads(1)
    data = run(parser.parse_args())
    (ROOT/"results/wave112_forecastlite.json").write_text(json.dumps(
        data, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
