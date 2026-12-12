"""Stress test simple speed control vs complete IP and test observable policies.

Uses Wave 107 seed shards. This is an exploratory sensitivity analysis on reused
data. No threshold or score in the test cohort is used for per-fold fitting.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from scripts.run_wave93_observation_boundary import (
    SEEDS, CPU, ROOT, load_data, load_vrut, load_model, predict, paired_ci,
)
from scripts.run_wave79_crossroad_interaction_and_turn_ranking import _ext_gd
from scripts.run_wave102_residual_boundary import motion_features
from scripts.run_wave106_module_boundaries import (
    metrics, average_by_site, condition_intervals, rounded, cohorts, linear_controls, estimable,
)

CAPS = (None, .5, .75, 1., 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 2., 2.1, 2.5, 3., 4., 5.)
DAMPINGS = (1., .975, .95, .925, .90, .85, .80, .70, .60)


def controlled(hist, cap, damping):
    v = (hist[:, -1] - hist[:, -2]) * 10
    if cap is not None:
        v *= np.minimum(1., cap / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9))
    return hist[:, -1:] + v[:, None] * damping * (np.arange(1, 31) / 10)[None, :, None]


def cv_grid(b):
    grid = {}
    for cap in CAPS:
        for damping in DAMPINGS:
            path = controlled(b["hist"], cap, damping)
            grid[cap, damping] = metrics(path, b["truth"])[:, -1] * 100
    np.testing.assert_allclose(controlled(b["hist"], None, 1.), linear_controls(b["hist"])["cv"],
                               atol=1e-7, rtol=0)
    return grid


def pick(grid, sites, mask, cap_only=False):
    scores = {key: float(average_by_site(e[mask, 0], sites[mask]))
              for key, e in grid.items() if not cap_only or key[1] == 1.}
    return min(scores, key=scores.get)


def compare(values, sites, conditions):
    summaries = {key: dict(macro=rounded(average_by_site(m, sites)), pooled=rounded(m.mean(0)))
                 for key, m in values.items()}
    contrasts = {
        "ip_vs_cv": ("ip", "cv"), "ip_vs_tuned": ("ip", "tuned"),
        "ip_vs_cap_only": ("ip", "cap_only"), "ip_vs_fixed15": ("ip", "fixed15"),
        "switch_vs_tuned": ("speed_switch", "tuned"),
        "switch_vs_ip": ("speed_switch", "ip"),
        "length_switch_vs_tuned": ("length_switch", "tuned"),
        "length_switch_vs_ip": ("length_switch", "ip"),
        "ip_vs_no_graph": ("ip", "no_graph"),
        "ip_vs_no_pose": ("ip", "no_pose"),
    }
    diff = np.stack([values[a] - values[c] for a, c in contrasts.values()], axis=1)
    macro_ci, pooled_ci = condition_intervals(diff.reshape(len(sites), -1), sites, conditions)
    ok = estimable(sites, conditions)
    by_site = np.stack([diff[sites == s].mean(0) for s in np.unique(sites)])
    pairs = {}
    for j, key in enumerate(contrasts):
        d = diff[:, j]
        pairs[key] = dict(
            macro=rounded(by_site[:, j].mean(0)), pooled=rounded(d.mean(0)),
            ade_fde_macro_95=rounded(macro_ci[2*j:2*j+2]) if ok else None,
            ade_fde_pooled_95=rounded(pooled_ci[2*j:2*j+2]) if ok else None,
            by_site_ade=rounded(by_site[:, j, 0]), median_ade=rounded(np.median(d[:, 0])),
            wins_gt1cm=int((d[:, 0] < -1).sum()), losses_gt1cm=int((d[:, 0] > 1).sum()))
    return dict(n=len(sites), n_conditions=len(set(conditions)),
                sites={s: int(sum(sites == s)) for s in np.unique(sites)},
                errors_cm=summaries, paired_cm=pairs)


@torch.inference_mode()
def external(archive, saved, cfg):
    b = load_vrut(archive)
    h, y = b["hist"], b["truth"]
    n = len(h)
    gd = _ext_gd(h, np.zeros_like(y), np.full((n,4), .1), np.tile(np.arange(1,31)/10, (n,1)),
                 np.zeros((n,12,9)), np.zeros((n,12)), np.zeros((n,12)), CPU)
    nets = {"external":[load_model(saved/f"{seed}_external_motion.pt", False) for seed in SEEDS]}
    paths = predict(b, nets, gd)[0]
    scores = {k:metrics(v, y)[:, -1] * 100 for k, v in linear_controls(h).items()}
    scores["tuned"] = metrics(controlled(h, *cfg), y)[:, -1] * 100
    scores["motion"] = np.mean([metrics(p, y)[:, -1] * 100 for p in paths], 0)
    ref = json.loads((ROOT/"results/wave93_native_lengths.json").read_text())["vrut"]["5"]
    result = {}
    for k, m in b["masks"].items():
        row = {a: rounded(e[m].mean(0)) for a,e in scores.items()}
        assert row["motion"][0] == ref[k]["native"]["ade_cm"]
        result[k] = dict(n=int(m.sum()), errors_cm=row, motion_vs_tuned_ade_95=paired_ci(
            (scores["motion"][m,0]-scores["tuned"][m,0])/100, b["grp"][m], b["unit"][m]))
    return result


def run(args):
    b = load_data(args.staged)
    g = b["grp"]
    conditions = np.array([c.rsplit("_",1)[0] for c in b["unit"]])
    grid = cv_grid(b)
    vals = {"cv":grid[None,1.], "fixed15":grid[1.5,1.]}
    settings = {}
    for name in ("cap_only", "tuned"):
        vals[name] = np.full_like(vals["cv"],np.nan)
        settings[name] = {}
        for site in np.unique(g):
            tr = g != site
            best = pick(grid,g,tr,name=="cap_only")
            vals[name][~tr] = grid[best][~tr]
            settings[name][site] = best
    seeds = []
    for seed in SEEDS:
        with np.load(args.scratch/f"ip_{seed}.npz") as z:
            assert seed == z["seed"]
            np.testing.assert_array_equal(z["observed"],b["hist"])
            np.testing.assert_array_equal(z["truth"],b["truth"])
            seeds.append(np.stack([z[key][:,-1] for key in ("ip","ip_off_pose","ip_off_graph")]))
    vals["ip"], vals["no_pose"], vals["no_graph"] = 100*np.mean(seeds,0)
    length = np.linalg.norm(np.diff(b["hist"],axis=1),axis=-1).sum(1)
    last = np.linalg.norm(b["hist"][:,-1] - b["hist"][:,-2],axis=1)*10
    angle = motion_features(b["hist"], b["gd"]["obs_dt"].numpy())["turn_degrees"]
    vals["speed_switch"] = np.where((last > 2.1)[:,None],vals["tuned"],vals["ip"])
    vals["length_switch"] = np.where((length >= .5)[:,None],vals["tuned"],vals["ip"])
    masks = cohorts(b,args.staged)
    masks.update(short=length<.5, long=length>=.5, last_fast=last>2.1, last_other=last<=2.1,
                 bending=angle>=15, straight=angle<15, heading_unknown=~np.isfinite(angle),
                 short_continued=(length<.5) & ~b["strata"]["first_contiguous_449"],
                 short_first=b["strata"]["first_short_323"], short_other=(length < .5)&~masks["core_74"],
                 first_contiguous=b["strata"]["first_contiguous_449"])
    report = {}
    reference = json.loads((ROOT/"results/wave107_ip_boundary.json").read_text())["groups"]
    for name, m in masks.items():
        if not m.any():
            continue
        report[name] = compare({k:v[m] for k,v in vals.items()},g[m],conditions[m])
        if name in reference:
            assert report[name]["errors_cm"]["ip"]["macro"] == reference[name]["models"]["ip"]["site_equal"][-1]
    ext_cfg = pick(grid,g,np.ones(len(g),bool))
    return dict(
        protocol="Post hoc PINNS sensitivity. All errors are [ADE,FDE] cm. Paired differences first minus second. "
        "Full IP replicated from Wave78 at five seeds in Wave107. Caps apply to the last velocity norm before damping. "
        "Grid minimizes macro ADE on the other three sites only. Fixed15 uses 1.5 m/s, no damping. "
        "Speed switch uses tuned CV when final single-step speed > 2.1 m/s, IP otherwise. Length switch uses "
        "tuned CV when four-step path length >= 0.5 m, IP otherwise. Both rules were motivated by Wave107, "
        "not prospectively validated. Observed bend means >=15 degrees between the first and last 0.2s velocity "
        "estimates, both speeds >=0.25 m/s. Turn-55 is defined using future labels. Paired percentile intervals "
        "use 10,000 resamples of calibration-condition folders within fixed sites. Singleton strata stay fixed. "
        "Not adjusted for repeated testing. VRUT uses head positions, source-only settings, pure motion branch only, "
        "5,000 resamples of recording prefixes. VRUT does not validate either IP policy.",
        caps=CAPS, dampings=DAMPINGS, settings=settings, groups=report,
        vrut_settings=ext_cfg, vrut=external(args.vrut,args.saved,ext_cfg))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("staged","saved","scratch","vrut"):
        parser.add_argument(key,type=Path)
    torch.set_num_threads(1)
    data = run(parser.parse_args())
    target = ROOT/"results/wave108_speed_control.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    tmp.replace(target)
