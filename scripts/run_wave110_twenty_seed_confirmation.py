"""Extend Wave 107–109 results with the 15 remaining historical training seeds.

Prerequisites: run Wave 107 and 109 seed shards, and merge through Wave 109.
Use --extra followed by any subset of additional seeds, then --merge once.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.run_wave107_ip_boundary import fit_seed
from scripts.run_wave108_speed_control import compare, controlled, load_vrut
from scripts.run_wave109_boundary_sensitivity import (
    ROOT, SEEDS, cohorts, load_data, metrics, transfer, cluster_test, policies, paired_ci, rounded,
)

REFERENCE = json.loads(next((ROOT/"results").glob("wave59_*.json")).read_text())
ALL_SEEDS = REFERENCE["seeds_20"]
assert tuple(ALL_SEEDS[:5]) == tuple(SEEDS)


def holm(tests):
    order = sorted(tests, key=lambda k: tests[k]["sign_p"])
    last = 0.
    for i, key in enumerate(order):
        last = min(1., max(last, tests[key]["sign_p"] * (len(order)-i)))
        tests[key]["holm_in_this_family"] = last


def merge(b, v, args):
    g = b["grp"]
    conditions = np.array([c.rsplit("_",1)[0] for c in b["unit"]])
    old = json.loads((ROOT/"results/wave108_speed_control.json").read_text())
    arms = ("ip","ip_off_pose","ip_off_graph","ip_no_med","ip_slot0","track_age")
    raw, external = [], []
    for seed in ALL_SEEDS:
        with np.load(args.scratch/f"ip_{seed}.npz") as z:
            assert seed == z["seed"]
            np.testing.assert_array_equal(z["observed"], b["hist"])
            np.testing.assert_array_equal(z["truth"], b["truth"])
            raw.append(np.stack([z[k][:,-1] * 100 for k in arms]))
        with np.load(args.scratch/f"vrut_{seed}.npz") as z:
            assert seed == z["seed"]
            external.append(z["err"])
    ip_seeds = np.stack(raw)[:,0]
    ip, no_pose, no_graph, no_med, slot, age = np.mean(raw,0)
    tuned, cap_only = np.zeros_like(ip), np.zeros_like(ip)
    for key, target in (("tuned",tuned), ("cap_only",cap_only)):
        for s, cfg in old["settings"][key].items():
            m = g == s
            target[m] = metrics(controlled(b["hist"][m], *cfg),b["truth"][m])[:,-1]*100
    cv = metrics(controlled(b["hist"],None,1.), b["truth"])[:,-1]*100
    fixed = metrics(controlled(b["hist"],1.5,1.), b["truth"])[:,-1]*100
    length = np.linalg.norm(np.diff(b["hist"],axis=1),axis=2).sum(1)
    fast = 10*np.linalg.norm(b["hist"][:,-1]-b["hist"][:,-2],axis=1) > 2.1
    hybrid = np.where(fast[:,None], tuned, ip)
    values = dict(ip=ip, no_pose=no_pose, no_graph=no_graph, no_med=no_med, slot0=slot,
                  track_age=age, tuned=tuned, cap_only=cap_only, cv=cv, fixed15=fixed,
                  speed_switch=hybrid, length_switch=np.where((length>=.5)[:,None],tuned,ip))
    masks = cohorts(b,args.staged)
    masks.update(short=length<.5, long=length>=.5, last_fast=fast, last_other=~fast,
                 short_continued=(length<.5)&~b["strata"]["first_contiguous_449"],
                 short_first=b["strata"]["first_short_323"],short_other=(length<.5)&~masks["core_74"])
    report = {}
    for name,m in masks.items():
        if not m.any():
            continue
        row = compare({k:v[m] for k,v in values.items()},g[m],conditions[m])
        row["n_speed_switch"] = int(fast[m].sum())
        by_seed = np.mean([ip_seeds[:,m & (g==site),0].mean(1) for site in np.unique(g[m])],0)
        row["per_seed_ade"] = rounded(by_seed)
        row["seed_wins_vs_tuned"] = int(sum(by_seed < row["errors_cm"]["tuned"]["macro"][0]))
        if name in b["masks"]:
            history = REFERENCE["pinns_20seed_4site_loso"][name]["models_20seed"]
            row["rerun_minus_wave59_cm"] = {}
            for arm,key in (("ip","IP_RIMM_SCPA_StrictO2_Top1"),("track_age","TA_IP_SharedHigh_NewTrackPassivity")):
                expected = [100*history[key][f"mean_20seed_{metric}_m"] for metric in ("ade","fde")]
                diff = np.subtract(row["errors_cm"][arm]["macro"],expected)
                row["rerun_minus_wave59_cm"][arm] = dict(
                    reference_cm=rounded(expected), difference=rounded(diff),
                    matches_0p001cm=bool((abs(diff)<=.001).all()))
        report[name] = row
    families = {}
    for name, candidate, reference in [("cv",ip,cv), ("tuned",ip,tuned), ("graph_removed",ip,no_graph),
                            ("pose_removed",ip,no_pose), ("medoid_removed",ip,no_med),
                            ("fixed15",ip,fixed), ("switch_vs_tuned",hybrid,tuned),
                            ("switch_vs_ip",hybrid,ip)]:
        d = (candidate - reference)[:,0]
        tests = {key:cluster_test(d,g,conditions,m) for key,m in b["masks"].items()}
        holm(tests)
        families[name] = tests
    differences = {}
    for a,c in (("car_0to2","car_2to4"),("short","long"),("core_74","short_other")):
        differences[a+"_minus_"+c] = cluster_test((ip-tuned)[:,0],g,conditions,masks[a],masks[c])
    holm(differences)
    ext_ip = np.mean(external,0)
    ext_cv = metrics(controlled(v["hist"],*old["vrut_settings"]),v["truth"])[:,-1]*100
    vrut = {}
    for k,m in v["masks"].items():
        vrut[k] = dict(n=int(m.sum()),ip=rounded(ext_ip[m].mean(0)),tuned=rounded(ext_cv[m].mean(0)),
                       ci95=paired_ci((ext_ip[m,0]-ext_cv[m,0])/100,v["grp"][m],v["unit"][m]),
                       policies=policies({"hist":v["hist"][m]},ext_ip[m],ext_cv[m],v["grp"][m],v["unit"][m]))
    return dict(seeds=ALL_SEEDS, settings=old["settings"], vrut_setting=old["vrut_settings"],
        protocol="20 seeds. Same estimands as Waves 107–109, trajectories scored separately before training-seed averaging. "
        "Report pairs of ADE/FDE in cm. Pointwise 95% intervals conditional on fixed sites use 22 calibration-condition "
        "groups across 47 clips; conditions may contain multiple video files. Exact two-sided cluster sign sensitivity "
        "assumes symmetric independent group contributions, Holm per comparator over the five original groups, "
        "separate Holm family for three exploratory subgroup contrasts. Not an adjustment for the entire project. "
        "Turn labels use future ground truth for analysis only. All groups reuse a development benchmark. "
        "One CPU thread for all new training; Wave 59 used two threads and historical caches. "
        "Paired analyses use only new predictions. Historical discrepancies are retained, cause not established. "
        "Track age uses additional earlier history. VRUT uses head positions with no camera, graph or pose input. "
        "Speed switch threshold of 2.1 m/s is exploratory; it is not a measured boundary of human behavior.",
        groups=report, sensitivity=families, heterogeneity=differences,
        pinns_speed_policies=policies(b,ip,tuned,g,conditions),vrut=vrut)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("staged","scratch","vrut"):
        parser.add_argument(key,type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--extra", type=int, nargs="+", choices=ALL_SEEDS[5:])
    mode.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    args.saved = None
    torch.set_num_threads(1)
    bundle, target = load_data(args.staged), load_vrut(args.vrut)
    if args.merge:
        out = merge(bundle, target, args)
        dest = ROOT/"results/wave110_twenty_seed_confirmation.json"
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
        tmp.replace(dest)
    else:
        for seed in args.extra:
            args.seed = seed
            fit_seed(bundle,args)
            transfer(bundle,target,args)
