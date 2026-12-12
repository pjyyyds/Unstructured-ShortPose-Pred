"""Condition-group sensitivity and trajectory-only external replay of the Wave 108 switch."""
import argparse
import json
import numpy as np
import torch
from pathlib import Path

from scripts.run_wave62_dut3066_zeroshot_transfer_conformal_and_o2_audit import _make_dut_states
from scripts.run_wave107_ip_boundary import (
    CPU, ROOT, SEEDS, _fit_joint_ip_and_ta_fold, _infer_joint_ip_and_ta,
    age_bit, load_data, make_state, metrics, rounded, cohorts,
)
from scripts.run_wave108_speed_control import controlled, load_vrut
from scripts.run_wave93_observation_boundary import paired_ci


def transfer(b, target, args):
    gd, g = b["gd"], b["grp"]
    state = make_state(b, True, True)
    fit = _fit_joint_ip_and_ta_fold(
        args.seed, True, g, gd, state["sc"], b["jac"], state, b["truth"], b["ya"],
        b["va"], b["onset"], age_bit(args.staged), np.arange(len(g)), .1, 128, 30, CPU)
    n = len(target["hist"])
    hist = target["hist"] - target["hist"][:, -1:]
    ext, _ = _make_dut_states(dict(
        n=n, h_rel=hist, truth=np.zeros((n, 30, 2)), obs_dt=np.full((n, 4), .1),
        fut_s=np.tile(np.arange(1, 31) / 10., (n, 1)), jac=None,
        g=dict(source=np.full((n, 12), -1), edges=np.zeros((n, 12, 9)))), False, CPU)
    raw = _infer_joint_ip_and_ta(ext, np.zeros(n, bool), np.arange(n), torch.arange(n), fit)
    ip = raw["IP_RIMM_SCPA_StrictO2_Top1"] + target["hist"][:, -1:]
    err = metrics(ip, target["truth"])[:, -1] * 100
    assert np.isfinite(err).all()
    np.savez_compressed(args.scratch / f"vrut_{args.seed}.npz", seed=args.seed, err=err)


def cluster_test(delta, sites, units, first, second=None):
    """Paired sign sensitivity for a mean or a difference of within-site means."""
    sites_used = sorted(set(sites[first]))
    if second is not None:
        assert not (first & second).any()
        sites_used = sorted(set(sites_used) & set(sites[second]))
    if not sites_used:
        raise ValueError("No common site")
    contribution = np.zeros_like(delta)
    by_site = {}
    for site in sites_used:
        a = first & (sites == site)
        contribution[a] = delta[a] / a.sum()
        if second is not None:
            c = second & (sites == site)
            contribution[c] = -delta[c] / c.sum()
        by_site[site] = rounded(contribution[sites == site].sum())
    contribution /= len(sites_used)
    keys, inverse = np.unique(units, return_inverse=True)
    sums = np.bincount(inverse, weights=contribution)
    sums = sums[sums != 0]
    estimate = sums.sum()
    if len(sums) == 0:
        return dict(delta_cm=0., n_nonzero=0, sign_p=1.)
    # Absolute two-sided tail. Fix the first sign and double by global symmetry.
    dist = sums[:1]
    for v in sums[1:]:
        dist = np.concatenate([dist + v, dist - v])
    return dict(delta_cm=rounded(estimate), by_site=by_site, n_nonzero=len(sums),
                sign_p=float(np.mean(np.abs(dist) >= abs(estimate) - 1e-10)))


def policies(d, ip, tuned, sites, clusters):
    speed = 10*np.linalg.norm(d["hist"][:, -1] - d["hist"][:, -2], axis=1)
    policies = {}
    for threshold in (1.8, 2.1, 2.4):
        sel = speed > threshold
        hybrid = np.where(sel[:, None], tuned, ip)
        row = dict(n_switch=int(sel.sum()), n=len(sel),
                   metrics_macro=rounded(np.mean([hybrid[sites == s].mean(0) for s in np.unique(sites)],0)),
                   pooled=rounded(hybrid.mean(0)))
        for name, other in (("ip",ip), ("tuned",tuned)):
            diff = hybrid[:,0] - other[:,0]
            row["vs_"+name] = dict(ci=paired_ci(diff/100, sites, clusters, draws=10000),
                                   improved_gt1cm=int((diff < -1).sum()),
                                   worse_gt1cm=int((diff > 1).sum()))
        policies[str(threshold)] = row
    return policies


def merge(b, v, args):
    ref = json.loads((ROOT/"results/wave108_speed_control.json").read_text())
    g = b["grp"]
    units = np.array([c.rsplit("_",1)[0] for c in b["unit"]])
    scores, external = [], []
    for seed in SEEDS:
        with np.load(args.scratch / f"ip_{seed}.npz") as z:
            assert seed == z["seed"]
            np.testing.assert_array_equal(z["observed"], b["hist"])
            scores.append(np.stack([z[k][:, -1] * 100 for k in ("ip","ip_off_graph","ip_off_pose")]))
        with np.load(args.scratch / f"vrut_{seed}.npz") as z:
            assert seed == z["seed"]
            external.append(z["err"])
    ip, off_graph, off_pose = np.mean(scores, 0)
    tuned = np.zeros_like(ip)
    for s, cfg in ref["settings"]["tuned"].items():
        m = g == s
        tuned[m] = metrics(controlled(b["hist"][m], *cfg), b["truth"][m])[:, -1] * 100
    cv = metrics(controlled(b["hist"], None, 1.), b["truth"])[:, -1] * 100
    masks = cohorts(b, args.staged)
    length = np.linalg.norm(np.diff(b["hist"],axis=1),axis=2).sum(1)
    masks["short"] = length < .5
    masks["long"] = length >= .5
    masks["short_other"] = masks["short"] & ~masks["core_74"]
    tests = {}
    deltas = dict(ip_vs_tuned=ip-tuned, ip_vs_cv=ip-cv, graph=ip-off_graph, pose=ip-off_pose)
    for name, x in deltas.items():
        results = {}
        for group in ("all_1482", "explicit_118", "core_74", "turn_55","car_99",
                      "car_0to2","car_2to4","short","long"):
            results[group] = cluster_test(x[:,0], g, units, masks[group])
        for a,c in (("car_0to2","car_2to4"),("short","long"),("core_74","short_other")):
            results[a+"_minus_"+c] = cluster_test(x[:,0],g,units,masks[a],masks[c])
        tests[name] = results
    tests["turn_end_ip_vs_tuned"] = cluster_test((ip-tuned)[:,1],g,units,masks["turn_55"])
    target_ip = np.mean(external,0)
    target_linear = metrics(controlled(v["hist"], *ref["vrut_settings"]), v["truth"])[:, -1] * 100
    target = {}
    for name, m in v["masks"].items():
        actual = target_linear[m].mean(0)
        np.testing.assert_allclose(actual, ref["vrut"][name]["errors_cm"]["tuned"], atol=.0001, rtol=0)
        target[name] = dict(n=int(m.sum()), ip=rounded(target_ip[m].mean(0)), tuned=rounded(actual),
                            ip_vs_tuned_ade_ci=paired_ci((target_ip[m,0]-target_linear[m,0])/100, v["grp"][m], v["unit"][m]),
                            policies=policies({"hist":v["hist"][m]},target_ip[m],target_linear[m],v["grp"][m],v["unit"][m]))
    return dict(
        protocol="Exploratory stress tests. PINNS: 22 calibration directory groups. Two-sided exact sign flips "
        "of group contributions to a fixed site-equal paired mean or difference of means. Denominators stay fixed. "
        "Symmetric independent cluster contributions are a sensitivity assumption, not random assignment. "
        "Intervals and p values are pointwise, post hoc and unadjusted. Groups can be small. "
        "VRUT: previously examined external head positions at 10Hz, 988 trajectories. Five full IP fits on PINNS "
        "only, no target pose, neighbors, calibration or tracking age. External errors in cm [ADE, FDE] before "
        "seed averaging, one window per track, prefix clusters. Policy substitutes training-site-calibrated CV "
        "when last 0.1s speed exceeds the stated threshold. The original switch was 2.1 m/s.",
        pinns_tests=tests, pinns_speed_policies=policies(b,ip,tuned,g,units), vrut=target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("staged","scratch","vrut"):
        parser.add_argument(key,type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seed",type=int,choices=SEEDS)
    mode.add_argument("--merge",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    bundle, target = load_data(args.staged), load_vrut(args.vrut)
    if args.merge:
        out = merge(bundle, target, args)
        dest = ROOT/"results/wave109_boundary_sensitivity.json"
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
        tmp.replace(dest)
    else:
        transfer(bundle, target, args)
