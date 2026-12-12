"""Audit the complete IP path, isolated switches, and source-fitted linear controls."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from scripts.benchmark_heldout_sites import load_site_windows
from scripts.run_wave55_10seed_ip_rimm_and_ta_ip_audit import (
    _fit_joint_ip_and_ta_fold, _infer_joint_ip_and_ta,
)
from scripts.run_wave78_equal_input_official_st_and_subgroups import (
    _build_state_from_extracted, compute_pinns_causal_midclip_new_bit,
    extract_coco17_cephalocaudal_and_gaze, mask_neighbors_by_type,
)
from scripts.run_wave93_observation_boundary import (
    ROOT, SEEDS, CPU, load_data, pose_stats, _fwd_rimm, load_model,
)
from scripts.run_wave106_module_boundaries import (
    cohorts, metrics, average_by_site, condition_intervals, rounded, linear_controls,
    delete_preserving_sites, estimable,
)


def make_state(b, pose, neighbors):
    gd = b["gd"].copy()
    if not neighbors:
        gd = mask_neighbors_by_type(gd, "none")
    if not pose:
        for key in ("m_pose", "pose_vec_world", "quality", "signed_knee", "bio_even", "ank_conf"):
            gd[key] = torch.zeros_like(gd[key])
    kp = b["kpts"] if pose else torch.zeros_like(b["kpts"])
    sc = pose_stats(gd, kp, b["bbox"])
    ceph = extract_coco17_cephalocaudal_and_gaze(
        kp.numpy(), b["bbox"].numpy(), gd["pose_vec_world"].numpy(),
        gd["bio_even"].numpy(), gd["signed_knee"].numpy())
    return _build_state_from_extracted(dict(b, gd=gd), sc, ceph, np.eye(2), CPU)


def age_bit(staged):
    groups, _, _ = load_site_windows(staged / "pinns_meta")
    keys = [(r.clip, r.person_id, r.t0) for s in sorted(groups) for r in groups[s]]
    raw = compute_pinns_causal_midclip_new_bit(staged)
    with np.load(staged / "pose.npz") as p:
        index = dict(zip(zip(p["clip"], p["person_id"], p["t0"]), raw))
    aligned = np.array([index[key] for key in keys])
    np.testing.assert_array_equal(raw, aligned)
    return aligned


def fit_seed(b, args):
    groups, gd, seed = b["grp"], b["gd"], args.seed
    states = {key: make_state(b, pose, graph)
              for key, pose, graph in [("ip", True, True), ("ip_off_pose", False, True),
                                       ("ip_off_graph", True, False), ("ip_off_both", False, False)]}
    state = states["ip"]
    new = age_bit(args.staged)
    arms = (*states, "ip_no_med", "ip_slot0", "track_age")
    if args.saved is not None:
        arms += ("direct", "pure_motion")
    err = {k: np.full((len(groups), 3, 2), np.nan) for k in arms}
    start = time.monotonic()
    ip_key = "IP_RIMM_SCPA_StrictO2_Top1"
    for site in sorted(set(groups)):
        tr = np.flatnonzero(groups != site)
        te = np.flatnonzero(groups == site)
        ids = torch.from_numpy(te)
        fit = _fit_joint_ip_and_ta_fold(
            seed, True, groups, gd, state["sc"], b["jac"], state, b["truth"], b["ya"],
            b["va"], b["onset"], new, tr, 0.1, 128, 30, CPU)
        for key, st in states.items():
            res = _infer_joint_ip_and_ta(st, new, te, ids, fit)
            err[key][te] = metrics(res[ip_key], b["truth"][te])
            if key == "ip":
                err["track_age"][te] = metrics(res["TA_IP_SharedHigh_NewTrackPassivity"], b["truth"][te])
        coupler = dict(fit["coup_ip"], wm_high=0., wm_low_inn=0.)
        single = _infer_joint_ip_and_ta(state, new, te, ids, dict(fit, coup_ip=coupler))
        err["ip_no_med"][te] = metrics(single[ip_key], b["truth"][te])
        with torch.inference_mode():
            models = {"ip_slot0": fit["m_ip"]}
            if args.saved is not None:
                models["direct"] = load_model(args.saved / f"{seed}_{site}_full.pt", True)
                models["pure_motion"] = load_model(args.saved / f"{seed}_{site}_motion.pt", False)
            for name, model in models.items():
                out = _fwd_rimm(model, gd, state["sc"], b["jac"], ids)
                err[name][te] = metrics(out["paths"][:, 0].numpy(), b["truth"][te])
        print(seed, site, round(time.monotonic()-start, 2), flush=True)
    assert all(np.isfinite(x).all() for x in err.values())
    np.savez_compressed(args.scratch / f"ip_{seed}.npz", **err, seed=seed,
                        observed=b["hist"], truth=b["truth"])


def simple_controls(hist, truth, groups):
    """Choose a speed cap and damping factor with the other three locations only."""
    pos = hist[:, -1:, :]
    raw = linear_controls(hist)
    speed = np.linalg.norm(hist[:, -1] - hist[:, -2], axis=1) * 10
    out = {k: metrics(v, truth) * 100 for k, v in raw.items()}
    grid = {}
    for cap in (None, 1.5, 2.1, 3., 4.):
        ratio = np.ones_like(speed) if cap is None else np.minimum(1., cap / np.maximum(speed, 1e-8))
        for damping in (1., .95, .9, .8, .7):
            pred = pos + (raw["cv"] - pos) * (ratio * damping)[:, None, None]
            grid[(cap, damping)] = metrics(pred, truth) * 100
    np.testing.assert_allclose(grid[(None, 1.)], out["cv"], atol=1e-7)
    out["cap_2p1"] = grid[(2.1, 1.)]
    out["calibrated_cv"] = np.full_like(out["cv"], np.nan)
    config = {}
    for site in np.unique(groups):
        tr = groups != site
        scores = {key: float(average_by_site(x[tr, -1, 0], groups[tr])) for key, x in grid.items()}
        best = min(scores, key=scores.get)
        out["calibrated_cv"][~tr] = grid[best][~tr]
        config[site] = dict(cap_mps=best[0], damping=best[1])
    return out, config


def group_summary(errors, sites, clips):
    records = np.array([c.rsplit("_", 1)[0] for c in clips])
    models = {k: dict(site_equal=rounded(average_by_site(v.mean(0), sites)),
                      pooled=rounded(v.mean((0, 1)))) for k, v in errors.items()}
    deltas = {f"ip_vs_{other}": errors["ip"] - e for other, e in errors.items() if other != "ip"}
    deltas["pure_motion_vs_calibrated_cv"] = errors["pure_motion"] - errors["calibrated_cv"]
    deltas["direct_vs_calibrated_cv"] = errors["direct"] - errors["calibrated_cv"]
    deltas["track_age_vs_cv"] = errors["track_age"] - errors["cv"]
    deltas["pose_graph_interaction"] = errors["ip"] + errors["ip_off_both"] - errors["ip_off_pose"] - errors["ip_off_graph"]
    raw = np.stack([x[:, :, -1, 0] for x in deltas.values()], axis=-1)
    win = raw.mean(0)
    site_rows = np.stack([win[sites == s].mean(0) for s in np.unique(sites)])
    site_ci, pooled_ci = condition_intervals(win, sites, records)
    delete = delete_preserving_sites(win,sites,records)
    ok=estimable(sites,records)
    seed = average_by_site(raw.transpose(1, 0, 2), sites)
    comparisons = {}
    for j, key in enumerate(deltas):
        d = win[:, j]
        comparisons[key] = dict(
            macro=rounded(site_rows[:, j].mean()), macro_ci=rounded(site_ci[j]) if ok else None,
            by_site=rounded(site_rows[:, j]), seed_macro=rounded(seed[:, j]),
            pooled=rounded(d.mean()), pooled_ci=rounded(pooled_ci[j]) if ok else None,
            median=rounded(np.median(d)), improved_gt1cm=int((d < -1).sum()),
            harmed_gt1cm=int((d > 1).sum()),
            drop_one_condition_range=rounded([delete[:, j].min(), delete[:, j].max()]) if delete is not None else None)
    return dict(n=len(sites), n_clips=len(set(clips)), n_conditions=len(set(records)),
                site_counts={s: int(sum(sites == s)) for s in np.unique(sites)},
                models=models, contrasts=comparisons)


def merge(b, args):
    paths = {}
    g = b["grp"]
    for seed in SEEDS:
        with np.load(args.scratch / f"ip_{seed}.npz") as z:
            assert z["seed"] == seed
            np.testing.assert_array_equal(z["observed"], b["hist"])
            np.testing.assert_array_equal(z["truth"], b["truth"])
            for key in set(z.files) - {"seed", "observed", "truth"}:
                paths.setdefault(key, []).append(z[key])
    errors = {k: 100 * np.stack(paths[k]) for k in sorted(paths)}
    controls, settings = simple_controls(b["hist"], b["truth"], g)
    for key, m in controls.items():
        errors[key] = np.broadcast_to(m, errors["ip"].shape)
    length = np.linalg.norm(np.diff(b["hist"], axis=1), axis=-1).sum(1)
    speed = np.linalg.norm(b["hist"][:, -1] - b["hist"][:, -2], axis=1) * 10
    known_new = age_bit(args.staged)
    errors["observable_switch"] = np.where((length < .5)[None, :, None, None],
                                            errors["cv"], errors["ip"])
    masks = cohorts(b, args.staged)
    masks.update(short_all=length < .5, long_all=length >= .5,
                 short_first=b["strata"]["first_short_323"], new_age_short=known_new & (length < .5),
                 explicit_le_2p1=masks["explicit_118"] & (speed <= 2.1),
                 explicit_gt_2p1=masks["explicit_118"] & (speed > 2.1),
                 le_2p1=speed <= 2.1, gt_2p1=speed > 2.1,
                 us_short=masks["core_74"] & (g == "america_crossroad"),
                 outside_us_long=(g != "america_crossroad") & (length >= .5))
    result = dict(seeds=list(SEEDS), source_fitted_cv=settings, unit="cm",
        protocol=(
        "Wave78 pure five-frame IP path with its fitted blending and six-way ranking. "
        "Five seed-wise errors averaged within each window, 4-site LOSO. Model arrays are [ADE, FDE] "
        "at 1,2,3 seconds. All paired contrasts are 3s ADE, first minus second. "
        "IP off-variants remove corresponding inputs at inference, retaining calibration, boxes, and the same weights. "
        "No_med disables only the final medoid weight; action probability can still affect other weights. "
        "Track_age runs a separate shared-high coupler with a past-history bit. "
        "CV grid of 25 caps and dampings (including unchanged CV) selected by site-equal ADE on training sites. "
        "Fixed 2.1 m/s cap mirrors a reference speed in the residual head, not a speed limit for people. "
        "Observable switch uses CV below 0.50 m cumulative distance, IP otherwise, no real occlusion or future flags required. "
        "Heterogeneous groups, paired 10000 resamples of shared calibration-condition directories within observed sites. "
        "Singleton strata remain fixed. No adjustment for multiple exploration; these datasets have been examined before."),
        groups={})
    old = json.loads(next((ROOT / "results").glob("wave78_equal_input*.json")).read_text())
    direct = json.loads((ROOT / "results/wave106_module_boundaries.json").read_text())
    for name, m in masks.items():
        if not m.any():
            continue
        group = group_summary({k:v[:, m] for k,v in errors.items()}, g[m], b["unit"][m])
        result["groups"][name] = group
        if name in b["masks"]:
            for arm, ref in [("ip","Ours_IP_RIMM_SCPA"), ("pure_motion","Ours_PureTrajOnly")]:
                expected = old["pinns_4site_loso_subgroups"][name]["models"][ref]["group_equal"]
                np.testing.assert_allclose(group["models"][arm]["site_equal"][-1],
                    [100*expected["ade_m"], 100*expected["fde_m"]], atol=.001, rtol=0)
            assert group["models"]["direct"] == direct["groups"][name]["models"]["full"]
    target = ROOT / "results/wave107_ip_boundary.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("staged", "saved", "scratch"):
        parser.add_argument(key, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seed", type=int, choices=SEEDS)
    mode.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.scratch.mkdir(exist_ok=True, parents=True)
    b = load_data(args.staged)
    if args.merge:
        merge(b, args)
    else:
        fit_seed(b, args)


if __name__ == "__main__":
    main()
