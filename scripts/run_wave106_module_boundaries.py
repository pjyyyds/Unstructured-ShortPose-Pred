"""Matched retraining of pose x context, with sensitivity to grouping clips by calibration directory.

Use the inputs and frozen full/motion checkpoints from Wave 93. Run once per
seed with --seed, then once with --merge using the same scratch directory.
"""
from pathlib import Path
import argparse
import json
import time

import numpy as np
import torch

from scripts.run_wave93_observation_boundary import (
    ROOT, CPU, SEEDS, load_data, load_model, pose_stats, _fwd_rimm,
    _fit_matched_rimm_variant, calibrate_source_rimm_params,
)
from scripts.run_wave97_context_boundaries import strata
from scripts.run_wave100_inference_switches import zero_correction
from src.models.observation_boundary import linear_controls

ARMS = ("motion_ray", "pose_ray", "neighbors_ray", "full")
HORIZONS = (10, 20, 30)


def metrics(path, truth):
    d = np.linalg.norm(path - truth, axis=-1)
    return np.stack([np.stack([d[:, :k].mean(1), d[:, k-1]], axis=-1)
                     for k in HORIZONS], axis=1)


def fit_seed(b, saved, scratch, seed):
    groups = b["grp"]
    gd = b["gd"]
    stats = pose_stats(gd, b["kpts"], b["bbox"])
    geometry = b["jac"]
    arm_names = (*ARMS, "motion", "anchor", "mask_pose", "mask_neighbors",
                 "mask_both", "ungated_pose", "no_ray")
    err = {name: np.full((len(groups), 3, 2), np.nan) for name in arm_names}
    start = time.monotonic()
    for fold in np.unique(groups):
        tr = np.flatnonzero(groups != fold)
        te = np.flatnonzero(groups == fold)
        ids = torch.from_numpy(te)
        full = load_model(saved / f"{seed}_{fold}_full.pt", True)
        motion = load_model(saved / f"{seed}_{fold}_motion.pt", False)
        cfg = calibrate_source_rimm_params(gd["history"][tr], gd["obs_dt"][tr],
                                          gd["fut_s"][tr], gd["truth"][tr], groups[tr])
        assert cfg == full.rimm_cfg == motion.rimm_cfg

        @torch.inference_mode()
        def score(name, model):
            out = _fwd_rimm(model, gd, stats, geometry, ids)
            err[name][te] = metrics(out["paths"][:, 0].numpy(), b["truth"][te])

        score("full", full)
        score("motion", motion)
        handle = full.register_forward_pre_hook(zero_correction, with_kwargs=True)
        try:
            score("anchor", full)
        finally:
            handle.remove()
        for name, pose, graph in (("mask_pose", False, True),
                                  ("mask_neighbors", True, False),
                                  ("mask_both", False, False)):
            full.use_pose, full.use_interaction = pose, graph
            score(name, full)
        full.use_pose = full.use_interaction = True
        full.use_usable_shutoff = False
        score("ungated_pose", full)
        full.use_usable_shutoff = True
        full.use_ray_aniso_gain = False
        score("no_ray", full)
        for name, pose, graph in (("motion_ray", False, False),
                                  ("pose_ray", True, False),
                                  ("neighbors_ray", False, True)):
            net = _fit_matched_rimm_variant(seed, pose, graph, True, cfg, groups, gd,
                                           stats if pose else None, geometry, tr,
                                           128, 30, 1.8e-3, CPU)
            score(name, net)
        print(seed, fold, round(time.monotonic()-start, 2), flush=True)
    assert all(np.isfinite(x).all() for x in err.values())
    np.savez_compressed(scratch / f"paired_{seed}.npz", **err, seed=seed,
                        observed=b["hist"], truth=b["truth"])


def cohorts(bundle, staged):
    from scripts.benchmark_heldout_sites import load_site_windows
    from scripts.run_wave102_residual_boundary import motion_features

    masks = dict(bundle["masks"])
    gd = bundle["gd"]
    speed = motion_features(bundle["hist"], gd["obs_dt"].numpy())["speed_mps"]
    context = strata(gd)
    labels = json.loads((ROOT / "data/annotations/pinns_explicit_241_visual_audit.json").read_text())
    groups, _, _ = load_site_windows(staged / "pinns_meta")
    rows = [r for site in sorted(groups) for r in groups[site]]
    kind = np.array([labels["labels"].get(f"{r.clip}:{r.person_id}:{r.t0}", "") for r in rows])
    np.testing.assert_array_equal(np.isin(kind, ["pers", "static", "veh"]), masks["explicit_118"])
    for label in ("pers", "static", "veh", "open"):
        masks["audit_" + label] = kind == label
    masks["explicit_other44"] = masks["explicit_118"] & ~masks["core_74"]
    masks["explicit_nonturn63"] = masks["explicit_118"] & ~masks["turn_55"]
    masks["explicit_outside_US"] = masks["explicit_118"] & (bundle["grp"] != "america_crossroad")
    masks["entire_outside_US"] = bundle["grp"] != "america_crossroad"
    masks["low_speed"] = speed < .25
    masks["high_speed"] = speed >= 1.5
    masks["car_0to2"] = context["car_0_to_2"]
    masks["car_2to4"] = context["car_2_to_4"]
    masks["car_no_ped"] = masks["car_99"] & ~context["person_present"]
    masks["car_and_ped"] = masks["car_99"] & context["person_present"]
    masks["no_car"] = ~context["car_present"]
    masks["no_neighbors"] = context["none"]
    return masks


def average_by_site(array, sites):
    return np.stack([array[sites == site].mean(0) for site in np.unique(sites)]).mean(0)


def delete_preserving_sites(values, sites, units):
    """Omit a unit only where all original sites remain represented."""
    rows=[]
    for key in np.unique(units):
        keep=units!=key
        if len(np.unique(sites[keep]))==len(np.unique(sites)):
            rows.append(average_by_site(values[keep], sites[keep]))
    return np.stack(rows) if rows else None


def estimable(sites,units):
    return any(len(np.unique(units[sites==site]))>1 for site in np.unique(sites))


def condition_intervals(values, sites, conditions):
    """Resample calibration-condition groups inside each contributing site, sharing draws across arms."""
    rng = np.random.default_rng(106)
    sums, counts = [], []
    for site in np.unique(sites):
        mask = sites == site
        _, index, ns = np.unique(conditions[mask], return_inverse=True, return_counts=True)
        totals = np.zeros((len(ns), values.shape[1]))
        np.add.at(totals, index, values[mask])
        weights = rng.multinomial(len(ns), np.ones(len(ns)) / len(ns), size=10000)
        sums.append(weights @ totals)
        counts.append(weights @ ns[:, None])
    macro = np.mean([v / n for v, n in zip(sums, counts)], axis=0)
    micro = np.sum(sums, axis=0) / np.sum(counts, axis=0)
    return [np.quantile(draws, [.025, .975], axis=0).T for draws in (macro, micro)]


def rounded(x):
    return np.round(x, 4).tolist()


def summarize_group(metrics_cm, sites, clips):
    records = np.array([clip.rsplit("_", 1)[0] for clip in clips])
    site_names = np.unique(sites)
    models = {}
    for name, errors in metrics_cm.items():
        seed_mean = errors.mean(0)
        models[name] = dict(site_equal=rounded(average_by_site(seed_mean, sites)),
                            pooled=rounded(seed_mean.mean(0)))
    contrasts = {
        "full_vs_cv": ("full", "cv"), "full_vs_ols": ("full", "ols"),
        "anchor_vs_cv": ("anchor", "cv"), "residual": ("full", "anchor"),
        "full_vs_motion": ("full", "motion"), "full_vs_motion_ray": ("full", "motion_ray"),
        "pose_with_graph": ("full", "neighbors_ray"),
        "pose_without_graph": ("pose_ray", "motion_ray"),
        "graph_with_pose": ("full", "pose_ray"),
        "graph_without_pose": ("neighbors_ray", "motion_ray"),
        "ray_motion": ("motion_ray", "motion"),
        "fixed_pose": ("full", "mask_pose"), "fixed_graph": ("full", "mask_neighbors"),
        "fixed_both": ("full", "mask_both"), "fixed_cutoff": ("full", "ungated_pose"),
        "fixed_ray": ("full", "no_ray"),
    }
    delta = {name: metrics_cm[a] - metrics_cm[b] for name, (a, b) in contrasts.items()}
    delta["joint_interaction"] = delta["pose_with_graph"] - delta["pose_without_graph"]
    # [window, contrast] after averaging errors over the same five training seeds
    last = np.stack([d[:, :, -1, 0] for d in delta.values()], axis=-1)
    win = last.mean(0)
    macro_ci, pooled_ci = condition_intervals(win, sites, records)
    by_site = np.stack([win[sites == site].mean(0) for site in site_names])
    leave_one = delete_preserving_sites(win,sites,records)
    ok = estimable(sites,records)
    per_seed = average_by_site(last.transpose(1, 0, 2), sites)
    result = {}
    for j, name in enumerate(delta):
        result[name] = dict(site_equal=rounded(by_site[:, j].mean()), ci=rounded(macro_ci[j]) if ok else None,
                            pooled=rounded(win[:, j].mean()), pooled_ci=rounded(pooled_ci[j]) if ok else None,
                            by_site=rounded(by_site[:, j]), seed_macro=rounded(per_seed[:, j]),
                            range_deleting_one_condition=(
                                rounded([leave_one[:, j].min(), leave_one[:, j].max()])
                                if leave_one is not None else None))
    return dict(n=len(sites), sites={s: dict(n=int((sites == s).sum()),
                      conditions=len(set(records[sites == s]))) for s in site_names},
                clips=len(set(clips)), conditions=len(set(records)), models=models, contrasts=result)


def merge(b, scratch, staged):
    arms = {}
    for seed in SEEDS:
        with np.load(scratch / f"paired_{seed}.npz") as f:
            assert f["seed"] == seed
            np.testing.assert_array_equal(f["truth"], b["truth"])
            np.testing.assert_array_equal(f["observed"], b["hist"])
            for name in set(f.files) - {"truth", "observed", "seed"}:
                arms.setdefault(name, []).append(f[name])
    errors = {name: 100 * np.stack(arms[name]) for name in sorted(arms)}
    for name, path in linear_controls(b["hist"]).items():
        errors[name] = np.broadcast_to(100 * metrics(path, b["truth"]), errors["full"].shape)
    result = dict(
        seeds=list(SEEDS), horizons_seconds=[1, 2, 3], unit="cm",
        protocol=(
            "PINNS, five positions at 10Hz, four held-out sites. Each model row has three [ADE,FDE] pairs. "
            "All contrasts are 3s ADE, first minus second. Full, motion and three additional matched "
            "training arms use identical Wave93 initial seeds, training order, labels, schedule and source-only "
            "anchors. The 2x2 arms all use camera geometry: motion_ray, pose_ray, neighbors_ray, full. "
            "Motion alone also removes geometry. Fixed contrasts remove inputs only at inference, same full "
            "weights. Residual compares full to zero correction retaining coordinate fallback. Joint interaction "
            "is pose gain with neighbors minus pose gain without. Observed groups overlap. Turn labels are "
            "retrospective. Last 0.2s velocity for speed strata. Error before seed averaging, site-equal vs "
            "window-weighted. Site order follows sites keys. Pointwise 95% intervals use 10000 paired calibration-directory "
            "cluster resamples inside fixed sites. A single-cluster stratum has no estimable within-site "
            "variation. A deletion must preserve all sites. No within-site replication yields null intervals. Exploratory, repeated "
            "benchmark reuse, no multiplicity correction or inference for new sites."),
        groups={})
    baseline = json.loads((ROOT / "results/wave100_inference_switches.json").read_text())["groups"]
    for name, mask in cohorts(b, staged).items():
        if not mask.any():
            continue
        group = summarize_group({k: v[:, mask] for k, v in errors.items()},
                                b["grp"][mask], b["unit"][mask])
        if name in baseline:
            for arm, key in [("full", "full"), ("anchor", "no_residual"),
                             ("no_ray", "no_ray_gain"), ("ungated_pose", "no_pose_cutoff")]:
                ref = baseline[name]["models"][key]
                assert group["models"][arm]["site_equal"][-1] == [ref["ade_cm"], ref["fde_cm"]]
        result["groups"][name] = group
    assert result["groups"]["all_1482"]["conditions"] == 22
    assert abs(result["groups"]["no_neighbors"]["contrasts"]["fixed_graph"]["pooled"]) < .0001
    target = ROOT / "results/wave106_module_boundaries.json"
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
    b = load_data(args.staged)
    args.scratch.mkdir(exist_ok=True, parents=True)
    if args.merge:
        merge(b, args.scratch, args.staged)
    else:
        fit_seed(b, args.saved, args.scratch, args.seed)


if __name__ == "__main__":
    main()
