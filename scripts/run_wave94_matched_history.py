"""Run local equal-position history ablations on the registered strict PINNS cohort."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from reviews.social_transmotion_adaptation.equal_input_official import (
    JTA_MODEL_SHA, REVISION, OPT_CONFIGS, _fetch_verified_jta_bytes,
    fit_eval_official_st_checkpoints, load_official_jta_transmotion_class,
)
from scripts.audit_pinns_matched_histories import digest_keys, load_matched_histories, overlaps
from scripts.run_wave17_ppt_ext_baselines_loso_5seed import (
    compute_so2_frenet_basis, rotate_world_to_local,
)
from scripts.run_wave38_rimm_scpa_ground_benchmarks import _fwd_rimm
from scripts.run_wave42_tnt_bodyparts_and_kooij_5seed import _fit_matched_rimm_variant
from scripts.run_wave78_equal_input_official_st_and_subgroups import make_stratified_source_val_fold
from scripts.run_wave79_crossroad_interaction_and_turn_ranking import _ext_gd
from scripts.train_pinns_heldout_sites import save_json
from src.models.observation_boundary import linear_controls
from src.models.rimm_ah_scpa import calibrate_source_rimm_params


ROOT = Path(__file__).resolve().parents[1]
CPU = torch.device("cpu")
LENGTHS = (2, 5, 20, 3, 8, 10)
METHODS = ("cv", "ols", "kalman", "rimm", "official_st")
SITES = {"america_crossroad": 342, "italy_park": 32, "japan_crossroad": 186, "thailand_street": 63}


def displacement_errors(prediction, truth):
    if prediction.shape != truth.shape or not np.isfinite(prediction).all():
        raise ValueError("Unexpected trajectory shape or nonfinite prediction")
    distances = np.linalg.norm(prediction - truth, axis=-1)
    return np.column_stack((distances.mean(axis=1), distances[:, -1]))


def site_mean(errors, sites):
    return np.stack([errors[sites == name].mean(axis=0) for name in np.unique(sites)]).mean(axis=0)


def checked_cohort(meta):
    cohort = load_matched_histories(meta)
    selected = sorted(np.flatnonzero(cohort.strict), key=lambda i: cohort.keys[i])
    history, truth, sites = cohort.history[selected], cohort.future[selected], cohort.sites[selected]
    keys = [cohort.keys[i] for i in selected]
    if Counter(sites) != SITES or not cohort.mask[selected].all():
        raise ValueError("Unexpected strict PINNS support")
    if np.any(history[:, -1]) or overlaps(cohort.keys, cohort.strict, 20)["same_track_overlapping_window_pairs"]:
        raise ValueError("Anchor or disjointness check failed")
    cv = displacement_errors(linear_controls(history)["cv"], truth)
    if not np.isclose(cv[:, 0].mean(), 0.6212785442354737, atol=1e-10, rtol=0):
        raise ValueError("Strict cohort differs from the registered CV control")
    metadata = {"n": len(keys), "site_n": dict(Counter(sites)), "clips": len({k[0] for k in keys}),
                "ordered_keys_sha256": digest_keys(keys), "labels_calibration_sha256": cohort.source_digest,
                "last2_cv_pooled_ade_m": cv[:, 0].mean()}
    return history, truth, sites, np.array([k[0] for k in keys]), metadata


def position_inputs(history, truth, device):
    n, length, _ = history.shape
    gd = _ext_gd(history, truth, np.full((n, length - 1), .1),
                 np.broadcast_to(np.arange(1, 31) / 10., (n, 30)).copy(),
                 np.zeros((n, 12, 9)), np.zeros((n, 12)), np.zeros((n, 12)), CPU)
    # No annotated auxiliary action supervision in the equal-position comparison.
    gd["y_act"] = torch.zeros((n, 5), dtype=torch.bool)
    gd["valid_act"] = torch.zeros((n, 5), dtype=torch.bool)
    rot = compute_so2_frenet_basis(gd["history"])
    ego = torch.zeros((n, length, 37, 4), dtype=torch.float32)
    ego[:, :, 0, :2] = rotate_world_to_local(gd["history"], rot).float()
    tensors = {"ego": ego.to(device), "nbr_tok": None, "nbr_pad": None, "modality": "traj",
               "y_loc": rotate_world_to_local(gd["truth"], rot).float().to(device)}
    return gd, tensors, rot


def select_official(args, length, inner, tensors, rot, truth, sites, device):
    epochs = tuple(args.official_epochs)
    score = {}
    itr, iva = inner
    for cfg in args.official_configs:
        preds = fit_eval_official_st_checkpoints(ROOT, tensors, rot, itr, iva, sites, length,
                                                length + 30, cfg, epochs, 42, args.batch, device)
        for epoch, pred in preds.items():
            score[cfg, epoch] = float(site_mean(displacement_errors(pred, truth[iva]), sites[iva])[0])
    cfg, epoch = min(score, key=score.__getitem__)
    return {"official_config": cfg, "official_epoch": epoch,
            "official_inner_grid_site_equal_ade_m": {f"{name}@{ep}": val for (name, ep), val in score.items()},
            "inner_train_n": len(itr), "inner_validation_n": len(iva)}


def run_fold(args, length, seed, train, test, selection, gd, tensors, rot, truth, sites, device):
    cfg, epoch = selection["official_config"], selection["official_epoch"]
    # Keep the learning-rate schedule's maximum epoch identical to the source trials.
    schedule_epochs = tuple(sorted({epoch, max(args.official_epochs)}))
    official = fit_eval_official_st_checkpoints(ROOT, tensors, rot, train, test, sites, length,
                                                 length + 30, cfg, schedule_epochs, seed,
                                                 args.batch, device)[epoch]
    config = calibrate_source_rimm_params(gd["history"][train], gd["obs_dt"][train],
                                         gd["fut_s"][train], gd["truth"][train], sites[train])
    model = _fit_matched_rimm_variant(seed, False, False, True, config, sites, gd, None, None,
                                     train, 128, args.rimm_epochs, 1.8e-3, CPU)
    with torch.inference_mode():
        rimm = _fwd_rimm(model, gd, None, None, torch.from_numpy(test))["paths"][:, 0].numpy()
    out = {name: displacement_errors(pred, truth[test]).tolist()
           for name, pred in (("rimm", rimm), ("official_st", official))}
    return {"test_n": len(test), "source_report": {
        "rimm_anchor": config, **selection, "outer_train_n": len(train),
    }, "errors": out}


def metrics(err, sites):
    return {"pooled_ade_fde_m": err.mean(axis=0).tolist(),
            "site_equal_ade_fde_m": site_mean(err, sites).tolist(),
            "site_ade_fde_m": {s: err[sites == s].mean(axis=0).tolist() for s in sorted(set(sites))}}


def bootstrap_delta(delta, sites, clips, draws=5000):
    """Resample entire clips within site, keeping every paired prediction together."""
    rng = np.random.default_rng(394)
    samples = []
    pooled_num = np.zeros((draws, 2))
    pooled_den = np.zeros((draws, 1))
    for site in sorted(set(sites)):
        cluster_rows = [delta[clips == clip] for clip in np.unique(clips[sites == site])]
        size = np.array([len(rows) for rows in cluster_rows])
        totals = np.stack([rows.sum(axis=0) for rows in cluster_rows])
        take = rng.integers(len(size), size=(draws, len(size)))
        num, den = totals[take].sum(axis=1), size[take].sum(axis=1, keepdims=True)
        pooled_num += num
        pooled_den += den
        samples.append(num / den)
    return {"pooled_ade_fde_ci95_m": np.quantile(pooled_num / pooled_den, [.025, .975], axis=0).T.tolist(),
            "site_equal_ade_fde_ci95_m": np.quantile(np.mean(samples, axis=0), [.025, .975], axis=0).T.tolist()}


def report_delta(delta, sites, clips):
    return {**metrics(delta, sites), **bootstrap_delta(delta, sites, clips)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("meta", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--output", type=Path, default=ROOT / "results/wave94_matched_history_preview.json")
    p.add_argument("--lengths", type=int, choices=LENGTHS, nargs="+", default=[2, 5, 20])
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--official-configs", choices=OPT_CONFIGS, nargs="+", default=["author_adam_1e4"])
    p.add_argument("--official-epochs", type=int, nargs="+", default=[4, 8])
    p.add_argument("--rimm-epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", choices=("cpu", "mps"), default="mps")
    args = p.parse_args()
    if sorted(set(args.official_epochs)) != args.official_epochs or min(args.official_epochs) < 1:
        p.error("Provide strictly ascending positive candidate epochs")
    if len(set(args.lengths)) != len(args.lengths) or len(set(args.seeds)) != len(args.seeds):
        p.error("Specify unique lengths and seeds")
    torch.set_num_threads(1)
    device = torch.device(args.device)
    _fetch_verified_jta_bytes(ROOT)
    history, truth, sites, clips, meta = checked_cohort(args.meta)
    print("verified cohort", meta, flush=True)
    protocol = {"cohort": meta, "upstream_revision": REVISION, "upstream_model_sha256": JTA_MODEL_SHA,
                "experiment_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "official_device": args.device, "rimm_device": "cpu", "torch": torch.__version__,
                "official_configs": args.official_configs, "candidate_epochs": args.official_epochs,
                "official_batch_size": args.batch, "rimm_epochs": args.rimm_epochs}
    cache_key = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:20]
    out = {"protocol": protocol, "seeds": args.seeds, "requested_lengths": args.lengths,
           "description": "True suffix at 10 Hz; same t0 and 30 future ground positions; native-length LOSO fits. "
           "Only target-pedestrian history coordinates enter either model. ST uses history-derived Frenet rotation "
           "and its repository adapter. RIMM is Wave93 trajectory variant, with auxiliary action supervision disabled. "
           "RIMM anchor grid uses outer training sites; ST selects epoch/config on clip-disjoint inner source validation. "
           "CV uses last two points; OLS uses all observed positions with last-point intercept; Kalman uses fixed Wave93 defaults. "
           "Uncertainty is clip bootstrap stratified by "
           "site, conditional on these observed sites and fits. Positive short-minus-reference indicates degradation.",
           "status": "preliminary" if len(args.seeds) == 1 or len(args.official_configs) == 1 else "multi_seed",
           "lengths": {}, "contrasts": {}}

    all_errors = {}
    for length in args.lengths:
        start = time.monotonic()
        visible = history[:, -length:]
        gd, tensors, rot = position_inputs(visible, truth, device)
        _, adapted_sha = load_official_jta_transmotion_class(ROOT, length, length + 30)
        controls = linear_controls(visible)
        errors = {name: displacement_errors(controls[name], truth) for name in ("cv", "ols", "kalman")}
        seed_scores, selection = {}, {}
        all_seed_errors = {name: [] for name in ("rimm", "official_st")}
        for seed in args.seeds:
            fold_errors = {name: np.empty((len(sites), 2)) for name in all_seed_errors}
            selection[seed] = {}
            for site in sorted(SITES):
                train = np.flatnonzero(sites != site)
                test = np.flatnonzero(sites == site)
                inner, = make_stratified_source_val_fold(train, sites, clips)
                itr, iva = inner
                if not len(itr) or not len(iva) or set(clips[itr]) & set(clips[iva]) or set(clips[train]) & set(clips[test]):
                    raise ValueError("Invalid source-only or outer site split")
                path = args.cache / cache_key / f"T{length}_{site}_seed{seed}.json"
                source_path = path.with_name(f"T{length}_{site}_official_source.json")
                if path.exists():
                    fold = json.loads(path.read_text())
                else:
                    if source_path.exists():
                        source_selection = json.loads(source_path.read_text())
                    else:
                        source_selection = select_official(args, length, inner, tensors, rot, truth, sites, device)
                        save_json(source_path, source_selection)
                        print(f"T={length} held={site} source selection "
                              f"{source_selection['official_config']}@{source_selection['official_epoch']}", flush=True)
                    fold = run_fold(args, length, seed, train, test, source_selection, gd, tensors, rot, truth, sites, device)
                    save_json(path, fold)
                for method, arr in fold_errors.items():
                    score = np.asarray(fold["errors"][method])
                    if score.shape != (len(test), 2) or not np.isfinite(score).all():
                        raise ValueError(f"Invalid fold cache {path}")
                    arr[test] = score
                selection[seed][site] = fold["source_report"]
                print(f"T={length} seed={seed} held={site} "
                      f"RIMM={fold_errors['rimm'][test, 0].mean():.4f} "
                      f"ST={fold_errors['official_st'][test, 0].mean():.4f} ({time.monotonic()-start:.0f}s)", flush=True)
            seed_scores[seed] = {m: metrics(e, sites) for m, e in fold_errors.items()}
            for method, arr in fold_errors.items():
                all_seed_errors[method].append(arr)
        errors.update({m: np.mean(e, axis=0) for m, e in all_seed_errors.items()})
        all_errors[length] = (errors, all_seed_errors)
        out["lengths"][length] = {
            "adapted_official_sha256": adapted_sha, "source_selections": selection, "per_seed": seed_scores,
            "methods": {m: metrics(errors[m], sites) for m in METHODS},
            "rimm_minus_official": report_delta(errors["rimm"] - errors["official_st"], sites, clips),
        }
        for ref in (5, 20):
            if ref not in all_errors:
                continue
            ref_errors, ref_seed_errors = all_errors[ref]
            for short, (short_errors, short_seed_errors) in all_errors.items():
                if short >= ref:
                    continue
                diffs = {m: short_errors[m] - ref_errors[m] for m in METHODS}
                seed_diffs = {m: np.asarray(short_seed_errors[m]) - np.asarray(ref_seed_errors[m])
                              for m in ("rimm", "official_st")}
                paired_by_seed = seed_diffs["rimm"] - seed_diffs["official_st"]
                out["contrasts"][f"{short}_minus_{ref}"] = {
                    "per_seed_rimm_degradation_minus_official": {
                        seed: metrics(delta, sites) for seed, delta in zip(args.seeds, paired_by_seed)
                    },
                    "degradation": {m: report_delta(diffs[m], sites, clips) for m in METHODS},
                    "rimm_degradation_minus_official": report_delta(diffs["rimm"] - diffs["official_st"], sites, clips),
                }
        save_json(args.output, out)
        print(f"saved T={length} to {args.output}", flush=True)


if __name__ == "__main__":
    main()
