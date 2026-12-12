"""Matched five-frame vs masked observations. No selection by future trajectory."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from scripts.run_wave29_pinns_pcr6_emergence import SEEDS
from scripts.run_wave38_rimm_scpa_ground_benchmarks import _fwd_rimm
from scripts.run_wave42_tnt_bodyparts_and_kooij_5seed import _fit_matched_rimm_variant
from scripts.run_wave45_same_path_o2_and_cache_5seed import _load_pinns_raw_camera_aux
from scripts.run_wave78_equal_input_official_st_and_subgroups import load_pinns_bundle_from_staged
from src.models.emergence_kalman_residual_6slot import compute_split_anatomical_covisibility
from src.models.rimm_ah_scpa import O2RIMMAdaptiveHorizonSCPA6SlotNet, calibrate_source_rimm_params

ROOT = Path(__file__).resolve().parents[1]
CPU = torch.device("cpu")


def pose_stats(gd, keypoints, boxes):
    return compute_split_anatomical_covisibility(
        keypoints, boxes, gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"]
    )


def fit_models(bundle, seed, output):
    """Four PINNS held-out folds plus one all-source fit for the external test."""
    groups = bundle["grp"]
    gd = bundle["gd"]
    stats = pose_stats(gd, bundle["kpts"], bundle["bbox"])
    start = time.monotonic()
    for fold in [*sorted(set(groups)), "external"]:
        train = np.flatnonzero(groups != fold)
        config = calibrate_source_rimm_params(
            gd["history"][train], gd["obs_dt"][train], gd["fut_s"][train],
            gd["truth"][train], groups[train],
        )
        for mode in ("motion", "full"):
            if fold == "external" and mode == "full":
                continue
            full = mode == "full"
            model = _fit_matched_rimm_variant(
                seed, full, full, True, config, groups, gd,
                stats if full else None, bundle["jac"] if full else None,
                train, 128, 30, 1.8e-3, CPU,
            )
            path = output / f"{seed}_{fold}_{mode}.pt"
            tmp = path.with_suffix(".tmp")
            torch.save({"weights": model.state_dict(), "config": {k: float(v) for k, v in config.items()}}, tmp)
            tmp.replace(path)
            print(seed, fold, mode, round(time.monotonic() - start, 1), flush=True)


def load_model(path, full):
    data = torch.load(path, map_location="cpu", weights_only=True)
    model = O2RIMMAdaptiveHorizonSCPA6SlotNet(
        use_pose=full, use_interaction=full, use_ray_aniso_gain=full,
        use_aid_pose=True, use_usable_shutoff=True, rimm_cfg=data["config"],
    )
    model.load_state_dict(data["weights"])
    return model.eval()


def load_data(inputs):
    bundle = load_pinns_bundle_from_staged(inputs, ROOT, CPU)
    sizes = {name: int(m.sum()) for name, m in bundle["masks"].items()}
    if sizes != dict(all_1482=1482, explicit_118=118, core_74=74, car_99=99, turn_55=55):
        raise ValueError(f"Unexpected source population {sizes}")
    return bundle


def load_vrut(archive):
    """One fixed 0.0-3.4 s window per public VRU trajectory, measured timestamps only."""
    import tarfile

    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != "e97c1440a43d47cb0a5a82b4d1a3f4e51d6964cc29ec19e73e4f9a97b0912c70":
        raise ValueError("Expected VRUT_Dataset_complete.tar.gz, DOI 10.5281/zenodo.6303669")
    categories = ("waiting", "starting", "moving", "stopping")
    tracks, labels, cluster = [], [], []
    with tarfile.open(archive) as data:
        for member in data:
            path = Path(member.name)
            if path.parent.parent.as_posix() != "VRU_dataset/pedestrians" or path.parent.name not in categories or path.suffix != ".csv":
                continue
            with data.extractfile(member) as stream:
                raw = np.loadtxt(stream, delimiter=",", skiprows=1, usecols=(1, 2, 3))
            ticks = np.rint(raw[:, 0] * 50).astype(int)
            if not np.allclose(ticks / 50, raw[:, 0]) or np.any(np.diff(ticks) <= 0):
                raise ValueError("Ambiguous measurement clock")
            wanted = np.arange(0, 171, 5)
            ids = np.searchsorted(ticks, wanted)
            if ids[-1] >= len(raw) or not np.array_equal(ticks[ids], wanted):
                continue
            tracks.append(raw[ids, 1:])
            labels.append(path.parent.name)
            cluster.append(path.stem.split("_")[0])
    xy = np.stack(tracks)
    if xy.shape != (988, 35, 2) or not np.isfinite(xy).all():
        raise ValueError("Unexpected VRU benchmark cohort")
    mask = {key: np.asarray(labels) == key for key in categories}
    mask["all"] = np.ones(len(xy), bool)
    return {"hist": xy[:, :5], "truth": xy[:, 5:], "masks": mask,
            "grp": np.full(len(xy), "external"), "unit": np.asarray(cluster)}


def masked_pose(bundle, camera, direction, fraction):
    from src.models.observation_boundary import masked_quality, spatial_mask
    from scripts.ppt_mainline_o2_models import build_ground_pose_o2_inputs

    gd = bundle["gd"].copy()
    box = camera["bbox_f64"]
    kp = spatial_mask(camera["kpts_f64"], box, direction, fraction)
    gd.update(build_ground_pose_o2_inputs(gd["history"], kp, box,
              torch.from_numpy(camera["h_mats"]), torch.from_numpy(camera["y_sums"])))
    gd["quality"] = masked_quality(kp.float(), box, gd["quality"])
    gd["ank_conf"] = kp[:, :, 15:17, 2].float().mean(2).clamp(0, 1)
    if fraction == 0:
        for key in ("quality", "pose_vec_world", "m_pose", "bio_even", "signed_knee", "ank_conf"):
            torch.testing.assert_close(gd[key], bundle["gd"][key], atol=1e-6, rtol=1e-5)
    return gd, pose_stats(gd, kp, box)


def predict(bundle, models, gd, stats=None, jac=None, gated=True):
    """Return per-seed predictions, never averaging trajectories before scoring."""
    n = len(bundle["hist"])
    paths = np.empty((len(SEEDS), n, 30, 2))
    active = np.zeros((len(SEEDS), n), bool)
    for fold, nets in models.items():
        ids = np.flatnonzero(bundle["grp"] == fold)
        for i, model in enumerate(nets):
            model.use_usable_shutoff = gated
            result = _fwd_rimm(model, gd, stats, jac, torch.from_numpy(ids))
            paths[i, ids] = result["paths"][:, 0].numpy()
            active[i, ids] = (result["gate_upper"] + result["gate_lower"]).numpy() > 1e-8
    return paths, active.mean(axis=0)


def errors(paths, truth):
    if paths.ndim == 3:
        paths = paths[None]
    distances = np.linalg.norm(paths - truth[None], axis=-1)
    return np.stack((distances.mean(2), distances[:, :, -1]), axis=-1).mean(0)


def summarize(error, mask, groups, clean=None):
    values = error[mask]
    grp = groups[mask]
    macro = np.mean([values[grp == g].mean(0) for g in np.unique(grp)], axis=0)
    result = dict(n=len(values), ade_cm=round(100 * macro[0], 4), fde_cm=round(100 * macro[1], 4),
                  pooled_ade_cm=round(100 * values[:, 0].mean(), 4),
                  pooled_p90_cm=round(100 * np.quantile(values[:, 0], .9), 4))
    if clean is not None:
        good = clean[mask, 0] <= 0.50
        now = values[:, 0] <= 0.50
        result.update(good_before=int(good.sum()), good_retained=int((good & now).sum()),
                      newly_good=int((~good & now).sum()),
                      worsened_over_5cm=int(((values[:, 0] - clean[mask, 0]) > .05).sum()))
    return result


def paired_ci(diff, groups, units, draws=5000):
    """Resample whole clips within each fixed site; VRUT uses a recording-prefix sensitivity."""
    rng = np.random.default_rng(93)
    means = []
    for g in np.unique(groups):
        ix = groups == g
        _, inverse, counts = np.unique(units[ix], return_inverse=True, return_counts=True)
        sums = np.bincount(inverse, weights=diff[ix])
        picks = rng.integers(len(counts), size=(draws, len(counts)))
        means.append(sums[picks].sum(1) / counts[picks].sum(1))
    return np.round(100 * np.quantile(np.mean(means, 0), [.025, .975]), 4).tolist()


def pose_sweep(b, inputs, models):
    cam = _load_pinns_raw_camera_aux(inputs / "pinns_meta", inputs / "pose.npz")
    truth, grp = b["truth"], b["grp"]
    result = {}
    masks = b["masks"].copy()
    for direction in ("bottom", "left"):
        rows = {}
        for percent in range(0, 101, 10):
            gd, stats = masked_pose(b, cam, direction, percent / 100)
            paths, active = predict(b, models, gd, stats, b["jac"])
            err = errors(paths, truth)
            if percent == 0:
                clean = err
                masks["initial_pose_gate_active"] = active > 0
                masked = {**gd, "m_pose": torch.zeros_like(gd["m_pose"])}
                off_paths, _ = predict(b, models, masked, stats, b["jac"])
                off = errors(off_paths, truth)
            if percent == 100:
                np.testing.assert_allclose(paths, off_paths, atol=1e-6, rtol=0)
            ungated, _ = predict(b, models, gd, stats, b["jac"], gated=False)
            no_shutoff = errors(ungated, truth)
            q1 = gd["quality"][:, 0].numpy()
            rows[percent] = {}
            for name, mask in masks.items():
                delta = (err - off)[mask, 0]
                rows[percent][name] = {
                    "valid_joint_fraction": round(float(q1[mask].mean()), 4),
                    "active_windows": int((active[mask] > 0).sum()),
                    "with_pose": summarize(err, mask, grp, clean),
                    "pose_off": summarize(off, mask, grp),
                    "disable_quality_cutoff": summarize(no_shutoff, mask, grp),
                    "pose_minus_off_cm_ci95": paired_ci(delta, grp[mask], b["unit"][mask]),
                }
        result[direction] = rows
    return result


def time_sweep(bundle, models):
    """Mask the oldest positions. Exclude pose/box/edges so they cannot reveal missing locations."""
    from scripts.run_wave79_crossroad_interaction_and_turn_ranking import _ext_gd
    from src.models.observation_boundary import blend_by_count, linear_controls, visible_tracks

    n = len(bundle["hist"])
    groups = bundle["grp"]
    results = {}
    for count in range(5, 0, -1):
        visible, padded = visible_tracks(bundle["hist"], count)
        gd = _ext_gd(padded, np.zeros((n, 30, 2)), np.full((n, 4), .1),
                     np.tile(np.arange(1, 31) / 10., (n, 1)),
                     np.zeros((n, 12, 9)), np.zeros((n, 12)), np.zeros((n, 12)), CPU)
        paths = linear_controls(visible)
        neural, _ = predict(bundle, models, gd)
        linear = paths["ols"] if count >= 2 else paths["hold"]
        paths["motion"] = neural
        paths["blend"] = blend_by_count(neural, linear, count)
        scores = {name: errors(path, bundle["truth"]) for name, path in paths.items()}
        if count == 5:
            clean = scores["motion"]
        results[count] = {}
        for name, mask in bundle["masks"].items():
            row = {k: summarize(score, mask, groups, clean) for k, score in scores.items()}
            for first, second in [("blend", "motion"), ("motion", "cv"), ("motion", "ols"), ("blend", "ols")]:
                if second in scores:
                    diff = (scores[first] - scores[second])[mask, 0]
                    row[f"{first}_minus_{second}_cm_ci95"] = paired_ci(diff, groups[mask], bundle["unit"][mask])
            results[count][name] = row
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="Staged PINNS with pose.npz and pinns_meta")
    parser.add_argument("vrut", type=Path, help="VRUT_Dataset_complete.tar.gz, Zenodo 6303669")
    parser.add_argument("checkpoints", type=Path, help="Local directory for the source-only weights")
    parser.add_argument("--reuse", action="store_true", help="Use previously fitted weights from this run")
    parser.add_argument("--output", type=Path, default=ROOT / "results/wave93_observation_boundary.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    bundle = load_data(args.inputs)
    external = load_vrut(args.vrut)
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    if not args.reuse:
        for seed in SEEDS:
            fit_models(bundle, seed, args.checkpoints)

    def nets(dataset, mode):
        return {g: [load_model(args.checkpoints / f"{seed}_{g}_{mode}.pt", mode == "full")
                    for seed in SEEDS] for g in np.unique(dataset["grp"])}

    payload = {
        "seeds": SEEDS, "epochs": 30, "prediction_s": 3, "sampling_hz": 10,
        "protocol": "PINNS 4-site LOSO, equal site mean, seed errors averaged per window. "
                    "External VRUT: PINNS only training, no external tuning. Raw counts are pooled.",
        "pose_test": "RIMM-SCPA raw slot 0; 0..100 percent of box height or width. "
                     "Coordinates, box, context fixed. Full blackout removes all skeleton cues.",
        "time_test": "Separate trajectory-only model. Oldest positions hidden; repeat earliest "
                     "remaining position for neural input. Blend weight for OLS = (5-visible)/3 "
                     "with 2-5 points, stationary with one. No output if no current observation.",
        "retention": "Mean per-seed ADE <= 0.50 m in the original sample, descriptive only. "
                     "For all temporal comparisons the reference is the unmasked neural predictor.",
        "uncertainty": "5000 within-site paired clip bootstrap draws. VRUT filename prefix "
                       "clustering is a sensitivity check, not confirmed person or site IDs.",
        "external_source": "Zernetsch et al., VRU Trajectory Dataset, v1, 2022, "
                           "https://doi.org/10.5281/zenodo.6303669, CC BY 4.0. Head XY in metres. "
                           "Only tracks with all 35 timestamps 0:0.1:3.4; labels are recording categories.",
    }
    with torch.inference_mode():
        payload["spatial"] = pose_sweep(bundle, args.inputs, nets(bundle, "full"))
        payload["temporal_pinns"] = time_sweep(bundle, nets(bundle, "motion"))
        payload["temporal_vrut"] = time_sweep(external, nets(external, "motion"))
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(data + "\n", encoding="utf-8")
    tmp.replace(args.output)


if __name__ == "__main__":
    main()
