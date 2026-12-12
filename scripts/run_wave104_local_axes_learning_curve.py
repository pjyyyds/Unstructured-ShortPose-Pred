"""PINNS trajectory-only local-frame ablation and fixed-update learning curves."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn.functional import interpolate

from scripts.ppt_mainline_o2_models import AXIS_THRESHOLD_M, local_frenet_with_pose
from scripts.run_wave93_observation_boundary import ROOT, SEEDS, load_data, paired_ci
from src.models.rimm_ah_scpa import calibrate_source_rimm_params, compute_von_neumann_rimm_anchor

FRACTIONS = (10, 25, 50, 100)
ARMS = ("world_gru", "local_gru", "local_mirror_gru")
STEPS = 300
BATCH = 64
LR = 0.0018


class ResidualGRU(nn.Module):
    def __init__(self, mirror=False):
        super().__init__()
        self.mirror = mirror
        self.gru = nn.GRU(4, 32, batch_first=True)
        self.decoder = nn.Linear(32, 8)
        nn.init.zeros_(self.decoder.weight)
        nn.init.zeros_(self.decoder.bias)

    def knots(self, sequence):
        _, hidden = self.gru(sequence)
        return self.decoder(hidden[0]).reshape(-1, 4, 2)

    def forward(self, sequence):
        if self.mirror:
            reflection = sequence.new_tensor([1, -1, 1, -1])
            original, reflected = self.knots(torch.cat((sequence, sequence * reflection))).chunk(2)
            knots = 0.5 * (original + reflected * reflection[:2])
        else:
            knots = self.knots(sequence)
        knots = torch.cat((torch.zeros_like(knots[:, :1]), knots), dim=1)
        return interpolate(knots.transpose(1, 2), size=31, mode="linear",
                           align_corners=True).transpose(1, 2)[:, 1:]


def coordinates(history, local):
    origin, basis, valid = local_frenet_with_pose(history)
    identity = torch.eye(2, dtype=history.dtype).expand(len(history), -1, -1)
    if not local:
        basis = identity
    basis = torch.where(valid[:, None, None], basis, identity)
    relative = (history - origin) @ basis
    velocity = torch.cat((torch.zeros_like(relative[:, :1]), relative.diff(dim=1) / 0.1), dim=1)
    return torch.cat((relative, velocity), dim=2).float(), basis, valid


def source_order(seed, groups, sites):
    """Independent per-site permutations retain the same nested subsets across folds."""
    return {site: np.random.default_rng([seed, i, 104]).permutation(np.flatnonzero(groups == site))
            for i, site in enumerate(sites)}


def pick(order, held_out, fraction):
    return {site: indices[:max(1, round(len(indices) * fraction / 100))]
            for site, indices in order.items() if site != held_out}


def run_seed(bundle, seed, destination):
    groups, clips, data = bundle["grp"], bundle["unit"], bundle["gd"]
    sites = np.unique(groups)
    history, truth = data["history"].double(), data["truth"].double()
    obs_dt, fut_s = data["obs_dt"], data["fut_s"]
    origin = history[:, -1:]
    inputs = [coordinates(history, local) for local in (False, True)]
    order = source_order(seed, groups, sites)
    shape = (len(FRACTIONS), len(ARMS), len(history), 2)
    errors = np.full(shape, np.nan)
    anchor_errors = np.full((len(FRACTIONS), len(history), 2), np.nan)
    consistency = np.zeros((len(FRACTIONS), len(ARMS), len(sites), 2))
    subsets = {}
    start = time.monotonic()
    for site_index, site in enumerate(sites):
        test = np.flatnonzero(groups == site)
        subsets[site] = {}
        for fraction_index, fraction in enumerate(FRACTIONS):
            by_site = pick(order, site, fraction)
            train = np.concatenate(list(by_site.values()))
            assert not np.intersect1d(train, test).size
            cfg = calibrate_source_rimm_params(history[train], obs_dt[train], fut_s[train], truth[train], groups[train])
            disp = compute_von_neumann_rimm_anchor(history, obs_dt, fut_s, **cfg)["disp_world"]
            anchor = origin + disp
            distance = torch.linalg.vector_norm(anchor[test] - truth[test], dim=-1)
            anchor_errors[fraction_index, test] = torch.stack((distance.mean(1), distance[:, -1]), dim=1).numpy()
            subsets[site][str(fraction)] = dict(config=cfg, n_windows=len(train),
                n_available=int((groups != site).sum()), train_indices=train.tolist(),
                source_sites={source: dict(n_windows=len(indices), n_available=len(order[source]),
                    n_clips=len(set(clips[indices])), n_clips_available=len(set(clips[order[source]])))
                    for source, indices in by_site.items()})
            draws = np.random.default_rng([seed, site_index, fraction, 104]).choice(train, size=(STEPS, BATCH))
            for j, arm in enumerate(ARMS):
                sequence, basis, valid = inputs[int(j > 0)]
                target = ((truth - anchor) @ basis).float()
                torch.manual_seed(seed)
                model = ResidualGRU(mirror=j == 2)
                opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
                for indices in draws:
                    opt.zero_grad(set_to_none=True)
                    correction = model(sequence[indices])
                    error = torch.linalg.vector_norm(correction - target[indices], dim=-1)
                    loss = (error.mean(1) * valid[indices]).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()

                with torch.inference_mode():
                    correction = model(sequence[test]).double() @ basis[test].transpose(1, 2)
                    prediction = anchor[test] + correction * valid[test, None, None]
                    distance = torch.linalg.vector_norm(prediction - truth[test], dim=-1)
                    errors[fraction_index, j, test] = torch.stack((distance.mean(1), distance[:, -1]), dim=1).numpy()
                    for k, matrix in enumerate((torch.tensor([[0.6, -0.8], [0.8, 0.6]], dtype=history.dtype),
                                                 torch.diag(history.new_tensor([1, -1])))):
                        hq = history[test] @ matrix + history.new_tensor([2.0, -3.0])
                        sq, bq, vq = coordinates(hq, local=j > 0)
                        aq = hq[:, -1:] + compute_von_neumann_rimm_anchor(
                            hq, obs_dt[test], fut_s[test], **cfg)["disp_world"]
                        yq = aq + (model(sq).double() @ bq.transpose(1, 2)) * vq[:, None, None]
                        yq = (yq - history.new_tensor([2.0, -3.0])) @ matrix.T
                        consistency[fraction_index, j, site_index, k] = torch.linalg.vector_norm(
                            yq - prediction, dim=-1).max().item()
            print(seed, site, fraction, len(train), f"{time.monotonic() - start:.1f}s", flush=True)
    assert np.isfinite(errors).all() and np.isfinite(anchor_errors).all()
    assert (consistency[:, 1:, :, 0] < 1e-5).all()
    assert (consistency[:, 2, :, 1] < 1e-5).all()
    np.savez_compressed(destination / f"wave104_{seed}.npz", seed=seed, groups=groups, clips=clips,
                        errors=errors, anchor_errors=anchor_errors, consistency=consistency,
                        subsets=json.dumps(subsets), axis_valid=inputs[0][2].numpy())


def metric(values, groups, clips, interval=False):
    by_site = {site: 100 * values[groups == site].mean(0) for site in np.unique(groups)}
    result = dict(site_equal_cm=np.round(np.mean(list(by_site.values()), axis=0), 4).tolist(),
                  pooled_cm=(100 * values.mean(0)).round(4).tolist(),
                  by_site_cm={site: value.round(4).tolist() for site, value in by_site.items()})
    if interval:
        result["site_equal_paired_clip_ci95_cm"] = [
            paired_ci(values[:, j], groups, clips) for j in range(2)]
        recordings = np.array([clip.rsplit("_", 1)[0] for clip in clips])
        result["site_equal_paired_recording_ci95_cm"] = [
            paired_ci(values[:, j], groups, recordings) for j in range(2)]
    return result


def audit_subsets(groups, clips, subsets):
    summary = {}
    sites = np.unique(groups)
    recordings = np.array([clip.rsplit("_", 1)[0] for clip in clips])
    for held_out in sites:
        summary[held_out] = {}
        for fraction in FRACTIONS:
            seen_windows, seen_clips, seen_recordings = [], [], []
            for seed in SEEDS:
                by_fraction = subsets[str(seed)][held_out]
                entry = by_fraction[str(fraction)]
                indices = np.array(entry["train_indices"])
                expected = np.concatenate(list(pick(source_order(seed, groups, sites), held_out, fraction).values()))
                np.testing.assert_array_equal(indices, expected)
                assert len(indices) == entry["n_windows"] == len(set(indices))
                assert not np.any(groups[indices] == held_out)
                if fraction != 10:
                    previous = FRACTIONS[FRACTIONS.index(fraction) - 1]
                    assert set(by_fraction[str(previous)]["train_indices"]).issubset(indices)
                seen_windows.append(len(indices))
                seen_clips.append(len(set(clips[indices])))
                seen_recordings.append(len(set(recordings[indices])))
            available = int((groups != held_out).sum())
            assert len(set(seen_windows)) == 1
            summary[held_out][str(fraction)] = dict(windows=seen_windows[0],
                available_windows=available, window_percent=round(100 * seen_windows[0] / available, 3),
                clip_counts_by_seed=seen_clips, available_clips=len(set(clips[groups != held_out])),
                recording_counts_by_seed=seen_recordings,
                available_recordings=len(set(recordings[groups != held_out])))
    return summary


def merge(bundle, directory):
    groups, clips = bundle["grp"], bundle["unit"]
    subsets, all_errors, all_anchors, checks = {}, [], [], []
    axis_valid = None
    for seed in SEEDS:
        with np.load(directory / f"wave104_{seed}.npz") as f:
            assert f["seed"] == seed
            np.testing.assert_array_equal(f["groups"], groups)
            np.testing.assert_array_equal(f["clips"], clips)
            if axis_valid is not None:
                np.testing.assert_array_equal(axis_valid, f["axis_valid"])
            axis_valid = f["axis_valid"]
            all_errors.append(f["errors"])
            all_anchors.append(f["anchor_errors"])
            checks.append(f["consistency"])
            subsets[str(seed)] = json.loads(f["subsets"].item())
    errors = np.stack(all_errors)
    anchors = np.stack(all_anchors)
    checks = np.stack(checks)
    assert np.isfinite(errors).all() and np.isfinite(anchors).all()
    for j in range(len(ARMS)):
        np.testing.assert_array_equal(errors[:, :, j, ~axis_valid], anchors[:, :, ~axis_valid])
    sampling_summary = audit_subsets(groups, clips, subsets)
    contrasts = {
        "local_minus_world": errors[:, :, 1] - errors[:, :, 0],
        "mirror_minus_local": errors[:, :, 2] - errors[:, :, 1],
        "equivariant_minus_world": errors[:, :, 2] - errors[:, :, 0],
    }
    report = dict(seeds=list(SEEDS), arms=list(ARMS), fractions=list(FRACTIONS), measures=["ADE", "FDE"],
        protocol="PINNS 1482 fixed test windows, four leave-one-site-out folds, five observed positions at "
        "10 Hz, 30 predicted positions. Site-stratified nested window sampling without replacement "
        "for source subsets, independent deterministic per-site permutation per seed. Source clips "
        "may contribute windows at multiple fractions. The held-out site remains disjoint. "
        "All three arms use the same subset-calibrated RIMM anchor, anchor-only fallback "
        "when the trajectory axis is unavailable, four-knot residual decoder, initialization, "
        "batch sequence, AdamW schedule and mean displacement loss. Batches sample training windows "
        "with replacement. No outer-fold tuning. Mirroring uses shared weights with two recurrent "
        "passes. Five seed errors are averaged before paired 5,000 clip bootstrap resamples within "
        "fixed sites. A sensitivity interval groups clips by their source video name. "
        "Intervals describe test cluster variation conditional on the four observed sites "
        "and five training runs. Negative contrasts favor the first arm.",
        parameters_per_arm=sum(p.numel() for p in ResidualGRU().parameters()),
        optimize=dict(updates=STEPS, batch=BATCH, lr=LR, weight_decay=0.01, grad_clip=1.0),
        axis_threshold_m=AXIS_THRESHOLD_M, test_windows=len(groups), test_clips=len(set(clips)),
        test_site_counts={s: dict(windows=int((groups == s).sum()), clips=len(set(clips[groups == s])),
                           axis_valid_windows=int(axis_valid[groups == s].sum())) for s in np.unique(groups)},
        sampling_summary=sampling_summary, subsets=subsets, scores={},
        max_transformed_forecast_difference_m={
            arm: dict(rotation=checks[:, :, j, :, 0].max(), reflection=checks[:, :, j, :, 1].max())
            for j, arm in enumerate(ARMS)})
    for i, fraction in enumerate(FRACTIONS):
        entry = dict(scores={arm: metric(errors[:, i, j].mean(0), groups, clips)
                             for j, arm in enumerate(ARMS)},
                     rimm_anchor=metric(anchors[:, i].mean(0), groups, clips),
                     contrasts={name: metric(diff[:, i].mean(0), groups, clips, True)
                                for name, diff in contrasts.items()})
        if fraction < 100:
            entry["contrast_change_from_100"] = {
                name: metric((diff[:, i] - diff[:, -1]).mean(0), groups, clips, True)
                for name, diff in contrasts.items()}
            entry["degradation_from_100"] = {
                arm: metric((errors[:, i, j] - errors[:, -1, j]).mean(0), groups, clips, True)
                for j, arm in enumerate(ARMS)}
        report["scores"][str(fraction)] = entry
    _, site_id = np.unique(groups, return_inverse=True)
    _, clip_id = np.unique(clips, return_inverse=True)
    _, recording_id = np.unique([clip.rsplit("_", 1)[0] for clip in clips], return_inverse=True)
    np.savez_compressed(ROOT / "results/wave104_local_axes_learning_curve_errors.npz",
                        errors=errors, anchor_errors=anchors, site_id=site_id, clip_id=clip_id,
                        recording_id=recording_id, axis_valid=axis_valid, seeds=SEEDS,
                        arms=ARMS, fractions=FRACTIONS, measures=report["measures"])
    (ROOT / "results/wave104_local_axes_learning_curve.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("staged", type=Path)
    parser.add_argument("scratch", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seed", type=int, choices=SEEDS)
    mode.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    bundle = load_data(args.staged)
    if args.merge:
        merge(bundle, args.scratch)
    else:
        run_seed(bundle, args.seed, args.scratch)


if __name__ == "__main__":
    main()
