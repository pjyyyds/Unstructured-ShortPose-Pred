"""Leave-one-PINNS-site-out residual probe of temporal and neighbor-neighbor edges."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts.benchmark_heldout_sites import load_site_windows
from scripts.ppt_mainline_o2_models import local_frenet_with_pose
from scripts.run_o2_hetero_graph_pinns_and_dut import _pinns_window_edges
from scripts.run_wave93_observation_boundary import ROOT, SEEDS, _fwd_rimm, load_data, load_model, paired_ci, pose_stats
from src.data.pinns_extractor import _check_right_handed_homography, _parse_pinns_label_file
from src.models.deocc_usable_scpa import compute_usable_pose_envelope

PAIR_RADIUS_M = 3.0
RIDGE_PENALTY = .15


def edge_blocks(snaps, ego, basis, static, car, mask):
    """Summaries use the same t0 nodes and type labels as the checkpoint's graph."""
    if len(snaps) != 5:
        raise ValueError("Expected exactly the five observed frames ending at t0")
    now = snaps[-1]
    keys = sorted((np.hypot(*(point - now[ego])), k[0], k[1])
                  for k, point in now.items()
                  if k != ego and 1e-5 < np.hypot(*(point - now[ego])) <= 10.)[:12]
    np.testing.assert_equal(len(keys), mask.sum())
    for i, (_, kind, ident) in enumerate(keys):
        np.testing.assert_allclose(static[i, :2], now[kind, ident] - now[ego], atol=1e-6)
        assert car[i] == (kind == "Car")
    n = len(keys)
    static = static[:n]
    car = car[:n].astype(bool)
    # Controls include all scalar channels, including the original velocity validity and coverage.
    direct, temporal, pair = [], [], []
    distances = static[:, 4]
    proximity = np.exp(-distances / 4)
    velocity_ok = static[:, 6].astype(bool)
    for kind in (False, True):
        same_type = car == kind
        weight = np.where(same_type, proximity, 0.)
        geom = static[:, :4].reshape(n, 2, 2) @ basis
        direct.append((np.r_[same_type.sum(), weight @ static[:, 4:]], weight @ geom[:, :, 0],
                       weight @ geom[:, :, 1]))

        # Matched track identities allow a true offset series. Missing offsets never become observations.
        # Each prior frame contributes distinct shape/visibility channels, including missingness.
        for snap in snaps[:-1]:
            present = np.array([(label, ident) in snap for _, label, ident in keys], dtype=bool)
            offset = np.zeros((n, 2))
            for i in np.flatnonzero(present):
                _, label, ident = keys[i]
                offset[i] = snap[label, ident] - snap[ego]
            change = np.where(present[:, None], offset - static[:, :2], 0.)
            range_change = np.where(present, np.linalg.norm(offset, axis=1) - distances, 0.)
            change_local = change @ basis
            temporal.append((np.array([weight @ present, weight @ range_change,
                                       weight @ np.linalg.norm(change, axis=1)]),
                             [weight @ change_local[:, 0]], [weight @ change_local[:, 1]]))

    if n:
        separation = static[None, :, :2] - static[:, None, :2]
        distance = np.linalg.norm(separation, axis=2)
        relative_velocity = static[None, :, 2:4] - static[:, None, 2:4]
        radial_closing = -(separation * relative_velocity).sum(2) / np.maximum(distance, 1e-5)
        good = velocity_ok[:, None] & velocity_ok[None, :]
        closeness = proximity[:, None] * np.exp(-distance / PAIR_RADIUS_M)
        eligible = (distance <= PAIR_RADIUS_M) & ~np.eye(n, dtype=bool)
        sep_local = separation @ basis
        velocity_local = relative_velocity @ basis
    else:
        distance = radial_closing = closeness = np.empty((0, 0))
        good = eligible = np.empty((0, 0), dtype=bool)
        sep_local = velocity_local = np.empty((0, 0, 2))
    connected = bool(eligible.any())
    for src in (False, True):
        for dst in (False, True):
            # Directed src->dst, weighted by ego->src distance, so same-type vectors need not cancel.
            valid = eligible & (car[:, None] == src) & (car[None, :] == dst)
            weight = np.where(valid, closeness, 0.)
            moving_weight = weight * good
            sep = np.einsum("ij,ijk->k", weight, sep_local)
            vel = np.einsum("ij,ijk->k", moving_weight, velocity_local)
            pair.append((np.array([valid.sum(), weight.sum(), np.sum(weight * distance),
                                   moving_weight.sum(), np.sum(moving_weight * radial_closing)]),
                         [sep[0], vel[0]], [sep[1], vel[1]]))

    return tuple(tuple(np.concatenate(columns) for columns in zip(*block))
                 for block in (direct, temporal, pair)), connected


def features(staged, b, basis):
    gd = b["gd"]
    groups, _, digest = load_site_windows(staged)
    rows = [r for site in sorted(groups) for r in groups[site]]
    np.testing.assert_array_equal([r.clip for r in rows], b["unit"])
    np.testing.assert_array_equal([site for site in sorted(groups) for _ in groups[site]], b["grp"])
    np.testing.assert_allclose(np.stack([r.xy[:5] for r in rows]), b["hist"], atol=1e-6)
    static = gd["edges"].numpy()
    car = gd["is_car"].numpy()
    mask = gd["nbr_mask"].numpy()
    result = [None] * len(rows)
    connected = np.zeros(len(rows), dtype=bool)
    for clip in np.unique(b["unit"]):
        calib = json.loads((staged / "videos" / clip.rsplit("_", 1)[0] / "calib.json").read_text())
        parsed = _parse_pinns_label_file(staged / "labels" / f"{clip}.txt",
                                        _check_right_handed_homography(calib), calib["y_min"], calib["y_max"])
        snaps = {t: {(r["type"], int(r["id"])): np.array([r["wx"], r["wy"]])
                     for r in objects if r["type"] in ("Person", "Car")}
                 for t, objects in parsed.items()}
        for i in np.flatnonzero(b["unit"] == clip):
            row = rows[i]
            past = [snaps[t] for t in range(row.t0 - 4, row.t0 + 1)]
            matches = _pinns_window_edges(past, row.person_id)
            for supplied, reconstructed in zip((static[i], car[i], mask[i]), matches):
                np.testing.assert_array_equal(supplied, reconstructed)
            result[i], connected[i] = edge_blocks(past, ("Person", row.person_id), basis[i],
                                                  static[i], car[i], mask[i])
    blocks = [tuple(np.stack(column) for column in zip(*block)) for block in zip(*result)]
    return blocks, connected, digest


def probe(x, y, tr, te, weights, odd=False):
    """Ridge by target component. Odd channels stay uncentered and have no intercept."""
    train = x[tr]
    mean = 0. if odd else np.average(train, axis=0, weights=weights)
    scale = np.sqrt(np.average((train - mean) ** 2, weights=weights, axis=0)).clip(.025)
    train = (train - mean) / scale
    test = (x[te] - mean) / scale
    response = y[tr]
    intercept = 0. if odd else np.average(response, axis=0, weights=weights)
    weighted = train.T * weights
    coef = np.linalg.solve(weighted @ train + RIDGE_PENALTY * np.eye(train.shape[1]),
                           weighted @ (response - intercept))
    return test @ coef + intercept


@torch.inference_mode()
def evaluate(b, checkpoints, basis, valid, blocks):
    sites = b["grp"]
    n = len(sites)
    gd = b["gd"]
    stats = pose_stats(gd, b["kpts"], b["bbox"])
    motion = np.einsum("ntd,ndk->ntk", np.diff(b["hist"], axis=1), basis)
    arms = dict(motion_probe=(), static_probe=(0,), temporal_probe=(0, 1),
                two_hop_probe=(0, 2), joint_probe=(0, 1, 2))
    errors = {name: np.empty((len(SEEDS), n, 2)) for name in ("checkpoint", *arms)}
    for site in np.unique(sites):
        tr = np.flatnonzero((sites != site) & valid)
        te = np.flatnonzero(sites == site)
        _, idx, counts = np.unique(sites[tr], return_inverse=True, return_counts=True)
        weights = 1. / (len(counts) * counts[idx])
        for s, seed in enumerate(SEEDS):
            model = load_model(checkpoints / f"{seed}_{site}_full.pt", True)
            prediction = _fwd_rimm(model, gd, stats, b["jac"], torch.arange(n))["paths"][:, 0].numpy()
            delta = np.einsum("ntd,ndk->ntk", b["truth"] - prediction, basis)

            def score(name, path):
                distance = np.linalg.norm(path - b["truth"][te], axis=-1)
                errors[name][s, te] = np.column_stack((distance.mean(1), distance[:, -1]))

            score("checkpoint", prediction[te])
            for name, indices in arms.items():
                even = np.column_stack([motion[..., 0], *[v for i in indices for v in blocks[i][:2]]])
                odd = np.column_stack([motion[..., 1], *[blocks[i][2] for i in indices]])
                local = np.stack((probe(even, delta[..., 0], tr, te, weights),
                                  probe(odd, delta[..., 1], tr, te, weights, odd=True)), axis=2)
                correction = np.einsum("ntk,ndk->ntd", local, basis[te])
                score(name, prediction[te] + correction * valid[te, None, None])
        print(f"Scored {site}: {len(te)} windows", flush=True)
    return errors


def comparison(a, b, groups, clips):
    by_seed = (a - b) * 100.
    delta = by_seed.mean(0)
    macro = np.stack([by_seed[:, groups == g].mean(1) for g in np.unique(groups)]).mean(0)
    return dict(ade_cm=round(float(macro[:, 0].mean()), 4),
                ade_ci95_cm=paired_ci(delta[:, 0] / 100., groups, clips),
                fde_cm=round(float(macro[:, 1].mean()), 4),
                fde_ci95_cm=paired_ci(delta[:, 1] / 100., groups, clips),
                pooled_ade_cm=round(float(delta[:, 0].mean()), 4),
                seed_ade_delta_cm=np.round(macro[:, 0], 4).tolist(),
                better_gt_1cm=int((delta[:, 0] < -1).sum()),
                worse_gt_1cm=int((delta[:, 0] > 1).sum()),
                site_ade_delta_cm={site: round(float(delta[groups == site, 0].mean()), 4)
                                   for site in np.unique(groups)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("staged", type=Path)
    parser.add_argument("checkpoints", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results/wave98_graph_probe.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    b = load_data(args.staged)
    gd = b["gd"]
    usable = compute_usable_pose_envelope(gd["m_pose"], gd["quality"], gd["bbox_h"]) > 1e-6
    pose = gd["pose_vec_world"] * usable[:, None, None, None]
    _, basis, valid = local_frenet_with_pose(gd["history"], pose, use_pose_backup=True)
    basis, valid = basis.numpy(), valid.numpy()
    blocks, connected, digest = features(args.staged / "pinns_meta", b, basis)
    errors = evaluate(b, args.checkpoints, basis, valid, blocks)
    wave97 = json.loads((ROOT / "results/wave97_context_boundaries.json").read_text())
    masks = {**b["masks"], "low_displacement_lt_0p5m":
             np.linalg.norm(b["hist"][:, -1] - b["hist"][:, 0], axis=-1) < .5,
             "has_two_hop": connected, "no_two_hop": ~connected}
    pairs = (("static_probe", "motion_probe"), ("temporal_probe", "static_probe"),
             ("two_hop_probe", "static_probe"), ("joint_probe", "static_probe"),
             ("joint_probe", "temporal_probe"), ("joint_probe", "two_hop_probe"),
             ("static_probe", "checkpoint"), ("temporal_probe", "checkpoint"),
             ("two_hop_probe", "checkpoint"), ("joint_probe", "checkpoint"))
    report = dict(
        protocol="Same 1,482 PINNS windows, five checkpoints per outer fold, frozen Wave 93 full "
        "model including pose and static star. Three training sites fit residual ridges with equal "
        "site weights, fixed 0.15 L2 effective penalty and training-only standardization. "
        "The backbone's training-site predictions are in-sample. Valid past-pose/motion basis "
        "gates every probe at fit and inference, with reflection parity imposed on local lateral corrections. "
        "The star uses t0 nodes, latest prior displacement velocity and observed coverage. "
        "Temporal features retain the same nodes and use four observed offsets relative to t0, "
        "with paired visibility. Two-hop features use directed type-specific pairs between these "
        "same present neighbors within 3 m, with optional valid relative velocities. "
        "No map used. Negative differences favor the first arm. Fixed-site macro differences, "
        "5000 paired within-site clip bootstrap draws after seed averaging, exploratory cohorts. "
        "Turn is retrospective; explicit=audited physical post-occlusion emergence.",
        seeds=list(SEEDS), source_labels_calib_sha256=digest, pair_radius_m=PAIR_RADIUS_M,
        checkpoint_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in sorted(args.checkpoints.glob("*_full.pt"))},
        basis_valid=int(valid.sum()), clip_count=int(len(np.unique(b["unit"]))), feature_shapes=[[v.shape[1] for v in block] for block in blocks],
        groups={})
    for name, mask in masks.items():
        groups, clips = b["grp"][mask], b["unit"][mask]
        scores = {arm: comparison(values[:, mask], np.zeros_like(values[:, mask]), groups, clips)
                  for arm, values in errors.items()}
        if name in b["masks"]:
            expected = wave97["groups"][name]["models"]["all"]
            for metric in ("ade_cm", "fde_cm"):
                assert abs(scores["checkpoint"][metric] - expected[metric]) <= .0002
        report["groups"][name] = dict(n=int(mask.sum()), n_clips=len(np.unique(clips)),
                                      n_two_hop=int((connected & mask).sum()),
                                      n_valid_basis=int((valid & mask).sum()),
                                      scores=scores, contrasts={
                                          f"{a}_minus_{ref}": comparison(errors[a][:, mask], errors[ref][:, mask],
                                                                         groups, clips)
                                          for a, ref in pairs})
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.output)


if __name__ == "__main__":
    main()
