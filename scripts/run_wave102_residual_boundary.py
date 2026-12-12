"""Reconstruct Wave 101 paired errors and audit the limits of Slot 0 correction.

Usage: PYTHONPATH=.:../pydeps python scripts/run_wave102_residual_boundary.py STAGED CHECKPOINTS
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.run_wave93_observation_boundary import (
    ROOT, SEEDS, _fwd_rimm, load_data, load_model, paired_ci, pose_stats, summarize,
)
from scripts.run_wave97_context_boundaries import group_difference, strata
from scripts.run_wave100_inference_switches import zero_correction
from scripts.run_wave101_kinematics_vs_correction import contrast


def motion_features(history, dt):
    """Summarize the first and last two velocity intervals of the observed history."""
    velocity = np.diff(history, axis=1) / dt[..., None]
    early = velocity[:, :2].mean(1)
    late = velocity[:, -2:].mean(1)
    early_speed = np.linalg.norm(early, axis=1)
    late_speed = np.linalg.norm(late, axis=1)
    span = (dt[:, :2].sum(1) + dt[:, -2:].sum(1)) / 2
    cross = early[:, 0] * late[:, 1] - early[:, 1] * late[:, 0]
    dot = (early * late).sum(1)
    reliable_heading = (early_speed >= .25) & (late_speed >= .25)
    return {
        'speed_mps': late_speed,
        'net_displacement_m': np.linalg.norm(history[:, -1] - history[:, 0], axis=1),
        'speed_change_mps2': (late_speed - early_speed) / span,
        'turn_degrees': np.where(reliable_heading, np.degrees(np.arctan2(abs(cross), dot)), np.nan),
    }


def observed_features(gd, stats):
    features = motion_features(gd['history'].numpy(), gd['obs_dt'].numpy())
    features['joint_fraction'] = gd['quality'][:, 0].numpy()
    features['upper_quality'] = stats['q_upper'].numpy()
    features['lower_quality'] = stats['q_lower'].numpy()
    edges = gd['edges'].numpy().astype(float)
    valid = gd['nbr_mask'].numpy() > .5
    car = gd['is_car'].numpy() > .5
    displacement, relative_velocity = edges[:, :, :2], edges[:, :, 2:4]
    distance = np.linalg.norm(displacement, axis=2)
    closing = -(displacement * relative_velocity).sum(2) / distance.clip(min=1e-4)
    for name, mask in [('person', valid & ~car), ('car', valid & car)]:
        features[f'{name}_distance_m'] = np.where(mask, distance, np.inf).min(1)
        projected = np.where(mask & (closing > 0), distance / closing.clip(min=1e-6), np.inf)
        features[f'{name}_radial_ttc_s'] = projected.min(1)
    return features


def error_classes(delta):
    return {'improved': delta < -.01, 'worsened': delta > .01, 'neutral': abs(delta) <= .01}


def bins(x, cuts):
    """Intervals are left-closed except missing values, which require a separate mask."""
    for lo, hi in zip([-np.inf, *cuts], [*cuts, np.inf]):
        yield f'[{lo:g},{hi:g})', (x >= lo) & (x < hi)


def describe(mask, delta, site, clip, per_seed=None):
    if not mask.any():
        return {'n': 0}
    values, sites, clips = delta[mask], site[mask], clip[mask]
    site_mean = {s: float(values[sites == s].mean()) for s in np.unique(sites)}
    row = dict(n=int(mask.sum()), clips=len(set(clips)),
               pooled_cm=round(float(values.mean()) * 100, 4),
               macro_cm=round(float(np.mean(list(site_mean.values()))) * 100, 4),
               pooled_ci95_cm=paired_ci(values, np.zeros(len(sites)), clips),
               macro_ci95_cm=paired_ci(values, sites, clips),
               counts={k: int(v.sum()) for k, v in error_classes(values).items()},
               sites={s: dict(n=int((sites == s).sum()), clips=len(set(clips[sites == s])),
                              cm=round(d * 100, 4),
                              ci95_cm=paired_ci(values[sites == s], sites[sites == s], clips[sites == s]))
                      for s, d in site_mean.items()})
    if per_seed is not None:
        seed_delta = per_seed[:, mask]
        row['macro_seed_cm'] = np.round(100 * np.stack([
            seed_delta[:, sites == s].mean(1) for s in site_mean
        ]).mean(0), 4).tolist()
        row['all_seeds_improved'] = int((seed_delta < -.01).all(0).sum())
        row['all_seeds_worsened'] = int((seed_delta > .01).all(0).sum())
        row['both_improved_and_worsened_across_seeds'] = int(
            ((seed_delta < -.01).any(0) & (seed_delta > .01).any(0)).sum())
    return row


def feature_rows(features, context, size, basis):
    thresholds = {
        'speed_mps': [.25, .75, 1.5],
        'net_displacement_m': [.1, .3, .6],
        'speed_change_mps2': [-1., 1.],
        'turn_degrees': [15., 35., 90.],
        'joint_fraction': [.5, .8],
        'upper_quality': [.01, .5],
        'lower_quality': [.01, .5],
        'person_distance_m': [2., 5.],
        'car_distance_m': [2., 5.],
        'person_radial_ttc_s': [2., 4.],
        'car_radial_ttc_s': [2., 4.],
        'correction_mean_path_m': [.01, .05, .15, .30],
    }
    features = {**features, 'correction_mean_path_m': size.mean(0)}
    result = {}
    for key, cuts in thresholds.items():
        rows = dict(bins(features[key], cuts))
        missing = ~np.isfinite(features[key])
        if missing.any():
            rows['unavailable_or_no_closing' if 'ttc' in key else 'unavailable'] = missing
        result[key] = rows
    result['agent_types'] = {k: context[k] for k in ('none', 'people_only', 'car_only', 'both')}
    result['motion_basis'] = {'available': basis, 'missing': ~basis}
    return result



def within_clip_difference(delta, a, b, site, clip, draws=5000):
    """Give clips containing both cohorts equal weight, preserving each site's clip count."""
    rng = np.random.default_rng(102)
    samples, observed_means, site_means, shared = [], [], {}, []
    for name in np.unique(site):
        local = site == name
        common = np.intersect1d(clip[local & a], clip[local & b])
        if not len(common):
            continue
        diffs = np.array([delta[a & (clip == c)].mean() - delta[b & (clip == c)].mean()
                          for c in common])
        shared.extend(common)
        observed_means.append(diffs.mean())
        site_means[name] = dict(clips=len(common), delta_cm=round(100 * float(observed_means[-1]), 4))
        idx = rng.integers(len(common), size=(draws, len(common)))
        samples.append(diffs[idx].mean(1))
    if not samples:
        return {'shared_clips': 0}
    use = np.isin(clip, shared)
    return dict(shared_clips=len(shared), n_a=int((use & a).sum()), n_b=int((use & b).sum()),
                sites=site_means, delta_a_minus_delta_b_cm=round(
                    100 * float(np.mean(observed_means)), 4),
                ci95_cm=np.round(100 * np.quantile(np.mean(samples, 0), [.025, .975]), 4).tolist())


def site_deletion(delta, site, clip):
    """Sensitivity of the pooled and equal-site means to omitting one observed site."""
    return {name: describe(site != name, delta, site, clip) for name in np.unique(site)}


def fixed_rules(features, size, basis):
    """Physical thresholds chosen before inference. True means apply the correction."""
    speed = features['speed_mps']
    quality = features['joint_fraction']
    # The motion and quality rules need no full pass. Magnitude rules use each model's
    # own proposed change, rather than requiring all five checkpoints online.
    return {
        'always_correct': np.ones_like(size, dtype=bool),
        'never_correct': np.zeros_like(size, dtype=bool),
        'skip_invalid_basis': basis,
        'skip_slow_below_0p25mps': np.broadcast_to(speed >= .25, size.shape),
        'skip_low_pose_below_0p5': np.broadcast_to(quality >= .5, size.shape),
        'skip_large_change_above_0p30m': size <= .30,
        'skip_tiny_change_below_0p01m': size >= .01,
    }


@torch.inference_mode()
def paired_predictions(b, checkpoints, stats):
    gd, groups = b['gd'], b['grp']
    shape = (len(SEEDS), len(groups))
    errors = {k: np.full((*shape, 30), np.nan) for k in ('full', 'no_residual')}
    size = np.full(shape, np.nan)
    basis = np.empty(shape, bool)
    for site in np.unique(groups):
        ids = np.flatnonzero(groups == site)
        ix = torch.from_numpy(ids)
        for j, seed in enumerate(SEEDS):
            net = load_model(checkpoints / f'{seed}_{site}_full.pt', True)
            full = _fwd_rimm(net, gd, stats, b['jac'], ix)
            hook = net.register_forward_pre_hook(zero_correction, with_kwargs=True)
            try:
                off = _fwd_rimm(net, gd, stats, b['jac'], ix)
            finally:
                hook.remove()
            np.testing.assert_array_equal(off['valid'], full['valid'])
            basis[j, ids] = off['valid'].numpy()
            paths = {k: v['paths'][:, 0].numpy() for k, v in [('full', full), ('no_residual', off)]}
            size[j, ids] = np.linalg.norm(paths['full'] - paths['no_residual'], axis=-1).mean(1)
            for name, path in paths.items():
                errors[name][j, ids] = np.linalg.norm(path - b['truth'][ids], axis=-1)
    assert np.isfinite(size).all() and all(np.isfinite(value).all() for value in errors.values())
    assert np.all(size[~basis] == 0)
    np.testing.assert_array_equal(basis, np.broadcast_to(basis[0], shape))
    return errors, size, basis


def run(staged, checkpoints):
    b = load_data(staged)
    site = b['grp']
    clip = np.array([f'{s}/{u}' for s, u in zip(site, b['unit'])])
    stats = pose_stats(b['gd'], b['kpts'], b['bbox'])
    features = observed_features(b['gd'], stats)
    errors, size, basis = paired_predictions(b, checkpoints, stats)
    step_delta = errors['full'] - errors['no_residual']
    paired = step_delta.mean(2)
    delta = paired.mean(0)
    wave101 = json.loads((ROOT / 'results/wave101_kinematics_vs_correction.json').read_text())
    for name, mask in b['masks'].items():
        original = wave101['groups'][name]
        for key, value in errors.items():
            avg = value.mean(0)
            actual = summarize(np.stack([avg.mean(1), avg[:, -1]], axis=-1), mask, site)
            assert all(actual[k] == original['models'][key][k] for k in actual), (name, key)
        actual = contrast(step_delta[:, mask], site[mask], b['unit'][mask])
        assert actual == original['contrasts']['full_minus_no_residual'], name
    all_windows = np.ones(len(site), bool)
    cohorts = error_classes(delta)
    assert [int(cohorts[k].sum()) for k in ('improved', 'worsened', 'neutral')] == [701, 430, 351]
    overall = describe(all_windows, delta, site, clip, paired)
    assert np.all(abs(paired) <= size + 1e-7), 'Triangle inequality on paired ADE'
    rows = feature_rows(features, strata(b['gd']), size, basis[0])
    for key, group in rows.items():
        assert np.all(np.stack(list(group.values())).sum(0) == 1), key
    by_outcome = {}
    for name, mask in cohorts.items():
        feature_summary = {}
        for key, values in {**features, 'correction_mean_path_m': size.mean(0)}.items():
            selected = values[mask & np.isfinite(values)]
            feature_summary[key] = dict(
                finite_n=len(selected),
                median=float(np.median(selected)) if len(selected) else None,
                q25_q75=np.quantile(selected, [.25, .75]).tolist() if len(selected) else None)
        row = describe(mask, delta, site, clip, paired)
        row['feature_summary'] = feature_summary
        row['median_delta_cm'] = round(float(np.median(delta[mask])) * 100, 4)
        row['sum_delta_window_cm'] = round(float(delta[mask].sum()) * 100, 4)
        by_outcome[name] = row
    comparisons = {}
    for key, first, second in [
        ('speed_mps', '[-inf,0.25)', '[0.75,1.5)'),
        ('joint_fraction', '[-inf,0.5)', '[0.8,inf)'),
        ('agent_types', 'none', 'people_only'),
        ('correction_mean_path_m', '[0.3,inf)', '[0.05,0.15)'),
        ('turn_degrees', '[35,90)', '[-inf,15)'),
        ('speed_change_mps2', '[1,inf)', '[-1,1)'),
    ]:
        a, b0 = rows[key][first], rows[key][second]
        if a.any() and b0.any():
            comparisons[key] = dict(
                first=first, second=second,
                pooled=group_difference(paired[:, :, None], a, b0, clip),
                within_shared_clips=within_clip_difference(delta, a, b0, site, clip))
    policies = {}
    for key, use_correction in fixed_rules(features, size, basis).items():
        vs_full = np.where(use_correction, 0, -paired)
        vs_off = np.where(use_correction, paired, 0)
        disabled = ~use_correction
        policies[key] = dict(
            disabled_all_seeds=int(disabled.all(0).sum()),
            disabled_any_seed=int(disabled.any(0).sum()),
            matches_full_or_nores_by_seed='Per-seed hard switch',
            vs_always_correct=describe(all_windows, vs_full.mean(0), site, clip, vs_full),
            vs_never_correct=describe(all_windows, vs_off.mean(0), site, clip, vs_off))
    return dict(
        protocol='PINNS Wave 93, 4 held-out sites, 5 matched seeds, full vs Slot 0 residual scale zero. '
                 'Three-second ADE across 30 steps then 5 seeds. Negative means correction helped. '
                 'Wave 101 full and zero-residual scores and their paired contrast replay exactly in each of the 5 cohorts. '
                 'Outcome bins use strict +/-1 cm and are retrospective. '
                 'Feature bins and fixed rules use observations at or before time zero, or the proposed change. '
                 'Thresholds fixed before inference in this audit. Policy comparisons are exploratory and share '
                 'the Wave 101 sites. No classifier was trained on cross-fold predictions. '
                 'Intervals use 5000 paired clip resamples conditional on the observed sites, without '
                 'multiplicity adjustment or unobserved-site uncertainty. Subgroup intervals can be weak where '
                 'few independent clips contribute. Pose detection scores are visibility/quality proxies. '
                 'Radial TTC is observed range divided by radial closing speed, assuming constant closing speed.',
        seeds=list(SEEDS), all_windows=overall, by_outcome=by_outcome,
        delete_one_site_sensitivity=site_deletion(delta, site, clip),
        feature_groups={key: {name: describe(mask, delta, site, clip, paired)
                              for name, mask in group.items()} for key, group in rows.items()},
        exploratory_group_differences=comparisons, fixed_policies=policies,
        oracle_using_future_error_vs_always_correct=describe(
            all_windows, -np.maximum(delta, 0), site, clip))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('staged', type=Path)
    parser.add_argument('checkpoints', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = run(args.staged, args.checkpoints)
    dest = ROOT / 'results/wave102_residual_boundary.json'
    tmp = dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, allow_nan=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(dest)
    print(json.dumps({k: result[k] for k in ('all_windows', 'exploratory_group_differences')}, indent=2))
