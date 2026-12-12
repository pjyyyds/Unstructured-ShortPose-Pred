"""Matched inference-only sensitivity of the Wave 93 direct Slot 0 predictor."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.run_wave93_observation_boundary import (
    ROOT, SEEDS, _fwd_rimm, load_data, load_model, pose_stats, summarize,
)
from scripts.run_wave97_context_boundaries import deltas


def zero_correction(module, args, kwargs):
    return args, dict(kwargs, slot0_res_scale=0.0)


@torch.inference_mode()
def run(staged, checkpoints):
    b = load_data(staged)
    gd, groups = b['gd'], b['grp']
    stats = pose_stats(gd, b['kpts'], b['bbox'])
    modes = ('full', 'no_residual', 'no_ray_gain', 'no_pose_cutoff')
    errors = {k: np.full((len(SEEDS), len(groups), 2), np.nan) for k in modes}
    configs = {}
    for j, seed in enumerate(SEEDS):
        for site in np.unique(groups):
            ids = np.flatnonzero(groups == site)
            net = load_model(checkpoints / f'{seed}_{site}_full.pt', True)
            assert configs.setdefault(site, net.rimm_cfg) == net.rimm_cfg
            for k in modes:
                net.use_ray_aniso_gain = k != 'no_ray_gain'
                net.use_usable_shutoff = k != 'no_pose_cutoff'
                handle = (net.register_forward_pre_hook(zero_correction, with_kwargs=True)
                          if k == 'no_residual' else None)
                try:
                    out = _fwd_rimm(net, gd, stats, b['jac'], torch.from_numpy(ids))
                finally:
                    if handle is not None:
                        handle.remove()
                pred = out['paths'][:, 0].numpy()
                d = np.linalg.norm(pred - b['truth'][ids], axis=-1)
                errors[k][j, ids] = np.stack((d.mean(1), d[:, -1]), -1)
    assert all(np.isfinite(d).all() for d in errors.values())
    ref = json.loads((ROOT/'results/wave97_context_boundaries.json').read_text())['groups']
    controls = json.loads((ROOT/'results/wave93_observation_boundary.json').read_text())['spatial']['bottom']['0']
    report = dict(seeds=list(SEEDS), anchor_by_site=configs, groups={}, protocol=(
        'PINNS, five observations, 3 seconds. Same Wave 93 full checkpoints, four held-out sites. '
        'Change one inference switch at a time. No retraining. No residual retains the basis, anchor, '
        'direction constraints and fallback logic. No ray gain uses identity in both input and output. '
        'No pose cutoff removes the usability envelope, retaining learned quality gates and pose mask. '
        'Switch effects overlap and cannot be summed. Full minus ablation, negative favors full. '
        'Site-equal ADE in cm, paired 5000 clip resamples within fixed sites. Also reports pooled ADE. '
        'Exploratory overlapping subgroups. Turn status defined retrospectively.'))
    for name, mask in b['masks'].items():
        scores = {k: summarize(e.mean(0), mask, groups) for k, e in errors.items()}
        assert scores['full'] == ref[name]['models']['all']
        assert scores['no_pose_cutoff']['ade_cm'] == controls[name]['disable_quality_cutoff']['ade_cm']
        report['groups'][name] = dict(n=int(mask.sum()), clips=len(set(b['unit'][mask])),
            site_counts={s: int(np.sum(mask & (groups == s))) for s in np.unique(groups)},
            models=scores, full_minus_ablation={
                k: deltas(errors['full'], errors[k], mask, groups, b['unit']) for k in modes[1:]})
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('staged', type=Path)
    parser.add_argument('checkpoints', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = run(args.staged, args.checkpoints)
    target = ROOT/'results/wave100_inference_switches.json'
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    for k, row in report['groups'].items():
        print(k, [(m, v['ade_cm'], v['pooled_ade_cm'], v['ci95_cm'])
                  for m, v in row['full_minus_ablation'].items()])
