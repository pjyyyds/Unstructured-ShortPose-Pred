"""Independently recompute the six sets of saved prediction errors and 12 archived CV baselines."""
import argparse
import os
import json
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out', type=Path, default=root)
parser.add_argument('--history', type=Path, default=root.parents[2] / 'work/pinns_matched_histories.npz')
parser.add_argument('--archive', type=Path, default=Path(os.environ.get('SHORTPOSE_REPO', '.')).resolve() / 'results/wave37_pose_trust_same_predictor_5seed_verified.json')
args = parser.parse_args()
results = json.loads((args.out/'results.json').read_text())
previous = json.loads(args.archive.read_text())['pinns_4site_loso_same_predictor']['strata']
with np.load(args.history, allow_pickle=False) as h, np.load(args.out/'predictions.npz', allow_pickle=False) as pred:
    for field in ['clip', 'person_id', 't0', 'site']:
        np.testing.assert_array_equal(h[field], pred[field])
    for group, mask, old_key in [
        ('all', np.ones(len(h['clip']), bool), 'all_1482'),
        ('core', pred['core'], 'core_explicit_short_phys_lt0p5m'),
        ('emergence', pred['emergence'], 'explicit_phys_emergence_118')
    ]:
        for name, values in results['metrics'][group]['metrics'].items():
            absolute_xy = pred[name][mask] + h['history_20_xy'][mask, -1:, :]
            errors = np.sqrt(((absolute_xy - h['future_30_xy'][mask])**2).sum(axis=2))
            np.testing.assert_allclose([errors.mean(), errors[:, -1].mean()], [values['ade_m'], values['fde_m']], atol=1e-12, rtol=0)
        for new, old in [('metrics', 'models_pooled_window_weighted'), ('equal_site_metrics','models_group_equal')]:
            cv = results['metrics'][group][new]['last_two_cv']
            ref = previous[old_key][old]['Last2_CV']
            np.testing.assert_allclose([cv['ade_m'], cv['fde_m']], [ref['ade1_full_m'], ref['fde1_full_m']], atol=1e-9, rtol=0)
print('Verified 36 absolute-coordinate ADE/FDE values and 12 archived Wave 37 CV metrics.')
