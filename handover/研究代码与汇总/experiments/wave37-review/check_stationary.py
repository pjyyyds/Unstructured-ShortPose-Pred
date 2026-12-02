"""Recompute the Wave 37 PINNS standing counts and distances from window coordinates."""

import argparse
import os
import json
import subprocess
from pathlib import Path

import numpy as np


workspace = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--histories', type=Path, default=workspace / 'work/pinns_matched_histories.npz')
parser.add_argument('--repo', type=Path, default=Path(os.environ.get('SHORTPOSE_REPO', '.')).resolve())
args = parser.parse_args()

labels_file = '92beed9:data/annotations/pinns_explicit_241_visual_audit.json'
labels = json.loads(subprocess.check_output(['git', '-C', str(args.repo), 'show', labels_file]))['labels']
with np.load(args.histories, allow_pickle=False) as data:
    keys = [f'{clip}:{pid}:{t}' for clip, pid, t in zip(data['clip'], data['person_id'], data['t0'])]
    history = data['history_20_xy'][:, -5:].astype(float)
    future = data['future_30_xy'].astype(float)
    assert data['history_20_mask'][:, -5:].all()

assert len(set(keys)) == len(keys) == 1482 and set(labels) <= set(keys)
emergence = np.array([labels.get(key) in {'veh', 'pers', 'static'} for key in keys])
observed_steps = np.linalg.norm(np.diff(history, axis=1), axis=-1)
core = emergence & (observed_steps.sum(axis=1) < 0.5)
distance = np.linalg.norm(future - history[:, -1:], axis=-1)
standing = distance.max(axis=1) < 0.25
moving = core & ~standing
assert emergence.sum() == 118 and core.sum() == 74 and standing.sum() == 114
assert (core & standing).sum() == 1 and moving.sum() == 73

for name, mask in [('core', core), ('core excluding standing', moving)]:
    print(f'{name} ({mask.sum()} windows), distances in metres')
    print(f'  Mean distance at 3 seconds: {distance[mask, -1].mean():.6f}')
    print(f'  Mean distance over all 30 future frames: {distance[mask].mean():.6f}')
    print(f'  Mean maximum distance: {distance[mask].max(axis=1).mean():.6f}')
cv_mean = (observed_steps[core, -1:] * np.arange(1, 31)).mean()
print(f'Standing windows in core: {(core & standing).sum()}/{core.sum()}')
print(f'Core CV mean predicted distance over the 30 future frames: {cv_mean:.6f} m')
np.testing.assert_allclose([distance[moving, -1].mean(), cv_mean], [2.357741, 1.112845], atol=1e-6, rtol=0)
