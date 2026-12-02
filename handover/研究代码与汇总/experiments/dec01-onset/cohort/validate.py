"""Verify the exported cohort against source action logic and archived decision keys."""
from collections import defaultdict
import json

import numpy as np

from collect import OUT, W, hashfile
from src.data.actions import compute_action_labels, _estimate_causal_velocities, _first_sustained_run


def main():
    path = OUT / 'cohort-uniform.npz'
    with np.load(path, allow_pickle=False) as src:
        values = {key: src[key] for key in src}
    clip, actor, ticks = (values[k] for k in ('clip', 'person_id', 't0'))
    keys = list(zip(clip, actor, ticks))
    assert len(set(keys)) == len(keys)
    assert hashfile(path) == json.loads((OUT / 'uniform-provenance.json').read_text())['cohort_sha256']
    assert (values['history'][:, -1] == 0).all() and (values['bbox'][:, :, 2:] > 0).all()
    no_offset = ~values['ambiguous_frame_origin']
    np.testing.assert_array_equal(values['joints'][no_offset], values['joints_plus_one'][no_offset])
    assert all(np.isfinite(values[k]).all() for k in ('history', 'truth', 'bbox', 'joints', 'joints_plus_one'))
    assert all((values[k][..., 2].max(axis=(1, 2)) > 0).all() for k in ('joints', 'joints_plus_one'))
    for i, (h, y) in enumerate(zip(values['history'], values['truth'])):
        action, valid = compute_action_labels(h, np.ones(5), y, np.ones(30))
        _, _, speeds = _estimate_causal_velocities(np.concatenate([h, y]), np.ones(35, bool))
        standing = speeds[2:5].mean() <= .2
        start = _first_sustained_run(speeds[5:] >= .6) if standing else -1
        delay = start + 1 if start >= 0 else -1
        assert bool(standing) == values['eligible'][i]
        assert valid == 1 and bool(action[0]) == values['is_start'][i]
        assert delay == values['delay_ticks'][i]
        assert (-1 if delay < 0 else ticks[i]+delay) == values['event_tick'][i]
    with np.load(W / 'pinns_matched_histories.npz') as old:
        archive_keys = set(zip(old['clip'], old['person_id'], old['t0']))
    archive_times = defaultdict(list)
    for c, p, t in archive_keys:
        archive_times[c, p].append(t)
    for i, (c, p, t) in enumerate(keys):
        assert ((c,p,t) in archive_keys) == values['mask_legacy'][i]
        assert any(abs(t-other) < 35 for other in archive_times[c,p]) == values['legacy_overlap'][i]
    minimum_spacing = {}
    for mask in ('mask_first_stationary', 'mask_case'):
        grouped = defaultdict(list)
        for i in np.flatnonzero(values[mask]):
            grouped[clip[i], actor[i]].append(ticks[i])
        gaps = [int(delta) for times in grouped.values() for delta in np.diff(sorted(times))]
        assert min(gaps) >= 35
        minimum_spacing[mask] = min(gaps)
    physical = values['mask_visual']
    people = np.array([str(c)+':'+str(p) for c, p in zip(clip, actor)])
    assert len(set(people[physical])) == int(physical.sum()) == 118
    assert (values['is_first_sampled_window'][physical]).all()
    assert np.count_nonzero(physical & values['is_start']) == np.count_nonzero(physical & values['eligible']) == 1
    with np.load(OUT / 'cohort.npz') as mixed:
        mixed_drift = np.linalg.norm(values['joints'][..., :2] - mixed['joints'][..., :2], axis=-1)
    phase_drift = np.linalg.norm((values['joints'] - values['joints_plus_one'])[~no_offset, ..., :2], axis=-1)
    report = {
        'cohort_sha256': hashfile(path), 'rows_checked': len(keys),
        'official_action_eligibility_delay_mismatches': 0,
        'archived_exact_or_overlap_flag_mismatches': 0,
        'within_person_minimum_t0_spacing_ticks': minimum_spacing,
        'nonfinite_metric_or_pose_values': 0,
        'mixed_vs_uniform_joint_error_px_median_p95': np.percentile(mixed_drift,[50,95]).tolist(),
        'mixed_vs_uniform_joint_error_px_fraction_above_5': float(np.mean(mixed_drift>5)),
        'three_clip_image_offset_joint_error_px_median_p95': np.percentile(phase_drift,[50,95]).tolist(),
    }
    (OUT/'verification.json').write_text(json.dumps(report, indent=2)+'\n')
    print(report)


if __name__ == '__main__':
    main()
