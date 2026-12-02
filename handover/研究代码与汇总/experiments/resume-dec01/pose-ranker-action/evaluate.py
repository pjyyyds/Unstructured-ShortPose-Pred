"""Window-level kinematic start/stop audit for frozen trajectory selectors."""
import argparse
import os
import hashlib
import io
from itertools import product
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[2] / 'work'
REPO = Path(os.environ.get('SHORTPOSE_REPO', '.')).resolve()
sys.path.insert(0, str(REPO))
from src.models.emergence_maneuver_6slot import compute_action_labels_with_onset

EVENTS = ('start', 'stop')
PHYSICAL = np.array([.6, -.2])
MASK_H = np.ones(5)
MASK_F = np.ones(30)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def eligibility_scores(history, future):
    """Vectorized equivalent to Wave 23 for complete 5+30 trajectories, dt=0.1 s."""
    velocities = np.diff(np.concatenate((history, future), axis=1), axis=1) / .1
    smooth = np.empty_like(velocities)
    smooth[:, 0] = velocities[:, 0]
    smooth[:, 1] = velocities[:, :2].mean(axis=1)
    smooth[:, 2:] = (velocities[:, :-2] + velocities[:, 1:-1] + velocities[:, 2:]) / 3.
    speed = np.hypot(smooth[..., 0], smooth[..., 1])
    ref = speed[:, 1:4].mean(axis=1)
    triplets = np.lib.stride_tricks.sliding_window_view(speed[:, 4:], 3, axis=1)
    scores = np.column_stack([triplets.min(axis=2).max(axis=1), -triplets.max(axis=2).min(axis=1)])
    return np.column_stack([ref <= .2, ref >= .6]), scores


def verify_official(history, future):
    official = [compute_action_labels_with_onset(h, MASK_H, y, MASK_F, dt=.1) for h, y in zip(history, future)]
    yy, valid, onset = [np.stack(v)[:, :2] for v in zip(*official)]
    elig, scores = eligibility_scores(history, future)
    np.testing.assert_array_equal(elig, valid)
    np.testing.assert_array_equal(elig & (scores >= PHYSICAL), yy)
    np.testing.assert_array_equal(yy, onset >= 0)
    return yy, valid, onset


def identifiers(rows):
    return list(zip(rows['clip'].astype(str), rows['person_id'].astype(int), rows['t0'].astype(int)))


def audit_inputs(dataset, rows, yy):
    if dataset == 'beijing_validation':
        with np.load(WORK/'dair-validation-cache/validation-derived.npz') as d:
            for k in ('history','truth','occlusion','actor','site'):
                np.testing.assert_array_equal(rows[k],d[k])
            np.testing.assert_array_equal(rows['clip'], [f'{s}/{c}' for s,c in zip(d['site'],d['seq'])])
        return
    if dataset == 'beijing':
        with zipfile.ZipFile(WORK / 'dair_roadside_third_cohort.zip') as z:
            with np.load(io.BytesIO(z.read('private.npz'))) as data:
                assert json.loads(str(rows['keys_json'])) == json.loads(str(data['keys_json']))
                np.testing.assert_allclose(rows['truth'], data['gt_relative'], atol=1e-7, rtol=0)
        with np.load(HERE.parent / 'o2-transfer/bundle/past.npz') as past:
            np.testing.assert_allclose(rows['history'], past['history'], atol=1e-8, rtol=0)
        return
    idx = identifiers(rows)
    assert len(idx) == len(set(idx)) == (1482 if dataset == 'pinns_full' else 623)
    data = {}
    with zipfile.ZipFile(WORK / 'joint_actions_all.zip') as z:
        for name in sorted(n for n in z.namelist() if n.endswith('/targets.npz')):
            with np.load(io.BytesIO(z.read(name))) as group:
                for key, ref in zip(identifiers(group), group['y_act'][:, :2]):
                    assert key not in data
                    data[key] = ref
    np.testing.assert_array_equal(yy, np.stack([data[k] for k in idx]))
    with np.load(WORK / 'pinns_matched_histories.npz') as history:
        lookup = {k: i for i, k in enumerate(identifiers(history))}
        src = np.array([lookup[k] for k in idx])
        h = history['history_20_xy'][src, -5:]
        np.testing.assert_allclose(h - h[:, -1:], rows['history'], atol=1e-7, rtol=0)
        np.testing.assert_allclose(history['future_30_xy'][src] - h[:, -1:], rows['truth'], atol=8e-7, rtol=0)


def fit_threshold(score, y, valid, event):
    neg = np.sort(score[valid & ~y])[::-1]
    if not len(neg):
        raise ValueError('No source negative windows')
    budget = int(.05 * len(neg))
    return float(max(PHYSICAL[event], np.nextafter(neg[budget], np.inf)))


def count_events(alarm, y, valid):
    pos, neg = valid & y, valid & ~y
    tp, fp = int((alarm & pos).sum()), int((alarm & neg).sum())
    return dict(n=int(valid.sum()), positive=int(pos.sum()), negative=int(neg.sum()), tp=tp, fp=fp,
                recall=tp / int(pos.sum()) if pos.any() else None,
                fpr=fp / int(neg.sum()) if neg.any() else None)


def paired(first, second, mask):
    return {name: int((a & b & mask).sum()) for name, a, b in (
        ('both', first, second), ('motion_quality_only', first, ~second),
        ('pose_only', ~first, second), ('neither', ~first, ~second))}


def bank_coverage(rows):
    """All feasible selected paths: 7 source or 7^4 fold-averaged external paths."""
    bank = rows['candidates']
    if bank.ndim == 4:
        bank = bank[None]
    nf, n, nk, horizon, dim = bank.shape
    assert nf in (1, 4) and nk == 7 and (horizon, dim) == (30, 2)
    combos = np.array(list(product(range(nk), repeat=nf)))
    order = np.arange(nf)
    any_event = []
    for i in range(n):
        paths = bank[order[None], i, combos].mean(axis=1)
        h = np.broadcast_to(rows['history'][i], (len(combos), 5, 2))
        valid, s = eligibility_scores(h, paths)
        choice = (valid & (s >= PHYSICAL)).any(axis=0)
        any_event.append(choice)
    # Direct parity audit on all atomic candidates plus (in Beijing) a nontrivial
    # four-fold average per decision window; other ensembles use the same formula.
    for fold in bank:
        for paths in fold.transpose(1, 0, 2, 3):
            verify_official(rows['history'], paths)
    if nf == 4:
        verify_official(rows['history'], bank[np.arange(4), :, np.arange(4)].mean(axis=0))
    return np.stack(any_event)


def get_scores(rows):
    yy, valid, _ = verify_official(rows['history'], rows['truth'])
    scores = {}
    for k in rows:
        if k.startswith('p_') and rows[k].shape == rows['truth'].shape:
            verify_official(rows['history'], rows[k])
            _, scores[k[2:]] = eligibility_scores(rows['history'], rows[k])
    return yy, valid, scores


def report(rows, dataset, source_cutoffs):
    y, valid, scores = get_scores(rows)
    audit_inputs(dataset, rows, y)
    coverage = bank_coverage(rows)
    cuts = {name: [fit_threshold(s[:, c], y[:, c], valid[:, c], c) for c in range(2)]
            for name, s in scores.items()} if dataset == 'pinns' else source_cutoffs
    assert set(cuts) == set(scores)
    out = {'nominal_dt_s': .1, 'window_count': len(y), 'source_thresholds': cuts, 'groups': {}}
    for group, mask in [('all', np.ones(len(y), bool)), ('core_or_low', rows['core'].astype(bool))]:
        groups = out['groups'][group] = {}
        for c, event in enumerate(EVENTS):
            truth = y[:, c]
            ok = valid[:, c] & mask
            covers = coverage[:, c]
            obj = groups[event] = {'n_windows': int(mask.sum()), 'events_with_any_candidate': int((ok & truth & covers).sum()),
                                   'negative_windows_with_any_candidate': int((ok & ~truth & covers).sum())}
            for mode in ('physical', 'source_5pct'):
                stats, pred = {}, {}
                for name, score in scores.items():
                    threshold = PHYSICAL[c] if mode == 'physical' else cuts[name][c]
                    pred[name] = score[:, c] >= threshold
                    stats[name] = count_events(pred[name], truth, ok)
                obj[mode] = stats
                mq, p = pred['motion_quality'], pred['pose']
                obj[mode + '_paired'] = {label: paired(mq, p, ok & flag)
                                         for label, flag in [('positives', truth), ('negatives', ~truth)]}
    return out, cuts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--validation-only',action='store_true')
    p.add_argument('--input-dir', type=Path, default=HERE.parent / 'pose-ranker/local')
    args = p.parse_args()
    results = {'protocol_sha256': sha(HERE / 'protocol.md'),
               'wave23_action_definition_sha256': sha(REPO / 'src/models/emergence_maneuver_6slot.py'),
               'velocity_smoothing_definition_sha256': sha(REPO / 'src/data/actions.py'),
               'input_sha256': {}, 'score_unit': 'm/s; start score positive, stop score negative'}
    if args.validation_only:
        source = HERE/'results.json'
        cuts = json.loads(source.read_text())['pinns']['source_thresholds']
        directory = args.input_dir.parent/'new-validation/local'
        path = directory/'forecasts.npz'
        with np.load(path) as archive:
            rows = dict(archive)
        rows['core'] = np.linalg.norm(np.diff(rows['history'],axis=1),axis=2).sum(1) < .5
        report_validation, _ = report(rows,'beijing_validation',cuts)
        results['validation_protocol_sha256'] = sha(HERE/'validation47_protocol.md')
        results['beijing_validation'] = report_validation
        results['input_sha256'] = dict(predictions=sha(path),source_cutoffs_archive=sha(source),
                                      cohort=sha(WORK/'dair-validation-cache/validation-derived.npz'))
        (HERE/'validation47.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
        return
    cuts = None
    for dataset in ('pinns', 'beijing', 'pinns_full'):
        path = (args.input_dir.parent / 'core-validation/full_predictions.npz' if dataset == 'pinns_full'
                else args.input_dir / f'{dataset}_predictions.npz')
        results['input_sha256'][dataset] = sha(path)
        with np.load(path, allow_pickle=False) as saved:
            rows = dict(saved)
        results[dataset], cuts = report(rows, dataset, cuts)
        for event, article in results[dataset]['groups']['all'].items():
            print(dataset, event, 'coverage', article['events_with_any_candidate'], 'physical',
                  [article['physical'][k] for k in ('motion_quality', 'pose')], 'source 5%',
                  [article['source_5pct'][k] for k in ('motion_quality', 'pose')], flush=True)
    (HERE / 'results.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
