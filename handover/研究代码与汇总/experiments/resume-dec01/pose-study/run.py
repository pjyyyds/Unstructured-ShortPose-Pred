"""Four-site, five-frame PINNS motion and walking geometry contrast. See protocol.md."""
import argparse
import os
import hashlib
import json
from pathlib import Path

import numpy as np


SEED = 20261201
RIDGE = 0.25
DIR = Path(__file__).resolve().parent
WORK = DIR.parents[2] / 'work'
REPO = Path(os.environ.get('SHORTPOSE_REPO', '.')).resolve()
CHECKSUMS = {
    'pose': 'b493a47536664ddb4fd66603c1bbf6b2c2e33f553520382027b3ae96b53447d0',
    'history': 'caa8f0959f28f2d69a6f16cc9df115ab6222d0b6eb3297edd575615fef81b94c',
    'labels': 'a2a869ed2d7f750caec9fdd22f3cd3b0fe36cc1fbcd70d5175f6b07fb2c2cb2b',
}
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def keys(data):
    return list(zip(data['clip'].tolist(), data['person_id'].tolist(), data['t0'].tolist()))


def loads(args):
    for name, digest in CHECKSUMS.items():
        if sha(getattr(args, name)) != digest:
            raise ValueError(f'Unexpected {name} digest')
    with np.load(args.pose, allow_pickle=False) as p, np.load(args.history, allow_pickle=False) as h:
        ordered = keys(h)
        assert len(ordered) == len(set(ordered)) == 1482 and keys(p) == ordered
        hist = h['history_20_xy'][:, -5:].astype(float)
        assert h['history_20_mask'][:, -5:].all() and p['hist_mask'].all()
        centered = hist - hist[:, -1:]
        np.testing.assert_allclose(centered, p['hist_pos_relative'], rtol=0, atol=1e-9)
        y = h['future_30_xy'].astype(float) - hist[:, -1:]
        pts, boxes = p['hist_kpts'].astype(float), p['hist_bbox'].astype(float)
        metadata = json.loads(p['metadata_json'].item())
        out = (centered, y, pts, boxes, h['site'], h['clip'], ordered, metadata)
    return out


def motion_design(h):
    delta = np.diff(h, axis=1)
    slope = np.einsum('t,ntd->nd', np.arange(-2, 3) / 10., h)
    speed = np.linalg.norm(slope, axis=1)
    forward = slope / np.maximum(speed[:, None], 1e-8)
    forward[speed < .003] = [1., 0.]  # Below 3 cm/s the slope direction is unstable.
    left = np.column_stack([-forward[:, 1], forward[:, 0]])
    frame = np.stack([forward, left], axis=2)
    dloc = delta @ frame
    path = np.linalg.norm(delta, axis=-1).sum(axis=1)
    net = np.linalg.norm(h[:, 0], axis=1)
    return (np.column_stack([dloc.reshape(len(h), -1), speed, path, net,
                             np.divide(net, path, out=np.zeros_like(net), where=path > 1e-8)]),
            frame, slope, path)


def pose_design(pts, boxes):
    conf = np.clip(pts[..., 2], 0, 1)
    uv = pts[..., :2] / np.maximum(boxes[..., 3:4, None], 1.)
    joint_ok = (conf >= .3) & (boxes[..., 3:4] > 0)
    geometry, flags = [], []

    def add(v, joints):
        valid = joint_ok[:, :, joints].all(axis=-1)
        geometry.append(np.where(valid, v, 0.))
        flags.append(valid)

    def dist(a, b):
        return np.linalg.norm(uv[:, :, a] - uv[:, :, b], axis=-1)

    for a, b in [(15, 16), (13, 14), (11, 12), (11, 15), (12, 16), (5, 6)]:
        add(dist(a, b), [a, b])
    for hip, knee, ankle in [(11, 13, 15), (12, 14, 16)]:
        a, b = uv[:, :, hip] - uv[:, :, knee], uv[:, :, ankle] - uv[:, :, knee]
        cosine = (a * b).sum(axis=-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-8)
        add(cosine, [hip, knee, ankle])
    for dim in range(2):
        add(uv[:, :, 15, dim] - uv[:, :, 16, dim], [15, 16])
    values, valid = np.stack(geometry, axis=-1), np.stack(flags, axis=-1)
    count = valid.sum(axis=1)
    mean = values.sum(axis=1) / np.maximum(count, 1)
    last = values[:, -1]
    change = (values[:, -1] - values[:, 0]) * (valid[:, -1] & valid[:, 0])
    valid_pair = valid[:, 1:] & valid[:, :-1]
    variation = (np.abs(np.diff(values, axis=1)) * valid_pair).sum(axis=1) / np.maximum(valid_pair.sum(axis=1), 1)
    reliability = conf.mean(axis=(1, 2))
    visibility = np.column_stack([conf.mean(axis=(1, 2)), conf[:, -1].mean(axis=-1),
                                  boxes[..., 3].mean(axis=1), boxes[:, -1, 3],
                                  count / 5, valid[:, -1], valid[:, 0] & valid[:, -1],
                                  valid_pair.mean(axis=1)])
    return visibility, np.column_stack([mean, last, change, variation]), reliability


def shuffled(clip, reliability, rng):
    indices = np.arange(len(clip))
    for c in np.unique(clip):
        rows = np.flatnonzero(clip == c)
        order = rows[np.argsort(reliability[rows], kind='stable')]
        for group in np.array_split(order, max(1, len(rows) // 8)):
            if len(group) > 1:
                indices[group] = np.roll(group, rng.integers(1, len(group)))
    return indices


def fit_predict(xtrain, ytrain, xeval, sites):
    w = np.zeros(len(sites))
    for s in np.unique(sites):
        rows = sites == s
        w[rows] = 1. / (rows.sum() * len(np.unique(sites)))
    mean = w @ xtrain
    centered = xtrain - mean
    scale = np.sqrt(w @ (centered ** 2))
    scale[scale < 1e-8] = 1.
    x = centered / scale
    avg = w @ ytrain
    param = np.linalg.solve(x.T @ (w[:, None] * x) + RIDGE * np.eye(x.shape[1]),
                            x.T @ (w[:, None] * (ytrain - avg)))
    return avg + (xeval - mean) / scale @ param


def bootstrap(d, site, clip, mask):
    """Within-site resampling of complete represented clips, conditional on the selected subgroup."""
    rng = np.random.default_rng(SEED)
    n_draws = 10000
    sums, counts = np.zeros(n_draws), np.zeros(n_draws)
    by_site = []
    for s in np.unique(site[mask]):
        rows = mask & (site == s)
        clips = np.unique(clip[rows])
        sums_by_clip = np.array([d[rows & (clip == c)].sum() for c in clips])
        ns = np.array([(rows & (clip == c)).sum() for c in clips])
        picks = rng.integers(len(clips), size=(n_draws, len(clips)))
        total, n = sums_by_clip[picks].sum(axis=1), ns[picks].sum(axis=1)
        sums += total
        counts += n
        by_site.append(total / n)
    return {'mean_delta_m': d[mask].mean(), 'percentile95_m': np.quantile(sums / counts, [.025, .975]).tolist(),
            'equal_site_delta_m': np.mean([d[mask & (site == s)].mean() for s in np.unique(site[mask])]),
            'equal_site_percentile95_m': np.quantile(np.mean(by_site, axis=0), [.025, .975]).tolist()}


def run(args):
    h, y, pts, boxes, site, clip, identifiers, meta = loads(args)
    motion, frame, slope, distance = motion_design(h)
    quality, geom, reliability = pose_design(pts, boxes)
    assert all(np.isfinite(v).all() for v in [motion, quality, geom, y])
    label = json.loads(args.labels.read_text())['labels']
    cat = np.array([label.get(f'{c}:{p}:{t}', '') for c, p, t in identifiers])
    emergence = np.isin(cat, ['veh', 'pers', 'static'])
    core = emergence & (distance < .5)
    assert [emergence.sum(), core.sum()] == [118, 74]
    steps = np.arange(1., 31.)
    basis = np.column_stack([steps / 30, (steps / 30) ** 2])
    pinv = np.linalg.pinv(basis)
    anchor = slope[:, None, :] * steps[None, :, None]
    preds = {'last_two_cv': (h[:, -1:] - h[:, -2:-1]) * steps[None, :, None], 'five_point_cv': anchor}
    arms = ['motion', 'quality', 'geometry', 'permuted_geometry']
    for arm in arms:
        preds[arm] = np.full_like(y, np.nan)
    xq = np.column_stack([motion, quality])
    xg = np.column_stack([xq, geom])
    folds = {}
    for held in np.unique(site):
        train, test = site != held, site == held
        assert not set(clip[train]) & set(clip[test])
        residuals = (y[train] - anchor[train]) @ frame[train]
        coef = (pinv @ residuals).reshape(train.sum(), -1)
        rng = np.random.default_rng(SEED)
        donors = shuffled(clip[train], reliability[train], rng)
        mixed = np.column_stack([xq[train], geom[train][donors]])
        folds[held] = {'train_n': int(train.sum()), 'test_n': int(test.sum()),
                       'same_window_donors': int((donors == np.arange(len(donors))).sum())}
        for arm, source, target in [('motion', motion[train], motion[test]),
                                    ('quality', xq[train], xq[test]), ('geometry', xg[train], xg[test]),
                                    ('permuted_geometry', mixed, xg[test])]:
            fit = fit_predict(source, coef, target, site[train]).reshape(test.sum(), 2, 2)
            preds[arm][test] = anchor[test] + (basis @ fit) @ frame[test].transpose(0, 2, 1)
    assert all(np.isfinite(v).all() for v in preds.values())
    errors = {k: np.linalg.norm(v - y, axis=-1) for k, v in preds.items()}
    metrics = {}
    contrasts = {}
    masks = {'all': np.ones(len(h), bool), 'emergence': emergence, 'core': core}
    for name, mask in masks.items():
        def summarize(m):
            return {'n': int(m.sum()), 'clips': len(set(clip[m])),
                    'metrics': {k: {'ade_m': v[m].mean(), 'fde_m': v[m, -1].mean()} for k, v in errors.items()}}
        rep = summarize(mask)
        rep['per_site'] = {s: summarize(mask & (site == s)) for s in np.unique(site[mask])}
        rep['equal_site_metrics'] = {k: {metric: np.mean([v['metrics'][k][metric] for v in rep['per_site'].values()])
                                         for metric in ['ade_m', 'fde_m']} for k in errors}
        metrics[name] = rep
        contrasts[name] = {f'geometry_minus_{baseline}': bootstrap((errors['geometry'] - errors[baseline]).mean(axis=1),
                                                                   site, clip, mask)
                           for baseline in ['motion', 'quality', 'permuted_geometry', 'five_point_cv', 'last_two_cv']}
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / 'predictions.npz', clip=clip, site=site, person_id=[v[1] for v in identifiers],
                        t0=[v[2] for v in identifiers], core=core, emergence=emergence, **preds)
    output = dict(protocol_sha256=sha(DIR/'protocol.md'), script_sha256=sha(Path(__file__)),
                  predictions_sha256=sha(args.out/'predictions.npz'), input_sha256=CHECKSUMS,
                  numpy=np.__version__, cache_source=meta['source'], frame_mapping=meta['frame_mapping'],
                  feature_counts={'motion': motion.shape[1], 'motion_quality': xq.shape[1],
                                  'motion_quality_geometry': xg.shape[1]}, ridge=RIDGE, seed=SEED,
                  folds=folds, metrics=metrics, paired_ade=contrasts)
    (args.out/'results.json').write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')
    for name, rep in metrics.items():
        print(name, rep['n'], {k: round(v['ade_m'], 5) for k, v in rep['metrics'].items()})
        print(contrasts[name]['geometry_minus_motion'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pose', type=Path, default=WORK/'loso_artifacts/pose.npz')
    parser.add_argument('--history', type=Path, default=WORK/'pinns_matched_histories.npz')
    parser.add_argument('--labels', type=Path, default=REPO/'data/annotations/pinns_explicit_241_visual_audit.json')
    parser.add_argument('--out', type=Path, default=DIR)
    run(parser.parse_args())
