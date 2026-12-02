"""Held-site action triggering and explicit, history-only start/stop proposals."""
import argparse
import hashlib
import importlib.util
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EVENTS = ('start', 'stop')
ARMS = ('motion_quality', 'pose')


def expit(z):
    return np.exp(-np.logaddexp(0., -z))


def event_flags(h, p):
    v = np.diff(np.concatenate((h, p), axis=1), axis=1) / .1
    filtered = v.copy()
    filtered[:, 1] = (v[:, 0] + v[:, 1]) / 2
    filtered[:, 2:] = (v[:, :-2] + v[:, 1:-1] + v[:, 2:]) / 3
    speed = np.hypot(filtered[..., 0], filtered[..., 1])
    reference = speed[:, 1:4].mean(axis=1)
    valid = np.column_stack((reference <= .2, reference >= .6))
    runs = np.lib.stride_tricks.sliding_window_view(speed[:, 4:], 3, axis=1)
    flags = np.column_stack(((runs >= .6).all(axis=2).any(axis=1), (runs <= .2).all(axis=2).any(axis=1)))
    return valid, valid & flags


def kinematics(h):
    dt = .1
    t = np.arange(1, 31) * dt
    v = np.einsum('t,ntd->nd', np.arange(-2, 3) / (10 * dt), h)
    heading = v.copy()
    for d in np.diff(h, axis=1)[:, ::-1].transpose(1, 0, 2):
        missing = (np.linalg.norm(heading, axis=1) <= 1e-10) & (np.linalg.norm(d, axis=1) > 1e-10)
        heading[missing] = d[missing]
    length = np.linalg.norm(heading, axis=1, keepdims=True)
    unit = np.divide(heading, length, out=np.zeros_like(heading), where=length > 1e-10)
    start_distance = .5 * np.minimum(t, 1.) ** 2 + np.maximum(t - 1., 0.)
    until = np.minimum(t, .8)
    stop_time_integral = until - until ** 2 / 1.6
    return np.stack((v[:, None] * t[None, :, None],
                     unit[:, None] * start_distance[None, :, None],
                     v[:, None] * stop_time_integral[None, :, None]), axis=1)


def options(h, bank):
    """Return precomputed paths for stable, alarm-start and alarm-stop decisions."""
    nf, n, k = bank.shape[:3]
    combo = np.array(list(product(range(k), repeat=nf)))
    ref = kinematics(h)
    before = np.empty_like(ref)
    after = np.empty_like(ref)
    ix = np.empty((n, 3), int)
    jx = np.empty_like(ix)
    coverage = np.zeros((n, 2, 2), bool)
    for i in range(n):
        paths = bank[np.arange(nf)[None], i, combo].mean(axis=1)
        proposed = ref[i, 1:]
        all_paths = np.concatenate((paths, proposed))
        histories = np.broadcast_to(h[i], (len(all_paths), 5, 2))
        _, flags = event_flags(histories, all_paths)
        old_flags = flags[:len(paths)]
        coverage[i, 0] = old_flags.any(axis=0)
        coverage[i, 1] = flags.any(axis=0)
        def closest(target, choices, allowed):
            dist = np.linalg.norm(choices - target, axis=-1).mean(axis=1)
            return int(np.where(allowed, dist, np.inf).argmin())
        stable = ~old_flags.any(axis=1)
        no_event = closest(ref[i, 0], paths, stable if stable.any() else np.ones(len(paths), bool))
        ix[i, 0] = jx[i, 0] = no_event
        for c in range(2):
            ix[i, c + 1] = closest(ref[i, c + 1], paths, old_flags[:, c]) if coverage[i, 0, c] else no_event
            jx[i, c + 1] = closest(ref[i, c + 1], all_paths, flags[:, c]) if coverage[i, 1, c] else no_event
        before[i], after[i] = paths[ix[i]], all_paths[jx[i]]
    return before, after, ix, jx, coverage


def fit(x, y, site):
    y = y.astype(float)
    if len(np.unique(y)) < 2:
        return (x.mean(0), np.ones(x.shape[1]), np.zeros(x.shape[1]), float(y.mean()), True)
    weights = np.zeros(len(y))
    for cls in (0, 1):
        mask = cls == y
        sites, idx, count = np.unique(site[mask], return_inverse=True, return_counts=True)
        weights[mask] = .5 / (len(sites) * count[idx])
    mu = weights @ x
    sd = np.sqrt(weights @ (x - mu) ** 2)
    sd[sd < 1e-8] = 1.
    features = np.clip((x - mu) / sd, -3, 3)
    X = np.column_stack((np.ones(len(y)), features))
    penalty = np.diag(np.r_[0., np.full(x.shape[1], .1)])
    beta = np.zeros(X.shape[1])
    for _ in range(80):
        prob = expit(X @ beta)
        grad = X.T @ (weights * (prob - y)) + penalty @ beta
        H = X.T @ ((weights * prob * (1 - prob))[:, None] * X) + penalty
        step = np.linalg.solve(H, grad)
        beta -= step
        if np.linalg.norm(step) < 1e-11:
            break
    assert np.linalg.norm(grad) < 1e-7
    return mu, sd, beta[1:], float(beta[0]), False


def score(model, x):
    mu, sd, beta, intercept, constant = model
    if constant:
        return np.full(len(x), intercept)
    return expit(intercept + np.clip((x - mu) / sd, -3, 3) @ beta)


def fit_folds(d, sites):
    folds = {}
    diagnostics = {}
    for held in sites:
        source = d['site'] != held
        diagnostics[held] = {}
        for arm in ARMS:
            x = d[arm]
            for c, event in enumerate(EVENTS):
                train = source & d['eligible'][:, c]
                y = d['y'][:, c]
                scores = np.full(len(y), np.nan)
                for inner in sites:
                    if inner == held:
                        continue
                    tr, va = train & (d['site'] != inner), train & (d['site'] == inner)
                    scores[va] = score(fit(x[tr], y[tr], d['site'][tr]), x[va])
                negatives = np.sort(scores[train & ~y])[::-1]
                assert len(negatives) and np.isfinite(scores[train]).all()
                cut = np.nextafter(negatives[len(negatives) // 20], np.inf)
                folds[held, arm, c] = (fit(x[train], y[train], d['site'][train]), cut)
                stats = counts(scores >= cut, y, train)
                assert stats['fp'] <= stats['neg'] // 20
                diagnostics[held][arm + '_' + event] = dict(cut=float(cut), **stats)
    return folds, diagnostics


def counts(alarm, y, valid):
    return dict(tp=int((alarm & y & valid).sum()), pos=int((y & valid).sum()),
                fp=int((alarm & ~y & valid).sum()), neg=int((~y & valid).sum()))


def extract(d, rank, bundle, source):
    h = np.asarray(d['history'], dtype=float)
    n = len(h)
    bank = np.empty((1 if source else len(rank.SITES), n, 7, 30, 2))
    for i, s in enumerate(rank.SITES):
        mask = np.flatnonzero(d['site'] == s) if source else np.arange(n)
        obs = rank.proposals(bundle, s, h[mask], d['joints'][mask], d['height'][mask])
        bank[0 if source else i, mask] = obs[0]
        for arm, extra in zip(ARMS, obs[3:5]):
            x = np.column_stack((obs[2][:, :-6], extra))
            if arm not in d:
                d[arm] = np.zeros((n, x.shape[1]))
            if not source and i:
                np.testing.assert_array_equal(d[arm][mask], x)
            d[arm][mask] = x
    d['old'], d['new'], d['ix'], d['jx'], d['coverage'] = options(h, bank)
    d['eligible'], d['y'] = event_flags(h, d['truth'])
    d['history'] = h


def evaluate(d, models, sites, source, tag, out):
    h, truth = d['history'], d['truth']
    n = len(h)
    rows = np.arange(n)
    preds = {'five_point': kinematics(h)[:, 0], 'last_two': np.diff(h[:, -2:], axis=1) * np.arange(1, 31)[None, :, None]}
    saved = {k:d[k] for k in ('site','clip','eligible','y','coverage','core','history','truth')}
    for k in ('person_id','t0','keys_json','actor','seq'):
        if k in d: saved[k] = d[k]
    for arm in ARMS:
        votes = np.zeros((n, 2), int)
        for site in sites:
            use = d['site'] == site if source else np.ones(n, bool)
            for c in range(2):
                model, cut = models[site, arm, c]
                votes[use, c] += score(model, d[arm][use]) >= cut
        trigger = d['eligible'] & (votes >= (1 if source else 3))
        mode = trigger @ np.array([1, 2])
        assert np.all(trigger.sum(1) <= 1)
        saved['trigger_' + arm] = trigger
        for bank, idx in [('old', 'ix'), ('new', 'jx')]:
            method = bank + '_' + arm
            preds[method] = d[bank][rows, mode]
            saved['choice_' + method] = d[idx][rows, mode]
    result = {}
    for group, mask in [('all', np.ones(n, bool)), ('core_or_low', d['core'])]:
        stats = result[group] = {'n':int(mask.sum()), 'methods':{}, 'coverage':{}}
        for i, bank in enumerate(('old','new')):
            stats['coverage'][bank] = {event: counts(d['coverage'][:, i, c], d['y'][:, c], mask & d['eligible'][:, c]) for c,event in enumerate(EVENTS)}
        for method, path in preds.items():
            err = np.linalg.norm(path - truth, axis=2)
            _, alarm = event_flags(h, path)
            stats['methods'][method] = dict(ade_m=float(err[mask].mean()), fde_m=float(err[mask,-1].mean()),
                **{ev:counts(alarm[:, c], d['y'][:, c], mask & d['eligible'][:, c]) for c,ev in enumerate(EVENTS)})
            saved['p_' + method] = path
        for kind in ('coverage', 'methods'):
            for name, values in stats[kind].items():
                print('ACTION', tag, group, stats['n'], kind, name, json.dumps(values, separators=(',',':')), flush=True)
    np.savez_compressed(out/(tag + '.npz'), **saved)
    return result


def main():
    parser = argparse.ArgumentParser()
    for name in ('bundle','loader','heldout','joint','dair','fresh','out'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.bundle))
    import run as rank
    spec = importlib.util.spec_from_file_location('coverage_inputs', args.loader)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rank.check_bundle(args.bundle)
    torch.set_num_threads(1)
    src = mod.full_source(args.bundle, args.heldout, args.joint)
    import io, zipfile
    with zipfile.ZipFile(args.heldout) as z, np.load(io.BytesIO(z.read('pose.npz'))) as p:
        for k in ('person_id','t0'): src[k] = p[k]
    _, beijing = rank.load_data(args.bundle, args.heldout, args.joint, args.dair)
    with np.load(args.fresh) as z:
        fresh = {k:z[k] for k in ('history','truth','joints','height','site','seq','actor')}
    fresh['clip'] = np.array([f'{s}/{v}' for s,v in zip(fresh['site'],fresh['seq'])])
    fresh['core'] = np.linalg.norm(np.diff(fresh['history'],axis=1), axis=2).sum(1) < .5
    args.out.mkdir(parents=True, exist_ok=True)
    extract(src, rank, args.bundle, True)
    models, calibration = fit_folds(src, rank.SITES)
    report = dict(protocol_sha256=hashlib.sha256((HERE/'protocol.md').read_bytes()).hexdigest(), calibration=calibration)
    for tag, d, is_src in [('pinns',src,True),('beijing54',beijing,False),('beijing47',fresh,False)]:
        if not is_src: extract(d, rank, args.bundle, False)
        report[tag] = evaluate(d, models, rank.SITES, is_src, tag, args.out)
    (args.out/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    coefficients = {}
    for (s,a,c), (model,cut) in models.items():
        for k,v in enumerate((*model,cut)): coefficients[f'{s}_{a}_{c}_{k}'] = v
    np.savez_compressed(args.out/'coefficients.npz', **coefficients)


if __name__ == '__main__':
    main()
