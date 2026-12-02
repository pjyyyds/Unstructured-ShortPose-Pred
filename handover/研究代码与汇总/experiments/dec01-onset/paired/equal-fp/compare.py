"""Audit archived out-of-site score rankings without fitting or threshold changes."""
from hashlib import sha256
from pathlib import Path
import json

import numpy as np


HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
BUDGETS = (0, 1, 3, 5, 10)
ARMS = ('motion', 'pose')
SCALES = ('raw', 'minus_frozen_threshold')
PROTOCOL_HASH = 'c538ab7db92c4e1b2f653668e2300de89d46cba4fc9cc87735aa73183fab7b48'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def ranked_summary(y, values):
    """Count at all achievable distinct score cutoffs, including zero calls."""
    assert y.dtype == bool and np.isfinite(values).all() and len(y) == len(values)
    order = np.argsort(-values, kind='stable')
    scores, cases = values[order], y[order]
    ends = np.r_[0, np.flatnonzero(scores[:-1] != scores[1:]) + 1, len(scores)]
    tp = np.r_[0, np.cumsum(cases)][ends]
    fp = ends - tp
    total_pos, total_neg = int(y.sum()), int((~y).sum())
    counts = []
    for budget in BUDGETS:
        valid = fp <= budget
        best_tp = int(tp[valid].max())
        best_fp = int(fp[valid & (tp == best_tp)].min())
        counts.append(dict(budget=budget, tp=best_tp, fp=best_fp,
                           sensitivity=best_tp/total_pos if total_pos else None))
    # Independent feasible envelope: crossing the (B+1)-th highest negative
    # score would consume too many negatives, including all negatives tied at it.
    negatives = np.sort(values[~y])[::-1]
    for row in counts:
        budget = row['budget']
        bound = negatives[budget] if budget < total_neg else -np.inf
        assert row['tp'] == int(np.sum(y & (values > bound)))
    auc = None
    if total_pos and total_neg:
        pos_neg = values[y, None] - values[None, ~y]
        auc = (int((pos_neg > 0).sum()) + .5*int((pos_neg == 0).sum())) / pos_neg.size
    _, ties = np.unique(scores, return_counts=True)
    return dict(auc=auc, frontier=counts, distinct_scores=len(ties),
                largest_tie_group=int(ties.max()) if len(ties) else 0)


def summarize(y, scores, alarms, rows):
    mask = np.asarray(rows, dtype=bool)
    assert mask.shape == y.shape
    out = dict(windows=int(mask.sum()), positive=int((y & mask).sum()), negative=int((~y & mask).sum()))
    out['models'] = {}
    for arm in ARMS:
        alarm = alarms[arm]
        out['models'][arm] = dict(
            frozen_operating_point=dict(tp=int((mask & y & alarm).sum()), fp=int((mask & ~y & alarm).sum())),
            **{scale: ranked_summary(y[mask], scores[arm][scale][mask]) for scale in SCALES})
    return out


def read_inputs(group, weights):
    feature = 'features.npz' if group == 'original' else 'new-features.npz'
    with np.load(PARENT / feature) as d, np.load(PARENT / 'local' / (group + '.npz')) as pred:
        site, y = d['site'], d['y']
        scores, alarms, cuts = {}, {}, {}
        for arm in ARMS:
            raw = pred['score_' + arm]
            cut_by_site = {str(s):float(weights[f'{s}_{arm}_5']) for s in np.unique(site)}
            margin = raw - np.array([cut_by_site[str(s)] for s in site])
            alarm = pred['alarm_'+arm]
            assert raw.shape == margin.shape == y.shape and raw.dtype == np.float64
            np.testing.assert_array_equal(margin >= 0., alarm)
            scores[arm], alarms[arm], cuts[arm] = {SCALES[0]:raw, SCALES[1]:margin}, alarm, cut_by_site
        if group == 'original':
            groups = {'original_178':np.ones_like(y)}
        else:
            episode = d['mask_first_stationary']
            groups = {'first_stationary_192':episode,'new_keys_141':episode & ~d['mask_legacy']}
    return y, site, scores, alarms, cuts, groups


def main():
    files = ['features.npz','new-features.npz','local/weights.npz','local/original.npz','local/transfer.npz']
    assert digest(HERE/'protocol.md') == PROTOCOL_HASH
    result = dict(protocol_sha256=PROTOCOL_HASH, code_sha256=digest(Path(__file__)),
                  input_sha256={f:digest(PARENT/f) for f in files}, analyses={}, thresholds={})
    with np.load(PARENT/'local/weights.npz') as weights:
        for dataset in ('original','transfer'):
            y, site, scores, alarms, cuts, groups = read_inputs(dataset, weights)
            if result['thresholds']:
                assert result['thresholds'] == cuts
            result['thresholds'] = cuts
            for name,mask in groups.items():
                panel = summarize(y,scores,alarms,mask)
                result['analyses'][name] = panel
                if name != 'first_stationary_192':
                    continue
                by_site, drop_site = {}, {}
                for s in np.unique(site):
                    within = summarize(y,scores,alarms,mask & (site==s))
                    site_auc = {}
                    for arm in ARMS:
                        cur = within['models'][arm]
                        assert cur[SCALES[0]]['auc'] == cur[SCALES[1]]['auc']
                        site_auc[arm] = cur['raw']['auc']
                    by_site[str(s)] = {k:within[k] for k in ('windows','positive','negative')}
                    by_site[str(s)]['auc'] = site_auc
                    drop_site[str(s)] = summarize(y,scores,alarms,mask & (site!=s))
                panel['by_site'] = by_site
                panel['omit_one_evaluation_site'] = drop_site
                panel['within_site_macro_auc'] = {
                    arm:float(np.mean([v['auc'][arm] for v in by_site.values() if v['auc'][arm] is not None]))
                    for arm in ARMS}
                panel['sites_with_both_classes'] = sum(v['positive']>0 and v['negative']>0 for v in by_site.values())
    expected = {'original_178':(178,49,129),'first_stationary_192':(192,91,101),'new_keys_141':(141,80,61)}
    for name,counts in expected.items():
        panel = result['analyses'][name]
        assert tuple(panel[k] for k in ('windows','positive','negative')) == counts
    (HERE/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for name,p in result['analyses'].items():
        for scale in SCALES:
            print(name, scale, *[(arm,p['models'][arm][scale]['auc'],[(r['tp'],r['fp']) for r in p['models'][arm][scale]['frontier']]) for arm in ARMS])
        print(name, 'frozen', [p['models'][arm]['frozen_operating_point'] for arm in ARMS])
        if 'by_site' in p:
            print(p['by_site'], p['within_site_macro_auc'])
            for s,z in p['omit_one_evaluation_site'].items():
                print('omit',s,[[z['models'][arm][scale]['auc'] for arm in ARMS] for scale in SCALES])


if __name__=='__main__':
    main()
