"""Separate native-length training from loss of past positions in a five-frame model."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.run_wave93_observation_boundary import (
    CPU, ROOT, SEEDS, _fit_matched_rimm_variant, calibrate_source_rimm_params,
    errors, load_data, load_model, load_vrut, paired_ci, predict, summarize,
)
from scripts.run_wave79_crossroad_interaction_and_turn_ranking import _ext_gd
from src.models.observation_boundary import linear_controls


def native_train(b, seed, folder):
    groups = b['grp']
    for t in (2, 3, 4):
        gd = short_inputs(b['gd'], t)
        for fold in [*sorted(set(groups)), 'external']:
            train = np.flatnonzero(groups != fold)
            cfg = calibrate_source_rimm_params(gd['history'][train], gd['obs_dt'][train],
                gd['fut_s'][train], gd['truth'][train], groups[train])
            net = _fit_matched_rimm_variant(seed, False, False, True, cfg, groups, gd,
                None, None, train, 128, 30, 1.8e-3, CPU)
            path = folder / f'{seed}_{fold}_motion{t}.pt'
            torch.save({'weights': net.state_dict(), 'config': {k: float(v) for k,v in cfg.items()}}, path)
        print('native fit',seed,t,flush=True)


def short_inputs(gd, count):
    if not 2 <= count <= 5:
        raise ValueError('Need 2–5 genuine positions')
    return {**gd, 'history': gd['history'][:, -count:], 'obs_dt': gd['obs_dt'][:, -(count-1):]}


def evaluate(b, folder):
    n, groups = len(b['hist']), b['grp']
    gd = _ext_gd(b['hist'], np.zeros((n,30,2)), np.full((n,4),.1),
              np.tile(np.arange(1,31)/10.,(n,1)), np.zeros((n,12,9)), np.zeros((n,12)), np.zeros((n,12)), CPU)
    def models(t):
        suffix = '' if t == 5 else str(t)
        return {g:[load_model(folder / f'{seed}_{g}_motion{suffix}.pt', False)
                   for seed in SEEDS] for g in np.unique(groups)}
    trained5 = models(5)
    out = {}
    for t in (5,4,3,2):
        inp = short_inputs(gd, t)
        frozen = errors(predict(b,trained5,inp)[0], b['truth'])
        if t == 5:
            clean = score = frozen
        else:
            score = errors(predict(b,models(t),inp)[0], b['truth'])
        cv = errors(linear_controls(b['hist'][:, -t:])['cv'],b['truth'])
        out[t] = {}
        for name, m in b['masks'].items():
            def ci(a,b0):
                return paired_ci((a-b0)[m,0],groups[m],b['unit'][m])
            out[t][name] = dict(native=summarize(score,m,groups,clean),
                fixed5_unpadded=summarize(frozen,m,groups,clean),
                native_minus_five_ci_cm=ci(score,clean), native_minus_cv_ci_cm=ci(score,cv))
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs', type=Path)
    p.add_argument('vrut', type=Path)
    p.add_argument('checkpoints', type=Path, help='Five-frame models from run_wave93_observation_boundary.py')
    p.add_argument('--reuse',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    b = load_data(args.inputs)
    if not args.reuse:
        for sd in SEEDS:
            native_train(b,sd,args.checkpoints)
    with torch.inference_mode():
        data = {'protocol': 'Same tracks, 10 Hz, final 2-5 positions only, no padding. Native = train and test same length. '
                'Fixed5 uses 5-position weights without padding. Same training action targets in all arms. '
                'Site-equal on PINNS, pooled on VRUT. 30 epochs per seed. Reference for retention is 5 positions, 50 cm. '
                'Intervals as in wave93_observation_boundary.json. No target fits.', 'seeds': SEEDS,
                'pinns': evaluate(b,args.checkpoints), 'vrut': evaluate(load_vrut(args.vrut),args.checkpoints)}
    (ROOT / 'results/wave93_native_lengths.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
