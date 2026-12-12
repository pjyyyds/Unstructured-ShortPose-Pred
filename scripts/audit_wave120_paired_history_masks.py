"""Matched difference of mask effects for shorter versus five-frame histories.

Requires W120 local folds, the W116 short input packs and W120 aggregate.
No additional fitting, threshold selection or per-window release.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.run_wave120_factorial_occlusion import CASES, ROOT, SEEDS, load_data, load_scores
from scripts.wave116_report import clustered


def infer(effects, sites, units, draws=10000):
    """Input shape: history, window, pose-enabled arm, non-clean mask."""
    if effects.ndim != 4 or effects.shape[0] != 4 or not np.isfinite(effects).all():
        raise ValueError("Four aligned finite arrays required")
    if effects.shape[1] != len(sites) or len(units) != len(sites):
        raise ValueError("Mismatched cohort")
    paired = (effects[:3] - effects[3]).swapaxes(0, 1)
    dims = paired.shape[1:]
    point, boot, _, _, per_site = clustered(paired.reshape(len(sites), -1), sites, units, draws)
    spread = boot.std(0, ddof=1)
    valid = spread > 1e-9
    if valid.any():
        stats = np.abs(boot[:, valid] - point[valid]) / spread[valid]
        critical = float(np.quantile(stats.max(1), .95))
    else:
        critical = 0.
    delta = critical * spread
    return (point.reshape(dims), (point - delta).reshape(dims), (point + delta).reshape(dims),
            valid.reshape(dims), (per_site > 0).sum(0).reshape(dims))


def run(staged, scratch):
    b = load_data(staged)
    sites = b["grp"]
    units = np.array([c.rsplit("_", 1)[0] for c in b["unit"]])
    ref = json.loads((ROOT / "results/wave120_factorial_occlusion.json").read_text())
    if ref["seeds"] != list(SEEDS) or ref["cases"] != [list(case) for case in CASES]:
        raise ValueError("Different W120 experiment")
    effects = []
    for t in (2, 3, 4, 5):
        mean, _, _ = load_scores(b, scratch, t)
        raw = mean[:, 4:, :, 0]
        observed = raw[:, :, 1:] - raw[:, :, :1]
        tab = ref["lengths"][str(t)]["macro"]["all_1482"]["models"][4:]
        np.testing.assert_allclose(
            np.mean([observed[sites == s].mean(0) for s in np.unique(sites)], 0),
            [row["mean_change"][1:] for row in tab], atol=.000051, rtol=0)
        effects.append(observed)
    point, lo, hi, valid, positive = infer(np.stack(effects), sites, units)
    rows = []
    for i, t in enumerate((2, 3, 4)):
        for j in range(4):
            for k, (side, pct) in enumerate(CASES[1:]):
                ix = (i, j, k)
                rows.append(dict(short=t, pose_neighbors_action=f"{4+j:03b}", side=side, percentage=pct,
                                 difference_cm=round(float(point[ix]), 5),
                                 family95_cm=[round(float(lo[ix]), 5), round(float(hi[ix]), 5)]
                                 if valid[ix] else None, positive_sites=int(positive[ix])))
    doc = dict(protocol="Positive = greater ADE penalty from masking at shorter history. "
               "(Masked minus original) at T minus (masked minus original) at 5. "
               "Separate trained weights at each length, fixed under masks. Equal-site PINNS. "
               "Approximate 95% simultaneous max-standardized-deviation intervals over all "
               "3 lengths x 4 pose-enabled training arms x 24 masks. Two 100% masks coincide. "
               "10000 within-site calibration-group bootstrap draws with paired windows. "
               "Zero variation suppressed. Exploratory after inspecting W120, not a physical visibility cutoff.",
               seeds=SEEDS, windows=int(len(sites)), conditions=len(set(units)), rows=rows)
    (ROOT / "results/wave120_paired_history_masks.json").write_text(
        json.dumps(doc, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("staged", type=Path)
    parser.add_argument("scratch", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.staged, args.scratch)
