"""Audit the 5 cm motion-axis split using previously cached Wave94 test errors."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts.ppt_mainline_o2_models import local_frenet_with_pose
from scripts.run_wave94_matched_history import (
    checked_cohort, displacement_errors, report_delta,
)
from scripts.train_pinns_heldout_sites import save_json


def audit(meta, cache, report):
    history, truth, sites, clips, cohort = checked_cohort(meta)
    protocol = report["protocol"]
    if protocol["cohort"] != cohort:
        raise ValueError("Run report and source cohort differ")
    key = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:20]
    cache = cache / key
    out = {
        "protocol": protocol,
        "seeds": report["seeds"],
        "description": "Subgroups use the observed position suffix only. Motion axis eligibility requires a "
        "displacement of at least 5 cm from t0 to any earlier observed position. RIMM predicts the observed "
        "anchor repeated through the horizon when no axis is eligible. ST uses an identity rotation when "
        "no axis is eligible. Bootstrap intervals condition on the fitted models and observed sites. Axis "
        "contrasts are descriptive subgroups, not interventions on the model.",
        "axis_missing_counts": {},
        "rimm_minus_st_degradation_by_short_axis": {},
    }
    holds = displacement_errors(np.zeros_like(truth), truth)
    valid_at, errors_at = {}, {}
    for length in (2, 3, 5, 8, 10, 20):
        _, _, valid = local_frenet_with_pose(torch.from_numpy(history[:, -length:]), None, use_pose_backup=False)
        valid = valid.numpy()
        valid_at[length] = valid
        out["axis_missing_counts"][length] = {
            "all": int((~valid).sum()),
            "by_site": {s: int(((sites == s) & ~valid).sum()) for s in np.unique(sites)},
        }
        if str(length) not in report["lengths"]:
            continue
        errors = {method: np.empty((len(report["seeds"]), len(sites), 2)) for method in ("rimm", "official_st")}
        for i, seed in enumerate(report["seeds"]):
            for site in np.unique(sites):
                fold = json.loads((cache / f"T{length}_{site}_seed{seed}.json").read_text())
                for method in errors:
                    errors[method][i, sites == site] = fold["errors"][method]
            np.testing.assert_array_equal(errors["rimm"][i, ~valid], holds[~valid])
        errors_at[length] = {method: err.mean(axis=0) for method, err in errors.items()}

    for short, errors in errors_at.items():
        for reference in (5, 20):
            if short >= reference or reference not in errors_at:
                continue
            a, b = valid_at[short], valid_at[reference]
            if np.any(a & ~b):
                raise ValueError("A history suffix lost an eligible axis when extended")
            diff = {method: err - errors_at[reference][method] for method, err in errors.items()}
            subsets = {"short_axis_valid": a, "short_axis_missing": ~a,
                       "only_reference_axis_valid": ~a & b, "both_axes_missing": ~b}
            out["rimm_minus_st_degradation_by_short_axis"][f"{short}_minus_{reference}"] = {
                name: {
                    "n": int(mask.sum()),
                    "rimm_degradation": report_delta(diff["rimm"][mask], sites[mask], clips[mask]),
                    "official_st_degradation": report_delta(diff["official_st"][mask], sites[mask], clips[mask]),
                    "rimm_degradation_minus_official": report_delta(
                        (diff["rimm"] - diff["official_st"])[mask], sites[mask], clips[mask]
                    ),
                }
                for name, mask in subsets.items() if mask.any()
            }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meta", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("run_report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = json.loads(args.run_report.read_text())
    save_json(args.output, audit(args.meta, args.cache, report))


if __name__ == "__main__":
    main()
