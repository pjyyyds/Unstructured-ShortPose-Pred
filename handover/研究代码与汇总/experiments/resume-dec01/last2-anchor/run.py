"""Nested held-site evaluation of quality-controlled geometry corrections to last-two CV."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "pose-study" / "run.py"
SOURCE_HASH = "992e90ec15181a639c6f861bdaf1640fad578ee7e7cfe6219d938425e5a45292"
GRID = np.array([0., .125, .25, .5, .75, 1.])
ARMS = ("quality", "geometry")


def load_source():
    spec = importlib.util.spec_from_file_location("pinns_geometry", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.sha(SOURCE) != SOURCE_HASH:
        raise ValueError("The feature extractor or fitting implementation has changed")
    return module


def design(history, points, boxes, source):
    delta = np.diff(history, axis=1)
    final = delta[:, -1]
    speed = np.linalg.norm(final, axis=-1)
    heading = np.tile([1., 0.], (len(speed), 1))
    moving = speed >= .003
    heading[moving] = final[moving] / speed[moving, None]
    frame = np.stack([heading, np.column_stack([-heading[:, 1], heading[:, 0]])], axis=2)
    path = np.linalg.norm(delta, axis=-1).sum(axis=1)
    net = np.linalg.norm(history[:, -1] - history[:, 0], axis=1)
    straightness = np.divide(net, path, out=np.zeros_like(net), where=path > 1e-8)
    motion = np.column_stack([(delta @ frame).reshape(len(history), -1), speed, path, net, straightness])
    quality, geom, _ = source.pose_design(points, boxes)
    features = {"quality": np.column_stack([motion, quality]), "geometry": np.column_stack([motion, quality, geom])}
    anchor = final[:, None] * np.arange(1., 31.)[None, :, None]
    return anchor, frame, features, path


def run(args, source):
    h, y, points, boxes, site, clip, ids, _ = source.loads(args)
    anchor, frame, features, observed_path = design(h, points, boxes, source)
    time = np.arange(1., 31.) / 30.
    basis = np.column_stack([time, time ** 2])
    transform = np.linalg.pinv(basis)

    def predict_residuals(train, test):
        assert not set(site[train]) & set(site[test])
        assert not set(clip[train]) & set(clip[test])
        local_target = (y[train] - anchor[train]) @ frame[train]
        target_coef = (transform @ local_target).reshape(len(train), 4)
        result = {}
        for arm, design_matrix in features.items():
            coef = source.fit_predict(design_matrix[train], target_coef, design_matrix[test], site[train])
            result[arm] = (basis @ coef.reshape(len(test), 2, 2)) @ frame[test].transpose(0, 2, 1)
        return result

    pred = {arm: np.full_like(y, np.nan) for arm in ARMS}
    pred["last_two_cv"] = anchor
    folds = {}
    test_count = np.zeros(len(y), dtype=int)
    for held in np.unique(site):
        train = np.flatnonzero(site != held)
        test = np.flatnonzero(site == held)
        inner = {}
        for validation_site in np.unique(site[train]):
            source_rows = train[site[train] != validation_site]
            val = train[site[train] == validation_site]
            residuals = predict_residuals(source_rows, val)
            inner[str(validation_site)] = {
                arm: [float(np.linalg.norm(anchor[val] + scale * residuals[arm] - y[val], axis=-1).mean())
                      for scale in GRID] for arm in ARMS
            }
        costs = np.mean([scores[arm] for scores in inner.values() for arm in ARMS], axis=0)
        scale = float(GRID[np.argmin(costs)])
        residuals = predict_residuals(train, test)
        for arm in ARMS:
            pred[arm][test] = anchor[test] + scale * residuals[arm]
        test_count[test] += 1
        folds[str(held)] = dict(n_train=len(train), n_test=len(test), inner_scores=inner,
                               mean_cost_by_scale=costs.tolist(), chosen_scale=scale)
    assert (test_count == 1).all() and all(np.isfinite(v).all() for v in pred.values())

    labels = json.loads(args.labels.read_text())["labels"]
    cats = np.array([labels.get(f"{c}:{p}:{t}", "") for c, p, t in ids])
    core = np.isin(cats, ["veh", "pers", "static"]) & (observed_path < .5)
    assert len(y) == 1482 and core.sum() == 74
    err = {k: np.linalg.norm(v - y, axis=-1) for k, v in pred.items()}
    def summarize(mask):
        return {k: dict(ade_m=float(v[mask].mean()), fde_m=float(v[mask, -1].mean())) for k, v in err.items()}
    results = {}
    for name, mask in [("core74", core), ("all1482", np.ones(len(y), dtype=bool))]:
        by_site = {str(g): dict(n=int((mask & (site == g)).sum()), **summarize(mask & (site == g)))
                   for g in np.unique(site[mask])}
        pairs = [("geometry", "quality"), ("geometry", "last_two_cv"), ("quality", "last_two_cv")]
        paired = {f"{a}_minus_{b}": source.bootstrap((err[a] - err[b]).mean(axis=1), site, clip, mask)
                  for a, b in pairs}
        macro = {k: {metric: np.mean([v[k][metric] for v in by_site.values()])
                     for metric in ("ade_m", "fde_m")} for k in pred}
        results[name] = dict(n=int(mask.sum()), n_clips=len(np.unique(clip[mask])), pooled=summarize(mask),
                             site_equal=macro, by_site=by_site, paired_ade=paired)

    reference = json.loads(args.reference.read_text())["pinns_4site_loso_same_predictor"]["strata"]
    checks = 0
    for name, rkey in [("all1482", "all_1482"), ("core74", "core_explicit_short_phys_lt0p5m")]:
        assert reference[rkey]["n_windows"] == results[name]["n"]
        for kind, rkind in [("pooled", "models_pooled_window_weighted"), ("site_equal", "models_group_equal")]:
            for metric, rmetric in [("ade_m", "ade1_full_m"), ("fde_m", "fde1_full_m")]:
                np.testing.assert_allclose(results[name][kind]["last_two_cv"][metric],
                                           reference[rkey][rkind]["Last2_CV"][rmetric], atol=1e-5, rtol=0)
                checks += 1
    args.out.mkdir(parents=True, exist_ok=True)
    p = args.out / "predictions.npz"
    np.savez_compressed(p, clip=clip, site=site, person_id=[v[1] for v in ids], t0=[v[2] for v in ids],
                        core=core, **pred)
    output = dict(sha256_inputs=source.CHECKSUMS, sha256_protocol=source.sha(HERE / "protocol.md"),
                  sha256_code=source.sha(Path(__file__)), sha256_shared_module=SOURCE_HASH,
                  sha256_predictions=source.sha(p), sha256_w37=source.sha(args.reference),
                  verified_reference_metrics=checks, numpy_version=np.__version__, grid=GRID.tolist(),
                  feature_counts={k: v.shape[1] for k, v in features.items()}, folds=folds, results=results)
    (args.out / "results.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print("Chosen scales", {k: v["chosen_scale"] for k, v in folds.items()})
    for name, row in results.items():
        print(name, row["pooled"], row["paired_ade"]["geometry_minus_quality"])


if __name__ == "__main__":
    module = load_source()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=module.WORK / "pinns_matched_histories.npz")
    parser.add_argument("--pose", type=Path, default=module.WORK / "loso_artifacts/pose.npz")
    parser.add_argument("--labels", type=Path, default=module.REPO / "data/annotations/pinns_explicit_241_visual_audit.json")
    parser.add_argument("--reference", type=Path, default=module.REPO / "results/wave37_pose_trust_same_predictor_5seed_verified.json")
    parser.add_argument("--out", type=Path, default=HERE)
    run(parser.parse_args(), module)
