"""Fit the source-only PINNS predictors and score their Beijing roadside transfer."""
import argparse
import hashlib
import importlib.util
import io
import json
import zipfile
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "pose-study" / "run.py"
SOURCE_HASH = "992e90ec15181a639c6f861bdaf1640fad578ee7e7cfe6219d938425e5a45292"
ARCHIVE_HASH = "8d4d78336868155a660a457e230024c3f5c6acc54ba8965be416bb39f2ccbf5b"
PREFIX = "V2X-Seq-SPD/infrastructure-side/"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_source():
    assert digest(SOURCE) == SOURCE_HASH
    spec = importlib.util.spec_from_file_location("pinns_source", SOURCE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_external(work):
    archive = work / "dair_roadside_third_cohort.zip"
    assert digest(archive) == ARCHIVE_HASH
    with zipfile.ZipFile(archive) as bundle:
        hashes = json.loads(bundle.read("source_members.json"))
        with np.load(io.BytesIO(bundle.read("private.npz")), allow_pickle=False) as data:
            cached = {key: data[key] for key in (
                "rtmpose_kpts", "gt_relative", "nominal_cv", "measured_cv",
                "timestamps_us", "actors", "keys_json")}
    root = work / "dair_external" / "private_expansion" / "metadata"
    def checked(name):
        raw = (root / PREFIX / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == hashes[PREFIX + name]
        return json.loads(raw)
    frames = {(r["sequence_id"], int(r["frame_id"])): r for r in checked("data_info.json")}
    keys = json.loads(cached["keys_json"].item())
    assert keys == json.loads((work / "dair_external/third_enrollment_keys.json").read_text())
    assert len(set(map(tuple, keys))) == len(keys) == 54
    inputs, boxes, sites, truths = [], [], [], []
    for i, (sequence, person, decision) in enumerate(keys):
        positions, past_boxes, times = [], [], []
        for offset in range(-4, 31):
            r = frames[sequence, decision + offset]
            cal = checked(r["calib_virtuallidar_to_world_path"])
            rot = np.asarray(cal["rotation"])
            origin = np.asarray(cal["translation"]).reshape(3)
            labels = checked(r["label_camera_std_path"])
            ped, = [v for v in labels if v["type"] == "Pedestrian" and int(v["track_id"]) == person]
            coord = np.array([ped["3d_location"][axis] for axis in "xyz"])
            positions.append(rot @ coord + origin)
            times.append(int(r["image_timestamp"]))
            if offset <= 0:
                b = ped["2d_box"]
                x1, y1, x2, y2 = [b[k] for k in ("xmin", "ymin", "xmax", "ymax")]
                past_boxes.append([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])
            if offset == 0:
                anchor_rot = rot
                sites.append(r["intersection_loc"])
        relative = np.linalg.solve(anchor_rot, (np.asarray(positions) - positions[4]).T).T[:, :2]
        inputs.append(relative[:5])
        truths.append(relative[5:])
        boxes.append(past_boxes)
        np.testing.assert_array_equal(times, cached["timestamps_us"][i])
    h, truth = np.array(inputs), np.array(truths)
    np.testing.assert_allclose(truth, cached["gt_relative"], atol=2e-8, rtol=0)
    np.testing.assert_array_equal([f"{s}:{p}" for s, p, t in keys], cached["actors"])
    return h, np.array(boxes), np.array(sites), np.array([k[0] for k in keys]), truth, cached


def features(mod, hist, joints, boxes):
    motion, frame, slope, path = mod.motion_design(hist)
    quality, geometry, _ = mod.pose_design(joints, boxes)
    q = np.column_stack([motion, quality])
    return {"motion": motion, "quality": q, "geometry": np.column_stack([q, geometry])}, frame, slope, path


def predict(mod, sx, sf, sv, source_y, source_site, tx, tf, tv):
    t = np.arange(1., 31.)
    basis = np.column_stack([t / 30, (t / 30) ** 2])
    anchored_residual = (source_y - sv[:, None] * t[None, :, None]) @ sf
    coefficients = (np.linalg.pinv(basis) @ anchored_residual).reshape(len(sv), -1)
    anchor = tv[:, None] * t[None, :, None]
    preds = {"five_point_cv": anchor}
    for name, source_x in sx.items():
        fit = mod.fit_predict(source_x, coefficients, tx[name], source_site).reshape(len(tv), 2, 2)
        preds[name] = anchor + (basis @ fit) @ tf.transpose(0, 2, 1)
    return preds


def summarize(errors, mask, site, seq, actors, mod):
    if not mask.any():
        return {"windows": 0}
    def stats(rows):
        return {k: {"ade_m": float(e[rows].mean()), "fde_m": float(e[rows, -1].mean())} for k, e in errors.items()}
    def group_equal(group):
        vals = [stats(mask & (group == g)) for g in np.unique(group[mask])]
        return {k: {m: np.mean([v[k][m] for v in vals]) for m in ("ade_m", "fde_m")} for k in errors}
    contrasts = {}
    for name in ("motion", "quality", "last_two_nominal", "last_two_measured"):
        d = (errors["geometry"] - errors[name]).mean(axis=1)
        contrasts["geometry_minus_" + name] = mod.bootstrap(d, site, seq, mask)
    return dict(windows=int(mask.sum()), intersections=len(set(site[mask])), sequences=len(set(seq[mask])),
                people_within_sequence=len(set(actors[mask])), window_equal=stats(mask),
                person_equal=group_equal(actors), intersection_equal=group_equal(site), paired_ade_m=contrasts,
                by_intersection={s: {"n": int((mask & (site == s)).sum()), "metrics": stats(mask & (site == s))}
                                 for s in np.unique(site[mask])})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=HERE.parents[2] / "work")
    p.add_argument("--out", type=Path, default=HERE)
    args = p.parse_args()
    mod = load_source()
    # The source data loader verifies trajectories, joint keys and the upstream label file hash.
    h, y, joints, boxes, site, _, _, _ = mod.loads(argparse.Namespace(
        pose=args.work / "loso_artifacts/pose.npz", history=args.work / "pinns_matched_histories.npz",
        labels=mod.REPO / "data/annotations/pinns_explicit_241_visual_audit.json"))
    sx, sf, sv, _ = features(mod, h, joints, boxes)
    th, tb, ts, seq, truth, cached = load_external(args.work)
    tx, tf, tv, observed_length = features(mod, th, cached["rtmpose_kpts"], tb)
    preds = predict(mod, sx, sf, sv, y, site, tx, tf, tv)
    clocks = cached["timestamps_us"]
    gain = (clocks[:, 5:] - clocks[:, 4:5]) / (clocks[:, 4:5] - clocks[:, 3:4])
    last = th[:, -1:] - th[:, -2:-1]
    preds["last_two_measured"] = gain[:, :, None] * last
    preds["last_two_nominal"] = np.arange(1, 31)[None, :, None] * last
    for name, old in [("last_two_measured", "measured_cv"), ("last_two_nominal", "nominal_cv")]:
        np.testing.assert_allclose(preds[name], cached[old], atol=2e-7, rtol=0)
    assert all(v.shape == truth.shape and np.isfinite(v).all() for v in preds.values())
    errors = {k: np.linalg.norm(v - truth, axis=-1) for k, v in preds.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    predictions = args.out / "predictions.npz"
    np.savez_compressed(predictions, keys_json=cached["keys_json"], site=ts, seq=seq, observed_length=observed_length, **preds)
    report = dict(protocol_sha256=digest(HERE / "protocol.md"), code_sha256=digest(Path(__file__)),
                  source_model_code_sha256=SOURCE_HASH, source_input_hashes=mod.CHECKSUMS,
                  target_archive_sha256=ARCHIVE_HASH, predictions_sha256=digest(predictions),
                  train_n=len(h), source_sites=sorted(set(site)), numpy=np.__version__)
    for name, m in [("all", np.ones(len(th), bool)), ("low_displacement", observed_length < .5)]:
        report[name] = summarize(errors, m, ts, seq, cached["actors"], mod)
        print(name, report[name]["windows"], report[name].get("window_equal"))
    (args.out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
