"""PINNS Wave 96 causal pose audit on fixed Wave 93 trajectory checkpoints."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts.ppt_mainline_o2_models import build_ground_pose_o2_inputs, local_frenet_with_pose
from scripts.run_wave90_skeleton_vs_trajectory_3arm_20seed import (
    _fit_rimm_3arm_fold, _fwd_rimm, calibrate_source_rimm_params, fit_pinns_ground_homography,
)
from scripts.run_wave93_observation_boundary import CPU, ROOT, SEEDS, errors, load_data, load_model, summarize
from scripts.run_wave95_short_history_pose import contrast, motion_axes
from scripts.run_wave93_native_lengths import short_inputs
from src.models.bioeq_neural import KP_CONF_MIN
from src.models.hip_aligned_skeleton_isolation import (
    build_hip_aligned_pinns_pose_tensors, make_zero_neighbor_bundle,
)

RELAX = "scripts.ppt_mainline_o2_models.AXIS_THRESHOLD_M"
FRENET = "src.models.rimm_ah_scpa.local_frenet_with_pose"
POSE_KEYS = ("bio_even", "pose_vec_world", "signed_knee", "quality", "m_pose", "bbox_h", "ank_conf")
COHORTS = ("all_1482", "explicit_118", "core_74", "turn_55")
PARTS = ("head", "shoulder_trunk", "pelvis_proxy", "knee_ankle", "full", "body_facing")


def no_pose_axis(history, pose_vec_world=None, use_pose_backup=False):
    return local_frenet_with_pose(history, None, False)


def freeze(x):
    return x[:, -1:].expand_as(x)


def dataset(b, staged, t):
    groups = b["grp"]
    h, y = np.zeros((len(groups), 3, 3)), np.zeros(len(groups))
    for clip in np.unique(b["unit"]):
        path = staged / "pinns_meta/videos" / clip.rsplit("_", 1)[0] / "calib.json"
        h[b["unit"] == clip], y[b["unit"] == clip] = fit_pinns_ground_homography(json.loads(path.read_text()))
    gd = short_inputs(make_zero_neighbor_bundle(b["gd"]), t)
    kp, bb = b["kpts"][:, -t:].double(), b["bbox"][:, -t:].double()
    geometry = (torch.from_numpy(h), torch.from_numpy(y))
    pack = build_hip_aligned_pinns_pose_tensors(gd["history"], kp, bb, *geometry)
    frozen = build_hip_aligned_pinns_pose_tensors(gd["history"], freeze(kp), freeze(bb), *geometry)
    assembled = {**gd, **{k: pack[k] for k in POSE_KEYS}}
    # Preserve the original visibility and quality gates for the geometry-only RIMM intervention.
    frozen_geometry = {**assembled, **{k: frozen[k] for k in POSE_KEYS[:3]}}
    frozen_geometry["bio_even"] = torch.cat((frozen["bio_even"][..., :10], assembled["bio_even"][..., 10:]), dim=-1)
    covis = pack["split_covis"]
    frozen_covis = {k: torch.zeros_like(v) if k.startswith("d_") else v for k, v in covis.items()}
    return assembled, covis, frozen_geometry, frozen_covis, parts(pack, shoulder_facing(pack, geometry))


def shoulder_facing(pack, geometry):
    kp = pack["kpts_aligned"].double().clone()
    bb = pack["bbox_aligned"].double().clone()
    ankles = (kp[:, -1:, 15:17, 2] >= KP_CONF_MIN).all(dim=-1)
    foot = torch.where(ankles, kp[:, -1:, 15:17, 1].mean(-1),
                       bb[:, -1:, 1] + .5 * bb[:, -1:, 3])
    kp[:, :, 15:17, 1] = foot[..., None]
    bb[:, :, 1] = foot - .5 * bb[:, :, 3]
    kp[:, :, 11:13, 2] = 0.
    pack_shoulder = build_ground_pose_o2_inputs(pack["history_zero"], kp, bb, *geometry)
    return pack_shoulder["pose_vec_world"][:, :, 0].numpy()


def parts(pack, facing):
    kp = pack["kpts_aligned"].numpy().astype(np.float64)
    bb = pack["bbox_aligned"].numpy().astype(np.float64)
    good = kp[..., 2] > 0
    xy = (kp[..., :2] - bb[:, :, None, :2]) / np.maximum(bb[:, :, None, 3:4], 1)
    feature = {}

    def add(group, value, valid):
        value = np.where(valid[..., None], value, 0.)
        feature.setdefault(group, []).append((value, valid))

    for name, a, z in (("head", 1, 2), ("head", 3, 4),
                       ("shoulder_trunk", 5, 6), ("pelvis_proxy", 11, 12)):
        add(name, xy[:, :, a] - xy[:, :, z], good[:, :, a] & good[:, :, z])
    magnitude = np.linalg.norm(facing, axis=-1, keepdims=True)
    # Shoulder-only coverage avoids interpreting the model's pelvis fallback as shoulder orientation.
    add("body_facing", facing / magnitude.clip(1e-6),
        good[:, :, [5, 6]].all(-1) & (magnitude[..., 0] >= .03))
    ears = (xy[:, :, 3] + xy[:, :, 4]) / 2
    eyes = (xy[:, :, 1] + xy[:, :, 2]) / 2
    add("head", xy[:, :, 0] - ears, good[:, :, [0, 3, 4]].all(-1))
    add("head", xy[:, :, 0] - eyes, good[:, :, [0, 1, 2]].all(-1))
    add("shoulder_trunk", (xy[:, :, 5] + xy[:, :, 6]) / 2,
        good[:, :, [5, 6, 11, 12]].all(-1))
    add("pelvis_proxy", -(xy[:, :, 15] + xy[:, :, 16]) / 2,
        good[:, :, [11, 12, 15, 16]].all(-1))
    for joint, reference in ((13, 11), (14, 12), (15, 13), (16, 14)):
        add("knee_ankle", xy[:, :, joint] - xy[:, :, reference],
            good[:, :, joint] & good[:, :, reference])
    for j in range(17):
        add("full", xy[:, :, j], good[:, :, j] & good[:, :, [11, 12]].all(-1))
    return {name: (np.stack([x for x, _ in pairs], axis=2),
                   np.stack([m for _, m in pairs], axis=2)) for name, pairs in feature.items()}


def static_dynamic(x, valid):
    t = x.shape[1]
    static = np.where(valid[:, -1, :, None], x[:, -1], 0).reshape(len(x), -1)
    paired = valid[:, :-1] & valid[:, -1:]
    dynamic = np.where(paired[..., None], x[:, :-1] - x[:, -1:], 0).reshape(len(x), -1)
    visibility = valid.reshape(len(x), -1).astype(float)
    assert dynamic.shape[1] == static.shape[1] * (t - 1)
    return visibility, static, dynamic


def fit_residual(x, tr, te, target):
    train = x[tr]
    center = train.mean(0)
    scale = train.std(0).clip(.025)
    z = (train - center) / scale
    held = (x[te] - center) / scale
    response = target[tr].reshape(len(tr), -1)
    centered = response - response.mean(0)
    penalty = .15 * len(tr)
    coef = np.linalg.solve(z.T @ z + penalty * np.eye(z.shape[1]), z.T @ centered)
    return (held @ coef + response.mean(0)).reshape(len(te), *target.shape[1:])


@torch.inference_mode()
def paths(net, gd, sc=None, ids=None):
    idx = torch.arange(len(gd["history"])) if ids is None else torch.from_numpy(ids)
    return _fwd_rimm(net, gd, sc, None, idx)["paths"][:, 0].numpy()


def ridge_fold(b, gd, components, base, tr, te, out):
    truth = b["truth"]
    out["motion_5cm"][te] = errors(paths(base, gd, ids=te), truth[te])
    with patch(RELAX, 1e-6):
        prediction = paths(base, gd)
        basis = no_pose_axis(gd["history"])[1].numpy()
    out["motion_relaxed"][te] = errors(prediction[te], truth[te])
    delta = gd["history"].diff(dim=1).numpy()
    motion = np.einsum("ntd,ndk->ntk", delta, basis).reshape(len(truth), -1)
    # Model corrections in the same past-motion basis, with no pose-based direction recovery.
    target = np.einsum("ntd,ndk->ntk", truth - prediction, basis)

    def score(name, x):
        correction = fit_residual(x, tr, te, target)
        corrected = prediction[te] + np.einsum("ntk,ndk->ntd", correction, basis[te])
        out[name][te] = errors(corrected, truth[te])

    score("motion_residual", motion)
    for part, (x, valid) in components.items():
        if part == "body_facing":
            x = np.einsum("ntpd,ndk->ntpk", x, basis)
        visibility, static, dynamic = static_dynamic(x, valid)
        score(f"{part}_visibility", np.column_stack((motion, visibility)))
        score(f"{part}_static", np.column_stack((motion, visibility, static)))
        score(f"{part}_dynamic", np.column_stack((motion, visibility, static, dynamic)))


def joint_fold(b, gd, sc, frozen, sc_frozen, base, tr, te, out, seed, state, epochs):
    groups, truth = b["grp"], b["truth"]
    cfg = calibrate_source_rimm_params(gd["history"][tr], gd["obs_dt"][tr], gd["fut_s"][tr],
                                      gd["truth"][tr], groups[tr])
    assert cfg == base.rimm_cfg
    with patch(RELAX, 1e-6), patch(FRENET, no_pose_axis):
        if not state.exists():
            both = _fit_rimm_3arm_fold(seed, "Arm3_SkeletonPlusTrajectory", cfg, groups, gd, sc, tr, CPU, epochs=epochs)
            temp = state.with_suffix(".tmp")
            torch.save(both.state_dict(), temp)
            temp.replace(state)
        else:
            both = type(base)(use_pose=True, use_interaction=False, use_ray_aniso_gain=False,
                              use_aid_pose=True, use_usable_shutoff=True, rimm_cfg=cfg).eval()
            both.load_state_dict(torch.load(state, map_location="cpu", weights_only=True))
        off = {**gd, "m_pose": torch.zeros_like(gd["m_pose"])}
        # Keep visibility/gates held fixed when testing orientation channels.
        visibility = {**gd, **{k: torch.zeros_like(gd[k]) for k in POSE_KEYS[:3]}}
        visibility["bio_even"][..., 10] = gd["bio_even"][..., 10]
        sc_visibility = {k: v if k.startswith("q_") else torch.zeros_like(v) for k, v in sc.items()}
        orientation = {**visibility, "pose_vec_world": visibility["pose_vec_world"].clone()}
        orientation["pose_vec_world"][:, :, 0] = frozen["pose_vec_world"][:, :, 0]
        for name, model, data, stats in (
            ("motion_relaxed", base, gd, None), ("joint_dynamic", both, gd, sc),
            ("joint_frozen", both, frozen, sc_frozen), ("joint_off", both, off, sc),
            ("joint_visibility", both, visibility, sc_visibility),
            ("joint_static_facing", both, orientation, sc_visibility),
        ):
            out[name][te] = errors(paths(model, data, stats, te), truth[te])


def matched_motion_fold(b, gd, base, tr, te, out, seed, state, epochs):
    groups, truth = b["grp"], b["truth"]
    cfg = calibrate_source_rimm_params(gd["history"][tr], gd["obs_dt"][tr], gd["fut_s"][tr],
                                      gd["truth"][tr], groups[tr])
    assert cfg == base.rimm_cfg
    with patch(RELAX, 1e-6):
        if not state.exists():
            fitted = _fit_rimm_3arm_fold(seed, "Arm2_TrajectoryOnly_5Frame", cfg,
                                         groups, gd, None, tr, CPU, epochs=epochs)
            temp = state.with_suffix(".tmp")
            torch.save(fitted.state_dict(), temp)
            temp.replace(state)
        else:
            fitted = type(base)(use_pose=False, use_interaction=False, use_ray_aniso_gain=False,
                                use_aid_pose=True, use_usable_shutoff=True, rimm_cfg=cfg).eval()
            fitted.load_state_dict(torch.load(state, map_location="cpu", weights_only=True))
        out["motion_relaxed"][te] = errors(paths(base, gd, ids=te), truth[te])
        out["motion_matched"][te] = errors(paths(fitted, gd, ids=te), truth[te])


def comparisons(kind):
    if kind == "matched-motion":
        return [("motion_matched", "motion_relaxed")]
    if kind == "joint":
        return [("joint_dynamic", "joint_frozen"), ("joint_dynamic", "joint_off"),
                ("joint_frozen", "joint_off"), ("joint_dynamic", "motion_relaxed"),
                ("joint_off", "motion_relaxed"), ("joint_static_facing", "joint_visibility"),
                ("joint_dynamic", "joint_static_facing"), ("joint_static_facing", "motion_relaxed")]
    pairs = [("motion_relaxed", "motion_5cm"), ("motion_residual", "motion_relaxed")]
    for p in PARTS:
        pairs += [(f"{p}_visibility", "motion_residual"), (f"{p}_static", f"{p}_visibility"),
                  (f"{p}_dynamic", f"{p}_static"), (f"{p}_dynamic", "motion_residual"),
                  (f"{p}_dynamic", "motion_relaxed")]
    return pairs


def report_cohorts(b, gd, results, pairs):
    groups, units = b["grp"], b["unit"]
    valid = motion_axes(gd)
    with patch(RELAX, 1e-6):
        relaxed = motion_axes(gd)
    cohorts = {}
    for name in COHORTS:
        mask = b["masks"][name]
        entry = cohorts[name] = {
            "n": int(mask.sum()), "missing_motion_axis_5cm": int((mask & ~valid).sum()),
            "missing_motion_axis_relaxed": int((mask & ~relaxed).sum()),
            "arms": {k: summarize(v.mean(0), mask, groups) for k, v in results.items()},
            "paired": {},
        }
        for a, z in pairs:
            diff = results[a] - results[z]
            row = entry["paired"][f"{a}__minus__{z}"] = contrast(diff, mask, groups, units)
            row["fde"] = contrast(diff[..., ::-1], mask, groups, units)
            row["by_site"] = {}
            for site in np.unique(groups[mask]):
                site_mask = mask & (groups == site)
                row["by_site"][site] = {
                    "n": int(site_mask.sum()), "clip_n": len(np.unique(units[site_mask])),
                    **contrast(diff, site_mask, groups, units),
                }
    return cohorts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("staged", type=Path)
    ap.add_argument("motion_cache", type=Path)
    ap.add_argument("--kind", choices=["ridge", "joint", "matched-motion"], default="ridge")
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--state-dir", type=Path, default=Path("/tmp/wave96_checkpoints"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--joint-reference", type=Path, help="Joint run JSON with matching seed order for a comparison.")
    args = ap.parse_args(argv)
    torch.set_num_threads(1)
    args.state_dir.mkdir(parents=True, exist_ok=True)
    b = load_data(args.staged)
    groups = b["grp"]
    pairs = comparisons(args.kind)
    arms = sorted({arm for p in pairs for arm in p})
    metadata = {
        "kind": args.kind, "seeds": list(args.seeds), "epochs_joint_only": args.epochs,
        "scope": "Same PINNS examples, 2 or 5 observed frames at 10 Hz, 4 held-out sites. 3 s slot-0 ADE/FDE. No neighbors or ray gain. Negative deltas favor first arm.",
        "training_targets": "Source-only original PINNS 5-frame/3-second action labels and future trajectory supervision match the Wave 93 and Wave 95 training contracts. Held-site labels are used only to score fixed cohorts, and inputs to the 2-frame model exclude the earlier three positions and poses.",
        "axis": "Data-shared motion-only axis with 1e-6 m threshold unless explicitly motion_5cm. No pose axis backup.",
        "ridge": "Fixed per-seed trajectory checkpoints and separate source-only ridge fit to forecast residuals using source in-sample baseline predictions. Visibility-only and static comparisons. Motion residual control uses observed position differences. Geometry dynamic terms are each earlier frame minus last, only when both observed. Fixed standardized L2 penalty 0.15 x source N.",
        "anatomy": "2D image geometry. Face/ear/eye offsets proxy head orientation. Shoulder line and hip-relative shoulder midpoint proxy torso rotation/lean. Pelvis line and hip midpoint relative to ankle midpoint proxy weight shift. Knee/ankle link coordinates proxy articulation. Full is all 17 hip-relative landmark coordinates. Body facing uses only normalized observed shoulder-derived ground directions, expressed in the fixed motion basis; it excludes hip fallback. Absolute rotation, gaze and true center of mass are unobserved.",
        "joint": "Train each native length with relaxed motion axis and no pose fallback in training and evaluation. Frozen replaces all learned pose geometry with terminal geometry and zeros derived differences, preserving actual confidence/availability gates. Pose off zeros modality availability. Static facing keeps the terminal coronal vector (shoulders with pelvis fallback), no other geometry, versus a gates-only tensor. These are fixed-weight interventions with partial inputs outside the joint training distribution. The fixed-weight interventions probe use by the trained model.",
        "matched_motion": "Refit the motion-only arm with the same relaxed axis, source folds, seeds, schedule, and loss as the joint arm. Compare to both the fixed Wave 93 evaluation and a completed joint run with identical example ordering.",
        "intervals": "Descriptive 5000 paired whole-clip draws on seed-averaged errors. Site-equal draws stratified by site; pooled resamples clips across sites. No multiplicity adjustment.",
    }
    report = {**metadata, "lengths": {}}
    if args.joint_reference:
        assert args.kind == "matched-motion"
        reference = json.loads(args.joint_reference.read_text())
        assert reference["kind"] == "joint" and reference["seeds"] == list(args.seeds)
        assert reference["epochs_joint_only"] == args.epochs
    for t in (2, 5):
        gd, sc, frozen, sc_frozen, components = dataset(b, args.staged, t)
        assert all(not gd[k].count_nonzero() for k in ("edges", "is_car", "nbr_mask"))
        results = {a: [] for a in arms}
        for seed in args.seeds:
            out = {a: np.full((len(groups), 2), np.nan) for a in arms}
            for site in np.unique(groups):
                tr, te = np.flatnonzero(groups != site), np.flatnonzero(groups == site)
                suffix = "" if t == 5 else str(t)
                base = load_model(args.motion_cache / f"{seed}_{site}_motion{suffix}.pt", False)
                if args.kind == "ridge":
                    ridge_fold(b, gd, components, base, tr, te, out)
                elif args.kind == "joint":
                    state = args.state_dir / f"wave96_{args.epochs}ep_{t}f_{seed}_{site}.pt"
                    joint_fold(b, gd, sc, frozen, sc_frozen, base, tr, te, out, seed, state, args.epochs)
                else:
                    state = args.state_dir / f"wave96_motion_{args.epochs}ep_{t}f_{seed}_{site}.pt"
                    matched_motion_fold(b, gd, base, tr, te, out, seed, state, args.epochs)
                print(f"finished {args.kind} {t}f seed={seed} site={site}", flush=True)
            for a in arms:
                assert np.isfinite(out[a]).all(), (a, t, seed)
                results[a].append(out[a])
        results = {a: np.stack(v) for a, v in results.items()}
        rows = pairs.copy()
        if args.joint_reference:
            raw_joint = args.joint_reference.with_name(f"{args.joint_reference.stem}_{t}f_errors.npz")
            with np.load(raw_joint) as saved:
                np.testing.assert_allclose(saved["motion_relaxed"], results["motion_relaxed"], rtol=0, atol=1e-10)
                for arm in ("joint_dynamic", "joint_frozen", "joint_static_facing", "joint_off"):
                    results[arm] = saved[arm]
                    rows.append((arm, "motion_matched"))
        raw = args.output.with_name(f"{args.output.stem}_{t}f_errors.npz")
        np.savez_compressed(raw, **results)
        report["lengths"][t] = report_cohorts(b, gd, results, rows)
        temp = args.output.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temp.replace(args.output)
        print(f"wrote {args.output} after {t} frames", flush=True)


if __name__ == "__main__":
    main()
