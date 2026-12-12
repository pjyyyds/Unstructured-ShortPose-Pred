"""Short observations: does a matched, hip-centred skeleton improve position forecasts?
Run with PYTHONPATH=.:../pydeps python scripts/run_wave95_short_history_pose.py STAGED_PINNS
Optionally supply --motion-cache pointing at Wave 93 native-length checkpoints.
"""
from __future__ import annotations
import argparse
from unittest.mock import patch
from scripts.ppt_mainline_o2_models import local_frenet_with_pose, AXIS_THRESHOLD_M
import json
from pathlib import Path
import numpy as np
import torch

from scripts.run_wave90_skeleton_vs_trajectory_3arm_20seed import (
    _fit_rimm_3arm_fold, _fwd_rimm, build_hip_aligned_pinns_pose_tensors,
    calibrate_source_rimm_params, fit_pinns_ground_homography, make_zero_neighbor_bundle,
)
from scripts.run_wave93_native_lengths import short_inputs
from scripts.run_wave93_observation_boundary import (
    CPU, ROOT, SEEDS, errors, load_data, load_model, paired_ci, summarize,
)

ARMS = ("motion","joint","joint_pose_off","joint_no_pose_axis","motion_relax_axis")


def prepare(b, staged, t):
    h, y = np.zeros((len(b["grp"]), 3, 3)), np.zeros(len(b["grp"]))
    for clip in np.unique(b["unit"]):
        path = staged / "pinns_meta/videos" / clip.rsplit("_",1)[0] / "calib.json"
        h[b["unit"]==clip], y[b["unit"]==clip] = fit_pinns_ground_homography(json.loads(path.read_text()))
    gd = short_inputs(make_zero_neighbor_bundle(b["gd"]), t)
    pack = build_hip_aligned_pinns_pose_tensors(
        gd["history"], b["kpts"][:,-t:].double(), b["bbox"][:,-t:].double(),
        torch.from_numpy(h), torch.from_numpy(y))
    for k in ("bio_even","pose_vec_world","signed_knee","quality","m_pose","bbox_h","ank_conf"):
        gd[k] = pack[k]
    return gd, pack["split_covis"]


def motion_axes(gd):
    return local_frenet_with_pose(gd["history"], None, False)[2].numpy()


def disable_pose_basis(history, pose_vec_world=None, use_pose_backup=False):
    return local_frenet_with_pose(history, None, False)


def run_one(job):
    t, seed = job
    gd, sc = prepared[t]
    groups = b["grp"]
    off = {**gd, "m_pose":torch.zeros_like(gd["m_pose"])}
    out = {k:np.full((len(groups),2), np.nan) for k in ARMS}
    for site in np.unique(groups):
        tr, te = np.flatnonzero(groups!=site), np.flatnonzero(groups==site)
        idx = torch.from_numpy(te)
        cfg = calibrate_source_rimm_params(gd["history"][tr],gd["obs_dt"][tr],
            gd["fut_s"][tr],gd["truth"][tr],groups[tr])
        if args.motion_cache:
            suffix = "" if t==5 else str(t)
            base = load_model(args.motion_cache / f"{seed}_{site}_motion{suffix}.pt",False)
            assert cfg == base.rimm_cfg
        else:
            base = _fit_rimm_3arm_fold(seed, "Arm2_TrajectoryOnly_5Frame",cfg,groups,off,None,tr,CPU)
        both = _fit_rimm_3arm_fold(seed, "Arm3_SkeletonPlusTrajectory",cfg,groups,gd,sc,tr,CPU)
        with torch.inference_mode():
            for name, net, data, stats in [
                ("motion",base,off,None), ("joint",both,gd,sc), ("joint_pose_off",both,off,sc)]:
                paths = _fwd_rimm(net,data,stats,None,idx)["paths"][:,0].numpy()
                out[name][te] = errors(paths,b["truth"][te])
            # Hold all learned weights fixed. Only the model-internal axis selection changes.
            with patch("src.models.rimm_ah_scpa.local_frenet_with_pose",disable_pose_basis):
                p = _fwd_rimm(both,gd,sc,None,idx)["paths"][:,0].numpy()
                out["joint_no_pose_axis"][te] = errors(p,b["truth"][te])
            with patch("scripts.ppt_mainline_o2_models.AXIS_THRESHOLD_M",1e-6):
                p = _fwd_rimm(base,off,None,None,idx)["paths"][:,0].numpy()
                out["motion_relax_axis"][te] = errors(p,b["truth"][te])
    good = motion_axes(gd)
    np.testing.assert_allclose(out["joint"][good],out["joint_no_pose_axis"][good],atol=1e-7)
    assert all(np.isfinite(x).all() for x in out.values())
    print(f"done: frames={t}, seed={seed}",flush=True)
    return t, seed, out


def contrast(diff, mask, groups, units):
    v = diff[:,mask,0].mean(0)
    g, u = groups[mask], units[mask]
    sites = np.unique(g)
    return dict(ade_cm=round(100*np.mean([v[g==s].mean() for s in sites]),4),
        site_equal_ci95_cm=paired_ci(v,g,u),pooled_cm=round(100*v.mean(),4),
        pooled_ci95_cm=paired_ci(v,np.zeros(len(v)),u),
        seed_site_equal_delta_cm=np.round(100*np.mean([diff[:,mask & (groups==s),0].mean(1)
                                                     for s in sites],axis=0),4).tolist())


def collect(shards, b):
    result = dict(protocol="PINNS 10 Hz. Last 2/3/4/5 positions and matched hip-centred keypoints. "
        "Train each length, no padding, 4-site LOSO, no interaction or ray gain, Wave 90 30-epoch slot 0. "
        "3 s ADE and FDE in cm. Compare separate fits and fixed joint weights with pose switched off. "
        "Signs are joint minus reference. Negative favors adding pose. Paired 5000 within-site clip draws "
        "on seed-mean errors. Pooled draws resample entire clips. Intervals are descriptive, no multiplicity adjustment.",
        seeds=list(SEEDS), lengths={},interactions={},
        axis_ablation=dict(original_threshold_m=AXIS_THRESHOLD_M, relaxed_threshold_m=1e-6,
            note="Post hoc mechanism probe. No retraining. joint_no_pose_axis disables pose direction backup only. "
                 "motion_relax_axis lets the trajectory-only model use tiny nonzero displacements. "
                 "No motion axis means no earlier point at least 5 cm from the current position."))
    indexed = {(t,seed):o for t,seed,o in shards}
    assert len(indexed)==4*len(SEEDS)
    delta = {}
    base93 = json.loads((ROOT/'results/wave93_native_lengths.json').read_text())['pinns']
    prior90 = json.loads((ROOT/'results/wave90_skeleton_vs_trajectory_3arm_20seed_verified.json').read_text())['pinns_loso_5seed']
    for t in (2,3,4,5):
        rows = result["lengths"][t] = {}
        scores = {k:np.stack([indexed[t,s][k] for s in SEEDS]) for k in ARMS}
        delta[t] = scores["joint"]-scores["motion"]
        valid = motion_axes(short_inputs(b["gd"],t))
        for name,m in b["masks"].items():
            r = rows[name] = {k:summarize(v.mean(0),m,b["grp"]) for k,v in scores.items()}
            r['joint_minus_motion'] = contrast(delta[t],m,b["grp"],b["unit"])
            r['joint_minus_off'] = contrast(scores["joint"]-scores["joint_pose_off"],m,b["grp"],b["unit"])
            r["joint_minus_no_pose_axis"] = contrast(scores["joint"]-scores["joint_no_pose_axis"],m,b["grp"],b["unit"])
            r["joint_minus_relaxed_motion"] = contrast(scores["joint"]-scores["motion_relax_axis"],m,b["grp"],b["unit"])
            r["motion_axis_unavailable_n"] = int((m & ~valid).sum())
            r["by_site"] = {}
            for g in np.unique(b["grp"][m]):
                take = m & (b["grp"]==g)
                r["by_site"][str(g)] = dict(n=int(take.sum()),no_motion_axis=int((take&~valid).sum()),
                    joint_minus_motion_cm=round(100*delta[t][:,take,0].mean(),4),
                    joint_minus_off_cm=round(100*(scores["joint"]-scores["joint_pose_off"])[:,take,0].mean(),4))
            assert abs(r["motion"]["ade_cm"]-base93[str(t)][name]["native"]["ade_cm"]) < .001
            if t==5:
                old = prior90[name]["models"]["Arm3_SkeletonPlusTrajectory"]["group_equal"]["ade_m"]
                assert abs(r["joint"]["ade_cm"]-100*old) < .001
    for t in (2,3,4):
        result["interactions"][f"pose_delta_{t}f_minus_5f"] = {
            name:contrast(delta[t]-delta[5],m,b["grp"],b["unit"]) for name,m in b["masks"].items()}
    return result


if __name__ == '__main__':
    import multiprocessing as mp
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('staged',type=Path)
    parser.add_argument('--motion-cache',type=Path)
    parser.add_argument('--workers',type=int,default=1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    b = load_data(args.staged)
    prepared = {t:prepare(b,args.staged,t) for t in (2,3,4,5)}
    jobs = [(t,s) for t in (2,5,3,4) for s in SEEDS]
    if args.workers>1:
        with mp.get_context("fork").Pool(args.workers) as pool:
            shards = pool.map(run_one,jobs,chunksize=1)
    else:
        shards = list(map(run_one,jobs))
    report = collect(shards,b)
    dest = ROOT/'results/wave95_short_history_pose.json'
    dest.with_suffix('.tmp').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    dest.with_suffix('.tmp').replace(dest)
