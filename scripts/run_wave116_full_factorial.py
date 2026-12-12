"""Full history x pose x neighborhood x action-supervision factorial for PINNS.
Pass STAGED SCRATCH --prepare, then --seed S once per W93 seed, then --merge.
Requires the corresponding W106 paired files. All predictions use direct slot 0.
"""
import argparse
import hashlib
import json
import time
from itertools import product
from pathlib import Path
import numpy as np
import torch
from scripts.run_wave106_module_boundaries import (
    CPU, ROOT, SEEDS, load_data, pose_stats, metrics, _fwd_rimm, calibrate_source_rimm_params,
    _fit_matched_rimm_variant, cohorts, average_by_site, condition_intervals, rounded)
from scripts.run_wave99_action_supervision import without_action_labels
from scripts.run_wave93_observation_boundary import _load_pinns_raw_camera_aux
from scripts.run_o2_hetero_graph_pinns_and_dut import _pinns_window_edges
from scripts.benchmark_heldout_sites import load_site_windows
from src.data.pinns_extractor import _parse_pinns_label_file, _check_right_handed_homography
from src.data.features import build_pose_and_quality_features
from scripts.ppt_mainline_o2_models import build_ground_pose_o2_inputs

LENGTHS = (5,2,3,4)
BITS = tuple(product((0,1),repeat=3))
LABELS = {(0,0):"motion_ray",(1,0):"pose_ray",(0,1):"neighbors_ray",(1,1):"full"}


def short_edges(snaps,idx):
    n=len(snaps)
    if n<2 or n>5:
        raise ValueError("2..5 frames required")
    edges,cars,valid=_pinns_window_edges([{} for _ in range(5-n)]+snaps,idx)
    edges[:,7:] = np.rint(edges[:,7:]*5.) / n
    return edges,cars,valid


def input_digest(values):
    h=hashlib.sha256()
    for k in sorted(values):
        v=np.ascontiguousarray(values[k])
        h.update(repr((k,v.dtype.str,v.shape)).encode())
        h.update(v.tobytes())
    return h.hexdigest()


def read_short_inputs(path):
    with np.load(path,allow_pickle=False) as z:
        values={k:z[k] for k in z.files if k!="input_sha256"}
        if "input_sha256" not in z or str(z["input_sha256"])!=input_digest(values):
            raise ValueError(f"Modified inputs: {path.name}")
    return values


def reject_previous_run(folder,seed=None,lengths=LENGTHS):
    """Never skip an expensive fit on the basis of an existing file name."""
    if seed is None:
        patterns=("short_input_*.npz","fit_*.pt","factor_*.npz","masked_*.npz")
    else:
        patterns=[f"{k}_{seed}_{t}_*.{ext}" for k,ext in
                  (("fit","pt"),("factor","npz"),("masked","npz")) for t in lengths]
    if any(next(folder.glob(pattern),None) is not None for pattern in patterns):
        raise FileExistsError("Existing W116 output. Use a clean W116 directory containing only W106 paired inputs.")


def prepare(b,args):
    reject_previous_run(args.scratch)
    meta=args.staged/"pinns_meta"
    groups,_,_=load_site_windows(meta)
    rows=[r for s in sorted(groups) for r in groups[s]]
    np.testing.assert_array_equal(b["unit"],[r.clip for r in rows])
    cam=_load_pinns_raw_camera_aux(meta,args.staged/"pose.npz")
    N=len(rows)
    all_edges = {t:np.zeros((N,12,9),dtype=np.float32) for t in LENGTHS}
    for clip in np.unique(b["unit"]):
        cal=json.loads((meta/"videos"/clip.rsplit("_",1)[0]/"calib.json").read_text())
        parsed=_parse_pinns_label_file(meta/"labels"/(clip+".txt"), _check_right_handed_homography(cal),cal["y_min"],cal["y_max"])
        snapshots={i:{(o["type"],int(o["id"])):np.array([o["wx"],o["wy"]],dtype=float) for o in v
                      if o["type"] in ("Person","Car")} for i,v in parsed.items()}
        for i in np.flatnonzero(b["unit"]==clip):
            r=rows[i]
            snaps=[snapshots[t] for t in range(r.t0-4,r.t0+1)]
            for t in LENGTHS:
                all_edges[t][i],_,_=short_edges(snaps[-t:],r.person_id)
    np.testing.assert_allclose(all_edges[5],b["gd"]["edges"].numpy(),atol=1e-7)
    with np.load(args.staged/"pose.npz") as z:
        lookup=dict(zip(zip(z["clip"],z["person_id"],z["t0"]),z["img_h"]))
        height=[float(lookup[r.clip,r.person_id,r.t0]) for r in rows]
        kp_type,bb_type=z["hist_kpts"].dtype,z["hist_bbox"].dtype
    for t in LENGTHS:
        kp=torch.from_numpy(cam["kpts_f64"][:,-t:].numpy().astype(kp_type))
        bb=torch.from_numpy(cam["bbox_f64"][:,-t:].numpy().astype(bb_type))
        q=np.stack([build_pose_and_quality_features(k.numpy(),v.numpy(),np.ones(t,dtype=np.float32),h)[1]
                    for k,v,h in zip(kp,bb,height)])
        gd=build_ground_pose_o2_inputs(b["gd"]["history"][:,-t:],kp,bb,torch.from_numpy(cam["h_mats"]),torch.from_numpy(cam["y_sums"]))
        pack={k:gd[k].numpy() for k in ("pose_vec_world","m_pose","bio_even","signed_knee")}
        pack.update(quality=q,edges=all_edges[t])
        if t==5:
            for k,v in pack.items():
                np.testing.assert_array_equal(v,b["gd"][k].numpy())
        np.savez_compressed(args.scratch/f"short_input_{t}.npz",input_sha256=input_digest(pack),**pack)
        print("verified",t,flush=True)


def job(b,args):
    seed=args.seed
    reject_previous_run(args.scratch,seed,args.lengths)
    g=b['grp']
    tic=time.time()
    for t in args.lengths:
        gd=b["gd"].copy()
        z=read_short_inputs(args.scratch/f"short_input_{t}.npz")
        gd.update({k:torch.from_numpy(v) for k,v in z.items()})
        signature=input_digest(z)
        for name in ("history","bbox_h","ank_conf"):
            gd[name]=gd[name][:,-t:]
        gd['obs_dt']=gd['obs_dt'][:,-(t-1):]
        sc=pose_stats(gd,b["kpts"][:,-t:],b["bbox"][:,-t:])
        jac=b["jac"][:,-t:]
        neutral=without_action_labels(gd)
        for s in sorted(set(g)):
            dest=args.scratch/f"factor_{seed}_{t}_{s}.npz"
            tr,te=np.flatnonzero(g!=s),np.flatnonzero(g==s)
            ix=torch.from_numpy(te)
            cfg=calibrate_source_rimm_params(gd["history"][tr],gd["obs_dt"][tr],gd["fut_s"][tr],gd["truth"][tr],g[tr])
            score=np.full((2,2,2,len(te),3,2),np.nan)
            for p,n,a in BITS:
                if t==5 and a and not args.save_models:
                    with np.load(args.scratch/f"paired_{seed}.npz") as z:
                        np.testing.assert_array_equal(z['truth'],b['truth'])
                        np.testing.assert_array_equal(z['observed'],b['hist'])
                        score[p,n,a]=z[LABELS[p,n]][te]
                    continue
                checkpoint=args.scratch/f"fit_{seed}_{t}_{s}_{p}{n}{a}.pt"
                if t==5 and p and n and a and args.saved:
                    from scripts.run_wave93_observation_boundary import load_model
                    model=load_model(args.saved/f"{seed}_{s}_full.pt",True)
                    assert cfg==model.rimm_cfg
                else:
                    model=_fit_matched_rimm_variant(seed,bool(p),bool(n),True,cfg,g,gd if a else neutral,
                                             sc if p else None,jac,tr,128,30,1.8e-3,CPU)
                with torch.inference_mode():
                    pred=_fwd_rimm(model,gd,sc if p else None,jac,ix)["paths"][:,0].numpy()
                score[p,n,a]=metrics(pred,b["truth"][te])
                if args.save_models:
                    if t==5 and a:
                        with np.load(args.scratch/f"paired_{seed}.npz") as z:
                            np.testing.assert_allclose(score[p,n,a],z[LABELS[p,n]][te],rtol=0,atol=1e-6)
                    tmp=checkpoint.with_suffix(".tmp")
                    torch.save(dict(weights=model.state_dict(),cfg={k:float(v) for k,v in cfg.items()},
                                    input_sha256=signature,seed=seed,site=str(s),bits=(p,n,a),length=t,
                                    errors=torch.from_numpy(score[p,n,a])),tmp)
                    tmp.replace(checkpoint)
            assert np.isfinite(score).all()
            tmp=dest.with_suffix(".tmp.npz")
            np.savez_compressed(tmp,errors=score,te=te,seed=seed,length=t,truth=b["truth"][te],input_sha256=signature)
            tmp.replace(dest)
            print(seed,t,s,round(time.time()-tic,1),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("staged",type=Path)
    p.add_argument("scratch",type=Path)
    p.add_argument("--lengths",type=int,nargs="+",default=LENGTHS,choices=LENGTHS)
    p.add_argument("--save-models",action="store_true")
    p.add_argument("--saved",type=Path)
    m=p.add_mutually_exclusive_group(required=True)
    m.add_argument("--seed",type=int,choices=SEEDS)
    m.add_argument("--prepare",action="store_true")
    m.add_argument("--merge",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(1)
    b=load_data(args.staged)
    if args.prepare: prepare(b,args)
    elif args.merge:
        from scripts.wave116_report import merge
        merge(b,args)
    else: job(b,args)
