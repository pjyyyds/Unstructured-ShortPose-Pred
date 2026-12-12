"""Single-path spatial keypoint masking after training, holding boxes, tracks and neighbors fixed."""
import argparse
import json
import torch
import numpy as np
from pathlib import Path
from scripts.run_wave93_observation_boundary import masked_pose, _load_pinns_raw_camera_aux
from scripts.run_wave107_ip_boundary import (
    CPU, SEEDS, ROOT, age_bit, load_data, _fit_joint_ip_and_ta_fold, _infer_joint_ip_and_ta,
    make_state, cohorts, metrics, rounded, average_by_site, condition_intervals)
from src.models.observation_boundary import spatial_mask


def run(b,args):
    g = b["grp"]
    cam = _load_pinns_raw_camera_aux(args.staged/"pinns_meta",args.staged/"pose.npz")
    new = age_bit(args.staged)
    states = {"clean":make_state(b,True,True)}
    for direction in ("bottom","left"):
        for pct in (10,25,40,50,60,75,90,100):
            gd,_ = masked_pose(b,cam,direction,pct/100.)
            kp = spatial_mask(cam["kpts_f64"],cam["bbox_f64"],direction,pct/100.)
            states[direction+str(pct)] = make_state(dict(b,gd=gd,kpts=kp.to(b["kpts"].dtype)),True,True)
    err = {k:np.full((len(g),2),np.nan) for k in states}
    for s in np.unique(g):
        tr,te = np.flatnonzero(g!=s),np.flatnonzero(g==s)
        fit = _fit_joint_ip_and_ta_fold(args.seed,True,g,b["gd"],states["clean"]["sc"],b["jac"],
            states["clean"],b["truth"],b["ya"],b["va"],b["onset"],new,tr,.1,128,30,CPU)
        for k,st in states.items():
            paths = _infer_joint_ip_and_ta(st,new,te,torch.from_numpy(te),fit)["IP_RIMM_SCPA_StrictO2_Top1"]
            err[k][te] = metrics(paths,b["truth"][te])[:,-1]*100
        print(s,flush=True)
    assert all(np.isfinite(x).all() for x in err.values())
    np.testing.assert_array_equal(err["bottom100"],err["left100"])
    with np.load(args.scratch/f"ip_{args.seed}.npz") as z:
        np.testing.assert_allclose(err["clean"],100*z["ip"][:,-1],atol=1.e-5,rtol=0)
    np.savez_compressed(args.scratch/f"occ_{args.seed}.npz",**err)


def merge(b,args):
    data = {}
    for seed in SEEDS:
        with np.load(args.scratch/f"occ_{seed}.npz") as z:
            for k in z.files:
                data.setdefault(k,[]).append(z[k])
    values = {k:np.mean(v,0) for k,v in data.items()}
    g = b["grp"]
    u = np.array([c.rsplit("_",1)[0] for c in b["unit"]])
    masks = cohorts(b,args.staged)
    report = {}
    for name in (*b["masks"],"audit_static","audit_pers","audit_veh"):
        m = masks[name]
        clean = values["clean"][m]
        good = clean[:,0]<=50
        results = {}
        for k,v in values.items():
            a = v[m]
            delta = a-clean
            results[k] = dict(ade_fde_cm=rounded(average_by_site(a,g[m])),
                delta=rounded(average_by_site(delta,g[m])),delta_ci=rounded(condition_intervals(delta,g[m],u[m])[0]),
                retained_good=int(np.sum(good & (a[:,0]<=50))), lost_good=int(np.sum(good & (a[:,0]>50))),
                newly_good=int(np.sum(~good & (a[:,0]<=50))),worse_gt5=int(np.sum(delta[:,0]>5.)),
                better_gt5=int(np.sum(delta[:,0]<-5.)))
        report[name] = dict(n=int(m.sum()),n_good_clean=int(sum(good)),results=results)
    out = dict(seeds=SEEDS,protocol="PINNS IP 5 seeds, fixed complete track, neighbor and box inputs, spatially "
        "masked target keypoints for all five frames without retraining. Percentages denote fractions "
        "of bounding-box height (bottom) or width (left). Not true image occlusion. "
        "Site-equal ADE/FDE cm, errors averaged across seeds per window, pointwise condition bootstrap. "
        "Good = mean ADE no more than 50cm, a retrospective description, not a gate.",groups=report)
    (ROOT/"results/wave115_ip_occlusion.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("staged",type=Path)
    p.add_argument("scratch",type=Path)
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument("--seed",type=int,choices=SEEDS)
    m.add_argument("--merge",action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    (merge if args.merge else run)(load_data(args.staged),args)
