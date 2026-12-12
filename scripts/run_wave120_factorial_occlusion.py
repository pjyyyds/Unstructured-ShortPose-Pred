"""Hold trained W116 models fixed. Mask target skeleton in image-box strips.
No change to center trajectory, box, homography, or neighbors. No model sees the masking percentages.
Run with STAGED SCRATCH --predict 5 2 3 4, then --merge after W116 finishes.
"""
import argparse
import csv
import hashlib
import inspect
import json
import numpy as np
from pathlib import Path
import torch
from scripts.run_wave116_full_factorial import (
    BITS, ROOT, SEEDS, CPU, load_data, _load_pinns_raw_camera_aux, build_ground_pose_o2_inputs,
    pose_stats, _fwd_rimm, metrics, rounded, read_short_inputs, input_digest)
from src.models.rimm_ah_scpa import O2RIMMAdaptiveHorizonSCPA6SlotNet
from src.models.observation_boundary import masked_quality, spatial_mask
from scripts.wave116_report import (SITES, GROUPS, label, build_masks, controls, site_average, clustered)
PCTS=(10,20,25,30,40,50,60,70,75,80,90,100)
CASES=[("clean",0)]+[(d,p) for d in ("bottom","left") for p in PCTS]


def make_inputs(b,cam,folder,t):
    """All quality and pose tensors are recomputed after restricting the input."""
    gd=b["gd"].copy()
    data=read_short_inputs(folder/f"short_input_{t}.npz")
    gd.update({k:torch.from_numpy(v) for k,v in data.items()})
    for k in ("history","bbox_h","ank_conf"):
        gd[k]=gd[k][:,-t:]
    gd["obs_dt"]=gd["obs_dt"][:,-(t-1):]
    h,y=torch.from_numpy(cam["h_mats"]),torch.from_numpy(cam["y_sums"])
    k0,bb=cam["kpts_f64"][:,-t:].float(),cam["bbox_f64"][:,-t:].float()
    assert torch.equal(k0,b["kpts"][:,-t:]) and torch.equal(bb,b["bbox"][:,-t:])
    views=[]
    for direction,pct in CASES:
        data=gd.copy()
        kp=k0 if pct==0 else spatial_mask(k0,bb,direction,pct/100.)
        if pct>0:
            gp=build_ground_pose_o2_inputs(gd["history"],kp,bb,h,y)
            for k in ("bio_even","pose_vec_world","signed_knee","m_pose"):
                data[k]=gp[k]
            data["quality"]=masked_quality(kp,bb,gd["quality"])
            data["ank_conf"]=kp[:,:,15:17,2].mean(2).clamp(0.,1.)
        views.append((data,pose_stats(data,kp,bb)))
    return views


def provenance(scratch,t,seed,s,signature):
    """A stale checkpoint, input array or mask definition invalidates the whole fold."""
    h=hashlib.sha256(repr((signature,t,seed,str(s),CASES,BITS)).encode())
    for fn in (masked_quality,spatial_mask,build_ground_pose_o2_inputs,make_inputs,predict):
        h.update(inspect.getsource(fn).encode())
    for p,n,a in BITS:
        path=scratch/f"fit_{seed}_{t}_{s}_{p}{n}{a}.pt"
        h.update(path.read_bytes())
    return h.hexdigest()


def model(path,p,n,signature,identity):
    f=torch.load(path,map_location=CPU,weights_only=True)
    if "input_sha256" not in f or (f["input_sha256"]!=signature or
            (f["seed"],f["site"],f["length"],f["bits"])!=identity):
        raise ValueError(f"Mismatched training shard {path.name}")
    net=O2RIMMAdaptiveHorizonSCPA6SlotNet(use_pose=bool(p),use_interaction=bool(n),
            use_ray_aniso_gain=True,use_aid_pose=True,use_usable_shutoff=True,rimm_cfg=f["cfg"])
    net.load_state_dict(f["weights"])
    return net.eval(),f["errors"].numpy()


@torch.inference_mode()
def predict(b,args,t,cam):
    g=b["grp"]
    signature=input_digest(read_short_inputs(args.scratch/f"short_input_{t}.npz"))
    views=make_inputs(b,cam,args.scratch,t)
    quality=np.stack([v["quality"][:,0].numpy() for v,_ in views],axis=-1)
    assert abs(quality[:,-1]).max()==0
    for direction in ("bottom","left"):
        j=[i for i,(d,p) in enumerate(CASES) if d==direction or not p]
        assert np.max(np.diff(quality[:,j],axis=1))<=1e-6
    jac=b["jac"][:,-t:]
    for seed in SEEDS:
        for s in np.unique(g):
            te=np.flatnonzero(g==s)
            ix=torch.from_numpy(te)
            dest=args.scratch/f"masked_{seed}_{t}_{s}.npz"
            token=provenance(args.scratch,t,seed,s,signature)
            scores=np.full((len(te),8,len(CASES),2),np.nan)
            active=np.zeros((len(te),8,len(CASES)),dtype=bool)
            for i,(p,n,a) in enumerate(BITS):
                net,clean=model(args.scratch/f"fit_{seed}_{t}_{s}_{p}{n}{a}.pt",p,n,signature,(seed,s,t,(p,n,a)))
                for j,(gd,sc) in enumerate(views):
                    if not p and 0<j<len(views)-1: continue
                    out=_fwd_rimm(net,gd,sc if p else None,jac,ix)
                    scores[:,i,j]=metrics(out["paths"][:,0].numpy(),b["truth"][te])[:,-1]*100
                    active[:,i,j]=(out["gate_upper"]+out["gate_lower"]).numpy()>1e-8
                np.testing.assert_allclose(scores[:,i,0],clean[:,-1]*100,atol=1e-5,rtol=0)
                if not p:
                    np.testing.assert_array_equal(scores[:,i,-1],scores[:,i,0])
                    scores[:,i,1:]=scores[:,i,0:1]
            np.testing.assert_array_equal(scores[:,:,-1],scores[:,:,len(PCTS)])
            assert not active[:,:,-1].any() and np.isfinite(scores).all()
            tmp=dest.with_suffix(".tmp.npz")
            np.savez_compressed(tmp,te=te,scores=scores,valid=quality[te],active=active,provenance=token)
            tmp.replace(dest)
            print(seed,t,s,flush=True)


def load_scores(b,folder,t):
    g=b["grp"]
    signature=input_digest(read_short_inputs(folder/f"short_input_{t}.npz"))
    v=np.full((len(SEEDS),len(g),len(BITS),len(CASES),2),np.nan)
    active=np.zeros(v.shape[1:-1],dtype=bool)
    q=np.zeros((len(g),len(CASES)))
    for i,seed in enumerate(SEEDS):
        for s in np.unique(g):
            with np.load(folder/f"masked_{seed}_{t}_{s}.npz") as z:
                if "provenance" not in z or str(z["provenance"])!=provenance(folder,t,seed,s,signature):
                    raise ValueError(f"Rerun --predict {t}: the stored mask results are stale")
                ix=np.flatnonzero(g==s)
                np.testing.assert_array_equal(ix,z["te"])
                v[i,ix]=z["scores"]
                q[ix]=z["valid"]
                active[ix]|=z["active"]
    assert np.isfinite(v).all()
    return v.mean(0),q,active


def summarize(x,q,active,grp,units,tuned,bootstrap):
    n=len(grp)
    clean=x[:,:,:1,0]
    good=clean<=50
    now=x[:,:,:,0]
    d=now-clean
    valid=q.sum(0)
    frac=valid/valid[0] if valid[0] else np.zeros(len(valid))
    delta=site_average(d,grp)
    score=site_average(x,grp)
    base=site_average(tuned,grp)
    out=[]
    if bootstrap:
        pt,draws,*_=clustered(d.reshape(n,-1),grp,units,5000)
        np.testing.assert_allclose(pt,delta.ravel(),atol=.0001)
        ci=np.quantile(draws,[.025,.975],axis=0).T.reshape(len(BITS),len(CASES),2)
    for i in range(len(BITS)):
        out.append(dict(ade_fde=rounded(score[i]),mean_change=rounded(delta[i]),
            delta_ci=rounded(ci[i]) if bootstrap and len(np.unique(units))>len(np.unique(grp)) else None,
            versus_tuned=rounded(score[i,:,0]-base),
            n_good=int(good[:,i].sum()),kept=np.sum(good[:,i]&(now[:,i]<=50),0).tolist(),
            became_good=np.sum(~good[:,i]&(now[:,i]<=50),0).tolist(),
            worse5=(d[:,i]>5).sum(0).tolist(),better5=(d[:,i]<-5).sum(0).tolist(),
            worse20=(d[:,i]>20).sum(0).tolist(),active=active[:,i].sum(0).tolist()))
    return dict(n=n,conditions=len(set(units)),retained_joints=rounded(frac),models=out)


def merge(b,args):
    g=b["grp"]
    u=np.array([c.rsplit("_",1)[0] for c in b["unit"]])
    masks=build_masks(b,args.staged)
    tuned=controls(b,g)[:,1,0]
    out=dict(seeds=SEEDS, cases=CASES, labels=[label((5,*z))[2:] for z in BITS],
             protocol="Fixed W116 weights. Last 2/3/4/5 complete tracks, no central-position or box loss. "
             "Bottom: height fraction, left: width fraction. Independently mask every observed frame, recompute pose. "
             "Count good if five-seed mean 3-second ADE<=50 cm, worse5/20 if mean rises by over 5/20 cm. "
             "Retained keypoints = number still usable at confidence >=.20 over originally usable at .20; "
             "distinct from natural coverage at .28 divided by possible points. Active = any of five seeds. "
             "Site macro, conditional percentile 5000 group draws on key cells only. All exploratory.",
             lengths={})
    ref=json.loads((ROOT/"results/wave116_full_factorial.json").read_text())
    with (ROOT/"reviews/ShortPose_组合遮挡曲线.tsv").open("w",encoding="utf-8-sig",newline="") as f:
        wr=csv.writer(f,delimiter="\t")
        wr.writerow(["地点","分组","窗口","标定组","组合","方向","框遮挡百分比","原可用关键点保留比例_置信0.20","ADE","FDE","对未加遮挡增量","下限","上限","对调速匀速差","原达标","仍达标","新达标","恶化超5cm","改善超5cm","恶化超20cm","至少一种子姿态门开启窗数"])
        for t in range(2,6):
            x,q,active=load_scores(b,args.scratch,t)
            result={}
            for s in SITES:
                result[s]={}
                for group in ("all_1482","explicit_118","core_74","turn_55","car_99","audit_static","audit_veh","audit_pers","car_0to2","car_2to4","short","long"):
                    m=masks[group].copy()
                    if s!="macro":m&=g==s
                    if not m.any():continue
                    r=summarize(x[m],q[m],active[m],g[m],u[m],tuned[m],s=="macro" or group=="all_1482")
                    result[s][group]=r
                    for i,z in enumerate(r["models"]):
                        key=label((t,*BITS[i]))
                        j=ref["labels"].index(key)
                        expected=ref["breakdown"][s][group]["models"][j]["ade_fde"][-1]
                        np.testing.assert_allclose(z["ade_fde"][0],expected,atol=.0001,rtol=0)
                        for k,(direction,pct) in enumerate(CASES):
                            wr.writerow([SITES[s],GROUPS[group],r["n"],r["conditions"],key,
                                {"bottom":"底部","left":"左侧","clean":"原始"}[direction],pct,r["retained_joints"][k],
                                *z["ade_fde"][k],z["mean_change"][k],*(z["delta_ci"][k] if z["delta_ci"] else ["",""]),
                                z["versus_tuned"][k],z["n_good"],*[z[a][k] for a in ("kept","became_good","worse5","better5","worse20","active")]])
            out["lengths"][t]=result
    (ROOT/"results/wave120_factorial_occlusion.json").write_text(json.dumps(out,ensure_ascii=False,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("staged",type=Path)
    p.add_argument("scratch",type=Path)
    m=p.add_mutually_exclusive_group(required=True)
    m.add_argument("--predict",type=int,nargs="+")
    m.add_argument("--merge",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(1)
    b=load_data(args.staged)
    if args.merge:
        merge(b,args)
    else:
        cam=_load_pinns_raw_camera_aux(args.staged/"pinns_meta",args.staged/"pose.npz")
        for t in args.predict:predict(b,args,t,cam)
