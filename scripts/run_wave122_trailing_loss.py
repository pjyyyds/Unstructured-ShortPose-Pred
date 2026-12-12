"""Frozen Wave 116 five-frame checkpoints under whole-scene trailing frame loss.

Run with --prepare to create private prefix inputs, then --evaluate for the audit.
The only use of original t0 and future data is to define the fixed retrospective cohort
and scoring targets. Predictors consume physical positions centered at the last seen
instant, rebuilt graph features, visible frames' boxes, keypoints and calibration.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from scripts.run_wave116_full_factorial import (
    ROOT, SEEDS, BITS, CPU, _fwd_rimm, load_data, load_site_windows,
    _check_right_handed_homography, _parse_pinns_label_file,
    pose_stats, build_pose_and_quality_features, build_ground_pose_o2_inputs,
    short_edges, metrics, rounded, average_by_site, condition_intervals,
)
from scripts.ppt_mainline_o2_models import fit_pinns_ground_homography
from src.models.ray_kalman_and_cusum import compute_homography_jacobian_world
from src.models.rimm_ah_scpa import O2RIMMAdaptiveHorizonSCPA6SlotNet
from src.models.observation_boundary import linear_controls
from scripts.run_wave108_speed_control import controlled

ARM = tuple("".join(map(str,k)) for k in BITS)
NAMES = (*ARM,"cv","tuned","ols")
GROUPS = ("all_1482","explicit_118","core_74","car_99","turn_55")


def prefix_graph(snaps,person,t):
    if not 2<=t<=5 or len(snaps)<t:
        raise ValueError("Require 2-5 visible snapshots")
    return short_edges(snaps[:t],person)


def geometry(xy,kp,bb,height,hm,ys,t):
    if not 2<=t<=5:
        raise ValueError("No neural features for fewer than two visible points")
    # Explicit owned copies: even the backing arrays have no hidden frames.
    xy=xy[:,:t].copy()
    k=torch.from_numpy(kp[:,:t].copy())
    b=torch.from_numpy(bb[:,:t].copy())
    h=torch.from_numpy(xy-xy[:,-1:])
    ht,yt=torch.from_numpy(hm),torch.from_numpy(ys)
    gp=build_ground_pose_o2_inputs(h,k,b,ht,yt)
    q=np.stack([build_pose_and_quality_features(i.numpy(),j.numpy(),np.ones(t,np.float32),z)[1]
                for i,j,z in zip(k,b,height)])
    gd={key:gp[key] for key in ("pose_vec_world","m_pose","bio_even","signed_knee")}
    gd.update(history=h,bbox_h=b.float()[:,:,3],quality=torch.from_numpy(q),
              ank_conf=k.float()[:,:,15:17,2].mean(-1).clamp(0.,1.),
              obs_dt=torch.full((len(xy),t-1),.1,dtype=torch.float64),
              fut_s=torch.arange(1,31,dtype=torch.float64)[None].expand(len(xy),-1)*.1)
    jac=compute_homography_jacobian_world(b.float(),ht,yt)
    return gd,pose_stats(gd,k.float(),b.float()),jac


def prepare(args):
    cache=args.cache
    cache.mkdir(parents=True,exist_ok=True)
    b=load_data(args.staged)
    meta=args.staged/"pinns_meta"
    groups,_,_=load_site_windows(meta)
    rows=[r for s in sorted(groups) for r in groups[s]]
    n=len(rows)
    np.testing.assert_array_equal(b["unit"],[r.clip for r in rows])
    keys=[(r.clip,r.person_id,r.t0) for r in rows]
    with np.load(args.staged/"pose.npz") as z:
        order=dict(zip(zip(z["clip"],z["person_id"],z["t0"]),range(len(z["clip"]))))
        ids=[order[key] for key in keys]
        kp,bb,height=z["hist_kpts"][ids],z["hist_bbox"][ids],z["img_h"][ids]
    xy=np.full((n,35,2),np.nan)
    hm,ys=np.empty((n,3,3)),np.empty(n)
    graphs={t:{key:np.zeros(shape,np.float32) for key,shape in
               [("edges",(n,12,9)),("nbr_mask",(n,12)),("is_car",(n,12))]}
            for t in range(2,6)}
    for clip in np.unique(b["unit"]):
        cal=json.loads((meta/"videos"/clip.rsplit("_",1)[0]/"calib.json").read_text())
        parsed=_parse_pinns_label_file(meta/"labels"/(clip+".txt"),
                  _check_right_handed_homography(cal),cal["y_min"],cal["y_max"])
        snaps={i:{(o["type"],int(o["id"])):np.array([o["wx"],o["wy"]]) for o in vals
                  if o["type"] in ("Person","Car")} for i,vals in parsed.items()}
        mat,y_sum=fit_pinns_ground_homography(cal)
        for i in np.flatnonzero(b["unit"]==clip):
            r=rows[i]
            hm[i],ys[i]=mat,y_sum
            xy[i]=np.stack([snaps[j]["Person",r.person_id] for j in range(r.t0-4,r.t0+31)])
            history=[snaps[j] for j in range(r.t0-4,r.t0+1)]
            for t,graph in graphs.items():
                graph["edges"][i],graph["is_car"][i],graph["nbr_mask"][i]=prefix_graph(history,r.person_id,t)
    np.testing.assert_array_equal(xy-xy[:,4:5],np.concatenate([b["hist"],b["truth"]],axis=1))
    for t in range(5,1,-1):
        gd,sc,jac=geometry(xy,kp,bb,height,hm,ys,t)
        gd.update({key:torch.from_numpy(val) for key,val in graphs[t].items()})
        assert "truth" not in gd and "y_act" not in gd
        if t==5:
            for key,v in gd.items():
                torch.testing.assert_close(v,b["gd"][key],rtol=0,atol=1e-7)
            torch.testing.assert_close(jac,b["jac"],rtol=0,atol=0)
            old=pose_stats(b["gd"],b["kpts"],b["bbox"])
            for key,v in sc.items():
                torch.testing.assert_close(v,old[key],rtol=0,atol=1e-7)
        torch.save((gd,sc,jac),cache/f"prefix_{t}.pt")
        print("Prepared",t,flush=True)
    # Targets are kept outside all model inputs, aligned to each last visible origin.
    target=np.stack([xy[:,5:]-xy[:,t-1:t] for t in range(1,6)])
    np.savez_compressed(cache/"labels.npz",target=target,sites=b["grp"],
                        units=np.array([c.rsplit("_",1)[0] for c in b["unit"]]),**b["masks"])


def cli():
    parser=argparse.ArgumentParser()
    for key in ("cache","staged","scratch"):
        parser.add_argument("--"+key,type=Path,required=True)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare",action="store_true")
    mode.add_argument("--evaluate",action="store_true")
    return parser.parse_args()


def align(path,lost):
    """Shift a visible-origin path to original times +.1..+3.0 seconds."""
    if lost not in range(4) or path.ndim!=3 or path.shape[1:]!=(30,2):
        raise ValueError("Expected a 30 step vector forecast and 0..3 missing frames")
    inc = path[:,-1:]-path[:,-2:-1]
    extrap = path[:,-1:]+inc*np.arange(1,lost+1)[None,:,None]
    return np.concatenate([path[:,lost:],extrap],axis=1)


def scores(path,target):
    if path.shape!=target.shape or path.shape[1:]!=(30,2):
        raise ValueError("Scores must refer to original 30 observed future instants")
    d=np.linalg.norm(path-target,axis=-1)
    return 100*np.column_stack((d[:,:27].mean(1),d[:,26],d.mean(1),d[:,29]))


def predict_controls(h,sites,settings):
    length=h.shape[1]
    if length<1:
        return {}
    if length==1:
        return {k:np.repeat(h,30,axis=1) for k in ("cv","ols","tuned")}
    controls=linear_controls(h)
    tuned=np.full_like(controls["cv"],np.nan)
    for s in np.unique(sites):
        m=sites==s
        tuned[m]=controlled(h[m],*settings[s])
    return {k:align(v,5-length) for k,v in
            [("cv",controls["cv"]),("tuned",tuned),("ols",controls["ols"])]}


def checkpoints(scratch,sites):
    for i,seed in enumerate(SEEDS):
        for s in np.unique(sites):
            for j,k in enumerate(ARM):
                yield i,s,j,scratch/f"fit_{seed}_5_{s}_{k}.pt"


@torch.inference_mode()
def infer(args,labels,settings):
    sites=labels["sites"]
    targets=labels["target"]
    assert targets.shape==(5,len(sites),30,2)
    packs={}
    vals=np.full((len(SEEDS),5,len(sites),len(NAMES),4),np.nan)
    one=scores(np.zeros_like(targets[0]),targets[0])
    vals[:,0]=one[None,:,None,:]
    for t in range(2,6):
        packs[t]=torch.load(args.cache/f"prefix_{t}.pt",map_location=CPU,weights_only=True)
        h=packs[t][0]["history"].numpy()
        assert np.all(h[:,-1]==0) and h.shape[1]==t
        for k,path in predict_controls(h,sites,settings).items():
            vals[:,t-1,:,NAMES.index(k)]=scores(path,targets[t-1])
    tasks=list(checkpoints(args.scratch,sites))
    done=0
    refreshed=time.monotonic()
    start=refreshed
    largest=0.
    while tasks:
        pending=[]
        for i,s,j,path in tasks:
            if not path.is_file():
                pending.append((i,s,j,path))
                continue
            p,n,a=BITS[j]
            ix=np.flatnonzero(sites==s)
            ids=torch.from_numpy(ix)
            ck=torch.load(path,map_location=CPU,weights_only=True)
            model=O2RIMMAdaptiveHorizonSCPA6SlotNet(
                use_pose=bool(p),use_interaction=bool(n),use_ray_aniso_gain=True,
                use_aid_pose=True,use_usable_shutoff=True,rimm_cfg=ck["cfg"])
            model.load_state_dict(ck["weights"])
            model.eval()
            for t in range(5,1,-1):
                gd,sc,jac=packs[t]
                out=_fwd_rimm(model,gd,sc if p else None,jac,ids)["paths"][:,0].numpy()
                if t==5:
                    e=metrics(out,targets[4,ix])
                    largest=max(largest,float(np.abs(e-ck["errors"].numpy()).max()))
                    np.testing.assert_allclose(e,ck["errors"].numpy(),rtol=0,atol=1e-6)
                vals[i,t-1,ix,j]=scores(align(out,5-t),targets[t-1,ix])
            done+=1
            if done%20==0:
                print("scored",done,"checkpoints",round(time.monotonic()-start,1),flush=True)
        tasks=pending
        if tasks:
            if time.monotonic()-start>300:
                raise TimeoutError(f"Waiting for {len(tasks)} W116 checkpoints")
            if time.monotonic()-refreshed>15:
                print("pending",len(tasks),flush=True)
                refreshed=time.monotonic()
            time.sleep(2)
    assert np.isfinite(vals).all() and done==160
    np.savez_compressed(args.cache/"errors.npz",values=vals,largest=largest)
    return vals,largest


def summarize(vals,sites,units):
    """All variants are paired; physical sites remain fixed during resampling."""
    from scripts.wave116_report import clustered
    n=len(sites)
    # [seed, visible=1..5, sample, model, (A27,F27,A30,F30)]
    data=vals.mean(0)
    points,bootstrap,_,_,_=clustered(data.transpose(1,0,2,3).reshape(n,-1),sites,units,5000)
    point=points.reshape(5,len(NAMES),4)
    boot=bootstrap.reshape(-1,5,len(NAMES),4)
    loc=np.unique(sites)
    seed_means=np.mean([vals[:,:,sites==s].mean(2) for s in loc],axis=0)
    np.testing.assert_allclose(seed_means.mean(0),point,atol=1e-9,rtol=0)
    def pair(x,b):
        return dict(delta=rounded(x),ci95=rounded(np.quantile(b,[.025,.975],axis=0).T))
    by_t={}
    for t in range(5):
        v=data[t]
        pairs={}
        for j,k in enumerate(ARM):
            for ref in ("cv","tuned","ols"):
                r=NAMES.index(ref)
                pairs[k+"_minus_"+ref]=pair(point[t,j]-point[t,r],boot[:,t,j]-boot[:,t,r])
        for j,k in enumerate(NAMES):
            pairs[k+"_minus_clean"]=pair(point[t,j]-point[4,j],boot[:,t,j]-boot[:,4,j])
        for idx,name in enumerate(("pose","neighbors","action")):
            on=np.asarray(BITS)[:,idx].astype(bool)
            pp=point[t,:8]
            bb=boot[:,t,:8]
            pairs[name+"_mean_effect"]=pair(pp[on].mean(0)-pp[~on].mean(0),
                                              bb[:,on].mean(1)-bb[:,~on].mean(1))
        for k in ("000","011","101","110"):
            j=ARM.index(k)
            pairs["111_minus_"+k]=pair(point[t,7]-point[t,j],boot[:,t,7]-boot[:,t,j])
        by_t[str(t+1)]=dict(
            lost=4-t, inference="stationary_fallback" if t==0 else "frozen_5",
            macro={k:rounded(point[t,j]) for j,k in enumerate(NAMES)},
            pooled={k:rounded(v[:,j].mean(0)) for j,k in enumerate(NAMES)},
            by_site={s:{k:rounded(v[sites==s,j].mean(0)) for j,k in enumerate(NAMES)}
                     for s in loc},
            seed_macro_ade30={k:rounded(seed_means[:,t,j,2]) for j,k in enumerate(ARM)},
            paired_macro=pairs)
    return dict(n=n,n_conditions=len(np.unique(units)),
                site_n={s:int((sites==s).sum()) for s in loc},visible=by_t)


def report(labels,vals,largest,settings):
    groups={}
    for name in GROUPS:
        m=labels[name]
        groups[name]=summarize(vals[:,:,m],labels["sites"][m],labels["units"][m])
        ref=groups[name]["visible"]
        print(name,"[visible,111,000,cv,tuned,ols] ADE30 cm",
              [[t]+[ref[str(t)]["macro"][k][2] for k in ("111","000","cv","tuned","ols")]
               for t in range(5,0,-1)],flush=True)
    w108=json.loads((ROOT/"results/wave108_speed_control.json").read_text())
    for name in GROUPS:
        for arm in ("cv","tuned"):
            assert groups[name]["visible"]["5"]["macro"][arm][2:]==w108["groups"][name]["errors_cm"][arm]["macro"]
    payload=dict(
        metrics_cm=["ADE_27","FDE_27","ADE_30","FDE_30"],
        protocol=("PINNS 10 Hz, artificially dropping the final d whole observations in a fixed five-frame "
                  "window. One prediction per original window. Keep the earliest 5-d observations and "
                  "recenter at the last visible location. Rebuild pose, quality, boxes, homography Jacobian, "
                  "edge features, masks and neighbor types from that prefix. Score at the original +0.1...+3.0 s. "
                  "For 2-5 visible frames discard the first d model outputs and append d steps extrapolating "
                  "the final predicted velocity. All first 27 predictions are native and do not use appended "
                  "points. This is a combined loss of history and recency. The original groups are only for "
                  "retrospective reporting, including future-defined turns. Single remaining frame means all "
                  "arms hold the last position; zero frames means abstention. This is a sensor dropout test, "
                  "not a measurement of natural visual occlusion or detector recovery."),
        methods=("W116 four-site held-out direct slot 0 weights frozen after training with five frames. "
                 "Each bit indicates pose, neighbor graph, action supervision in that order. Every arm "
                 "retains the ray gain and the kinematic anchor. cv uses the last two observed points. "
                 "tuned uses the source-only W108 cap and damping with no refit for dropped frames. "
                 "ols fits all visible positions, anchored at the last visible location."),
        statistics=("Per-window errors averaged across the same five training seeds. Macro equally weights "
                    "sites that contain each subgroup. Differences are first minus second; negative favors "
                    "the first arm. Mean factor effects average across the four settings of other factors. "
                    "Paired 95% percentile intervals from 5000 calibration-folder resamples within fixed "
                    "sites. Singleton sites are kept fixed. Exploratory unadjusted intervals."),
        checkpoint_count=160,max_clean_checkpoint_error_difference_m=largest,
        seeds=SEEDS,settings=settings,zero_visible=dict(n_predicted=0,abstentions=len(labels["sites"])),
        groups=groups)
    (ROOT/"results/wave122_trailing_loss.json").write_text(json.dumps(
        payload,indent=2,allow_nan=False,ensure_ascii=False)+"\n")
    write_csv(groups)


def write_csv(groups):
    import csv
    dst=ROOT/"results/wave122_trailing_loss.csv"
    with dst.open("w",encoding="utf-8-sig",newline="") as stream:
        w=csv.writer(stream)
        w.writerow(["组别","地点","窗数","可见帧","丢失末帧","组合","姿态","邻居","动作监督",
                    "推理方式","前27步ADE厘米","前27步FDE厘米","30步ADE厘米","30步FDE厘米"])
        for name,group in groups.items():
            for t in range(5,0,-1):
                part=group["visible"][str(t)]
                for s,table in {"地点等权":part["macro"],"窗口等权":part["pooled"],**part["by_site"]}.items():
                    for arm,row in table.items():
                        p,n,a=tuple(arm) if arm in ARM else ("","","")
                        label="组合"+arm if arm in ARM else arm
                        method="原地保持" if t==1 else ("固定五帧权重" if arm in ARM else "可见位置外推")
                        w.writerow([name,s,group["site_n"].get(s,group["n"]),t,5-t,label,p,n,a,method,*row])


if __name__=="__main__":
    args=cli()
    torch.set_num_threads(1)
    if args.prepare:
        prepare(args)
    else:
        with np.load(args.cache/"labels.npz") as z:
            labels={k:z[k] for k in z}
        cfg=json.loads((ROOT/"results/wave110_twenty_seed_confirmation.json").read_text())["settings"]["tuned"]
        values,maxdiff=infer(args,labels,cfg)
        report(labels,values,maxdiff,cfg)
