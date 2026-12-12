"""W118 | Frozen PINNS -> Stanford Drone Dataset. Uses annotation text only."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
import subprocess
import time

import numpy as np
import yaml

COMMIT="97ec1d5e1b579f26febeaa9083705952deac338a"
TREE=f"https://api.github.com/repos/crowdbotp/OpenTraj/git/trees/{COMMIT}?recursive=1"
RAW=f"https://raw.githubusercontent.com/crowdbotp/OpenTraj/{COMMIT}/"
PREFIX="datasets/SDD/"


def pull(root):
    root.mkdir(exist_ok=True,parents=True)
    def get(url):
        return subprocess.check_output(["curl","--retry","3","--max-time","120","--compressed","-fsSL",url])
    tree=json.loads(get(TREE))
    assert tree["sha"]==COMMIT
    files=[f for f in tree["tree"] if f["path"].startswith(PREFIX)
           and f["path"].endswith(("/annotations.txt","estimated_scales.yaml"))]
    assert len(files)==61 and sum(f["size"] for f in files)<450_000_000

    def fetch(entry):
        rel=entry["path"]
        path=root/rel[len(PREFIX):]
        path.parent.mkdir(parents=True,exist_ok=True)
        raw=path.read_bytes() if path.exists() else get(RAW+rel)
        assert len(raw)==entry["size"]
        assert hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()==entry["sha"]
        if not path.exists():
            path.write_bytes(raw)
        print(rel,len(raw),flush=True)
        return entry["sha"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        verified=list(pool.map(fetch,files))
    (root/"manifest.json").write_text(json.dumps(files))
    print("verified",len(verified),sum(f["size"] for f in files))


def train_ips(args):
    import torch
    from scripts.run_wave107_ip_boundary import (
        CPU, SEEDS, _fit_joint_ip_and_ta_fold, age_bit, load_data, make_state)
    torch.set_num_threads(1)
    b=load_data(args.staged)
    state=make_state(b,True,True)
    new=age_bit(args.staged)
    start=time.monotonic()
    for seed in SEEDS:
        path=args.root/f"fit_{seed}.pt"
        if path.exists():
            continue
        fit=_fit_joint_ip_and_ta_fold(
            seed,True,b["grp"],b["gd"],state["sc"],b["jac"],state,b["truth"],b["ya"],
            b["va"],b["onset"],new,np.arange(len(b["grp"])),.1,128,30,CPU)
        tmp=path.with_suffix(".partial")
        torch.save(fit,tmp)
        tmp.replace(path)
        print(seed,round(time.monotonic()-start,1),flush=True)


def read_one(path,scale,confidence):
    """Return per-track first complete windows, with a separate manual t0 protocol."""
    from scripts.run_o2_hetero_graph_pinns_and_dut import _pinns_window_edges
    raw=np.loadtxt(path,dtype=[("num","i4",(9,)), ("label","S24")],usecols=range(10))
    labels=raw["label"]
    ped=labels==b'"Pedestrian"'
    num=raw["num"]
    ntracks=len(np.unique(num[ped,0]))
    keep=(ped | (labels==b'"Car"')) & (num[:,6]==0) & (num[:,7]==0)
    xy=((num[keep,1:3]+num[keep,3:5])*.5)*np.array([scale,-scale])
    person=ped[keep]
    idx,frame,gen=num[keep][:,[0,5,8]].T
    del raw,labels,num
    order=np.lexsort((frame,idx))
    bytime=np.argsort(frame,kind="stable")
    frames=frame[bytime]
    def snapshot(t,strict):
        j=bytime[np.searchsorted(frames,t):np.searchsorted(frames,t+1)]
        return {("Person" if person[k] else "Car",int(idx[k])):xy[k] for k in j
                if not strict or gen[k]==0}
    seq=[]
    offsets=np.arange(0,103,3)
    assert len(offsets)==35
    fully_manual_possible=0
    for tr in np.split(order,np.flatnonzero(np.diff(idx[order]))+1):
        if not len(tr) or not person[tr[0]]:
            continue
        assert person[tr].all()
        if (np.diff(frame[tr])<=0).any():
            raise ValueError(f"ambiguous ordering {path}")
        # Do not bridge any native-frame lost or occluded periods.
        valid=np.flatnonzero(frame[tr[102:]]-frame[tr[:-102]]==102)
        if not len(valid):
            continue
        starts=valid[gen[tr[valid+12]]==0]
        if len(starts) and (gen[tr[starts[:,None]+offsets[None,:5]]].sum(1)==0).any():
            fully_manual_possible+=1
        for strict,start in ((False,valid[0]),(True,starts[0] if len(starts) else None)):
            if start is None:
                continue
            selected=tr[start+offsets]
            np.testing.assert_array_equal(np.diff(frame[selected]),np.full(34,3))
            obs=selected[:5]
            if strict:
                assert not gen[obs[-1]]
            past=[snapshot(int(frame[k]),strict and j==4) for j,k in enumerate(obs)]
            # Only pedestrian and car neighbors present at t0 are eligible. In the
            # keyframe protocol, every t0 box used in the graph is non-generated.
            edges,cars,mask=_pinns_window_edges(past,idx[obs[0]])
            source=np.where(mask>0,cars,-1).astype(np.int8)
            seq.append(dict(strict=strict,xy=xy[selected]-xy[selected[4]],gen=gen[selected].astype(bool),
                            edges=edges,source=source,scale=scale,certainty=confidence,
                            scene=path.parent.parent.name,clip=path.parent.parent.name+"_"+path.parent.name,
                            first_visible=bool(start==0)))
    return seq,ntracks,fully_manual_possible


def prepare(root):
    files=json.loads((root/"manifest.json").read_text())
    assert len(files)==61
    for f in files:
        r=(root/f["path"][len(PREFIX):]).read_bytes()
        assert hashlib.sha1(f"blob {len(r)}\0".encode()+r).hexdigest()==f["sha"]
    scales=yaml.safe_load((root/"estimated_scales.yaml").read_text())
    windows=[]
    ntracks=0
    manual=0
    for path in sorted(root.glob("*/*/annotations.txt")):
        entry=scales[path.parent.parent.name][path.parent.name]
        items,n,k=read_one(path,entry["scale"],entry["certainty"])
        windows.extend(items)
        ntracks+=n
        manual+=k
        print(path.parent.parent.name,path.parent.name,n,len(items),k,flush=True)
    packed={k:np.asarray([row[k] for row in windows]) for k in windows[0]}
    np.savez_compressed(root/"pairs.npz",**packed,ntracks=ntracks,manual5_possible=manual)
    print("track counts",ntracks,len(windows),manual,"anchored",packed["strict"].sum(),flush=True)


def external_state(hist,edges,source,graph):
    from scripts.run_wave62_dut3066_zeroshot_transfer_conformal_and_o2_audit import _make_dut_states
    import torch
    n=len(hist)
    if not graph:
        edges=np.zeros_like(edges)
        source=np.full_like(source,-1)
    st,_=_make_dut_states(dict(
        n=n,h_rel=hist,truth=np.zeros((n,30,2)),obs_dt=np.full((n,4),.1),
        fut_s=np.tile(np.arange(1,31)/10.,(n,1)),jac=None,g=dict(source=source,edges=edges)
    ),graph,torch.device("cpu"))
    return st


def predict(args,d):
    """One score per seed and window before aggregation. No target fitting."""
    import torch
    from scripts.run_wave107_ip_boundary import ROOT,SEEDS,_infer_joint_ip_and_ta,metrics
    from scripts.run_wave93_observation_boundary import load_model, _fwd_rimm
    from scripts.run_wave108_speed_control import controlled, linear_controls
    torch.set_num_threads(1)
    cfg=json.loads((ROOT/"results/wave108_speed_control.json").read_text())["vrut_settings"]
    assert cfg==[1.4,.975]
    fit=[torch.load(args.root/f"fit_{seed}.pt",map_location="cpu",weights_only=False) for seed in SEEDS]
    motion=[load_model(args.saved/f"{seed}_external_motion.pt",False) for seed in SEEDS]
    out={}
    tm=time.monotonic()
    for sf in (1.,.9,1.1):
        ids=np.arange(len(d["xy"])) if sf==1. else np.flatnonzero(d["strict"])
        h=d["xy"][ids,:5]*sf
        truth=d["xy"][ids,5:]*sf
        assert np.all(h[:,-1]==0)
        scores={}
        def error(p,y):
            return metrics(p,y)[:,-1,:]*100.
        def sm(p):
            return np.broadcast_to(error(p,truth),(len(SEEDS),len(h),2))
        ctr=linear_controls(h)
        scores["cv"]=sm(ctr["cv"])
        scores["ols"]=sm(ctr["ols"])
        scores["tuned"]=sm(controlled(h,*cfg))
        scores["fixed15"]=sm(controlled(h,1.5,1.))
        for name in (("ip","graph") if sf==1. else ("ip",)):
            scores[name]=np.full((len(fit),len(h),2),np.nan)
            if name=="ip" and sf==1.:
                scores["pure_motion"]=np.full_like(scores[name],np.nan)
            for lo in range(0,len(h),1024):
                sl=slice(lo,lo+1024)
                hh=h[sl]
                st=external_state(hh,d["edges"][ids[sl]],d["source"][ids[sl]],name=="graph")
                n=len(hh)
                ix=np.arange(n)
                ti=torch.arange(n)
                with torch.inference_mode():
                    for j,f in enumerate(fit):
                        pred=_infer_joint_ip_and_ta(st,np.zeros(n,bool),ix,ti,f)["IP_RIMM_SCPA_StrictO2_Top1"]
                        scores[name][j,sl]=error(pred,truth[sl])
                        if name=="ip" and sf==1.:
                            path=_fwd_rimm(motion[j],st["gd"],None,None,ti)["paths"][:,0].numpy()
                            scores["pure_motion"][j,sl]=error(path,truth[sl])
                del st
            print("predicted",sf,name,len(h),round(time.monotonic()-tm,1),flush=True)
        switch=np.linalg.norm(h[:,-1]-h[:,-2],axis=-1)*10>2.1
        scores["switch"]=np.where(switch[None,:,None],scores["tuned"],scores["ip"])
        if sf==1.:
            scores["switch_graph"]=np.where(switch[None,:,None],scores["tuned"],scores["graph"])
            no_nbr=(d["source"]<0).all(1)
            np.testing.assert_allclose(scores["graph"][:,no_nbr],scores["ip"][:,no_nbr],atol=1.e-6)
        assert all(np.isfinite(v).all() for v in scores.values())
        out[sf]=scores
        np.savez_compressed(args.root/f"cm_{sf}.npz",**scores)
    return out


def label_only_check(args,d):
    """Independent score on future non-generated labels. Same t0, no new training."""
    import torch
    from scripts.run_wave107_ip_boundary import ROOT,SEEDS,_infer_joint_ip_and_ta
    from scripts.run_wave108_speed_control import controlled,linear_controls
    torch.set_num_threads(1)
    use=d["strict"] & (~d["gen"][:,5:]).any(1)
    h=d["xy"][use,:5]
    y=d["xy"][use,5:]
    truth_mask=~d["gen"][use,5:]
    def err(path):
        return (np.linalg.norm(path-y,axis=-1)*truth_mask).sum(1)/truth_mask.sum(1)*100.
    rates=json.loads((ROOT/"results/wave108_speed_control.json").read_text())["vrut_settings"]
    controls=linear_controls(h)
    scores={k:err(controls[k]) for k in ("cv","ols")}
    scores["tuned"]=err(controlled(h,*rates))
    fits=[torch.load(args.root/f"fit_{seed}.pt",map_location="cpu",weights_only=False) for seed in SEEDS]
    for g,k in ((False,"ip"),(True,"graph")):
        errors=np.full((len(fits),len(h)),np.nan)
        st=external_state(h,d["edges"][use],d["source"][use],g)
        n=len(h)
        with torch.inference_mode():
            for si,f in enumerate(fits):
                p=_infer_joint_ip_and_ta(st,np.zeros(n,bool),np.arange(n),torch.arange(n),f)
                errors[si]=err(p["IP_RIMM_SCPA_StrictO2_Top1"])
        scores[k]=errors.mean(0)
        del st
    assert all(np.isfinite(v).all() for v in scores.values())
    np.savez_compressed(args.root/"label_check.npz",**scores)
    print("label only",use.sum(),int(truth_mask.sum()),{k:v.mean() for k,v in scores.items()},flush=True)


def report_group(s,sites,clips,nseeds,details=True):
    """Input [seeds,window,metric] in cm, or in pixels for the pixel audit."""
    from scripts.run_wave106_module_boundaries import rounded,average_by_site,condition_intervals
    avg={k:v.mean(0) for k,v in s.items()}
    methods={k:dict(macro=rounded(average_by_site(e,sites)),pooled=rounded(e.mean(0))) for k,e in avg.items()}
    row=dict(n=len(sites),n_clips=len(set(clips)),n_scenes=len(set(sites)),models=methods)
    if not details:
        return row
    pairs=[("ip","cv"),("ip","tuned"),("ip","fixed15"),("ip","ols"),
           ("pure_motion","ols"),("graph","ip"),("graph","ols"),("graph","tuned"),
           ("switch","ip"),("switch","tuned"),("switch","ols"),("switch_graph","graph")]
    pairs=[(x,y) for x,y in pairs if x in s and y in s]
    contrasts=np.stack([avg[x]-avg[y] for x,y in pairs],1)
    k=contrasts.shape[-1]
    nclusters=[len(set(clips[sites==g])) for g in np.unique(sites)]
    if max(nclusters)>1:
        macro_ci,pool_ci=condition_intervals(contrasts.reshape(len(sites),-1),sites,clips)
    comparisons={}
    for j,(x,y) in enumerate(pairs):
        v=contrasts[:,j]
        sd=s[x]-s[y]
        assert sd.shape[0]==nseeds
        comparisons[x+"_vs_"+y]=dict(
            macro=rounded(average_by_site(v,sites)),pooled=rounded(v.mean(0)),
            macro_ci=rounded(macro_ci[k*j:k*(j+1)]) if max(nclusters)>1 else None,
            pooled_ci=rounded(pool_ci[k*j:k*(j+1)]) if max(nclusters)>1 else None,
            by_seed_macro_ade=rounded(average_by_site(sd[:,:,0].T,sites)) if nseeds>1 else None)
    row.update(contrasts=comparisons)
    return row


def summarize(args,d):
    from scripts.run_wave107_ip_boundary import ROOT,SEEDS
    assert int(d["manual5_possible"])==0
    n=len(SEEDS)
    results=dict(np.load(args.root/"cm_1.0.npz"))
    sites=d["scene"]
    clips=d["clip"]
    strict=d["strict"]
    h=d["xy"][:,:5]
    short=np.linalg.norm(np.diff(h,axis=1),axis=2).sum(1)<.5
    fast=np.linalg.norm(h[:,-1]-h[:,-2],axis=1)*10>2.1
    # Equally spaced 0.1 s ticks give OLS slope weights [-2,-1,0,1,2] in inverse seconds.
    consistency=np.linalg.norm((h[:,-1]-h[:,-2])*10-np.einsum("ntd,t->nd",h,np.arange(-2,3)),axis=1)
    graph=(d["source"]>=0).any(1)
    car=(d["source"]==1).any(1)
    assert set(np.unique(sites))==set("bookstore coupa deathCircle gates hyang little nexus quad".split())
    assert len(np.unique(clips))==60
    files=json.loads((args.root/"manifest.json").read_text())
    support=json.loads((ROOT/"reviews/sdd_external/annotation_support.json").read_text())
    assert support["source_trees"][0]["revision"]==COMMIT
    assert len(support["recordings"])==60
    for rel,meta in support["recordings"].items():
        assert hashlib.sha256((args.root/rel).read_bytes()).hexdigest()==meta["sha256"]
    assert support["possible_noninterpolated_windows_sum_over_phases"]["5"]==0
    r=dict(source=dict(
        official="https://cvgl.stanford.edu/projects/uav_data/",
        citation="Robicquet, Sadeghian, Alahi and Savarese. Learning Social Etiquette. ECCV 2016.",
        mirror="https://github.com/crowdbotp/OpenTraj/tree/"+COMMIT+"/datasets/SDD",
        scale=RAW+PREFIX+"estimated_scales.yaml",
        timing="https://github.com/NVlabs/trajdata/blob/main/src/trajdata/dataset_specific/sdd_peds/sddpeds_dataset.py",
        files=len(files),bytes=sum(f["size"] for f in files),
        same_as_prior_support_audit="60/60 annotation SHA-256 matched reviews/sdd_external/annotation_support.json",
        manifest_sha256=hashlib.sha256((args.root/"manifest.json").read_bytes()).hexdigest(),
        scale_sha256=hashlib.sha256((args.root/"estimated_scales.yaml").read_bytes()).hexdigest()),
        seeds=list(SEEDS),n_ped_tracks=int(d["ntracks"]),n_tracks_with_any_fully_nongenerated_history=int(d["manual5_possible"]),
        protocol=[
        "External annotated SDD tracks. No target training or model calibration. Prior SDD audit only checked sampling. "
        "The eight locations are Stanford campus settings, not eight independent cities. Tracks are local to clips.",
        "One first eligible window per video-local pedestrian track separately for each protocol. "
        "No lost or occluded raw frames across 103 consecutive 30Hz frames. Use every third annotated "
        "bounding-box center (y flipped, last point centered). Five history samples span 0.4s, 30 future steps span 3s. "
        "Requiring available future labels selects survivors. This does not test occlusion recovery.",
        "Offline allows generated=1 at t0 and may indirectly use a future annotation via interpolation. "
        "Keyframe requires generated=0 at t0 for target and all included neighbors. The preceding four samples "
        "can still be interpolated from sparse annotations, potentially using information from before the window. "
        "Future labels are predominantly generated. Do not claim five independent observations, live operation or "
        "raw position accuracy. The two first-window protocols overlap, use different anchors and must not be pooled.",
        "OpenTraj per-video scale is an estimate, not official metric calibration. Certainty is the label in their "
        "YAML, not a probability. Pixel errors score the same model outputs without meter conversion for scoring. "
        "Uniform +/-10% scale sensitivity reruns graph-free IP and controls on keyframe windows.",
        "Frozen complete PINNS source fits (Wave109). IP has no target pose, graph, calibration Jacobian or age. "
        "Graph adds t0 pedestrians and cars only, up to 12 within 10m using the same 5 sampled times. "
        "Bikes, skaters, carts and buses are excluded. Pure_motion uses five Wave93 PINNS-only checkpoints. "
        "CV extrapolates the last two points. OLS fits a velocity to all five points anchored at t0. "
        "Tuned uses the Wave108 fixed PINNS-trained 1.4m/s cap and 0.975 multiplier, fixed15 uses 1.5 and 1.0. "
        "Switch uses tuned instead of IP at final-step speed >2.1m/s. Graph-switch applies the same rule with graph.",
        "Errors in approximate cm [ADE,FDE] unless indicated. Mean of five seed-specific errors in each window. "
        "Macro: equal contributing scenes. Pooled: equal tracks. Contrast first minus second. "
        "Pointwise paired 95% percentile CIs resample videos within each scene 10000 times. "
        "Singleton videos remain fixed. Exploratory external comparison without multiplicity correction."
        ])
    for protocol,m in [("keyframe",strict),("offline",~strict)]:
        g=d["gen"][m]
        block=dict(n=int(m.sum()),n_t0_nongenerated=int((~g[:,4]).sum()),
                   n_history_endpoints_nongenerated=int((~(g[:,0]|g[:,4])).sum()),
                   n_history_generated_0to5=np.bincount(g[:,:5].sum(1),minlength=6).tolist(),
                   n_future_generated=int(g[:,5:].sum()),n_future_total=int(g[:,5:].size),
                   n_at_first_visible=int(d["first_visible"][m].sum()),
                   n_graph=int(graph[m].sum()),n_car=int(car[m].sum()),n_switch=int(fast[m].sum()))
        groups={}
        for label,sel in [("all",m),("short",m&short),("long",m&~short),("fast",m&fast),
                          ("not_fast",m&~fast),("graph_available",m&graph),
                          ("car_available",m&car),("scale_certainty_1",m&(d["certainty"]==1))]:
            if sel.any():
                groups[label]=report_group({k:v[:,sel] for k,v in results.items()},sites[sel],clips[sel],n)
        block["groups"]=groups
        diagnostic=dict(definition="Post hoc, target-observable norm of last-interval velocity minus OLS velocity "
                        "in m/s. Pooled cm ADE only. This is descriptive and does not identify interpolation as a cause.",
                        q25_50_75_90=np.round(np.quantile(consistency[m],[.25,.50,.75,.90]),5).tolist())
        for sub,sel in (("below_0p25",m&(consistency<.25)),("at_least_0p25",m&(consistency>=.25))):
            diagnostic[sub]=dict(n=int(sel.sum()),pooled_ade_cm={
                k:round(float(results[k][:,sel,0].mean()),4) for k in ("cv","ols","ip")})
        block["velocity_consistency"]=diagnostic
        block["by_scene"]={}
        for site in np.unique(sites[m]):
            sel=m&(sites==site)
            block["by_scene"][site]=report_group({k:v[:,sel] for k,v in results.items()},sites[sel],clips[sel],n,False)
        block["pixels"]=report_group({k:v[:,m]/(100*d["scale"][m][None,:,None]) for k,v in results.items()},
                                     sites[m],clips[m],n,False)
        r[protocol]=block
    r["keyframe_scale_sensitivity"]={}
    for sf in (.9,1.1):
        e=dict(np.load(args.root/f"cm_{sf}.npz"))
        r["keyframe_scale_sensitivity"][str(sf)]=report_group(e,sites[strict],clips[strict],n)
    avail=strict&(~d["gen"][:,5:]).any(1)
    e=dict(np.load(args.root/"label_check.npz"))
    r["keyframe_nongenerated_future_only"]=dict(
        definition="Average distance in approximate cm only at future 10 Hz sample times marked generated=0, "
                   "averaged per track before grouping, variable horizon and count. No endpoint claim.",
        n_positions=int((~d["gen"][avail,5:]).sum()),
        summary=report_group({k:v[None,:,None] for k,v in e.items()},sites[avail],clips[avail],1))
    dest=ROOT/"results/wave118_sdd.json"
    dest.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    return r


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for arg in ("root","staged","saved"):
        ap.add_argument("--"+arg,type=Path,required=True)
    ap.add_argument("--step",choices=("pull","train","prepare","score","report","all"),default="all")
    args=ap.parse_args()
    args.root.mkdir(exist_ok=True,parents=True)
    if args.step in ("pull","all"):
        pull(args.root)
    if args.step in ("train","all"):
        train_ips(args)
    if args.step in ("prepare","all"):
        prepare(args.root)
    if args.step in ("score","report","all"):
        data=dict(np.load(args.root/"pairs.npz"))
        if args.step!="report":
            predict(args,data)
            label_only_check(args,data)
        summarize(args,data)
