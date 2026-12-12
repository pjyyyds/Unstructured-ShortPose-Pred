"""Natural visibility diagnostics using the frozen 20-seed PINNS predictions (Wave 110).

Usage: PYTHONPATH=.:../pydeps python scripts/run_wave121_natural_visibility.py STAGED W107_SCRATCH
Both measurements are proxies. Neither measures hidden body area or depth ordering.
"""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import json

import numpy as np
import torch

from scripts.run_wave110_twenty_seed_confirmation import ALL_SEEDS, ROOT, load_data, cohorts, metrics, controlled
from scripts.run_wave106_module_boundaries import condition_intervals, average_by_site, rounded, linear_controls
from src.models.emergence_kalman_residual_6slot import KP_CONF_MIN


def rect_union_fraction(box,others):
    """Image-plane area of the target box covered by at least one other annotated person box."""
    x0,y0,x1,y1=box
    assert x1>x0 and y1>y0
    clipped=[]
    for a,b,c,d in others:
        left,bottom,right,top=max(a,x0),max(b,y0),min(c,x1),min(d,y1)
        if right>left and top>bottom:
            clipped.append((left,bottom,right,top))
    xs=sorted({v for r in clipped for v in (r[0],r[2])})
    total=0.
    for l,r in zip(xs,xs[1:]):
        runs=sorted((b,d) for a,b,c,d in clipped if a<r and c>l)
        prev=y0
        for b,d in runs:
            total+=(r-l)*max(0.,d-max(b,prev))
            prev=max(prev,d)
    return float(np.clip(total/((x1-x0)*(y1-y0)),0,1))


def proxies(b,staged):
    with np.load(staged/"pose.npz") as p:
        np.testing.assert_array_equal(p["clip"],b["unit"])
        np.testing.assert_allclose(p["hist_bbox"],b["bbox"].numpy(),atol=.0001)
        np.testing.assert_allclose(p["hist_kpts"],b["kpts"].numpy(),atol=.0001)
        t0,person=p["t0"],p["person_id"]
        k,bb=p["hist_kpts"],p["hist_bbox"]
        assert np.all(p["pose_inferred"]) and np.all(p["hist_mask"])
    threshold=max(.28,float(KP_CONF_MIN))
    good=np.isfinite(k).all(-1)&(k[...,2]>=threshold)&np.isfinite(bb[...,3:])&(bb[...,3:]>1.)
    assert good.shape==(1482,5,17)
    torso=good[:,:,[5,6,11,12]].all(2)
    leg=good[:,:,[13,14,15,16]].all(2)
    # Count all Person rows, then rebuild only frames needed for the five observed times.
    conf,fixed,cols=Counter(),Counter(),Counter()
    areas=np.full((1482,5),np.nan)
    paths=sorted((staged/"pinns_meta/labels").glob("*.txt"))
    for path in paths:
        rec=defaultdict(dict)
        clip=path.stem
        for line in path.read_text().splitlines():
            a=line.split()
            if len(a)<2 or a[1]!="Person":
                continue
            cols[len(a)]+=1
            conf[float(a[5])]+=1
            fixed[int(a[10])]+=1
            fr=int(a[0])-1
            if fr%3:
                continue
            x,base,w,h=map(float,(a[3],a[4],a[6],a[7]))
            rec[fr//3][int(a[2])]=(x-w/2,base-h,x+w/2,base)
        for i in np.flatnonzero(b["unit"]==clip):
            for t in range(5):
                now=rec[int(t0[i])-4+t]
                target=now[int(person[i])]
                x0,y0,x1,y1=target
                if not np.allclose([(x0+x1)/2,(y0+y1)/2,x1-x0,y1-y0],bb[i,t],atol=.0003,rtol=1e-6):
                    raise ValueError("Image-space box alignment failed")
                areas[i,t]=rect_union_fraction(target,[r for j,r in now.items() if j!=int(person[i])])
    assert np.isfinite(areas).all() and conf=={1.:180344} and fixed=={-1:180344}
    counts=dict(n_files=len(paths),person_column_count=dict(cols),person_field_6_conf=dict(conf),
                person_field_11_fixed=dict(fixed),detector_confidence_threshold=threshold,
                exact_frame_box_matches=int(areas.size),
                shoulders_hips_valid_frame_count_0to5=np.bincount(torso.sum(1),minlength=6).tolist(),
                knees_ankles_valid_frame_count_0to5=np.bincount(leg.sum(1),minlength=6).tolist())
    return dict(kp=good.mean((1,2)),height=bb[:,:,3].mean(1),torso=torso.sum(1),leg=leg.sum(1),
                mean_overlap=areas.mean(1),peak_overlap=areas.max(1),
                torso_anchor=torso[:,-1]&torso[:,:-1].any(1),
                leg_anchor=leg[:,-1]&leg[:,:-1].any(1)),counts


def scores(b,scratch,ref):
    keys=dict(ip="ip",no_pose="ip_off_pose",no_graph="ip_off_graph",neither="ip_off_both")
    raw=defaultdict(list)
    for seed in ALL_SEEDS:
        with np.load(scratch/f"ip_{seed}.npz") as z:
            assert int(z["seed"])==seed
            np.testing.assert_array_equal(z["observed"],b["hist"])
            np.testing.assert_array_equal(z["truth"],b["truth"])
            for label,key in keys.items():
                raw[label].append(z[key][:,-1]*100)
    values={k:np.mean(v,axis=0) for k,v in raw.items()}
    for key,x in linear_controls(b["hist"]).items():
        if key in ("cv","ols"):
            values[key]=metrics(x,b["truth"])[:,-1]*100
    tuned=np.full_like(values["ip"],np.nan)
    for site,cfg in ref["settings"]["tuned"].items():
        m=b["grp"]==site
        tuned[m]=metrics(controlled(b["hist"][m],*cfg),b["truth"][m])[:,-1]*100
    values["tuned"]=tuned
    assert all(np.isfinite(v).all() for v in values.values())
    return values


def contrast_matrix(values):
    pairs=[("ip","tuned"),("ip","cv"),("ip","ols"),("ip","no_pose"),("ip","no_graph"),
           ("ip","neither"),("no_pose","neither"),("no_graph","neither")]
    return {f"{a}_vs_{b}":values[a]-values[b] for a,b in pairs}


def group(mask,sites,cond,x,extra,values):
    g,c=sites[mask],cond[mask]
    assert len(g)>0
    gs=np.unique(g)
    by_site={s:int(sum(g==s)) for s in gs}
    ncond={s:len(set(c[g==s])) for s in gs}
    met={k:dict(macro=rounded(average_by_site(v[mask],g)),pooled=rounded(v[mask].mean(0))) for k,v in values.items()}
    paired=contrast_matrix(values)
    d=np.stack([v[mask] for v in paired.values()],1)
    macro_ci,pool_ci=condition_intervals(d.reshape(len(g),-1),g,c)
    varies=max(ncond.values())>1
    tests={}
    for j,key in enumerate(paired):
        arr=d[:,j]
        tests[key]=dict(macro=rounded(average_by_site(arr,g)),pooled=rounded(arr.mean(0)),
                        macro_ci=rounded(macro_ci[2*j:2*j+2]) if varies else None,
                        pooled_ci=rounded(pool_ci[2*j:2*j+2]) if varies else None,
                        by_site_ade={s:rounded(arr[g==s,0].mean()) for s in gs})
    return dict(n=len(g),sites=by_site,conditions=ncond,n_conditions=len(set(c)),
                any_one_condition_site=min(ncond.values())==1,errors_cm=met,contrasts_cm=tests,
                median_height_px=rounded(np.median(x["height"][mask])),
                median_kp_fraction=rounded(np.median(x["kp"][mask])),
                n_short=int(extra["short"][mask].sum()),n_explicit=int(extra["explicit_118"][mask].sum()),
                n_torso_anchor=int(x["torso_anchor"][mask].sum()),
                n_leg_anchor=int(x["leg_anchor"][mask].sum()))


def matched(a,b,sites,cond,x,short,values):
    """Compare strata within common calibration condition x path bin x box height bin."""
    assert not np.any(a&b)
    height_bin=np.digitize(x["height"],[50.,100.])
    strata=defaultdict(list)
    for i in np.flatnonzero(a|b):
        strata[(sites[i],cond[i],short[i],height_bin[i])].append(i)
    measures={k:v[:,0] for k,v in {**values,**contrast_matrix(values)}.items()}
    y=np.stack(list(measures.values()),1)
    chunks=[]
    for (site,folder,_,_),ix in strata.items():
        ii=np.asarray(ix)
        ia,ib=ii[a[ii]],ii[b[ii]]
        if not len(ia) or not len(ib):
            continue
        delta=y[ia].mean(0)-y[ib].mean(0)
        chunks.append((site,folder,len(ia),len(ib),delta))
    if not chunks:
        return dict(n_cells=0)
    rows=np.stack([c[4] for c in chunks])
    weight=np.array([min(c[2],c[3]) for c in chunks])
    owners=np.array([c[0] for c in chunks])
    folders=np.array([c[1] for c in chunks])
    # Replicate weighted cell differences, then resample whole calibration folders within sites.
    ds,gs,cs=(np.repeat(u,weight,axis=0) for u in (rows,owners,folders))
    ci,_=condition_intervals(ds,gs,cs)
    vals=average_by_site(ds,gs)
    site_values={g:ds[gs==g].mean(0) for g in np.unique(gs)}
    deleted={g:average_by_site(ds[gs!=g],gs[gs!=g]) for g in site_values if len(site_values)>1}
    by={g:int(sum(owners==g)) for g in np.unique(owners)}
    ncond={g:len(set(folders[owners==g])) for g in by}
    return dict(n_cells=len(chunks),n_first=sum(c[2] for c in chunks),n_second=sum(c[3] for c in chunks),
                sum_min_cell_sizes=int(sum(weight)),cells_by_site=by,n_conditions=len(set(folders)),
                n_conditions_by_site=ncond,ade_difference_cm={k:dict(estimate=rounded(vals[j]),
                    by_site={g:rounded(v[j]) for g,v in site_values.items()},
                    omit_one_site={g:rounded(v[j]) for g,v in deleted.items()},
                    ci=rounded(ci[j]) if max(ncond.values())>1 else None)
                    for j,k in enumerate(measures)})



def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("staged",type=Path)
    parser.add_argument("scratch",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    # Unit tests for nested, duplicate, clipped and disjoint boxes.
    assert rect_union_fraction((0,0,2,2),[(0,0,1,2),(0,0,1,1)])==.5
    assert rect_union_fraction((0,0,2,2),[(1,1,3,3),(0,0,1,2)])==.75
    assert rect_union_fraction((0,0,2,2),[])==0.
    b=load_data(args.staged)
    reference=json.loads((ROOT/"results/wave110_twenty_seed_confirmation.json").read_text())
    assert list(ALL_SEEDS)==reference["seeds"]
    x,audit=proxies(b,args.staged)
    values=scores(b,args.scratch,reference)
    base=cohorts(b,args.staged)
    short=np.linalg.norm(np.diff(b["hist"],axis=1),axis=2).sum(1)<.5
    base["short"]=short
    sites=b["grp"]
    cond=np.array([u.rsplit("_",1)[0] for u in b["unit"]])
    assert len(set(cond))==22
    masks={"all_1482":np.ones(len(sites),bool)}
    q=x["kp"]
    peak=x["peak_overlap"]
    mean=x["mean_overlap"]
    for tag,arr in (("joint_fraction",q),("peak_other_person_box",peak),("average_other_person_box",mean)):
        start=arr>0 if "box" in tag else arr>=0
        masks[tag+"_0to25"]=start&(arr<.25)
        masks[tag+"_25to50"]=(arr>=.25)&(arr<.5)
        masks[tag+"_50to75"]=(arr>=.5)&(arr<.75)
        masks[tag+"_75to100"]=arr>=.75
    masks["no_other_person_box"]=peak==0
    for part in ("torso","leg"):
        f=x[part]
        masks[part+"_0frames"]=f==0
        masks[part+"_1to2frames"]=(f>=1)&(f<=2)
        masks[part+"_3to4frames"]=(f>=3)&(f<=4)
        masks[part+"_5frames"]=f==5
    masks["both_anchors"]=x["torso_anchor"]&x["leg_anchor"]
    masks["no_anchor"]=~x["torso_anchor"]&~x["leg_anchor"]
    masks["torso_anchor_only"]=x["torso_anchor"]&~x["leg_anchor"]
    masks["leg_anchor_only"]=x["leg_anchor"]&~x["torso_anchor"]
    for name,mask in (("short",short),("long",~short),("explicit",base["explicit_118"])):
        masks[name+"_joint_lt50"]=mask&(q<.5)
        masks[name+"_joint_50to75"]=mask&(q>=.5)&(q<.75)
        masks[name+"_joint_ge75"]=mask&(q>=.75)
        masks[name+"_box_ge50"]=mask&(peak>=.5)
        masks[name+"_box_none"]=mask&(peak==0)
    groups={}
    for name,m in masks.items():
        if m.any():
            groups[name]=group(m,sites,cond,x,base,values)
    for arm in ("ip","cv","tuned","no_pose","no_graph"):
        assert groups["all_1482"]["errors_cm"][arm]==reference["groups"]["all_1482"]["errors_cm"][arm]
    print("checked",len(groups),"cohorts",flush=True)
    audit["existing_manual_source_counts"]=json.loads(
        (ROOT/"data/annotations/pinns_explicit_241_visual_audit.json").read_text())["counts"]
    src={}
    for key in ("audit_pers","audit_veh","audit_static","audit_open","explicit_118","core_74"):
        m=base[key]
        src[key]=dict(n=int(m.sum()),kp_lt50=int((m&(q<.5)).sum()),kp_ge75=int((m&(q>=.75)).sum()),
                      peak_other_person_box_ge50=int((m&(peak>=.5)).sum()),
                      median_kp=rounded(np.median(q[m])),median_peak=rounded(np.median(peak[m])))
    results=dict(
        protocol=[
            "Wave 110 twenty source seeds. One Top1 prediction scored before seed averaging, 4-site held-out PINNS. "
            "No retraining. Per-window fixed-weight removal of pose, graph or both at inference. Neither is not a "
            "separately trained motion-only model. CV uses the last two observations. Tuned CV uses Wave 108 source "
            "settings per fold. ADE and FDE in cm over 3s. Contrast equals first minus second.",
            "Fraction passing the existing covisibility check = finite RTMPose detection with confidence >=0.28 "
            "and valid frame box, out of 17 joints x 5 times. It is neither physical visibility nor manual labels. "
            "Low values can reflect distance, crop, lighting, estimated pose or occlusion. Torso valid = both "
            "shoulders and hips pass. Leg valid = both knees and ankles pass. Anchor = valid at decision and "
            "at least one prior time. No anchor does not mean all pose channels are zero.",
            "Other-person overlap is a 2D geometry proxy: union of all other annotated pedestrian rectangles "
            "intersected with the target rectangle, divided by target rectangle area. Maximum and mean across "
            "5 observations are separate. No depth ordering, car, structure or segmentation is available here. "
            "Zero overlap does not imply an unoccluded pedestrian. Brackets [0,.25), [.25,.5), [.5,.75), [.75,1], "
            "except that the overlap 0to25 bin excludes zero. Short = four observed steps total below 0.5m.",
            "Macro averages contributing sites equally. Pooled averages windows equally. 95% pointwise paired "
            "percentile intervals resample calibration folders within fixed sites 10,000 times. Single-folder "
            "sites remain fixed. Null if none vary. Intervals ignore repeated testing. All bins are exploratory.",
            "Matched sensitivity contrasts first subgroup minus second. Require common camera calibration folder, "
            "short or long history, and average target height bins [0,50),[50,100),[100,infinity) pixels. "
            "Weight eligible cells by the smaller group count within a site, then average supported sites equally. "
            "Intervals resample contributing folders within sites. Residual confounding precludes causal claims."
        ], seeds=ALL_SEEDS, source_audit=audit, manual_source_comparison=src,
        local_evidence={
            "pinns":"src/data/pinns_extractor.py, _parse_pinns_label_file. No per-frame hidden fraction in the "
                    "consumed schema. The 241 visual labels are source types rather than severity.",
            "jaad":"scripts/run_wave21_jaad_deocclusion_and_eth_ucy_6dataset.py reads none/part/full. Its "
                   "deocc includes abrupt starts as well as prior occlusion. Distinct 2D task.",
            "pie":"scripts/run_wave36_pie_set03_blind_holdout.py reads none/part/full. strict_5f_deocc combines "
                  "part/full in preceding four frames and requires none at t0. No area percentage.",
            "kitti":"scripts/run_wave92_unseen_intersection_blind_emergence_20seed.py uses separate truncation "
                    "and occlusion fields. 92/304 windows named strict_human_deocclusion include a branch "
                    "requiring an initially occluded track but not necessarily unoccluded at t0. Grades 1 and 2 "
                    "are pooled. This is a different checkpoint and protocol."
        },groups=groups,
        matched={
            "joint_lt50_minus_ge75":matched(q<.50,q>=.75,sites,cond,x,short,values),
            "peak_box_ge50_minus_zero":matched(peak>=.5,peak==0,sites,cond,x,short,values),
            "mean_box_ge50_minus_zero":matched(mean>=.5,mean==0,sites,cond,x,short,values),
            "no_anchor_minus_both":matched(masks["no_anchor"],masks["both_anchors"],sites,cond,x,short,values)
        })
    (ROOT/"results/wave121_natural_visibility.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
