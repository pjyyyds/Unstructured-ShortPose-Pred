"""Audit real KITTI occlusion grades with the Wave 92 eligibility rule.

Requires duckdb 1.4.4 plus local Wave 93 and Wave 118 PINNS model caches.
Only the two attributed annotation tables are used. No images, no OXTS.
Camera-relative X,Z errors do not measure ego-compensated ground motion.
"""
from pathlib import Path
import argparse
from collections import defaultdict
import hashlib
import json
import subprocess

import duckdb
import numpy as np

from scripts.run_o2_hetero_graph_pinns_and_dut import _pinns_window_edges
from scripts.run_wave119_interaction_dlr import evaluate, ROOT

REV = "771bcacef7a36a22848876c3d2221ab1b591ab99"
HOST = "https://huggingface.co/datasets/trackbench/kitti_tracking"
DIGEST = {
    "boxes": "b93e0fd840a87007b1e129b43614ce8d02c0b2fe05115c3f5343159931344c1d",
    "boxes_3d": "b1ba144e901e012ecb05f72d3b19a83d8b79273b54bb3215e4c5565ef590a5e0",
}


def load(root, pull=False):
    files = []
    for key, digest in DIGEST.items():
        f = root / (key+".parquet")
        if not f.exists() and pull:
            subprocess.run(["curl", "-fsSL", "--retry", "2",
                            f"{HOST}/resolve/{REV}/annotations/{key}.parquet", "-o", str(f)], check=True)
        assert hashlib.sha256(f.read_bytes()).hexdigest()==digest
        files.append(str(f))
    with duckdb.connect(config={"threads":1}) as db:
        rows = db.execute("""
            SELECT sequence, frame, track_id, class_name, x, y, w, h, truncated,
                   occluded, x_m, y_m, z_m, timestamp
            FROM read_parquet(?) a JOIN read_parquet(?) b USING (sequence,frame,track_id)
            ORDER BY sequence, frame, track_id
        """,files).fetchall()
    assert len(rows)==47262 and len({r[:3] for r in rows})==len(rows)
    all_seqs = defaultdict(list)
    for seq, frame, tid, cls, x, y, w, h, tr, occ, cx, cy, cz, stamp in rows:
        assert abs(frame/10-stamp)<1.e-5
        all_seqs[seq].append((frame,tid,cls,float(tr),int(occ),x,w,h,np.array([cx,cz])))
    return all_seqs


def collect(raw):
    records = []
    for seq, rows in raw.items():
        peds = defaultdict(dict)
        snaps = defaultdict(dict)
        for frame,tid,cls,tr,occ,x,w,h,pos in rows:
            if cls=="pedestrian":
                assert occ in [0,1,2,3]
                peds[tid][frame]=(tr,occ,x,w,h,pos)
                snaps[frame]["Person",tid]=pos
            elif cls=="cyclist":
                snaps[frame]["Person",100000+tid]=pos
            elif cls in {"car","van","truck","tram"}:
                snaps[frame]["Car",tid]=pos
        for tid, track in sorted(peds.items()):
            frames = np.array(sorted(track))
            first = True
            for run in np.split(frames,np.where(np.diff(frames)!=1)[0]+1):
                if len(run)<35:
                    continue
                # Replicate Wave 92 union, retaining distinct analysis masks.
                disjoint = set(range(4,len(run)-30,35))
                emergence = {}
                last = -999
                for i in range(4,len(run)-30):
                    tr,occ,x,w,h,_ = track[run[i]]
                    if i-last<35 or h<50 or tr>=.35:
                        continue
                    tr0,occ0,x0,w0,_,_ = track[run[i-4]]
                    entry = i==4 and run[0]>0
                    internal = entry and tr0<.20 and x0>35. and x0+w0<1207.
                    prior = [track[k][1] for k in run[max(i-8,0):i]]
                    recovered = occ==0 and any(v in (1,2) for v in prior)
                    from_occluded = entry and occ0 in (1,2)
                    if internal or recovered or from_occluded:
                        emergence[i]=(internal,recovered,from_occluded)
                        last=i
                for i in sorted(disjoint|set(emergence)):
                    block = run[i-4:i+31]
                    assert len(block)==35 and (np.diff(block)==1).all()
                    hist = [track[k] for k in block[:5]]
                    occ = np.array([x[1] for x in hist])
                    xy = np.stack([track[k][-1] for k in block])
                    edges,car,valid = _pinns_window_edges([snaps[k] for k in block[:5]],tid)
                    enter,clear,start_occ = emergence.get(i,(False,False,False))
                    changed = any(v in (1,2) for v in occ[:-1]) and occ[-1]==0
                    records.append(dict(
                        scene="KITTI", clip=seq, track=f"{seq}_{tid}", t0=run[i],
                        first=first, disjoint=i in disjoint, emergence=i in emergence,
                        internal=enter, clear=clear, start_occ=start_occ, recovered5=changed,
                        occ=occ, tr=hist[-1][0], height=hist[-1][4], depth=xy[4,1],
                        xy=xy-xy[4], edges=edges, source=np.where(valid>0,car,-1).astype(np.int8)))
                    first=False
    d = {k:np.asarray([r[k] for r in records]) for k in records[0]}
    assert len(records)==304 and d["disjoint"].sum()==249 and d["emergence"].sum()==99
    assert (d["clear"]|d["start_occ"]).sum()==92
    assert np.isfinite(d["xy"]).all()
    assert abs(np.mean(d["height"])-98.35)<.005
    return d


def groups(d):
    oc = d["occ"]
    worst = oc.max(1)
    counts = ((oc==1)|(oc==2)).sum(1)
    out = dict(disjoint=d["disjoint"], first_track=d["first"], emergence=d["emergence"],
               prior_or_initial_occlusion=d["clear"]|d["start_occ"],clear_now_earlier_8=d["clear"],
               initial_occluded_still_not_clear=d["start_occ"]&~d["clear"],
               disjoint_recovered_within_5=d["disjoint"]&d["recovered5"])
    for arm in ("disjoint","first_track","emergence"):
        for j,label in enumerate(["clear","partial","large","unknown"]):
            out[arm+"_t0_"+label] = out[arm] & (oc[:,-1]==j)
            out[arm+"_peak_"+label] = out[arm] & (worst==j)
        for k in range(6):
            out[arm+f"_affected_{k}"] = out[arm] & (worst!=3) & (counts==k)
        for axle in ("t0","peak"):
            assert sum(out[arm+"_"+axle+"_"+l].sum() for l in ("clear","partial","large","unknown"))==out[arm].sum()
    return out

def summarize(d, scores, m):
    from scripts.run_wave106_module_boundaries import rounded, condition_intervals, average_by_site
    from scripts.run_wave109_boundary_sensitivity import cluster_test
    n = int(m.sum())
    clips = d["clip"][m]
    scene = d["scene"][m]
    persons = d["track"][m]
    h = d["xy"][m,:5]
    speed = np.linalg.norm(np.diff(h,axis=1),axis=2).mean(1)*10.
    arms = ("cv","ols","pure_motion","ip","graph")
    errors = {k:scores[k][:,m].mean(0) for k in arms}
    summary = dict(n=n, sequences=len(set(clips)), distinct_tracks=len(set(persons)),
                   largest_sequence_n=int(max(np.unique(clips,return_counts=True)[1])),
                   median_observed_relative_speed_mps=rounded(np.median(speed)),
                   median_depth_m=rounded(np.median(d["depth"][m])),
                   median_height_px=rounded(np.median(d["height"][m])),
                   truncation_nonzero=int((d["tr"][m]!=0).sum()),
                   t0_0_1_2_3=np.bincount(d["occ"][m,-1],minlength=4).tolist(),
                   neighbor_count_nonempty=int((d["source"][m]>=0).any(1).sum()),
                   cm={k:dict(pooled=rounded(v.mean(0)),sequence_equal=rounded(average_by_site(v,clips)))
                       for k,v in errors.items()})
    contrasts = [("graph","cv"),("graph","ols"),("ip","cv"),("graph","ip")]
    diff = np.column_stack([errors[a]-errors[b] for a,b in contrasts])
    many = len(np.unique(clips))>1
    ci = condition_intervals(diff,scene,clips)[0] if many else None
    summary["paired_cm"] = {}
    for j,(a,b) in enumerate(contrasts):
        delta = errors[a]-errors[b]
        sign = cluster_test(delta[:,0],scene,clips,np.ones(n,bool))["sign_p"] if many else None
        summary["paired_cm"][a+"_minus_"+b] = dict(
            pooled=rounded(delta.mean(0)),sequence_equal=rounded(average_by_site(delta,clips)),
            pooled_95=rounded(ci[2*j:2*j+2]) if many else None,
            ade_sign_p=sign,seed_ade=rounded((scores[a][:,m,0]-scores[b][:,m,0]).mean(1)))
    return summary


def within(d, scores, masks, name, a, b, group_key):
    """Average windows within each severity level for the same sequence or track."""
    from scripts.run_wave106_module_boundaries import rounded,condition_intervals
    from scripts.run_wave109_boundary_sensitivity import cluster_test
    key=d[group_key]
    ma, mb=masks["disjoint_"+name+"_"+a],masks["disjoint_"+name+"_"+b]
    common=sorted(set(key[ma])&set(key[mb]))
    if not common:
        return dict(n=0)
    clip=np.array([d["clip"][key==k][0] for k in common])
    scores={k:v.mean(0)[:,0] for k,v in scores.items()}
    values={"graph":scores["graph"],"cv":scores["cv"],
            "graph_minus_cv":scores["graph"]-scores["cv"],
            "graph_minus_ip":scores["graph"]-scores["ip"]}
    per_group=lambda v,m: np.array([v[m&(key==k)].mean() for k in common])
    x=np.column_stack([per_group(v,ma)-per_group(v,mb) for v in values.values()])
    scene=np.full(len(clip),"KITTI")
    many=len(set(clip))>1
    ci=condition_intervals(x,scene,clip)[0] if many else None
    return dict(n=len(common),n_sequences=len(set(clip)),
                ADE_cm={k:dict(mean=rounded(x[:,j].mean()),ci95=rounded(ci[j]) if many else None,
                               sign_p=cluster_test(x[:,j],scene,clip,np.ones(len(clip),bool))["sign_p"] if many else None)
                        for j,k in enumerate(values)})


def save(d,scores):
    from scripts.run_wave93_observation_boundary import SEEDS
    masks=groups(d)
    info=dict(
        original="https://www.cvlibs.net/datasets/kitti/eval_tracking.php",
        citation="Geiger, Lenz and Urtasun, Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite, CVPR 2012",
        source=HOST+"/tree/"+REV+"/annotations", sha256=DIGEST,
        license="CC BY-NC-SA 3.0. TrackBench repackaging of KITTI Tracking labels. Aggregate statistics only.",
        seeds=list(SEEDS),duckdb_version=duckdb.__version__,
        protocol=[
            "All numeric outcomes below are relative to each frame's moving camera, in X,Z meters, reported as [ADE,FDE] cm. "
            "NO OXTS ego compensation. No images, pose, calibration, supplied velocities, or ego-vehicle edge used. "
            "Do not pool with fixed-world benchmarks or use to infer pedestrian-only kinematics.",
            "KITTI tracking annotation codes 0 fully visible, 1 partly occluded, 2 largely occluded, 3 unknown. "
            "TrackBench's 2D and 3D tables joined exactly once per sequence/track/frame. Nominal 10 Hz. "
            "5 labeled X,Z pairs over 0.4s, then 30 steps. Requires complete trajectories despite occlusion. "
            "Forecasting conditional on labels, not the ability to detect an obscured person. Severity never enters a model.",
            "PINNS pretrained Wave 109 IP coupler, frozen at 5 seeds. ip without graph, graph same weights with neighbors. "
            "Wave 93 pure_motion separately trained. Direct and IP outputs scored before averaging across seeds. "
            "Up to 12 neighbors within 10m, cyclists mapped to nonmotor users, motor vehicles from labeled tracks only. "
            "No use of sequence-average ego speed in graph construction.",
            "Primary disjoint = fixed 35-step blocks. Secondary first_track = first such block per track. "
            "emergence reproduces Wave 92 selection allowing prior frames before the observed five. "
            "The prior_or_initial_occlusion rule accepts initial occlusion without subsequent clearance. "
            "clear_now_earlier_8 requires t0 clear and at least one occluded observation in up to 8 previous frames.",
            "t0 is the decision-time code. peak is the worst of the five observed codes with any unknown placed separately. "
            "affected is the number of partially/largely occluded observations, dropping unknown-containing windows. "
            "These are natural differences in observed labels, not a randomized intervention or controlled sensor dropout.",
            "Pooled averages over windows. Sequence_equal averages over included recordings. "
            "Paired intervals resample whole sequences 10000 times conditional on these videos. "
            "Sign flips are two-sided sensitivity tests assuming symmetric independent sequence contributions. "
            "Within estimates compare disjoint windows in the same sequence or the same pedestrian track with both grades, "
            "one equally weighted difference per contributing unit and resampling at sequence level. "
            "Exploratory, no multiplicity correction, residual ego motion, behavior, weather and distance confounding."
        ],
        audit=dict(w92_union=int(len(d["xy"])),disjoint_and_emergence=int((d["disjoint"]&d["emergence"]).sum()),
                   mean_t0_height_px=round(float(d["height"].mean()),3),
                   disjoint_tracks=len(set(d["track"][d["disjoint"]]))),
        groups={k:summarize(d,scores,m) for k,m in masks.items() if m.any()},
        counts={k:int(m.sum()) for k,m in masks.items()},
        matched={group:{f"{rule}_{a}_minus_{b}":within(d,scores,masks,rule,a,b,group)
                        for rule in ("t0","peak")
                        for a,b in (("large","clear"),("partial","clear"),("large","partial"))}
                 for group in ("clip","track")})
    target=ROOT/"results/wave123_kitti_occlusion_levels.json"
    tmp=target.with_suffix(".tmp")
    tmp.write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
    tmp.replace(target)
    return info


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","fits","saved"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--pull",action="store_true")
    args=p.parse_args()
    args.root.mkdir(exist_ok=True,parents=True)
    data=collect(load(args.root,args.pull))
    scores=evaluate(data,args.fits,args.saved)
    result=save(data,scores)
    print(result["audit"], result["matched"]["track"]["t0_large_minus_clear"])
