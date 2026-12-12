"""Frozen five-seed PINNS -> INTERACTION DR 1.1 and DLR UT 1.3.1.

Run with --root WORK --pull --dataset interaction
(or dlr) --saved W93_MODELS --fits W118_MODELS. Recreate local source
checkpoints with run_wave93_observation_boundary.fit_models and
run_wave118_sdd.train_ips. Never load checkpoints from untrusted sources.
"""
import argparse
from collections import defaultdict, Counter
import concurrent.futures
import hashlib
from io import BytesIO
import json
from pathlib import Path
import struct
import subprocess
from zipfile import ZipFile
import zlib

import numpy as np


URL = "https://zenodo.org/api/records/20919480/files/DLR-Urban-Traffic-dataset_v1-3-1.zip/content"
SIZE = 463386085


def get_bytes(start, end):
    data = subprocess.check_output(["curl","-fsSL","--retry","2","--max-time","600","-r",f"{start}-{end}",URL])
    assert len(data) == end - start + 1
    return data

def get_dlr(root):
    root.mkdir(parents=True, exist_ok=True)
    tail = get_bytes(SIZE - 86000, SIZE - 1)
    assert hashlib.sha256(tail).hexdigest() == "c8978eed5932f3f3aa780c4a7e152c7af4209e168fcb539c83ba5aaab6ea4efe"
    z = ZipFile(BytesIO(tail))
    files = {int(f.filename.split("-")[-2][:2]):f for f in z.infolist()
             if '/trajectories/' in f.filename and f.filename.endswith('.csv') and '0000_' in f.filename}
    def work(hour):
        f = files[hour]
        dest = root/Path(f.filename).name
        if dest.exists() and zlib.crc32(dest.read_bytes()) == f.CRC:
            return
        pos = f.header_offset + SIZE - len(tail)
        part = get_bytes(pos, pos + f.compress_size + 2047)
        assert part[:4] == b'PK\x03\x04'
        n, extra = struct.unpack_from('<HH', part, 26)
        assert part[30:30+n].decode('utf8') == f.filename and f.compress_type == 8
        start = 30+n+extra
        data = zlib.decompress(part[start:start+f.compress_size], -15)
        assert zlib.crc32(data) == f.CRC and len(data) == f.file_size
        dest.write_bytes(data)
        print(hour, len(data), flush=True)
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        list(pool.map(work,(15,12,9,18,3,0,6,21)))

HF = "https://huggingface.co/datasets/INTERACTION-dataset/INTERACTION-dataset"
REV = "3587152b529f26649ada0838a308eeaf77f5bdc2"
RAR = "INTERACTION-Dataset-DR-v1_1.rar"
DRHASH = "a43e04dcbbc9961e5fce7b898386b4946c65f3f66274f4b821bc92c84e8e1388"
CSVHASH = "33ac34c2c6c5e9324f67855589482a91334fdd046a1d4e8d38d9e50014cb168c"
ROOT = Path(__file__).resolve().parents[1]


def get_dr(root):
    archive = root / RAR
    if not archive.exists():
        subprocess.run(["curl","--retry","2","-fsSL",f"{HF}/resolve/{REV}/{RAR}",
                        "-o", str(archive)], check=True)
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == DRHASH
    subprocess.run(["tar", "xf", RAR, "recorded_trackfiles/DR_DEU_Roundabout*/*.csv",
                    "recorded_trackfiles/DR_USA*/*.csv"], cwd=root, check=True)


def one_record(entries, step, clip, scene, count):
    """Use only the observed 5 snapshots for the graph and participant type."""
    from scripts.run_o2_hetero_graph_pinns_and_dut import _pinns_window_edges
    snapshots = defaultdict(dict)
    tracks = defaultdict(dict)
    for ident, frame, xy, label, interp in entries:
        if interp:
            count["excluded_interpolated_rows"] += 1
            continue
        if label is None:
            continue
        pos = np.asarray(xy, dtype=np.float64)
        key = (label, ident)
        assert key not in snapshots[frame]
        snapshots[frame][key] = pos
        if label == "Person":
            tracks[ident][frame] = pos
    count["target_track_ids_with_at_least_one_class_eligible_frame"] += len(tracks)
    # Collect positions separately from types. Future class probabilities do
    # not determine eligibility, only future XY availability is required.
    for ident, tr in tracks.items():
        times = sorted(tr)
        for t in times:
            ticks = [t+i*step for i in range(35)]
            if not all(x in tr for x in ticks[:5]):
                continue
            if not all(x in entries.future[ident] for x in ticks[5:]):
                continue
            path = np.stack([entries.future[ident][x] for x in ticks])
            assert np.isfinite(path).all()
            past = [snapshots[x] for x in ticks[:5]]
            np.testing.assert_allclose(path[:5], [s[("Person",ident)] for s in past], atol=0, rtol=0)
            edges, iscar, valid = _pinns_window_edges(past,ident)
            source = np.where(valid>0,iscar,-1).astype(np.int8)
            yield dict(xy=path-path[4], source=source, edges=edges, clip=clip, scene=scene,
                       offset=t-min(entries.future[ident]))
            break


class Rows:
    def __init__(self, iterator):
        self.future = defaultdict(dict)
        self.iterator = iterator

    def __iter__(self):
        for ident, frame, pos, label, interp in self.iterator:
            if not interp and ident > 0:
                assert frame not in self.future[ident]
                self.future[ident][frame] = pos
            yield ident, frame, pos, label, interp


def dr_entries(ped, veh):
    needed = set()
    for f, person in [(ped, True), (veh, False)]:
        with f.open() as fin:
            header = next(fin)
            assert header.startswith("track_id,frame_id,timestamp_ms,agent_type,x,y,")
            for line in fin:
                a = line.split(",",6)
                frame = int(a[1])
                assert frame*100 == int(a[2])
                if person:
                    assert a[3] == "pedestrian/bicycle"
                    ident = int(a[0][1:])
                    assert ident>0
                    label = "Person"  # mixed VRU kept distinct from motor vehicles
                    needed.add(frame)
                else:
                    if frame not in needed:
                        continue
                    ident = -int(a[0])-1
                    label = "Car"
                yield ident, frame, [float(a[4]),float(a[5])], label, False


def dlr_entries(f):
    anchor = None
    with f.open() as fin:
        names = next(fin).strip().split(",")
        assert names[14] == "classifications_pedestrian" and names[-1]=="interpolated"
        for line in fin:
            a = line.strip().split(",")
            stamp = a[0]
            # Only within-file differences are needed, all 15-min blocks are within one day.
            usec = ((int(stamp[11:13])*60+int(stamp[14:16]))*60+int(stamp[17:19]))*10**6 + int(stamp[20:26])
            if anchor is None:
                anchor = usec
            t, remainder = divmod(usec-anchor, 50000)
            assert remainder == 0 and a[-1] in ("True","False")
            typ = ("Person" if float(a[14]) > .50 else
                   "Car" if sum(map(float,a[17:20])) > .50 else None)
            yield int(a[1]), t, [float(a[2]),float(a[3])], typ, a[-1]=="True"


def prepare(root, dataset):
    items = []
    count = Counter()
    digest = hashlib.sha256()
    if dataset=="interaction":
        files = sorted((root/"recorded_trackfiles").glob("*/pedestrian_tracks_*.csv"))
        assert len(files)==166
        for ped in files:
            veh = ped.parent / ped.name.replace("pedestrian","vehicle")
            for p in (ped,veh):
                digest.update(str(p.relative_to(root)).encode())
                digest.update(hashlib.sha256(p.read_bytes()).digest())
            clip = ped.parent.name+"_"+ped.stem.split("_")[-1]
            entries = Rows(dr_entries(ped,veh))
            items.extend(one_record(entries,1,clip,ped.parent.name,count))
        assert digest.hexdigest()==CSVHASH
    else:
        files = sorted((root/"dlr").glob("trajectories_*.csv"))
        assert len(files)==8
        for i, f in enumerate(files):
            assert f.name == f"trajectories_230924-{3*i:02d}0000_230924-{3*i:02d}1500.csv"
            digest.update(f.name.encode())
            digest.update(hashlib.sha256(f.read_bytes()).digest())
            items.extend(one_record(Rows(dlr_entries(f)),2,f.stem,"DLR_AIM",count))
        assert digest.hexdigest()=="78bdff63832d3f4a54f9230aa9c709781313afb277b590cf02fa12d7f3e6cb45"
    result = {key:np.asarray([row[key] for row in items]) for key in items[0]}
    print(dataset,len(items),dict(count),digest.hexdigest(),flush=True)
    return result, dict(count), digest.hexdigest()



def evaluate(d, fits, saved):
    import torch
    from scripts.run_wave107_ip_boundary import SEEDS, _infer_joint_ip_and_ta, metrics
    from scripts.run_wave93_observation_boundary import load_model, _fwd_rimm
    from scripts.run_wave108_speed_control import controlled, linear_controls
    from scripts.run_wave118_sdd import external_state
    torch.set_num_threads(1)
    config = json.loads((ROOT/"results/wave108_speed_control.json").read_text())["vrut_settings"]
    assert config == [1.4, .975]
    h = d["xy"][:, :5]
    y = d["xy"][:, 5:]
    n = len(h)
    assert h.shape==(n,5,2) and y.shape==(n,30,2)
    speed = np.linalg.norm(h[:,-1]-h[:,-2],axis=-1)*10.
    controls = linear_controls(h)
    controls["tuned"] = controlled(h,*config)
    controls["fixed15"] = controlled(h,1.5,1.)
    def score(path):
        return metrics(path,y)[:, -1] * 100
    scores = {name: np.broadcast_to(score(v), (len(SEEDS),n,2)) for name,v in controls.items()}
    assert all(np.isfinite(v).all() for v in scores.values())
    masks = dict(ip=np.zeros_like(d["source"],bool), graph=d["source"]>=0,
                 motor_only=d["source"]==1, nonmotor_only=d["source"]==0)
    ids = np.arange(n)
    ti = torch.arange(n)
    allfits = [torch.load(fits/f"fit_{seed}.pt",map_location="cpu",weights_only=False) for seed in SEEDS]
    scores["pure_motion"] = np.empty_like(scores["cv"])
    for key, m in masks.items():
        state = external_state(h, np.where(m[:,:,None],d["edges"],0.), np.where(m,d["source"],-1), key!="ip")
        scores[key] = np.empty_like(scores["cv"])
        with torch.inference_mode():
            for j,(seed,fit) in enumerate(zip(SEEDS,allfits)):
                raw = _infer_joint_ip_and_ta(state,np.zeros(n,bool),ids,ti,fit)
                scores[key][j] = score(raw["IP_RIMM_SCPA_StrictO2_Top1"])
                if key=="ip":
                    net = load_model(saved/f"{seed}_external_motion.pt",False)
                    scores["pure_motion"][j] = score(_fwd_rimm(net,state["gd"],None,None,ti)["paths"][:,0].numpy())
        print(key,n,flush=True)
    for key in ("ip","graph"):
        scores["switch_"+key] = np.where((speed>2.1)[None,:,None],scores["tuned"],scores[key])
    for key in ("graph","nonmotor_only","motor_only"):
        off = ~masks[key].any(1)
        np.testing.assert_allclose(scores[key][:,off], scores["ip"][:,off], atol=1.e-6)
    assert all(np.isfinite(v).all() for v in scores.values())
    return scores

def summarize(d, scores, m):
    from scripts.run_wave106_module_boundaries import rounded, average_by_site, condition_intervals
    clips, scenes = d["clip"][m], d["scene"][m]
    info = dict(n=int(m.sum()), recordings=len(np.unique(clips)), folders=len(np.unique(scenes)))
    scores = {k:v[:,m] for k,v in scores.items()}
    pairs = [("ip","cv"),("ip","ols"),("ip","tuned"),("graph","ip"),("graph","cv"),
             ("graph","ols"),("graph","tuned"),("graph","motor_only"),("graph","nonmotor_only"),
             ("switch_graph","ip"),("switch_graph","graph"),("switch_graph","tuned"),("switch_graph","cv"),
             ("pure_motion","cv")]
    means = {k:v.mean(0) for k,v in scores.items()}
    info["cm"] = {k:dict(macro=rounded(average_by_site(v,scenes)), pooled=rounded(v.mean(0)),
                         recording_equal=rounded(average_by_site(v,clips))) for k,v in means.items()}
    diffs = np.column_stack([means[a]-means[b] for a,b in pairs])
    ci, pci = condition_intervals(diffs,scenes,clips)
    info["differences_cm"] = {}
    for i,(a,b) in enumerate(pairs):
        de = means[a]-means[b]
        info["differences_cm"][a+"_minus_"+b]=dict(
            macro=rounded(average_by_site(de,scenes)), pooled=rounded(de.mean(0)),
            macro_95=rounded(ci[2*i:2*i+2]) if info["recordings"]>1 else None,
            pooled_95=rounded(pci[2*i:2*i+2]) if info["recordings"]>1 else None,
            paired_recording_ade_wins=int((average_recordings(de[:,0],clips)<0).sum()),
            seed_macro_ade=rounded(average_by_site((scores[a]-scores[b])[:,:,0].T,scenes)))
    return info


def average_recordings(x,clip):
    return np.array([x[clip==c].mean() for c in np.unique(clip)])


def report(name,d,scores,counts,checksum):
    from scripts.run_wave93_observation_boundary import SEEDS
    n = len(d["scene"])
    assert all(x.shape==(len(SEEDS),n,2) and np.isfinite(x).all() for x in scores.values())
    h = d["xy"][:,:5]
    short = np.linalg.norm(np.diff(h,axis=1),axis=-1).sum(1)<.5
    fast = np.linalg.norm(h[:,-1]-h[:,-2],axis=1)*10>2.1
    car = (d["source"]==1).any(1)
    person = (d["source"]==0).any(1)
    edge = d["edges"]
    closing = np.where((d["source"]==1)&(edge[:,:,5]>0),
                       edge[:,:,4]/np.maximum(1e-8,edge[:,:,5]),np.inf).min(1)
    masks = dict(all=np.ones(n,bool),short=short,long=~short,fast=fast,other=~fast,
                 motor_present=car,nonmotor_present=person,combined=car&person,no_graph_eligible=~(car|person),
                 closing_4=closing<=4, closing_0to2=closing<=2,closing_2to4=(closing>2)&(closing<=4),
                 earliest_observed=d["offset"]==0)
    if name=="interaction":
        masks.update(intersection=np.char.find(d["scene"],"Intersection")>=0,
                     roundabout=np.char.find(d["scene"],"Roundabout")>=0)
    source = dict(
        interaction=dict(url=HF+"/tree/"+REV,citation="Zhan et al. INTERACTION Dataset, arXiv:1910.03088",
           license="CC BY 4.0", archive=RAR, sha256=DRHASH,
           notes="Every drone folder with pedestrian_tracks CSV in DR v1.1. All 166 pairs of tracks by file index. "
           "Every target labeled pedestrian/bicycle. These are mixed vulnerable road users. No identity inference "
           "from observed or future speed. Vehicle tracks treated as motor traffic. Timestamps verified at 10 Hz. "
           "Folders are scenarios, not necessarily independent intersections. No raw RGB."),
        dlr=dict(url="https://zenodo.org/records/20919480",citation="DLR Urban Traffic dataset v1.3.1, doi:10.5281/zenodo.20919480",
           notes="AIM Research Intersection, one day. Eight 15-min time blocks starting at 00,03,06,09,12,15,18,21 UTC. "
           "Selected before model evaluation. ZIP central directory SHA and member CRC checked in --pull. "
           "Timestamp on 20 Hz grid. Take every second sample. Reject any sampled interpolated=True record. "
           "At each of the five observed points classification_pedestrian must exceed 0.50. Vehicle neighbors "
           "require car+van+truck probability above 0.50. No future class filter. Underlying trajectories are "
           "processed and smoothed. Pedestrians are machine classified. No manual identity verification. "
           "Recording units are non-contiguous 15-min blocks of one intersection, not independent locations."))[name]
    by_scene = {k:summarize(d,scores,d["scene"]==k) for k in np.unique(d["scene"])}
    out = dict(dataset=name,source=source,selected_csv_sha256=checksum,source_counts=counts,seeds=list(SEEDS),
        protocol=[
         "Frozen full-PINNS models. 5 real XY points 0.1 s apart, then 30 scored points. No interpolation by this adapter. "
         "One first eligible window per track in each recording with all 35 sampled XY points. Complete targets required. "
         "Only XY, observed neighbor types and positions enter prediction. No pose, Jacobian, track age, or supplied velocity.",
         "Positions centered on target at t0. Graph computed from observed five snapshots only using PINNS code. "
         "12 nearest within 10 m. motor_only and nonmotor_only mask the same slots. graph uses both. "
         "ip is the exact same IP weights without the graph. pure_motion is Wave 93 separately trained trajectory model. "
         "Fixed15 CV capped at 1.5 m/s. tuned CV caps at 1.4 and multiplies velocity by .975 from Wave 108 PINNS only. "
         "switch_ip and switch_graph select tuned CV when final step speed exceeds 2.1 m/s. "
         "Short means observed path length below 0.5 m, fast means final step speed above 2.1 m/s. "
         "Closing proxy is distance divided by positive radial closing speed. Not a collision label.",
         "All entries cm [ADE,FDE]. Errors averaged within each window over seeds before aggregation. "
         "Macro gives equal weight to scenario folders with data. Pooled gives equal weight to tracks within recording IDs. "
         "Recording_equal gives equal weight to files or blocks. 95% pointwise paired percentile intervals use "
         "10000 recording resamples inside each fixed scenario. Singleton units remain fixed. No multiple testing adjustment. "
         "No threshold tuned or selected on these examples. Test of transfer, not an occlusion ground-truth benchmark."],
        scenes=by_scene, groups={k:summarize(d,scores,m) for k,m in masks.items() if m.any()},
        group_counts={k:int(m.sum()) for k,m in masks.items()})
    for k,v in out["groups"].items():
        print(k,v['n'], {a:round(x['macro'][0],2) for a,x in v["cm"].items() if a in ("cv","ols","ip","graph","tuned","switch_graph")})
    target=ROOT/"results"/f"wave119_{name}.json"
    tmp=target.with_suffix(".tmp")
    tmp.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    tmp.replace(target)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--dataset",choices=("interaction","dlr"),required=True)
    parser.add_argument("--fits",type=Path,required=True)
    parser.add_argument("--saved",type=Path,required=True)
    parser.add_argument("--pull",action="store_true")
    args=parser.parse_args()
    args.root.mkdir(parents=True,exist_ok=True)
    if args.pull:
        if args.dataset=="interaction":
            get_dr(args.root)
        else:
            get_dlr(args.root/"dlr")
    data,counts,digest=prepare(args.root,args.dataset)
    score_map=evaluate(data,args.fits,args.saved)
    report(args.dataset,data,score_map,counts,digest)
