"""Wave 117. Frozen five-position transfer to an AV2-derived pedestrian subset.

Dependencies in addition to W113: duckdb 1.4.4. --data is a local cache;
--fits contains trusted W118 PINNS-only weights, --saved is the W93 cache.
--lstm and --forecastlite point to clean checkouts of the W113 and W112 upstreams.
No Argoverse observations or per-track outputs are written to the project.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
import duckdb

from scripts.run_wave93_observation_boundary import CPU, ROOT, SEEDS, load_data, load_model, errors, _fwd_rimm
from scripts.run_wave106_module_boundaries import linear_controls, rounded
from scripts.run_wave107_ip_boundary import _infer_joint_ip_and_ta
from scripts.run_wave108_speed_control import controlled
from scripts.run_wave62_dut3066_zeroshot_transfer_conformal_and_o2_audit import _make_dut_states
from scripts.run_wave113_lstm_202611 import load_authors, fit, validation, REV as LSTM_REV
from scripts.run_wave112_forecastlite import REV as FL_REV

REPO = "Jonioss/Motion-Behavior-Representation-Learning"
REV = "a101b0849ad315f4c7ee014bc1fde179fc441a09"
BASE = "https://raw.githubusercontent.com/"
DATA = BASE + REPO + "/" + REV + "/SOURCE/PART%20A/output_val.parquet"
SHA = "70c8fb0b02f74c7b1c3d1a7bd34f66bf03a0b258e6bf484f23f41050e5fd20f8"
OFFICIAL_REV = "b7321d1f71f6ce0ecdd151f4f2b648338c191edd"
SAMPLE = "0a1e6f0a-1817-4a98-b02e-db8c9327d151"
OFFICIAL = (BASE+"argoverse/av2-api/"+OFFICIAL_REV+"/tests/unit/test_data/"
            "forecasting_scenarios/"+SAMPLE+"/scenario_"+SAMPLE+".parquet")
OFFICIAL_SHA = "b7790ba7092dbb60d268e8e43d8f920236fb4cb5e6b8864ca7706a879e84e455"


def obtain(path, url, digest):
    if not path.is_file():
        tmp = path.with_suffix(".partial")
        subprocess.run(["curl","-fsSL","--max-filesize","90000000","--retry","2",
                        "--max-time","360",url,"-o",str(tmp)], check=True)
        if hashlib.sha256(tmp.read_bytes()).hexdigest()!=digest:
            raise ValueError("Unexpected download")
        tmp.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError("Unexpected cached file")


def read_tracks(folder):
    folder.mkdir(exist_ok=True,parents=True)
    a, b = folder/"output_val.parquet", folder/"original.parquet"
    obtain(a, DATA, SHA)
    obtain(b, OFFICIAL, OFFICIAL_SHA)
    with duckdb.connect(config={"threads":1}) as db:
        db.read_parquet(str(a)).create_view("tracks")
        db.read_parquet(str(b)).create_view("sample_raw")
        matched = db.execute("""SELECT count(*),max(abs(a.position_x-b.position_x)),
                             max(abs(a.position_y-b.position_y))
                             FROM tracks a JOIN sample_raw b USING(scenario_id,track_id,timestep)
                             WHERE a.track_id='AV' AND a.object_type=b.object_type""").fetchone()
        assert matched == (50,0.,0.)
        n_scenarios = db.execute("SELECT count(distinct scenario_id) FROM tracks").fetchone()[0]
        arr = db.execute("""SELECT dense_rank() OVER(ORDER BY scenario_id) AS g,
            dense_rank() OVER (ORDER BY scenario_id,track_id) AS u,
            timestep AS t,position_x AS x,position_y AS y
            FROM tracks WHERE object_type='pedestrian' ORDER BY scenario_id,track_id,timestep""").fetchnumpy()
    assert n_scenarios == 24988 and len(arr["x"])==8002*50
    np.testing.assert_array_equal(arr["u"], np.repeat(np.arange(1,8003),50))
    np.testing.assert_array_equal(arr["t"], np.tile(np.arange(50),8002))
    unit = arr["g"][::50]
    xy = np.column_stack([arr["x"],arr["y"]]).reshape(-1,50,2)
    assert np.isfinite(xy).all() and len(np.unique(unit))==4864
    # Translation only, preserve original meter scale.
    xy = xy - xy[:,4:5]
    return xy[:,:5],xy[:,5:35],unit


def forecastlite(hist, repo):
    cmd = ["git","-C",str(repo)]
    assert subprocess.check_output(cmd+["rev-parse","HEAD"],text=True).strip()==FL_REV
    assert not subprocess.check_output(cmd+["status","--porcelain","--","src"])
    sys.path.insert(0,str(repo/"src"))
    from forecastlite.selector import observed_features
    from forecastlite.config import KalmanConfig
    from forecastlite.predictors import build_predictors
    obs, fut = np.arange(5)/10., np.arange(5,35)/10.
    models = {p.name:p for p in build_predictors(
        ("stationary","last_step_cv","ols_4","ols_8","kalman_cv"),KalmanConfig())}
    names = [observed_features(str(i),x,obs,noise_sigma_m=0.,noise_seed=0)["selected_model_name"]
             for i,x in enumerate(hist)]
    return np.stack([models[k].predict(x,obs,fut) for k,x in zip(names,hist)]), np.asarray(names)


@torch.inference_mode()
def score_xy_models(hist, truth, args):
    fits = [torch.load(args.fits/f"fit_{s}.pt",map_location="cpu",weights_only=False) for s in SEEDS]
    pure = [load_model(args.saved/f"{s}_external_motion.pt",False) for s in SEEDS]
    ip, motion = [], []
    for j in range(0,len(hist),768):
        h = hist[j:j+768]
        y = truth[j:j+768]
        n = len(h)
        ext,_ = _make_dut_states(dict(
            n=n,h_rel=h,truth=np.zeros((n,30,2)),obs_dt=np.full((n,4),.1),
            fut_s=np.tile(np.arange(1,31)/10.,(n,1)),jac=None,
            g=dict(source=np.full((n,12),-1),edges=np.zeros((n,12,9)))),False,CPU)
        ids = torch.arange(n)
        ip_batch, motion_batch = [], []
        for trained, model in zip(fits,pure):
            pred = _infer_joint_ip_and_ta(ext,np.zeros(n,bool),np.arange(n),ids,trained)
            mp = _fwd_rimm(model,ext["gd"],None,None,ids)["paths"][:,0].numpy()
            ip_batch.append(100*errors(pred["IP_RIMM_SCPA_StrictO2_Top1"],y))
            motion_batch.append(100*errors(mp,y))
        ip.append(np.stack(ip_batch))
        motion.append(np.stack(motion_batch))
    return dict(ip=np.concatenate(ip,1),pure_motion=np.concatenate(motion,1))


def score_lstm(hist, truth, args):
    train,prep,_,cfg = load_authors(args.lstm)
    b = load_data(args.staged)
    units = np.array([c.rsplit("_",1)[0] for c in b["unit"]])
    va = validation(b["grp"],units)
    log = json.loads((ROOT/"results/wave113_lstm_202611.json").read_text())["splits"]["external"]
    output = {}
    for key,step in (("lstm_last",1),("lstm_span",4)):
        paths, epochs = fit(train,prep,cfg,b["hist"],b["truth"],va,hist,step)
        assert epochs==log[key]
        output[key] = np.stack([100*errors(p,truth) for p in paths])
    return output


def summary(scores, units, mask, branch, switched):
    names = list(scores)
    data = np.stack([scores[k][:,mask].mean(0) for k in names],axis=1)
    n = len(data)
    if not n:
        return {"n":0}
    _,grp,counts = np.unique(units[mask],return_inverse=True,return_counts=True)
    g = len(counts)
    sums = np.zeros((g,len(names),2))
    np.add.at(sums,grp,data)
    means = data.mean(0)
    equal_scenario = (sums/counts[:,None,None]).mean(0)
    # Paired bootstrap of complete scenarios, preserving person weights within each draw.
    draws = np.empty((5000,len(names),2))
    rng = np.random.default_rng(117)
    for i in range(0,len(draws),100):
        ix = rng.integers(0,g,(100,g))
        w = np.bincount((ix+np.arange(100)[:,None]*g).ravel(),minlength=100*g).reshape(100,g)
        draws[i:i+100] = ((w@sums.reshape(g,-1))/(w@counts)[:,None]).reshape(100,len(names),2)
    chosen = [(a,c) for a in ("ip","pure_motion","switch_2p1") for c in names if c != a]
    pairs = {}
    for a,c in chosen:
        j, k = names.index(a),names.index(c)
        ci = np.quantile(draws[:,j]-draws[:,k],[.025,.975],axis=0).T
        pairs[a+"_minus_"+c] = dict(delta=rounded(means[j]-means[k]),ci95=rounded(ci))
    return dict(n=n,scenarios=g,n_switch=int(switched[mask].sum()),
                fl_choices={k:int(np.sum(branch[mask]==k)) for k in np.unique(branch)},
                errors_cm={k:rounded(means[j]) for j,k in enumerate(names)},
                scene_equal_cm={k:rounded(equal_scenario[j]) for j,k in enumerate(names)},
                differences_cm=pairs)


def main(args):
    hist,y,unit = read_tracks(args.data)
    print("checked",len(hist),len(set(unit)),flush=True)
    speed = np.linalg.norm(hist[:,4]-hist[:,3],axis=-1)*10
    length = np.linalg.norm(np.diff(hist,axis=1),axis=-1).sum(1)
    masks = dict(all=np.ones(len(hist),bool),short=length<.5,long=length>=.5,
                 fast=speed>2.1,other=speed<=2.1,very_slow=speed<.3,
                 intermediate=(speed>=.3)&(speed<=2.1))
    settings = json.loads((ROOT/"results/wave108_speed_control.json").read_text())["vrut_settings"]
    scores = score_xy_models(hist,y,args)
    print("IP and motion complete",flush=True)
    controls = linear_controls(hist)
    controls.update(fixed15=controlled(hist,1.5,1.),tuned=controlled(hist,*settings),
                    stationary=np.broadcast_to(hist[:,4:5],y.shape))
    controls["fl_fixed"], branch = forecastlite(hist,args.forecastlite)
    print("controls complete",flush=True)
    scores.update(score_lstm(hist,y,args))
    print("LSTM complete",flush=True)
    scores.update({k:100*errors(v,y)[None] for k,v in controls.items()})
    scores["switch_2p1"] = np.where(masks["fast"][None,:,None],scores["tuned"],scores["ip"])
    assert all(np.isfinite(x).all() for x in scores.values())
    report = {}
    for key,mask in masks.items():
        report[key] = summary(scores,unit,mask,branch,masks["fast"])
        print(key,report[key]["n"],{k:v[0] for k,v in report[key]["errors_cm"].items()},flush=True)
    return dict(
        attribution="Argoverse 2 © 2021 Argo AI, LLC. CC BY-NC-SA 4.0. Derived academic analysis.",
        license="https://creativecommons.org/licenses/by-nc-sa/4.0/",
        official="https://www.argoverse.org/av2.html",source=DATA,sha256=SHA,
        api_example=OFFICIAL,api_sha256=OFFICIAL_SHA,
        release="University of Patras 2025 team project, derived validation table, not the official AV2 leaderboard. "
                "Project table preserves 50 observed frames of retained tracks. Of 24,988 scenes, 4,864 contain "
                "8,002 complete pedestrian tracks. Only the single overlapping official example's 50 AV "
                "positions could be cross-checked (exact match); original pedestrian positions not independently revalidated.",
        protocol="One window per (scenario,track); pedestrian only, strictly consecutive 0..49 verified; "
                 "0..4 forecast 5..34 at 10 Hz, meters. No AV2 training, validation tuning, heading, map, "
                 "pose, neighbors or track age. Complete-track selection can bias results. IP uses W109 "
                 "PINNS-only source training cached by W118 and W93 motion-only uses original source weights. "
                 "LSTM uses W113 author training with two observed headings; W112 ForecastLite fixed rule; "
                 "fixed15 = last velocity capped at 1.5 m/s. W108 all-source settings for tuned CV. "
                 "Switch to tuned CV if final 0.1 s speed >2.1 m/s; short = observed 4-step path length <0.5 m. "
                 "Very slow = last speed <0.3 m/s. ADE,FDE in cm, seed errors then trajectories averaged. "
                 "Scene-equal means separately reported. Paired 95% percentile intervals for track-weighted "
                 "differences, 5000 resamples of scenario IDs; no multiple-test adjustment or cross-scene "
                 "person linkage, no visibility labels. Cohorts describe observed motion only.",
        seeds=SEEDS, tuned=settings, duckdb=duckdb.__version__, lstm_rev=LSTM_REV, fl_rev=FL_REV,
        by_seed_cm={k:rounded(v.mean(1)) for k,v in scores.items() if len(v)>1},groups=report)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    for key in ("staged","saved","fits","lstm","forecastlite","data"):
        parser.add_argument("--"+key,required=True,type=Path)
    torch.set_num_threads(1)
    out=main(parser.parse_args())
    (ROOT/"results/wave117_av2.json").write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
