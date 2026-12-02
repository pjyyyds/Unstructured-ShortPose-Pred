"""Score the frozen T=5 source O2 BioEq checkpoints on all 54 Beijing windows."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import torch

SITES = ("america_crossroad", "italy_park", "japan_crossroad", "thailand_street")
ARMS = ("motion_twin", "bio_disabled", "bio_enabled")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def bootstrap(delta, site, seq):
    rng = np.random.default_rng(20261201)
    sums = np.zeros(10000)
    ns = np.zeros(10000)
    for group in np.unique(site):
        m = site == group
        clips = np.unique(seq[m])
        ds = np.array([delta[m & (seq == c)].sum() for c in clips])
        counts = np.array([(m & (seq == c)).sum() for c in clips])
        chosen = rng.integers(len(clips), size=(10000, len(clips)))
        sums += ds[chosen].sum(axis=1)
        ns += counts[chosen].sum(axis=1)
    return dict(delta_m=float(delta.mean()), ci95_m=np.quantile(sums/ns, [.025, .975]).tolist())


@torch.inference_mode()
def run(args):
    root = args.bundle
    manifest = json.loads((root / "manifest.json").read_text())
    for name, expected in manifest["assets"].items():
        if sha((root/name).read_bytes()) != expected:
            raise ValueError(f"Asset digest mismatch: {name}")
    sys.path.insert(0, str(root))
    from src.models.bioeq_o2_joint import O2BioEqJointForecaster
    from src.models.bioeq_neural import biomech_sequence_torch
    torch.set_num_threads(1)
    if zipfile.is_zipfile(args.data):
        with zipfile.ZipFile(args.data) as z:
            private = z.read("private.npz")
    else:
        private = args.data.read_bytes()
    if sha(private) != manifest["private_npz_sha256"]:
        raise ValueError("Unexpected evaluation archive")
    with np.load(io.BytesIO(private), allow_pickle=False) as a:
        keys_json = a["keys_json"].item()
        assert sha(keys_json.encode()) == manifest["ordered_keys_sha256"]
        y = a["gt_relative"].astype(float)
        kpts = torch.from_numpy(a["rtmpose_kpts"].astype(np.float32))
        clocks, ncv, mcv = a["timestamps_us"], a["nominal_cv"], a["measured_cv"]
    with np.load(root/"past.npz", allow_pickle=False) as past:
        h = past["history"]
        height = past["height"]
        group = past["intersection_code"]
    keys = json.loads(keys_json)
    seq = np.array([x[0] for x in keys])
    assert len(keys) == 54 and len(np.unique(seq)) == 10 and len(np.unique(group)) == 4
    assert h.shape == (54,5,2) and np.isfinite(h).all() and np.all(h[:,-1] == 0)
    assert height.shape == (54,5) and (height > 0).all()
    boxes = np.zeros((54,5,4), dtype=np.float32)
    boxes[:,:,3] = height
    bs, qb = biomech_sequence_torch(kpts, torch.from_numpy(boxes))
    hist = torch.from_numpy(h)
    times = (clocks-clocks[:,4:5])/1e6
    dt = torch.from_numpy(np.diff(times[:,:5],axis=1))
    fut = torch.from_numpy(times[:,5:])
    pred = {}
    individual = {}
    scale_record = {}
    valid = {}
    for group_clock in ("nominal", "measured"):
        ht = np.broadcast_to(np.arange(-4,1)*.1, (54,5)) if group_clock == "nominal" else times[:,:5]
        ft = np.broadcast_to(np.arange(1,31)*.1, (54,30)) if group_clock == "nominal" else times[:,5:]
        centered = ht-ht.mean(axis=1,keepdims=True)
        slope = (centered[:,:,None]*h).sum(axis=1) / (centered**2).sum(axis=1)[:,None]
        prefix = group_clock + "__"
        pred[prefix+"five_point_cv"] = slope[:,None] * ft[:,:,None]
        pred[prefix+"last_two_cv"] = (h[:,-1:]-h[:,-2:-1]) / (ht[:,-1:]-ht[:,-2:-1])[:,:,None] * ft[:,:,None]
        np.testing.assert_allclose(pred[prefix+"last_two_cv"], ncv if group_clock == "nominal" else mcv, atol=2e-7, rtol=0)
        by_arm = {k: [] for k in ARMS}
        for fold in SITES:
            models = {}
            for tag in ("motion", "bio_pose"):
                path = root/"T5"/fold/(tag+".pt")
                checkpoint = torch.load(path, map_location="cpu", weights_only=True)
                assert checkpoint["duration"] == 5 and checkpoint["site"] == fold
                model = O2BioEqJointForecaster(pose_mode=tag, action_mode="none").eval()
                model.load_state_dict(checkpoint["state_dict"], strict=True)
                models[tag] = model
                scale = float(checkpoint["bio_scale"])
                assert scale == manifest["scales"][fold]
            scale_record[fold] = scale
            for tag, model, gain in [("motion_twin", models["motion"], 0.),
                                     ("bio_disabled", models["bio_pose"], 0.),
                                     ("bio_enabled", models["bio_pose"], scale)]:
                use_clock = group_clock == "measured"
                out = model(hist, bs, qb*gain, obs_dt=dt if use_clock else None, fut_times_s=fut if use_clock else None)
                top = out["logits"].argmax(dim=1)
                by_arm[tag].append(out["paths"][torch.arange(len(h)), top].numpy())
                if tag == "bio_enabled":
                    valid[fold] = int(out["valid"].sum())
        for arm in ARMS:
            per_fold = np.stack(by_arm[arm])
            individual[prefix+arm] = per_fold
            pred[prefix+arm] = per_fold.mean(axis=0)
        np.testing.assert_allclose(individual[prefix+"motion_twin"], individual[prefix+"bio_disabled"], atol=1e-9, rtol=0)
    results = {}
    for clock in ("nominal", "measured"):
        prefix = clock+"__"
        err = {k[len(prefix):]:np.linalg.norm(v-y,axis=2) for k,v in pred.items() if k.startswith(prefix)}
        def avg(mask):
            return {k:dict(ade_m=float(v[mask].mean()),fde_m=float(v[mask,-1].mean())) for k,v in err.items()}
        by_group = {str(g):avg(group==g) for g in np.unique(group)}
        macro = {k:{m:np.mean([v[k][m] for v in by_group.values()]) for m in ("ade_m","fde_m")} for k in err}
        comparisons = {k:bootstrap((err["bio_enabled"]-err[k]).mean(1),group,seq)
                       for k in ("bio_disabled","five_point_cv","last_two_cv")}
        folds = {}
        for arm in ARMS:
            df = np.linalg.norm(individual[prefix+arm]-y[None],axis=-1)
            folds[arm] = {s:dict(ade_m=float(v.mean()),fde_m=float(v[:,-1].mean())) for s,v in zip(SITES,df)}
        results[clock] = dict(window_equal=avg(np.ones(54,bool)), intersection_equal=macro, per_intersection=by_group,
                              paired_ade=comparisons, source_fold_metrics=folds)
    output = args.out
    output.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output/"predictions.npz",keys_json=keys_json,**pred,**{"folds__"+k:v for k,v in individual.items()})
    report = dict(checkpoint_archive_sha256=manifest["checkpoint_archive_sha256"], primary_seed=42,
                  sha256_manifest=sha((root/"manifest.json").read_bytes()), sha256_script=sha(Path(__file__).read_bytes()),
                  windows=len(y),sequences=len(set(seq)),actors=len({tuple(x[:2]) for x in keys}),
                  intersection_counts={str(g):int((group==g).sum()) for g in np.unique(group)}, source_gains=scale_record,
                  valid_reference_frames_by_fold=valid, torch_version=torch.__version__, numpy=np.__version__,results=results)
    (output/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:dict(scores=v["window_equal"],paired=v["paired_ade"]) for k,v in results.items()},indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle",type=Path,required=True)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    run(parser.parse_args())
