"""Wave 111. ViTE (AAAI 2026), official forward with a PINNS single-output training adapter.

For each branch run with --mode social or --mode solo, then --mode merge.
Pass --upstream /path/to/ViTE-AAAI2026 --inputs STAGED --scratch TMP --ip W107TMP.
The authors released testing, not training. This is a transfer protocol, not paper numbers.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import tempfile
import time

import numpy as np
import torch
import yaml

from scripts.run_wave93_observation_boundary import ROOT, SEEDS, load_data
from scripts.run_wave106_module_boundaries import average_by_site, condition_intervals, metrics
from scripts.benchmark_heldout_sites import load_site_windows
from src.data.pinns_extractor import _check_right_handed_homography, _parse_pinns_label_file

PIN = "04370e2e9d3184de1f88f556010fb04b389364cf"
FILES = {
    "model/ViTE_model.py": "5102c45e17b39968760fddca923fc764d229e6031a501f9b3a374fd0caf0a06e",
    "configs/ethucy.yaml": "79d59ef3570461852dda29bdfc1f9a17ad5ee9949172156b6c1432efec8d1593",
    "utils/RT_layer.py": "5a1c623a602ae51a00e9dc39a919abab7f63f4c1c6f1474c9057d492b38e6836",
}
SCALE = 4.
EPOCHS = 30
BATCH = 128


def batch_graph(self, x, batch_info):
    """Vectorized original cosine/threshold/KNN graph builder for equal-size scenes."""
    batch = int(batch_info[-1])+1
    q = torch.nn.functional.normalize(x.view(batch, -1, x.shape[-1]), dim=-1)
    n = q.shape[1]
    sim = q @ q.transpose(-2, -1)
    ids = sim.topk(min(n, 5), -1).indices[:, :, 1:]
    adj = torch.zeros_like(sim).scatter_(-1, ids, 1.)
    edge = (((sim > .15).float() - torch.eye(n)) * adj).nonzero()
    b, i, j = edge.T
    return torch.stack([b*n+i, b*n+j]), sim[b, i, j]


def two_stage(self, x, edge_index, edge_attr, batch_size):
    """Construct exactly the released directed virtual node edges in the same order."""
    v, n = self.num_virtual_nodes, len(x)//batch_size
    real = torch.arange(len(x)).view(-1, n)
    virt = torch.arange(batch_size*v).view(-1, v)+len(x)
    first = torch.stack([real.repeat_interleave(v, 1).flatten(), virt.repeat(1, n).flatten()])
    second = torch.stack([virt.repeat_interleave(n, 1).flatten(), real.repeat(1, v).flatten()])
    ones = torch.ones(len(x)*v)
    return torch.cat([x, self.virtual_nodes.repeat(batch_size, 1)]), first, ones, second, ones


def load_model(upstream, heads=1):
    for file, digest in FILES.items():
        assert hashlib.sha256((upstream/file).read_bytes()).hexdigest() == digest
    cfg = yaml.safe_load((upstream/"configs/ethucy.yaml").read_text())
    cfg.update(past_length=5, future_length=30, sample_k=heads, device="cpu")
    with tempfile.TemporaryDirectory(prefix="wave111_") as p:
        for file in FILES:
            if not file.endswith(".py"):
                continue
            dest = Path(p)/file
            dest.parent.mkdir(exist_ok=True)
            (dest.parent/"__init__.py").touch()
            dest.write_text((upstream/file).read_text().replace(".cuda()", ""))
        sys.path.insert(0, p)
        from model import ViTE_model as vite
        sys.path.pop(0)
    torch.manual_seed(111)
    test = vite.ViTE(argparse.Namespace(**cfg)).eval()
    probe = [torch.randn(4, n, 5, 2) for n in (1, 2, 3)]
    with torch.no_grad():
        reference = [test(q, q)[0] for q in probe]
        vite.GraphStructureBuilder.build_batch_graph = batch_graph
        vite.HighOrderExpert.build_two_stage_graphs = two_stage
        for q, out in zip(probe, reference):
            torch.testing.assert_close(test(q, q)[0], out, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(test(q[:1], q[:1])[0], out[:1], atol=1e-6, rtol=1e-5)
    return lambda: vite.ViTE(argparse.Namespace(**cfg))


def neighbors(staged, b):
    """Use only five genuine past observations for each pedestrian, never future availability."""
    groups, _, _ = load_site_windows(staged)
    rows = [r for site in sorted(groups) for r in groups[site]]
    np.testing.assert_array_equal([r.clip for r in rows], b["unit"])
    np.testing.assert_allclose(np.stack([r.xy[:5] for r in rows]), b["hist"], atol=1e-6)
    obs = np.zeros((len(rows), 3, 5, 2))
    count = np.ones(len(rows), int)
    for clip in np.unique(b["unit"]):
        calib = json.loads((staged / "videos" / clip.rsplit("_", 1)[0] / "calib.json").read_text())
        parsed = _parse_pinns_label_file(staged / "labels" / f"{clip}.txt",
                                        _check_right_handed_homography(calib), calib["y_min"], calib["y_max"])
        snaps = {t: {int(r["id"]): np.array([r["wx"], r["wy"]]) for r in obj if r["type"] == "Person"}
                 for t, obj in parsed.items()}
        for i in np.flatnonzero(b["unit"] == clip):
            row = rows[i]
            past = [snaps[t] for t in range(row.t0-4, row.t0+1)]
            ego = row.person_id
            origin = past[-1][ego]
            keys = set.intersection(*(set(s.keys()) for s in past)) - {ego}
            near = sorted((np.linalg.norm(past[-1][k]-origin), k) for k in keys)
            ids = [ego] + [k for d, k in near if 1e-5 < d <= 10.][:2]
            count[i] = len(ids)
            for j, k in enumerate(ids):
                obs[i, j] = np.stack([s[k]-origin for s in past])
    np.testing.assert_allclose(obs[:, 0], b["hist"]-b["hist"][:, -1:], atol=1e-5)
    return obs, count


def data(inputs, b, mode):
    if mode == "solo":
        x = (b["hist"] - b["hist"][:, -1:])[:, None]
        count = np.ones(len(x), int)
    else:
        x, count = neighbors(inputs/"pinns_meta", b)
    h = -x[:, 0, 0]
    theta = np.arctan2(h[:, 1], h[:, 0])
    theta[np.linalg.norm(h, axis=1)<1e-6] = 0.
    c, s = np.cos(theta), np.sin(theta)
    rot = np.stack([c, -s, s, c], -1).reshape(-1, 2, 2)
    x = torch.tensor((x @ rot[:, None])*SCALE, dtype=torch.float32)
    y = torch.tensor((b["truth"]-b["hist"][:, -1:]) @ rot, dtype=torch.float32)
    d = x[:, :, 1:] - x[:, :, :-1]
    rel = torch.cat([d[:, :, :1], d], dim=2)
    return x, rel, y, count, rot


def fit(b, pack, factory, seed, mode, output):
    tm = time.monotonic()
    x, r, y, count, rot = pack
    grp = b["grp"]
    paths = np.full(b["truth"].shape, np.nan)
    for fold in np.unique(grp):
        tr, te = np.flatnonzero(grp != fold), np.flatnonzero(grp == fold)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = factory()
        opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=.0001)
        weights = np.zeros(len(x))
        for site in np.unique(grp[tr]):
            weights[grp == site] = len(tr)/(3 * sum(grp == site))
        weights = torch.tensor(weights, dtype=torch.float32)

        def batches(ids):
            result = []
            for k in np.unique(count[ids]):
                ii = ids[count[ids] == k]
                result.extend((ii[j:j+BATCH], int(k)) for j in range(0, len(ii), BATCH))
            return result

        def pred(i, k):
            z, aux = model(x[i, :k], r[i, :k])
            return z[:, 0, 0].cumsum(1)/SCALE, aux

        for _ in range(EPOCHS):
            chunks = batches(rng.permutation(tr))
            rng.shuffle(chunks)
            for i, k in chunks:
                pred_xy, aux = pred(i, k)
                dst = (pred_xy-y[i]).norm(dim=-1)
                loss = ((dst.mean(1) + .25 * dst[:, -1]) * weights[i]).sum()/BATCH + .01*aux.mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
            scheduler.step()
        model.eval()
        with torch.no_grad():
            for i, k in batches(te):
                xy, _ = pred(i, k)
                paths[i] = xy.numpy() @ rot[i].transpose(0, 2, 1) + b["hist"][i, -1:]
        print(mode, seed, fold, round(time.monotonic()-tm, 2), flush=True)
    assert np.isfinite(paths).all()
    np.savez_compressed(output/f"wave111_{mode}_{seed}.npz", seed=seed, count=count,
                        observed=b["hist"], truth=b["truth"], errors=metrics(paths, b["truth"]))


def summarize(scores, grp, cond):
    from scripts.run_wave106_module_boundaries import rounded
    group_counts = {g:len(set(cond[grp==g])) for g in np.unique(grp)}
    resample = any(n > 1 for n in group_counts.values())
    mean = {k: val.mean(0) for k, val in scores.items()}
    models = {k: dict(macro=rounded(average_by_site(v, grp)), pooled=rounded(v.mean(0)))
              for k, v in mean.items()}
    contrasts = [
        ("ip", "social"), ("pure_motion", "solo"), ("social", "solo"),
        ("pure_motion", "social"), ("tuned", "social"), ("cv", "social")
    ]
    comparisons = {}
    for first, second in contrasts:
        diff = scores[first] - scores[second]
        vals = diff.mean(0)
        ci, pool = condition_intervals(vals, grp, cond)
        by_site = {g: rounded(vals[grp == g].mean(0)) for g in np.unique(grp)}
        comparisons[first+"_vs_"+second] = dict(
            macro=rounded(average_by_site(vals, grp)), macro_ci=rounded(ci) if resample else None,
            pooled=rounded(vals.mean(0)), pooled_ci=rounded(pool) if resample else None, by_site=by_site,
            by_seed_macro=rounded(average_by_site(diff.transpose(1,0,2), grp)),
            wins_gt_1cm=int((vals[:,0]<-1).sum()), losses_gt_1cm=int((vals[:,0]>1).sum()))
    return dict(n=len(grp), n_conditions=len(set(cond)), conditions_by_site=group_counts,
                site_counts={g:int((grp==g).sum()) for g in np.unique(grp)},
                models=models, comparisons=comparisons)


def merge(args, b, seeds=SEEDS, preview=False):
    from scripts.run_wave108_speed_control import cv_grid, pick
    from scripts.run_wave106_module_boundaries import cohorts
    import torch_geometric
    grp, h = b["grp"], b["hist"]
    cond = np.array([u.rsplit("_", 1)[0] for u in b["unit"]])
    outputs = {k: [] for k in ("ip", "pure_motion", "solo", "social")}
    count = None
    for seed in seeds:
        for mode in ("ours", "solo", "social"):
            file = (args.ip/f"ip_{seed}.npz" if mode == "ours" else
                    args.scratch/f"wave111_{mode}_{seed}.npz")
            with np.load(file) as z:
                assert int(z["seed"]) == seed
                np.testing.assert_array_equal(z["observed"], h)
                np.testing.assert_array_equal(z["truth"], b["truth"])
                if mode == "ours":
                    for k in ("pure_motion","ip"):
                        outputs[k].append(z[k][:,-1])
                else:
                    outputs[mode].append(z["errors"][:,-1])
                    if mode == "social":
                        if count is not None:
                            np.testing.assert_array_equal(count,z["count"])
                        count = z["count"]
    scores = {k: 100 * np.stack(v) for k, v in outputs.items()}
    for v in scores.values():
        assert v.shape == (len(seeds),1482,2) and np.isfinite(v).all()
    grid = cv_grid(b)
    cv = grid[None,1.]
    tuned = np.full_like(cv, np.nan)
    for g in np.unique(grp):
        tr = grp != g
        tuned[~tr] = grid[pick(grid,grp,tr)][~tr]
    scores["cv"] = np.broadcast_to(cv, scores["ip"].shape)
    scores["tuned"] = np.broadcast_to(tuned, scores["ip"].shape)
    masks = dict(b["masks"])
    more = cohorts(b,args.inputs)
    for k in ("explicit_other44", "explicit_nonturn63", "audit_veh", "audit_static",
              "audit_pers", "audit_open", "car_no_ped", "car_and_ped","entire_outside_US"):
        masks[k] = more[k]
    length = np.linalg.norm(np.diff(h,axis=1), axis=-1).sum(1)
    masks.update(short=length<.5, long=length>=.5, no_complete_ped=count==1,
                 complete_ped=count>=2, two_complete_peds=count==3)
    report = dict(
        method="ViTE (AAAI 2026) official inference architecture, PINNS single-head adapter",
        upstream="https://github.com/Carrotsniper/ViTE-AAAI2026/tree/"+PIN,
        paper="https://arxiv.org/abs/2511.12214", upstream_sha256=FILES,
        publication="https://www.hubertshum.com/pbl_aaai2026trajectory.htm",
        n_observed_ped_neighbors_0_1_2plus=np.bincount(count-1).tolist(),
        torch=torch.__version__, torch_geometric=torch_geometric.__version__, seeds=list(seeds),
        adaptation=[
            "Released source provides test code only. New training here. No paper scores or paper checkpoints.",
            "ETH/UCY YAML 8->12, K=20 changed to 5->30 at 10 Hz, K=1. Deterministic output, no oracle selection.",
            "Original velocity input and cumulative decoder. Duplicate first displacement. "
            "Align to ego chord, scale relative coordinates by 4, invert for scoring.",
            "CPU only. Vectorize disjoint graph and virtual edges. Check base-forward parity and batch invariance on N=1..3.",
            "Social: target plus up to two nearest other pedestrians within 10m at t0, requiring five real past steps. "
            "No padding, no future selection or neighbor supervision. Solo: only target. No pose or car inputs.",
            "Group equal-size graphs. Four disjoint site holdouts. 30 fixed epochs AdamW lr .002 to .0001 cosine, "
            "decay .0001, grad clip 1, batch 128, equal-site weighted focal ADE + .25 FDE in meters, .01 router loss.",
            "Wave 107 pure_motion is trajectory only. Full ip has additional sensor inputs. "
            "Wave 108 tuned CV grid selected on the three source sites only."
        ], protocol="Centimeters [ADE,FDE] over 3s. Equal contributing sites and pooled separately. "
                    "Differences first minus second. Errors averaged over seeds per window. "
                    "95% paired percentile CIs, 10,000 resamples of calibration groups within sites. "
                    "Sites with one condition contribute no resampling variance. Null CI if all such. "
                    "Turn-55 is a post-hoc diagnostic using future labels only for scoring. "
                    "Exploratory, no adjustment for multiplicity or reuse of these sites.",
        groups={k: summarize({m:e[:,mask] for m,e in scores.items()}, grp[mask], cond[mask])
                for k,mask in masks.items() if np.any(mask)})
    if not preview:
        assert tuple(seeds) == tuple(SEEDS)
        # Guard against label, split and unit drift before writing the public aggregate.
        ref = json.loads((ROOT/"results/wave108_speed_control.json").read_text())["groups"]
        motion = json.loads((ROOT/"results/wave107_ip_boundary.json").read_text())["groups"]
        for key in b["masks"]:
            models = report["groups"][key]["models"]
            for arm in ("ip", "cv", "tuned"):
                assert models[arm] == ref[key]["errors_cm"][arm]
            assert models["pure_motion"]["macro"] == motion[key]["models"]["pure_motion"]["site_equal"][-1]
        assert report["n_observed_ped_neighbors_0_1_2plus"] == [69, 128, 1285]
        path = ROOT/"results/wave111_vite.json"
        path.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--mode", choices=["solo", "social", "merge"], required=True)
    for name in ("inputs", "scratch", "ip", "upstream"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    args.scratch.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    b = load_data(args.inputs)
    if args.mode == "merge":
        return merge(args, b)
    factory = load_model(args.upstream)
    pack = data(args.inputs, b, args.mode)
    print(args.mode, np.bincount(pack[3]), flush=True)
    for seed in args.seeds:
        fit(b, pack, factory, seed, args.mode, args.scratch)


if __name__ == "__main__":
    main()
