"""Influence of sites/conditions on apparent boundaries. Requires W110, W111 per-seed files."""
from pathlib import Path
import argparse
import json
import numpy as np
from scripts.run_wave110_twenty_seed_confirmation import (
    ROOT, SEEDS, ALL_SEEDS, REFERENCE, cohorts, load_data, metrics, cluster_test, holm, rounded,
    controlled)
from scripts.run_wave106_module_boundaries import average_by_site, condition_intervals


def jackknife(d, g, u, a, c=None):
    """Remove a whole cluster. Track losses of site support separately."""
    def support(mask):
        sites = set(g[mask & a])
        if c is not None:
            sites &= set(g[mask & c])
        return sorted(sites)

    def diff(mask, sites):
        terms = []
        for site in sites:
            m = mask & (g == site)
            x = d[m & a].mean()
            if c is not None:
                x -= d[m & c].mean()
            terms.append(x)
        return np.mean(terms)

    used = a if c is None else a | c
    sites = support(used)
    if not sites:
        raise ValueError("comparison has no shared site")
    site_deletions = [diff(used, [s for s in sites if s != site]) for site in sites if len(sites) > 1]
    intact, lost = [], 0
    for unit in np.unique(u[used & np.isin(g, sites)]):
        keep = used & (u != unit)
        if support(keep) == sites:
            intact.append(diff(keep,sites))
        else:
            lost += 1
    def summary(est):
        return dict(n=len(est),negative=int(np.sum(np.array(est)<0)),rng_cm=rounded([min(est),max(est)]) if est else None)
    return dict(difference_cm=rounded(diff(used,sites)), sites=sites,
                omit_site=summary(site_deletions), omit_condition=summary(intact), lost_support=lost)


def ttc(gd):
    e = gd["edges"].numpy().astype(float)
    valid = (gd["nbr_mask"].numpy()>.5) & (gd["is_car"].numpy()>.5)
    r = np.linalg.norm(e[:,:,:2],axis=-1)
    closing = -(e[:,:,:2]*e[:,:,2:4]).sum(-1)/np.maximum(r,1e-4)
    return np.min(np.where(valid & (closing>0),r/np.maximum(closing,1e-6),np.inf),axis=1)


def main(staged, scratch, vite):
    b = load_data(staged)
    g = b["grp"]
    u = np.array([c.rsplit("_",1)[0] for c in b["unit"]])
    assert len(np.unique(u)) == 22
    assert all(len(set(g[u==c])) == 1 for c in np.unique(u))
    masks = cohorts(b,staged)
    w110 = json.loads((ROOT/"results/wave110_twenty_seed_confirmation.json").read_text())
    raw = {k:[] for k in ("ip","ip_off_graph","ip_off_pose","ip_no_med","pure_motion","solo","social")}
    for seed in ALL_SEEDS:
        with np.load(scratch/f"ip_{seed}.npz") as z:
            np.testing.assert_array_equal(z["observed"],b["hist"])
            for k in raw:
                if k.startswith("ip") or (k=="pure_motion" and seed in SEEDS):
                    raw[k].append(100*z[k][:,-1,0])
        if seed in SEEDS:
            for mode in ("solo","social"):
                with np.load(vite/f"wave111_{mode}_{seed}.npz") as z:
                    np.testing.assert_array_equal(z["truth"],b["truth"])
                    np.testing.assert_array_equal(z["observed"],b["hist"])
                    assert z["seed"] == seed
                    raw[mode].append(100*z["errors"][:,-1,0])
    mean = {k:np.mean(v,0) for k,v in raw.items()}
    split = {}
    for name,m in b["masks"].items():
        hist = REFERENCE["pinns_20seed_4site_loso"][name]["models_20seed"]["IP_RIMM_SCPA_StrictO2_Top1"]
        halves = []
        for i,key in enumerate(["first","second"]):
            using = np.mean(raw["ip"][10*i:10*i+10],0)
            halves.append(average_by_site(using[m],g[m])-100*hist[key+"_10seed_ade_m"])
        split[name] = rounded(halves)
        assert abs(average_by_site(mean['ip'][m],g[m])-w110["groups"][name]["errors_cm"]["ip"]["macro"][0])<.0001
    tuned = np.zeros(len(g))
    for s, cfg in w110["settings"]["tuned"].items():
        m = g==s
        tuned[m] = 100*metrics(controlled(b["hist"][m],*cfg),b["truth"][m])[:,-1,0]
    fast = np.linalg.norm(b["hist"][:,-1]-b["hist"][:,-2],axis=1)*10 > 2.1
    plain = 100*metrics(controlled(b["hist"],None,1.),b["truth"])[:,-1,0]
    fixed = 100*metrics(controlled(b["hist"],1.5,1.),b["truth"])[:,-1,0]
    d = {"ip20_tuned":mean["ip"]-tuned, "ip20_fixed":mean["ip"]-fixed,
         "ip20_cv":mean["ip"]-plain, "ip20_off_graph":mean["ip"]-mean["ip_off_graph"],
         "ip20_off_pose":mean["ip"]-mean["ip_off_pose"], "ip20_no_med":mean["ip"]-mean["ip_no_med"],
         "switch20_tuned":np.where(fast,0.,mean["ip"]-tuned),
         "motion5_solo":mean["pure_motion"]-mean["solo"],
         "ip5_social":np.mean(raw["ip"][:5],0)-mean["social"],
         "tuned_social":tuned-mean["social"]}
    time = ttc(b["gd"])
    np.testing.assert_array_equal(time<=4.,masks["car_99"])
    np.testing.assert_array_equal(time<=2.,masks["car_0to2"])
    extra = ["car_0to2","car_2to4","audit_static","audit_veh","audit_pers"]
    for key in list(extra):
        masks[key+"_exclude_last_fast"] = masks[key] & ~fast
        extra.append(key+"_exclude_last_fast")
    reports = {}
    for name,v in d.items():
        core = {k:cluster_test(v,g,u,m) for k,m in b["masks"].items()}
        holm(core)
        influences = {}
        for key in list(core)+extra:
            m = masks[key]
            j = jackknife(v,g,u,m)
            j.update(n=int(m.sum()),conditions=len(set(u[m])),pooled=rounded(v[m].mean()),
                     by_site={s:rounded(v[m & (g==s)].mean()) for s in np.unique(g[m])})
            j["pointwise_interval"] = rounded(condition_intervals(v[m,None],g[m],u[m])[0][0])
            influences[key] = j
        thresholds = {}
        for cut in (1.5,1.75,2.,2.25,2.5):
            a,c = time<=cut, (time>cut)&(time<=4.)
            j = jackknife(v,g,u,a,c)
            j.update(n=[int(a.sum()),int(c.sum())],
                     common_site_deltas=rounded([average_by_site(v[m],g[m]) for m in
                       [z & np.isin(g,j["sites"]) for z in (a,c)]]))
            thresholds[str(cut)] = j
        stress = {}
        for speed in (1.8,2.1,2.4,None):
            keep = (np.ones(len(g),bool) if speed is None else
                    np.linalg.norm(b["hist"][:,-1]-b["hist"][:,-2],axis=1)*10 <= speed)
            a,c = (time<=2.)&keep, (time>2.)&(time<=4.)&keep
            z=cluster_test(v,g,u,a,c)
            z.update(n=[int(a.sum()),int(c.sum())],ade=[cluster_test(v,g,u,m) for m in (a,c)])
            stress[str(speed)]=z
        reports[name] = dict(primary=core, deletion=influences, ttc_sensitivity=thresholds,
                             ttc_excluding_fast=stress)
    out = dict(
        protocol="cm ADE for first minus second. 20 seeds for IP20, five matched seeds for motion/ViTE and IP5. "
                 "Reused data, exploratory, exact two-sided cluster sign sensitivity under symmetric "
                 "independent contributions; Holm per five-group contrast only. "
                 "Deletion analysis recomputes means for existing held-out predictions only, no retraining. "
                 "Loss of a site on either side excludes a condition deletion; counts are given. "
                 "TTC = range over positive radial closing speed, not actual collision or safety. "
                 "Differences below vs above cut use only sites with windows on both sides. "
                 "No selection by future turn at prediction.",wave59_delta_first_second_ten_cm=split,comparisons=reports)
    (ROOT/"results/wave114_supported_boundaries.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("staged","scratch","vite"):
        p.add_argument(key,type=Path)
    main(**vars(p.parse_args()))
