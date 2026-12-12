"""Fixed-weight IP inference combinations by site and scenario. No new training."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from scripts.wave116_report import SITES,GROUPS,site_average,clustered,build_masks,controls
from scripts.run_wave110_twenty_seed_confirmation import ALL_SEEDS,load_data,ROOT,rounded
from scripts.run_wave106_module_boundaries import metrics,linear_controls

ORDER={"cv":"普通匀速","fixed15":"限速1.5","tuned":"调速匀速","ols":"五点线性",
       "neither":"关姿态和图","no_graph":"只开姿态","no_pose":"只开邻居","ip":"完整IP",
       "no_med":"关闭代表轨迹权重","slot0":"原始主槽","track_age":"另一跟踪历史方案","speed_switch":"高速回退"}
PAIR=[("ip","tuned"),("ip","cv"),("ip","ols"),("ip","no_graph"),("ip","no_pose"),
      ("no_graph","neither"),("no_pose","neither"),("ip","neither"),("ip","no_med"),
      ("speed_switch","tuned"),("speed_switch","ip")]


def run(staged,scratch):
    b=load_data(staged)
    g=b["grp"]
    u=np.array([v.rsplit("_",1)[0] for v in b["unit"]])
    masks=build_masks(b,staged)
    base=controls(b,g)
    speed=10*np.linalg.norm(b["hist"][:,-1]-b["hist"][:,-2],axis=1)
    control={"cv":base[:,0],"tuned":base[:,1],"fixed15":base[:,2],
             "ols":100*metrics(linear_controls(b["hist"])["ols"],b["truth"])[:,-1]}
    data=[]
    for seed in ALL_SEEDS:
        with np.load(scratch/f"ip_{seed}.npz") as z:
            assert z['seed']==seed
            np.testing.assert_array_equal(z["truth"],b["truth"])
            np.testing.assert_array_equal(z["observed"],b["hist"])
            d=dict(control)
            for k,key in [("ip","ip"),("no_graph","ip_off_graph"),("no_pose","ip_off_pose"),
                          ("neither","ip_off_both"),("no_med","ip_no_med"),("slot0","ip_slot0"),("track_age","track_age")]:
                d[k]=100*z[key][:,-1]
            d["speed_switch"]=np.where((speed>2.1)[:,None],control["tuned"],d["ip"])
            data.append(np.stack([d[k] for k in ORDER],axis=1))
    errors=np.stack(data,axis=1)
    assert errors.shape==(1482,20,len(ORDER),2) and np.isfinite(errors).all()
    mean=errors.mean(1)
    a=np.array([list(ORDER).index(i) for i,j in PAIR])
    c=np.array([list(ORDER).index(j) for i,j in PAIR])
    out={}
    ref=json.loads((ROOT/"results/wave110_twenty_seed_confirmation.json").read_text())
    with (ROOT/"reviews/ShortPose_IP分站开关.tsv").open("w",encoding="utf-8-sig",newline="") as file:
        wr=csv.writer(file,delimiter="\t")
        wr.writerow(["地点","情形","窗口","标定组","仅一组的地点","方法","对照","ADE","对照ADE","差值","点区间下界","点区间上界","改善种子数","FDE","对照FDE"])
        for site in SITES:
            out[site]={}
            for key in GROUPS:
                m=masks[key].copy()
                if site!="macro":m&=g==site
                if not m.any():
                    out[site][key]={"n":0}
                    continue
                vals=site_average(mean[m],g[m])
                if site=="macro" and key in ref["groups"]:
                    for i,name in enumerate(ORDER):
                        if name in ref["groups"][key]["errors_cm"]:
                            np.testing.assert_allclose(vals[i],ref["groups"][key]["errors_cm"][name]["macro"],atol=.0001,rtol=0)
                delta=mean[m][:,a,0]-mean[m][:,c,0]
                d,draws,drop,lost,by=clustered(delta,g[m],u[m],10000 if key in b["masks"] else 3000)
                seed_d=site_average(errors[m][:,:,a,0]-errors[m][:,:,c,0],g[m])
                lo,hi=np.quantile(draws,[.025,.975],axis=0)
                record=dict(n=int(m.sum()),groups=len(set(u[m])),singleton_sites=lost,
                           ade_fde={k:rounded(v) for k,v in zip(ORDER,vals)},contrasts={})
                for j,(k,r) in enumerate(PAIR):
                    ci=rounded([lo[j],hi[j]]) if abs(lo[j]-hi[j])>1e-9 else None
                    item=dict(ade=rounded(d[j]),ci=ci,seeds=int((seed_d[:,j]<0).sum()),
                              deletion=rounded([drop[:,j].min(),drop[:,j].max()]) if drop is not None else None)
                    record["contrasts"][k+"_vs_"+r]=item
                    v1,v2=record["ade_fde"][k],record["ade_fde"][r]
                    wr.writerow([SITES[site],GROUPS[key],record["n"],record["groups"],lost,ORDER[k],ORDER[r],v1[0],v2[0],
                                 item["ade"],*(ci or ["",""]),item["seeds"],v1[1],v2[1]])
                out[site][key]=record
    payload=dict(protocol="Wave110 20-seed inference switches. No retraining, error averaged before site means. "
           "All tables use cm ADE and FDE. Conditional pointwise 95% percentile intervals with calibration group "
           "resampling within fixed sites. Singleton sites contribute no empirical variation. "
           "Age uses additional past data and changes coupler. All switches refer to this model, not complete ablation retraining.",
           sites=SITES,groups=GROUPS,arms=ORDER,breakdown=out)
    (ROOT/"results/wave124_ip_site_matrix.json").write_text(json.dumps(payload,indent=2,ensure_ascii=False,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("staged",type=Path)
    p.add_argument("scratch",type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    run(args.staged,args.scratch)
