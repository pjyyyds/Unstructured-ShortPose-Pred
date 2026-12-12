"""Merge short history fits. All subgroups refer to the same five-frame index for cross-history matching."""
import csv
import json
import numpy as np
from scripts.run_wave116_full_factorial import BITS, LABELS, ROOT, SEEDS, cohorts, metrics, rounded, read_short_inputs, input_digest
from scripts.run_wave108_speed_control import controlled
from scripts.run_wave109_boundary_sensitivity import cluster_test
from scripts.run_wave110_twenty_seed_confirmation import holm

SITES={"america_crossroad":"美国路口","italy_park":"意大利公园","japan_crossroad":"日本路口","thailand_street":"泰国街道","macro":"地点等权"}
MODULES = ("姿态","邻居","动作监督")
GROUPS = {
    "all_1482":"全部","explicit_118":"实体遮挡初现","core_74":"低位移遮挡初现","car_99":"车辆接近","turn_55":"遮挡转向",
    "audit_static":"静态物遮挡","audit_veh":"车辆遮挡","audit_pers":"行人遮挡","car_0to2":"接近不超过2秒","car_2to4":"接近2至4秒",
    "short":"低位移","long":"非低位移","last_fast":"末步超过2.1米每秒","last_other":"末步不超过2.1米每秒",
    "only_ped":"只有行人邻居","only_car":"只有车辆邻居","both_types":"行人车辆并存","no_neighbors":"无邻居",
    "pose0":"有效关节不足25%","pose1":"有效关节25%至50%","pose2":"有效关节50%至75%","pose3":"有效关节至少75%"}
KEYS=[(t,*bits) for t in (2,3,4,5) for bits in BITS]


def label(key):
    return str(key[0])+"帧运动"+"".join("+"+MODULES[i] for i,z in enumerate(key[1:]) if z)


def comparisons(keys):
    pairs=[]
    for idx,k in enumerate(keys):
        for col in (1,2,3,0):
            if col==0 and k[0]==min(x[0] for x in keys): continue
            if col and not k[col]: continue
            reduced=list(k)
            reduced[col]-=1
            if tuple(reduced) in keys:
                pairs.append((idx,keys.index(tuple(reduced)),MODULES[col-1] if col else "多一帧"))
    return pairs


def load_errors(g,truth,scratch,lengths=range(2,6)):
    out = np.full((len(SEEDS),len(g),len(lengths)*8,3,2),np.nan)
    digest={t:input_digest(read_short_inputs(scratch/f"short_input_{t}.npz")) for t in lengths}
    for i,seed in enumerate(SEEDS):
        for j,t in enumerate(lengths):
            for s in np.unique(g):
                with np.load(scratch/f"factor_{seed}_{t}_{s}.npz") as z:
                    if "input_sha256" not in z or str(z["input_sha256"])!=digest[t]:
                        raise ValueError("Model scores and prepared inputs disagree")
                    ix=np.flatnonzero(g==s)
                    np.testing.assert_array_equal(ix,z["te"])
                    np.testing.assert_array_equal(z["truth"],truth[ix])
                    assert seed==z['seed'] and t==z['length']
                    out[i,ix,j*8:(j+1)*8]=np.moveaxis(z["errors"].reshape(8,len(ix),3,2),1,0)*100
    assert np.isfinite(out).all()
    return out


def site_average(x,g):
    return np.mean([x[g==s].mean(0) for s in np.unique(g)],axis=0)


def clustered(values,g,u,n_boot):
    rng=np.random.default_rng(116)
    agg=0.
    leave=[]
    parts=[]
    lost=0
    for s in np.unique(g):
        use=g==s
        names,index,weight=np.unique(u[use],return_counts=True,return_inverse=True)
        sums=np.zeros((len(names),values.shape[1]))
        np.add.at(sums,index,values[use])
        draws=rng.multinomial(len(names),np.full(len(names),1/len(names)),size=n_boot)
        agg=agg+(draws@sums)/(draws@weight[:,None])
        avg=sums.sum(0)/weight.sum()
        parts.append(avg)
        if len(names)>1:
            leave.extend((sums.sum(0)-sums)/(weight.sum()-weight[:,None])-avg)
        else:
            lost+=1
    point=np.mean(parts,0)
    return (point,agg/len(parts),
            point+np.array(leave)/len(parts) if leave else None,lost,np.stack(parts))


def contrasts(values,boot,delete,by_site,per_seed,a,b):
    delta=values[a]-values[b]
    draws=boot[:,a]-boot[:,b]
    loc=by_site[:,a]-by_site[:,b]
    seeds=per_seed[:,a]-per_seed[:,b]
    ci=np.quantile(draws,[.025,.975],axis=0)
    sd=draws.std(0,ddof=1)
    # Approximate family bands conditional on the same observed sites.
    scale=np.where(sd>1e-9,sd,1.)
    critical=np.quantile((abs(draws-delta)/scale).max(1),.95)
    spread=critical*sd
    j=delete[:,a]-delete[:,b] if delete is not None else None
    return [dict(d=rounded(v),point95=rounded(ci[:,i]) if sd[i]>1e-9 else None,
                 family95=rounded([v-spread[i],v+spread[i]]) if sd[i]>1e-9 else None,
                 omit_one=rounded([j[:,i].min(),j[:,i].max()]) if j is not None else None,
                 seed_wins=int((seeds[:,i]<0).sum()),site_wins=int((loc[:,i]<0).sum()))
            for i,v in enumerate(delta)]


def sample(out,ctrl,g,u,pairs,keys,main=False):
    size=len(g)
    if size==0:
        return dict(n=0,conditions=0)
    m=out.mean(0)
    a=np.concatenate([m[:,:,-1,0],ctrl[:,:,0]],1)
    point,boot,delete,lost,per_site=clustered(a,g,u,10000 if main else 2500)
    seedwise=site_average(out[:,:,:,-1,0].transpose(1,0,2),g)
    per_seed=np.concatenate((seedwise,np.tile(point[-ctrl.shape[1]:],(len(out),1))),1)
    vs=contrasts(point,boot,delete,per_site,per_seed,np.arange(len(keys)),np.full(len(keys),len(keys)+1))
    switches=contrasts(point,boot,delete,per_site,per_seed,
                        [a for a,b,n in pairs],[b for a,b,n in pairs])
    err=site_average(m,g)
    base=site_average(ctrl,g)
    for j,z in enumerate(vs):
        z.update(ade_fde=rounded(err[j]),pooled3s=rounded(m[:,j,-1].mean(0)))
    exact={}
    if main:
        for j,key in enumerate(keys):
            x=a[:,j]-a[:,len(keys)+1]
            exact[label(key)]=cluster_test(x,g,u,np.ones(size,bool))
        holm(exact)
    return dict(n=size,conditions=len(set(u)),singleton_conditions_at_site_level=int(lost),
                sites={s:int(sum(g==s)) for s in np.unique(g)},controls_cm=rounded(base),
                models=vs, changes=switches, sign_test=exact)


def build_masks(b,staged):
    masks=cohorts(b,staged)
    h=b["hist"]
    length=np.linalg.norm(np.diff(h,axis=1),axis=-1).sum(1)
    high=10*np.linalg.norm(h[:,-1]-h[:,-2],axis=1)>2.1
    kp=b["kpts"].numpy()
    box=b["bbox"].numpy()[:,:,3:4]
    q=(np.isfinite(kp).all(-1)&(kp[...,2]>=.28)&np.isfinite(box)&(box>1)).mean((1,2))
    assert np.array_equal(np.histogram(q,[0,.25,.50,.75,1.])[0],[100,110,126,1146])
    valid=b["gd"]["nbr_mask"].numpy()>.5
    car=b["gd"]["is_car"].numpy()>.5
    cars=(valid&car).any(1)
    people=(valid&~car).any(1)
    masks.update(short=length<.5,long=length>=.5,last_fast=high,last_other=~high,
                 only_ped=~cars&people,only_car=cars&~people,both_types=cars&people,
                 pose0=q<.25,pose1=(q>=.25)&(q<.5),pose2=(q>=.5)&(q<.75),pose3=q>=.75)
    return masks


def controls(b,g):
    cfg=json.loads((ROOT/"results/wave110_twenty_seed_confirmation.json").read_text())["settings"]["tuned"]
    def calc(cap,scale):
        return metrics(controlled(b["hist"],cap,scale),b["truth"])[:,-1]*100
    tuned=np.zeros((len(g),2))
    for s,v in cfg.items(): tuned[g==s]=calc(*v)[g==s]
    return np.stack([calc(None,1.),tuned,calc(1.5,1.)],axis=1)


def export_tables(report):
    def ascols(z):
        return [z["d"],*sum([z[k] or ["",""] for k in ("point95","family95","omit_one")],[]),
                z["seed_wins"],z["site_wins"]]
    base=["地点","场景","窗口数","标定组数","单组地点数"]
    common=["ADE差cm","区间下限","区间上限","组内多比较带下限","组内多比较带上限","删除单组最小差","删除单组最大差","改善种子数","改善地点数"]
    out=ROOT/"reviews"
    with (out/"ShortPose_各地组合.tsv").open("w",encoding="utf-8-sig",newline="") as f, (out/"ShortPose_各地单因素.tsv").open("w",encoding="utf-8-sig",newline="") as c:
        wr,delta=[csv.writer(x,delimiter="\t") for x in (f,c)]
        wr.writerow(base+["组合","ADE1","FDE1","ADE2","FDE2","ADE3","FDE3","普通匀速ADE3","调速匀速ADE3","固定限速ADE3","逐窗ADE3"]+common+["符号检验p","Holm校正p"])
        delta.writerow(base+["打开项","打开后","打开前"]+common)
        for s,grp in report["breakdown"].items():
            for k,r in grp.items():
                prefix=[SITES[s],GROUPS[k],r["n"],r["conditions"],r.get("singleton_conditions_at_site_level","")]
                if not r["n"]:
                    wr.writerow(prefix+["无样本"])
                    delta.writerow(prefix+["无样本"])
                    continue
                for name,z in zip(report["labels"],r["models"]):
                    test=r["sign_test"].get(name,{})
                    wr.writerow(prefix+[name]+sum(z["ade_fde"],[])+[a[0] for a in r["controls_cm"]]+
                                [z["pooled3s"][0]]+ascols(z)+[test.get("sign_p","未检验"),test.get("holm_in_this_family","未检验")])
                for (a,b,n),z in zip(report["changes"],r["changes"]):
                    delta.writerow(prefix+[n,report["labels"][a],report["labels"][b]]+ascols(z))


def merge(b,args):
    g=b["grp"]
    u=np.array([c.rsplit("_",1)[0] for c in b["unit"]])
    keys=KEYS
    pairs=comparisons(keys)
    err=load_errors(g,b["truth"],args.scratch)
    masks=build_masks(b,args.staged)
    ctrl=controls(b,g)
    report=dict(seeds=SEEDS,labels=list(map(label,keys)),changes=pairs,columns=["pose","neighbors","action training"],
         control_order=["last2","source_cap_shrink","fixed_1.5"],
         protocol="Slot0 direct RIMM, camera ray fixed on. Raw pose and graph inputs restricted to last T frames. "
           "Supervision and evaluation subgroups held fixed from the five-frame reference; labels only used at training. "
           "Paths independently scored per seed. ADE/FDE in cm, negative differences favor the named model. "
           "Each model delta vs source-calibrated CV. Edges are enabled minus disabled or longer minus shorter. "
           "Bootstrap inside fixed sites by calibration condition, 10000 for all, 2500 per subgroup. "
           "Pointwise percentile and exploratory simultaneous max standardized-deviation bands within each cell "
           "for the 32 model contrasts or the 72 single changes. No projectwide adjustment. "
           "Zero bootstrap variance suppressed. Omit one condition if the site retains support. "
           "Exact two-sided cluster sign sensitivity and Holm across 32 models within each overall result. "
           "Same-site retrospective winners cannot be used as deployment selectors.",breakdown={})
    for s in SITES:
        report["breakdown"][s]={}
        for name in GROUPS:
            m=masks[name].copy()
            if s!="macro": m=m&(g==s)
            report["breakdown"][s][name]=sample(err[:,m],ctrl[m],g[m],u[m],pairs,keys,name=="all_1482")
        print(s,"computed",flush=True)
    ref=json.loads((ROOT/"results/wave106_module_boundaries.json").read_text())
    for k in b["masks"]:
        a=report["breakdown"]["macro"][k]
        for (i,j),name in LABELS.items():
            expected=ref["groups"][k]["models"][name]["site_equal"]
            np.testing.assert_allclose(a["models"][keys.index((5,i,j,1))]["ade_fde"],expected,rtol=0,atol=.0001)
    dest=ROOT/"results/wave116_full_factorial.json"
    tmp=dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False)+"\n")
    tmp.replace(dest)
    export_tables(report)
