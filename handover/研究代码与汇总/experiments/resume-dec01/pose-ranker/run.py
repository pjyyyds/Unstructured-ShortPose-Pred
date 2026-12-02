"""Score identical O2 proposals with or without five-frame biomechanical features."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import torch

SITES = ('america_crossroad', 'italy_park', 'japan_crossroad', 'thailand_street')
ARMS = ('common', 'motion_quality', 'pose', 'shuffled')
METHODS = ('original', 'last_two', 'five_point') + ARMS


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def array_sha(a):
    return sha(np.ascontiguousarray(a).tobytes())


def npz_in(z, member):
    return np.load(io.BytesIO(z.read(member)), allow_pickle=False)


def keys(a):
    return list(zip(a['clip'].astype(str), a['person_id'].astype(int), a['t0'].astype(int)))


def load_data(bundle, heldout, joint, dair):
    src = {}
    with zipfile.ZipFile(heldout) as z:
        raw = z.read('pose.npz')
        assert sha(raw) == 'b493a47536664ddb4fd66603c1bbf6b2c2e33f553520382027b3ae96b53447d0'
        with np.load(io.BytesIO(raw)) as p, np.load(bundle/'cohort.npz') as cohort:
            idx = cohort['indices']
            assert len(np.unique(idx)) == len(idx) == 623 and p['hist_mask'][idx].all()
            ids = [keys(p)[i] for i in idx]
            src.update(history=p['hist_pos_relative'][idx], joints=p['hist_kpts'][idx], height=p['hist_bbox'][idx,:,3],
                       core=cohort['core'], clip=p['clip'][idx], person_id=p['person_id'][idx], t0=p['t0'][idx])
    lookup = {}
    with zipfile.ZipFile(joint) as z:
        for site in SITES:
            with npz_in(z, site+'/targets.npz') as t:
                assert t['fut_mask'].all()
                for key, y in zip(keys(t),t['fut_xy']):
                    assert key not in lookup
                    lookup[key] = site,y
    src['site'] = np.array([lookup[k][0] for k in ids])
    y = np.stack([lookup[k][1] for k in ids]).astype('<f4')
    assert array_sha(y) == (bundle/'source_truth.sha256').read_text().strip()
    src['truth'] = y.astype(float)
    with np.load(bundle/'past.npz') as p:
        h, height, site = p['history'],p['height'],p['intersection_code']
    with zipfile.ZipFile(dair) as z:
        raw = z.read('private.npz')
    assert sha(raw) == '4b4c56aa530b5468d88d677f70f608a5ff8da41c99412348502c710b09712c7f'
    with np.load(io.BytesIO(raw)) as d:
        k = d['keys_json'].item()
        assert sha(k.encode()) == '829bc5338bb6b867a7d7b1d6a90372558490d8d125f765e7f6b744992cc10ef0'
        seq = np.array([s[0] for s in json.loads(k)])
        ext = dict(history=h,joints=d['rtmpose_kpts'],height=height,site=site,clip=seq,truth=d['gt_relative'],
                   keys_json=k,core=np.linalg.norm(np.diff(h,axis=1),axis=-1).sum(1)<.5)
    return src,ext


def check_bundle(root):
    for k,v in json.loads((root/'manifest.json').read_text()).items():
        assert sha((root/k).read_bytes()) == v, k


@torch.inference_mode()
def proposals(bundle, site, history, joints, height):
    if str(bundle) not in sys.path:
        sys.path.insert(0,str(bundle))
    from src.models.bioeq_neural import biomech_sequence_torch
    from src.models.bioeq_o2_joint import O2BioEqJointForecaster
    h = np.asarray(history,dtype=float)
    np.testing.assert_allclose(h[:,-1],0.,rtol=0,atol=1e-8)
    assert h.shape[1:] == (5,2) and joints.shape==(len(h),5,17,3) and height.shape==(len(h),5)
    assert np.isfinite(h).all()
    box = np.zeros((len(h),5,4),np.float32)
    box[:,:,3]=height
    b,q=biomech_sequence_torch(torch.as_tensor(joints,dtype=torch.float32),torch.from_numpy(box))
    ck=torch.load(bundle/'T5'/site/'bio_pose.pt',map_location='cpu',weights_only=True)
    assert ck['site']==site and ck['duration']==5
    m=O2BioEqJointForecaster(pose_mode='bio_pose',action_mode='none').eval()
    m.load_state_dict(ck['state_dict'])
    o=m(torch.from_numpy(h),b,q*float(ck['bio_scale']))
    t=np.arange(1,31)[None,:,None]
    v=np.einsum('t,ntd->nd',np.arange(-2,3)/10,h)
    cv=v[:,None]*t
    paths=np.concatenate([o['paths'].numpy(),cv[:,None]],axis=1)
    np.testing.assert_allclose(paths[:,0],(h[:,-1:]-h[:,-2:-1])*t,atol=1e-10,rtol=0)
    d=np.diff(h,axis=1)
    speed=np.linalg.norm(d,axis=-1)
    path=speed.sum(1)
    span=np.linalg.norm(h[:,0],axis=-1)
    unit=v/np.maximum(np.linalg.norm(v,axis=1)[:,None],1e-8)
    along=np.einsum('ntd,nd->nt',d,unit)
    lateral=d[:,:,1]*unit[:,None,0]-d[:,:,0]*unit[:,None,1]
    conf=np.nan_to_num(joints[...,2],nan=0.).clip(0,1)
    logits=o['logits'].numpy()
    # These original logits are shared across all arms. Frozen weights do not use gait in their score heads.
    common=np.column_stack([speed,along,lateral,path,span,q.numpy(),conf.mean((1,2)),conf[:,-1].mean(1),
                            (conf>=.2).mean((1,2)),np.log1p(np.maximum(height,0.)).mean(1),logits])
    acc=np.diff(d,axis=1)
    jitter=np.linalg.norm(acc,axis=2)
    # Ten additional motion/box covariates, matched to the ten gait covariates.
    extra=np.column_stack([jitter,np.diff(speed,axis=1),speed.std(1),lateral.std(1),
                           np.linalg.norm(v-d[:,-1],axis=1),
                           np.abs(np.diff(np.log1p(np.maximum(height,0.)),axis=1)).mean(1)])
    seq=b.numpy()
    gait=np.column_stack([seq[:,-1,:5],seq[:,1:,5:10].mean(1)])
    assert extra.shape == gait.shape == (len(h),10)
    assert np.isfinite(common).all() and np.isfinite(extra).all() and np.isfinite(gait).all()
    return paths,logits.argmax(1),common,extra,gait,q.numpy()


def shuffled_donors(clip,q):
    rng=np.random.default_rng(20261201)
    perm=np.arange(len(clip))
    for c in np.unique(clip):
        rows=np.flatnonzero(clip==c)
        order=rows[np.argsort(q[rows],kind='stable')]
        for band in np.array_split(order,max(1,len(order)//8)):
            if len(band)>1:
                perm[band]=np.roll(band,rng.integers(1,len(band)))
    return perm


def feature_matrix(arm, obs, rows, donors=None):
    common, extra, gait = obs[2:5]
    if arm=='common':
        return common[rows]
    block = extra if arm=='motion_quality' else gait
    supplemental=block[rows]
    if donors is not None:
        supplemental=supplemental[donors]
    return np.column_stack([common[rows],supplemental])


def fit_score(x, cost, groups):
    _,i,count=np.unique(groups,return_inverse=True,return_counts=True)
    w=1/(len(count)*count[i])
    mu=w@x
    sd=np.sqrt(w@((x-mu)**2))
    sd[sd<1e-8]=1
    z=np.clip((x-mu)/sd,-3.,3.)
    zmean=w@z
    z=z-zmean
    base=w@cost
    beta=np.linalg.solve(z.T@(w[:,None]*z)+.25*np.eye(x.shape[1]),z.T@(w[:,None]*(cost-base)))
    return mu,sd,zmean,base,beta


def score_idx(x,fit):
    mu,sd,zmean,base,beta=fit
    return (base+(np.clip((x-mu)/sd,-3.,3.)-zmean)@beta).argmin(1)


def select(obs, rows, params):
    ix=dict(original=obs[1][rows],last_two=np.zeros(len(rows),int),five_point=np.full(len(rows),6))
    for arm in ARMS:
        ix[arm]=score_idx(feature_matrix(arm,obs,rows),params[arm])
    return ix


def predict_external(bundle, coefficients, history, joints, height):
    """Apply source-only frozen parameters on N new windows; all trajectories relative to last observation."""
    all_paths=[]
    all_ids={a:[] for a in METHODS}
    with np.load(coefficients) as z:
        for site in SITES:
            params={a:[z[f'{site}_{a}_{k}'] for k in range(5)] for a in ARMS}
            obs=proposals(bundle,site,history,joints,height)
            all_paths.append(obs[0])
            for a,ids in select(obs,np.arange(len(history)),params).items():
                all_ids[a].append(ids)
    return np.stack(all_paths),{a:np.stack(ids) for a,ids in all_ids.items()}


def paired_ci(delta,site,clip):
    rng=np.random.default_rng(20261201)
    total=np.zeros(10000)
    count=np.zeros(10000)
    for s in np.unique(site):
        m=site==s
        c=np.unique(clip[m])
        sums=np.array([delta[m&(clip==k)].sum() for k in c])
        counts=np.array([(m&(clip==k)).sum() for k in c])
        draws=rng.integers(len(c),size=(len(total),len(c)))
        total+=sums[draws].sum(1)
        count+=counts[draws].sum(1)
    return dict(delta_m=float(delta.mean()),ci95_m=np.quantile(total/count,[.025,.975]).tolist())


def evaluate(data, paths, indexes, output, label):
    n=len(data['truth'])
    predictions={a:paths[np.arange(len(paths))[:,None],np.arange(n)[None,:],idx].mean(0) for a,idx in indexes.items()}
    errors={a:np.linalg.norm(p-data['truth'],axis=-1) for a,p in predictions.items()}
    groups={}
    for tag,rows in [('all',np.ones(n,bool)),('core',data['core'])]:
        site,clip=data['site'][rows],data['clip'][rows]
        if not len(clip):
            continue
        summary={}
        for a,e in errors.items():
            v=e[rows]
            summary[a]=dict(ade_m=float(v.mean()),fde_m=float(v[:,-1].mean()),
                            site_equal_ade_m=float(np.mean([v[site==k].mean() for k in np.unique(site)])))
        ci={a:paired_ci((errors['pose'][rows]-errors[a][rows]).mean(1),site,clip)
            for a in ('motion_quality','shuffled','common','five_point','original')}
        delta=(errors['pose'][rows]-errors['motion_quality'][rows]).mean(1)
        groups[tag]=dict(n=len(clip),sites=len(set(site)),clips=len(set(clip)),metrics=summary,pose_minus=ci,
                         window_better=int((delta < -1e-9).sum()),window_worse=int((delta>1e-9).sum()),
                         switched_fold_rows=int((indexes['pose'][:,rows]!=indexes['motion_quality'][:,rows]).sum()),
                         ols_selections={a:(ix[:,rows]==6).sum(1).tolist() for a,ix in indexes.items()})
        if len(paths)==1:
            groups[tag]['held_source_ols_selections']={str(s):{a:int((ix[:,rows][:,site==s]==6).sum()) for a,ix in indexes.items()} for s in np.unique(site)}
    metadata={k:v for k,v in data.items() if k not in ('height','joints')}
    np.savez_compressed(output/(label+'_predictions.npz'),**metadata,candidates=paths,
                        **{'p_'+a:p for a,p in predictions.items()},**{'idx_'+a:v for a,v in indexes.items()})
    return groups


def main():
    parser=argparse.ArgumentParser()
    for arg in ('bundle','heldout','joint','dair','out'):
        parser.add_argument('--'+arg,type=Path,required=True)
    args=parser.parse_args()
    check_bundle(args.bundle)
    torch.set_num_threads(1)
    src,ext=load_data(args.bundle,args.heldout,args.joint,args.dair)
    n=len(src['history'])
    assert n==623 and len(ext['truth'])==54
    p=np.full((1,n,7,30,2),np.nan)
    ids={a:np.full((1,n),-1) for a in METHODS}
    models={}
    fold_summary={}
    for site in SITES:
        obs=proposals(args.bundle,site,src['history'],src['joints'],src['height'])
        tr=np.flatnonzero(src['site']!=site)
        te=np.flatnonzero(src['site']==site)
        assert not set(src['clip'][tr]) & set(src['clip'][te])
        cost=np.linalg.norm(obs[0][tr]-src['truth'][tr,None],axis=-1).mean(2)
        cost-=cost[:,:1].copy()
        perm=shuffled_donors(src['clip'][tr],obs[-1][tr])
        params={}
        for a in ARMS:
            x=feature_matrix(a,obs,tr,perm if a=='shuffled' else None)
            params[a]=fit_score(x,cost,src['site'][tr])
            models.update({f'{site}_{a}_{k}':v for k,v in enumerate(params[a])})
        p[0,te]=obs[0][te]
        for a,v in select(obs,te,params).items():
            ids[a][0,te]=v
        fold_summary[site]=dict(train_n=len(tr),test_n=len(te),unshuffled_donors=int((perm==np.arange(len(perm))).sum()))
    assert np.isfinite(p).all() and all((ix>=0).all() for ix in ids.values())
    args.out.mkdir(parents=True,exist_ok=True)
    coefficients=args.out/'source_coefficients.npz'
    np.savez_compressed(coefficients,**models)
    be_paths,be_ids=predict_external(args.bundle,coefficients,ext['history'],ext['joints'],ext['height'])
    result=dict(protocol_sha256=sha((args.bundle/'protocol.md').read_bytes()),folds=fold_summary)
    result['pinns']=evaluate(src,p,ids,args.out,'pinns')
    result['beijing']=evaluate(ext,be_paths,be_ids,args.out,'beijing')
    assert abs(result['beijing']['all']['metrics']['original']['ade_m']-1.71998031)<2e-6
    assert abs(result['beijing']['all']['metrics']['five_point']['ade_m']-.615782984)<1e-8
    (args.out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for label in ('pinns','beijing'):
        for subgroup,v in result[label].items():
            print(label,subgroup,'n',v['n'],'ADE',json.dumps({a:e['ade_m'] for a,e in v['metrics'].items()}))
            print('pose minus matched control',json.dumps(v['pose_minus']['motion_quality']))


if __name__=='__main__':
    main()
