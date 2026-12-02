"""Change only the source training rows in the pre-existing seven-candidate ranker."""
import argparse
import io
import json
from pathlib import Path
import sys
import zipfile
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent
sys.path.insert(0,str(PARENT))
import run as rank


def full_source(bundle, heldout, joint):
    with zipfile.ZipFile(heldout) as z:
        raw=z.read('pose.npz')
    assert rank.sha(raw)=='b493a47536664ddb4fd66603c1bbf6b2c2e33f553520382027b3ae96b53447d0'
    with np.load(io.BytesIO(raw)) as p, np.load(bundle/'full-masks.npz') as masks:
        assert p['hist_mask'].all()
        keys=rank.keys(p)
        s=dict(history=p['hist_pos_relative'],joints=p['hist_kpts'],height=p['hist_bbox'][:,:,3],clip=p['clip'],core=masks['core'])
    labels={}
    with zipfile.ZipFile(joint) as z:
        for site in rank.SITES:
            with rank.npz_in(z,site+'/targets.npz') as t:
                assert t['fut_mask'].all()
                for k,v in zip(rank.keys(t),t['fut_xy']):
                    assert k not in labels
                    labels[k]=(site,v)
    assert len(labels)==len(set(keys))==len(keys)==1482
    s['site']=np.array([labels[k][0] for k in keys])
    s['truth']=np.array([labels[k][1] for k in keys],dtype=float)
    return s


def fit(data,obs,rows):
    tr_site=data['site'][rows]
    costs=np.linalg.norm(obs[0][rows]-data['truth'][rows,None],axis=-1).mean(2)
    costs-=costs[:,:1].copy()
    shuffle=rank.shuffled_donors(data['clip'][rows],obs[-1][rows])
    return {a:rank.fit_score(rank.feature_matrix(a,obs,rows,shuffle if a=='shuffled' else None),costs,tr_site) for a in rank.ARMS}


def targets(data,bundle,site):
    return rank.proposals(bundle,site,data['history'],data['joints'],data['height'])


def measure(data, paths, old, new, mask, line):
    n=len(data['truth'])
    def evaluate(index):
        pred=paths[np.arange(len(paths))[:,None],np.arange(n)[None,:],index].mean(0)
        return np.linalg.norm(pred[mask]-data['truth'][mask],axis=2)
    def metrics(e):
        return {'ade_m':float(e.mean()),'fde_m':float(e[:,-1].mean())}
    errs={v:{a:evaluate(idx) for a,idx in armset.items()} for v,armset in [('old',old),('new',new)]}
    s,c=data['site'][mask],data['clip'][mask]
    def change(a,b): return rank.paired_ci((a-b).mean(1),s,c)
    result={'n':int(mask.sum()),'clips':len(set(c)),'sites':len(set(s)),'selected_baseline':line,
            'metrics':{k:{a:metrics(e) for a,e in arms.items()} for k,arms in errs.items()},
            'new_minus_old':{},'new_pose_minus':{}}
    for a in rank.ARMS:
        delta=(errs['new'][a]-errs['old'][a]).mean(1)
        result['new_minus_old'][a]={**change(errs['new'][a],errs['old'][a]),
            'selected_ols_old':(old[a][:,mask]==6).sum(1).tolist(),'selected_ols_new':(new[a][:,mask]==6).sum(1).tolist(),
            'changed_fold_choices':int((old[a][:,mask]!=new[a][:,mask]).sum()),
            'improved':int((delta< -1e-9).sum()),'worsened':int((delta>1e-9).sum())}
    for a in (line,'motion_quality','common','shuffled','original'):
        result['new_pose_minus'][a]=change(errs['new']['pose'],errs['new'][a])
    return result


def main():
    p=argparse.ArgumentParser()
    for k in ('bundle','heldout','joint','dair','fresh','old_models','out'):
        p.add_argument('--'+k,type=Path,required=True)
    args=p.parse_args()
    rank.check_bundle(args.bundle)
    torch.set_num_threads(1)
    src=full_source(args.bundle,args.heldout,args.joint)
    matched,old_beijing=rank.load_data(args.bundle,args.heldout,args.joint,args.dair)
    with np.load(args.fresh) as fresh:
        ny={k:fresh[k] for k in ('history','joints','height','truth','site')}
        ny['clip']=np.array([f'{s}/{seq}' for s,seq in zip(ny['site'],fresh['seq'])])
        ny['core']=np.linalg.norm(np.diff(ny['history'],axis=1),axis=2).sum(1)<.5
    assert len(ny['history'])==47 and len(old_beijing['history'])==54
    with np.load(args.bundle/'cohort.npz') as ck:
        subset=ck['indices']
    np.testing.assert_array_equal(src['history'][subset],matched['history'])
    np.testing.assert_array_equal(src['truth'][subset],matched['truth'])
    assert src['core'].sum()==74 and not src['core'][subset].any()
    n=len(src['core'])
    source_paths=np.full((1,n,7,30,2),np.nan)
    source_ids={v:{a:np.full((1,n),-1) for a in rank.METHODS} for v in ('old','new')}
    state={}
    report={'folds':{},'protocol_sha256':rank.sha((HERE/'protocol.md').read_bytes())}
    with np.load(args.old_models) as original:
        for site in rank.SITES:
            train=np.flatnonzero(src['site']!=site)
            test=np.flatnonzero(src['site']==site)
            old_rows=np.flatnonzero(matched['site']!=site)
            assert not set(src['clip'][train])&set(src['clip'][test])
            obs=targets(src,args.bundle,site)
            retrained=fit(matched,targets(matched,args.bundle,site),old_rows)
            old={a:[original[f'{site}_{a}_{i}'] for i in range(5)] for a in rank.ARMS}
            maxdiff=0.
            for a in old:
                for x,y in zip(retrained[a],old[a]):
                    maxdiff=max(maxdiff,float(np.abs(x-y).max()))
                    np.testing.assert_allclose(x,y,atol=2e-5,rtol=2e-5)
            new=fit(src,obs,train)
            for a,param in new.items():
                for i,v in enumerate(param): state[f'{site}_{a}_{i}']=v
            for name,params in [('old',old),('new',new)]:
                for a,v in rank.select(obs,test,params).items(): source_ids[name][a][0,test]=v
            source_paths[0,test]=obs[0][test]
            report['folds'][site]=dict(train_623=len(old_rows),train_1482=len(train),train_core_623=0,train_core_1482=int(src['core'][train].sum()),
                test=len(test),test_core=int(src['core'][test].sum()),old_coefficients_max_abs_diff=maxdiff)
    args.out.mkdir(parents=True,exist_ok=True)
    models=args.out/'expanded_coefficients.npz'
    np.savez_compressed(models,**state)
    evaluations={'pinns':(src,source_paths,source_ids['old'],source_ids['new'],'last_two')}
    for name,d in [('beijing_54',old_beijing),('beijing_47',ny)]:
        fixed,old=rank.predict_external(args.bundle,args.old_models,d['history'],d['joints'],d['height'])
        newpaths,new=rank.predict_external(args.bundle,models,d['history'],d['joints'],d['height'])
        np.testing.assert_array_equal(fixed,newpaths)
        evaluations[name]=(d,fixed,old,new,'five_point')
    for name,(d,cand,old,new,line) in evaluations.items():
        assert np.isfinite(cand).all() and all((v>=0).all() for v in new.values())
        report[name]={}
        for subset_name,mask in [('all',np.ones(len(d['history']),bool)),('core_or_low',d['core'])]:
            g=measure(d,cand,old,new,mask,line)
            report[name][subset_name]=g
            print(name,subset_name, 'n',g['n'],'ADE',json.dumps({v:g['metrics'][v]['pose']['ade_m'] for v in ('old','new')}),
                  'delta',json.dumps(g['new_minus_old']['pose']), 'fixed_line',g['metrics']['new'][line]['ade_m'])
        np.savez_compressed(args.out/(name+'_indices.npz'),**{'old_'+a:v for a,v in old.items()},**{'new_'+a:v for a,v in new.items()})
    report['equal_Beijing_cohort_average']={v:{a:float(np.mean([report[b]['all']['metrics'][v][a]['ade_m'] for b in ('beijing_54','beijing_47')])) for a in rank.METHODS} for v in ('old','new')}
    report['original_model_sha256']=rank.sha(args.old_models.read_bytes())
    report['new_model_sha256']=rank.sha(models.read_bytes())
    (args.out/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
