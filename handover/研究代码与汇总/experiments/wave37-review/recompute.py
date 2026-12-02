"""Recompute paired comparisons from the public archives pinned below. Uses only Python's standard library."""
import argparse
import csv
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

REV = '92beed9'
BASE = 'https://github.com/pjyyyds/Unstructured-ShortPose-Pred/blob/' + REV + '/results/'
parser = argparse.ArgumentParser()
parser.add_argument('repository', type=Path)
parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent)
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
rows = []
video_rows = []
checks = []

def archive(stem):
    names = subprocess.check_output(['git','-C',str(args.repository),'ls-tree','-r','--name-only',REV,'results'],text=True).splitlines()
    matches = [n for n in names if Path(n).name.startswith(stem) and n.endswith('_verified.json')]
    if len(matches) != 1:
        raise ValueError(matches)
    body = subprocess.check_output(['git','-C',str(args.repository),'show',REV+':'+matches[0]])
    return json.loads(body), BASE + Path(matches[0]).name

def add(scene, subset, n, weighting, unit, models, model, baseline, metric, end_metric, src):
    a, b = models[model], models[baseline]
    rows.append(dict(scene=scene,subset=subset,windows=n,weighting=weighting,unit=unit,method=model,baseline=baseline,
        ade_method=a[metric],ade_baseline=b[metric],ade_gain=b[metric]-a[metric],ade_gain_pct=100*(b[metric]-a[metric])/b[metric],
        fde_method=a[end_metric],fde_baseline=b[end_metric],source=src))

doc,src=archive('wave37_pose')
for scene,root,key in [('PINNS','pinns_4site_loso_same_predictor','models_group_equal'),('JRDB','jrdb_untouched_blind_same_predictor','models_scene_equal')]:
    for sub, v in doc[root]['strata'].items():
        for weight in [key,'models_pooled_window_weighted']:
            for b in ['Last2_CV','SamePred_NoPose','SamePred_DispOnly_PoseTrust','SamePred_AlwaysPose']:
                add(scene,sub,v['n_windows'],weight,'m',v[weight],'SamePred_FootTurn_PoseTrust',b,'ade1_full_m','fde1_full_m',src)

doc,src=archive('wave36_jrdb')
for sub,v in doc['results']['strata'].items():
    for sc, val in v.get('per_scene_breakdown',{}).items():
        if not val.get('n_windows') or not val.get('models'):continue
        for b in ['Last2_CV','EKR6_M2b_nopose_conflict','Official_SocialTransmotion']:
            add('JRDB '+sc,sub,val['n_windows'],'within_recording','m',val['models'],'EKR6_Full_Slot0',b,'ade1_full_m','fde1_full_m',src)
    for b in ['Last2_CV','EKR6_M2b_nopose_conflict','Official_SocialTransmotion']:
        add('JRDB',sub,v['n_windows'],'models_scene_equal','m',v['models_scene_equal'],'EKR6_Full_Slot0',b,'ade1_full_m','fde1_full_m',src)

doc,src=archive('wave37_pie')
for sub,v in doc['blind_dashcam_scale_ray_trajectory']['strata'].items():
    for b in ['Last2_CV','J28_SameArch_NoPose_Veh','PedGT_GraphTransformer_TrajHead']:
        add('PIE set03',sub,v['n_windows'],'window','bbox_height',v['models'],'J28_AutoPose17_ScaleRay_Veh',b,'ade_2s','fde_2s',src)
for protocol,block in doc['blind_action_early_warning'].items():
    if not isinstance(block,dict) or 'models' not in block:continue
    method='SPRT_Occ24_TrainCamGate'
    for b in ['M0_KinOnly_Box','SameArch_NoPose_SPRT_TrainCamGate','PedGT_GraphTransformer_IV2025']:
        for cls in ['Start','Stop','Cross']:
            a=block['models'][method][cls]; ref=block['models'][b][cls]
            def events(v):return {(e['video_id'],e['ped_id'],e['event_id']):int(e['hit_strict_post_reappear_pre_onset']) for e in v['events']}
            ea,eb=events(a),events(ref)
            assert ea.keys()==eb.keys() and len(ea)==a['n_strict_deocc_events']
            tally=defaultdict(lambda: [0,0,0])
            for k,hit in ea.items():
                t=tally[k[0]];t[0]+=1;t[1]+=hit;t[2]+=eb[k]
            assert sum(ea.values())==a['strict_post_reappear_pre_onset_hits']
            deltas=[]
            for vid,(n,ours,theirs) in sorted(tally.items()):
                delta=ours-theirs;deltas.append(delta)
                video_rows.append(dict(protocol=protocol,action=cls,video=vid,events=n,method=method,baseline=b,method_hits=ours,baseline_hits=theirs,extra_hits=delta,source=src))
            # Each video swaps both models' event labels together under the paired null.
            dist=Counter({0:1})
            for v in deltas:
                nxt=Counter()
                for value,count in dist.items():
                    nxt[value+v]+=count;nxt[value-v]+=count
                dist=nxt
            p=sum(n for s,n in dist.items() if abs(s)>=abs(sum(deltas)))/sum(dist.values())
            checks.append(dict(protocol=protocol,action=cls,method=method,baseline=b,events=len(ea),videos=len(tally),
                ours=sum(ea.values()),theirs=sum(eb.values()),win_video=sum(x>0 for x in deltas),tie_video=deltas.count(0),loss_video=sum(x<0 for x in deltas),
                video_p=p,method_fp=a['test_fp_count'],baseline_fp=ref['test_fp_count'],negative_windows=a['n_test_neg'],source=src))

for fw,domain,root,arm in [('wave30_jta','ETH/UCY','eth_ucy_5scene_lodo','PCR6_M2b_Conflict_ZeroPose'),('wave30_multidur','IMPTC','imptc_564_zeroshot_transfer','PCR6_M2b_Conflict_ZeroShot'),('wave32_jaad','DUT','dut_3066_zeroshot_aid_vccpa_5seed','PCR6_M2b_Radial_ZeroShot')]:
    doc,src=archive(fw)
    for sub,v in doc[root]['strata'].items():
        eth=domain=='ETH/UCY'
        models=v['models'] if eth else v
        for model in ([arm,'AID_VCCPA_M2b_ZeroShot'] if domain=='DUT' else [arm]):
            add(domain,sub,v['n_windows'],'5_scene_equal' if eth else 'window','m',models,model,'Last2_CV','ade_5scene_m' if eth else 'ade_m','fde_5scene_m' if eth else 'fde_m',src)

for name,items in [('trajectory_comparisons',rows),('pie_paired_by_video',video_rows),('pie_video_sensitivity',checks)]:
    with (args.out/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
    print(name,len(items))
