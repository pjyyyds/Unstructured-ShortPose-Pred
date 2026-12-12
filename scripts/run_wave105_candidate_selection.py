"""Frozen six-trajectory generation and ranking audit for the Wave 93 direct predictor."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.models.emergence_maneuver_6slot import compute_action_labels_with_onset
from scripts.run_wave93_observation_boundary import (
    ROOT, SEEDS, load_data, load_model, pose_stats, _fwd_rimm, paired_ci, summarize,
)

SLOTS = ['primary', 'start', 'stop', 'left', 'right', 'slow']


def gather(errors, indices):
    """Extract predicted candidate metrics for each seed and window."""
    return np.take_along_axis(errors, indices[:, :, None, None], axis=2)[:, :, 0, :]


def compare(first, second, mask, sites, clips):
    delta = (first[:, mask, 0] - second[:, mask, 0]).mean(0)
    local_sites, local_clips = sites[mask], clips[mask]
    site_equal = np.mean([delta[local_sites == s].mean() for s in np.unique(local_sites)])
    return {'ade_delta_cm': round(float(100 * site_equal), 4),
            'ci95_cm': paired_ci(delta, local_sites, local_clips)}


def turn_geometry(bundle, native_paths, slot_indices, physical_onset):
    """Actual turn windows only: check whether the named candidate also turns as labelled."""
    n_seeds, n_turns = slot_indices.shape
    timing_error = []
    length_error = []
    matched = 0
    turn_ids = np.flatnonzero(bundle['masks']['turn_55'])
    hist_mask, future_mask = np.ones(5), np.ones(30)
    for j in range(n_seeds):
        for k, i in enumerate(turn_ids):
            h = bundle['hist'][i]
            label = 2 if bundle['ya'][i, 2] else 3
            candidate = native_paths[j, k, slot_indices[j, k]]
            observed = bundle['truth'][i]
            predicted_length = np.linalg.norm(np.diff(np.vstack((h[-1],candidate)),axis=0),axis=1).sum()
            true_length = np.linalg.norm(np.diff(np.vstack((h[-1],observed)),axis=0),axis=1).sum()
            length_error.append(abs(predicted_length-true_length))
            action, _, onset = compute_action_labels_with_onset(h-h[-1], hist_mask, candidate-h[-1], future_mask)
            if action[label]:
                matched += 1
                timing_error.append(abs(onset[label]-physical_onset[i,label])*.1)
    return dict(seed_window_evaluations=n_seeds*n_turns,matched_sign_and_threshold=matched,
                fraction_matching_true_turn_rule=round(matched/(n_seeds*n_turns),5),
                median_abs_onset_error_s_given_matching=float(np.median(timing_error)) if timing_error else None,
                median_abs_travel_length_error_m=float(np.median(length_error)))


def plot_window(bundle, native, paths_errors, score_order):
    """Select one anonymous seed-42 turn case near the median regret among clear score mis-rankings."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.ticker import MaxNLocator
    font_path=Path('/System/Library/Fonts/Hiragino Sans GB.ttc')
    font_path=font_manager.FontProperties(fname=str(font_path)) if font_path.exists() else None
    if font_path is not None:
        plt.rcParams['font.family']=font_path.get_name()
    plt.rcParams.update({'axes.unicode_minus': False,'font.size':11, 'svg.fonttype':'path'})
    ids=np.flatnonzero(bundle['masks']['turn_55'])
    ade=paths_errors[:,:,0]
    selected=score_order[:,0]
    winners=ade.argmin(1)
    gap=ade[np.arange(len(ids)),selected] - ade.min(1)
    eligible=np.flatnonzero((gap>.10) & (selected!=winners))
    if not len(eligible):
        return None
    k=eligible[np.argmin(abs(gap[eligible]-np.median(gap[eligible])))]
    i, chosen, winner = ids[k], int(selected[k]), int(winners[k])
    assert chosen!=winner
    h=bundle['hist'][i]
    v=h[-1]-h[0]
    v=v/max(np.linalg.norm(v),1.e-8)
    basis=np.column_stack((v,[-v[1],v[0]]))
    xy=lambda arr:(arr-h[-1])@basis
    outcome=xy(bundle['truth'][i])
    candidates=xy(native[k])
    slot_names=['主轨迹','起步／加速','减速／停步','左转','右转','缓行']
    colors=['#628080']*6
    colors[chosen]='#be6225'
    colors[winner]='#117066'
    fig, (panel, bars)=plt.subplots(1,2,figsize=(10.4,4.7),gridspec_kw={'width_ratios':[1.28,1]})
    fig.subplots_adjust(left=.075,right=.958,top=.80,bottom=.21,wspace=.39)
    fig.suptitle('同一段观测生成的六条未来轨迹',x=.07,y=.972,ha='left',weight='bold',fontsize=17)
    for j in range(6):
        path=np.vstack(([0,0],candidates[j]))
        panel.plot(*path.T,color=colors[j],lw=2.4 if j in (chosen,winner) else 1.,ls='--' if j==chosen else '-',alpha=1. if j in (chosen,winner) else .48,zorder=3 if j in (chosen,winner) else 1)
    panel.plot(*np.vstack(([0,0],outcome)).T,lw=2.1,color='#1f3043',ls=':',label='真实未来')
    panel.plot(*xy(h).T,color='#1f3043',marker='o',ms=3,lw=1.3,label='观测 5 帧')
    panel.scatter([0],[0],marker='s',s=25,color='#1f3043')
    panel.set_aspect('equal',adjustable='datalim')
    panel.set_xlabel('沿观测运动方向（米）')
    panel.set_ylabel('横向位移（米）')
    panel.xaxis.set_major_locator(MaxNLocator(5))
    panel.yaxis.set_major_locator(MaxNLocator(5))
    panel.legend(loc='best',fontsize=9,frameon=False)
    panel.set_title('预测范围 3 秒',loc='left',fontsize=12)
    y=np.arange(6)
    bars.barh(y,100*ade[k],color=colors,height=.55)
    bars.set_yticks(y,slot_names); bars.invert_yaxis()
    bars.set_xlabel('平均位置误差 ADE（厘米）')
    bars.set_title('每条候选对照真实轨迹',loc='left',fontsize=12)
    right=max(100*ade[k])*1.34
    bars.set_xlim(0,max(1,right))
    for j in y:
        bars.text(100*ade[k,j]+.013*right,j,f'{100*ade[k,j]:.1f}',va='center',fontsize=10)
    for ax in [panel,bars]:
        ax.spines[['right','top']].set_visible(False)
        ax.grid(axis='x',alpha=.18)
        ax.set_axisbelow(True)
    fig.text(.07,.065,'橙色虚线为原始分数最高的候选，深绿色为事后误差最小的候选。',fontsize=10)
    fig.text(.07,.012,'PINNS 遮挡转向组，种子 42。匿名案例按明显错排中接近中位的误差差距选取。',fontsize=9,color='#485966')
    name='wave105_candidate_example.png'
    fig.savefig(ROOT/'docs/figures'/name,dpi=180,bbox_inches='tight')
    plt.close(fig)
    return dict(seed=42,eligible_cases=len(eligible),winner=SLOTS[winner],
                highest_score=SLOTS[chosen],ade_cm=np.round(100*ade[k],2).tolist(),
                plotted_case_regret_cm=round(float(100*gap[k]),3),
                median_eligible_regret_cm=round(float(100*np.median(gap[eligible])),3))


@torch.inference_mode()
def run(staged, checkpoints):
    bundle = load_data(staged)
    gd, sites, clips = bundle['gd'], bundle['grp'], bundle['unit']
    stats = pose_stats(gd, bundle['kpts'], bundle['bbox'])
    n = len(sites)
    errors = np.full((len(SEEDS), n, 6, 2), np.nan)
    logits = np.full((len(SEEDS), n, 6), np.nan)
    actions = np.full((len(SEEDS), n, 5), np.nan)
    expected = np.full_like(logits, np.nan)
    turn_mask=bundle["masks"]["turn_55"]
    turn_ids=np.flatnonzero(turn_mask)
    native_turn=np.full((len(SEEDS),len(turn_ids),6,30,2),np.nan)
    for j, seed in enumerate(SEEDS):
        for site in np.unique(sites):
            indices = np.flatnonzero(sites == site)
            model = load_model(checkpoints / f'{seed}_{site}_full.pt', True)
            out = _fwd_rimm(model, gd, stats, bundle['jac'], torch.from_numpy(indices))
            paths = out['paths'].numpy()
            selected_turns = turn_mask[indices]
            native_turn[j,np.searchsorted(turn_ids,indices[selected_turns])] = paths[selected_turns]
            scores = out['logits'].numpy().astype(float)
            probs = np.exp(scores - scores.max(1, keepdims=True))
            probs /= probs.sum(1, keepdims=True)
            distances = np.linalg.norm(paths[:, :, None] - paths[:, None, :], axis=-1).mean(axis=-1)
            expected[j, indices] = (distances * probs[:, None, :]).sum(axis=-1)
            truth_dist = np.linalg.norm(paths - bundle['truth'][indices, None], axis=-1)
            errors[j, indices] = np.stack([truth_dist.mean(-1), truth_dist[:, :, -1]], -1)
            logits[j, indices] = scores
            actions[j, indices] = out['act_logits'].numpy()
    assert all(np.isfinite(x).all() for x in [logits, actions, expected, errors])
    ade = errors[:, :, :, 0]
    ordering = np.argsort(-logits, axis=2, kind='stable')
    top = ordering[:, :, 0]
    best = ade.argmin(axis=2)
    runnerup = ordering[:, :, 1]
    primary = np.zeros_like(top)
    rows = {'primary': errors[:, :, 0], 'max_score': gather(errors, top),
            'uncalibrated_medoid': gather(errors, expected.argmin(axis=2)),
            'oracle_best_six': gather(errors, best)}
    truth_turn = bundle['ya'][:, 2] | bundle['ya'][:, 3]
    truth_side = np.broadcast_to(np.where(bundle['ya'][:, 2], 3, 4), top.shape)
    action_side = np.where(actions[:, :, 2] >= actions[:, :, 3], 3, 4)
    best_turn = ade[:, :, 3:5].argmin(axis=2) + 3
    top_two = np.where(gather(errors, top)[:, :, 0] <= gather(errors, runnerup)[:, :, 0], top, runnerup)
    rows['oracle_within_top_two'] = gather(errors, top_two)
    best_ade = rows['oracle_best_six'][:, :, 0]
    prev = json.loads((ROOT / 'results/wave100_inference_switches.json').read_text())['groups']
    ref99 = json.loads((ROOT / 'results/wave99_action_supervision.json').read_text())
    result = dict(seeds=list(SEEDS), slots=SLOTS, protocol=(
        'Wave 93 full, held-out-site weights, five observed positions at 10 Hz, 3s future. '
        'Same six unmodified native candidates in all arms. Primary is the standard Slot 0 output. '
        'Max score and uncalibrated medoid use current observations. Oracle chooses a single whole path '
        'by its ADE over the true 30 future positions. Its FDE is that same path endpoint. '
        'Accuracy scores use equal weight per site unless marked pooled. Frequencies average the '
        'indicators of the five seeds and use equal window weight, not independent observations. '
        'A choice counts near-best within 1 cm of best ADE, mitigating ties. '
        'Positive/negative switch contributions are per seed-window using exactly the same aggregation. '
        'Left/right route diagnostics condition on future actual turns, never a deployable gate. '
        'Paired intervals resample video clips within sites, conditional on observed sites.'),
        groups={})
    masks = dict(bundle['masks'], all_turns=truth_turn)
    for name, mask in masks.items():
        models = {k: summarize(x.mean(0), mask, sites) for k, x in rows.items()}
        if name in prev:
            assert prev[name]['models']['full'] == models['primary']
        assert (rows['oracle_best_six'][:, mask, 0] <= rows['primary'][:, mask, 0]+1e-10).all()
        assert (rows['oracle_best_six'][:, mask, 0] <= rows['oracle_within_top_two'][:, mask, 0]+1e-10).all()
        assert (rows['oracle_within_top_two'][:, mask, 0] <= rows['max_score'][:, mask, 0]+1e-10).all()
        def pct(condition):
            return round(100 * float(np.mean(condition[:, mask])), 3)
        def near(indices):
            return pct(gather(errors, indices)[:, :, 0] <= best_ade + .01)
        diff = rows['max_score'][:, :, 0] - rows['primary'][:, :, 0]
        switches = top != 0
        near_best = np.min(ade, axis=2)
        block = {'n': int(mask.sum()), 'n_clips': len(set(clips[mask])),
                 'n_by_site': {s:int((mask & (sites==s)).sum()) for s in np.unique(sites)},
                 'models': models,
                 'vs_primary': {k: compare(x, rows['primary'], mask, sites, clips) for k,x in rows.items() if k!='primary'},
                 'pooled_near_best_pct': {'primary': near(primary), 'max_score': near(top),
                          'top_two_contains_a_near_best': near(top_two)},
                 'pooled_gap_over_10cm_primary_pct': pct(ade[:, :, 0]-near_best > .10),
                 'pooled_raw_score_switch_pct': pct(switches),
                 'pooled_switch_helped_gt1cm_pct_of_all': pct(switches & (diff<-.01)),
                 'pooled_switch_harmed_gt1cm_pct_of_all': pct(switches & (diff>.01)),
                 'pooled_winner_freq_pct': {s:pct(best == i) for i,s in enumerate(SLOTS)},
                 'pooled_chosen_freq_pct': {s:pct(top == i) for i,s in enumerate(SLOTS)}}
        if name in ('turn_55', 'all_turns'):
            probes = {'action_score_turn_side':action_side,'kinematic_label_turn_side':truth_side,
                      'oracle_turn_slots_only':best_turn}
            block['retrospective_known_turn'] = {
                'n_left':int((bundle['ya'][:,2]&mask).sum()),
                'n_right':int((bundle['ya'][:,3]&mask).sum()),
                'action_side_accuracy_pct':pct(action_side == truth_side),
                'kinematic_label_side_is_near_best_pct':near(truth_side),
                'oracle_any_slot_beats_both_turn_slots_over_10cm_pct':pct(gather(errors, best_turn)[:,:,0]-near_best > .10),
                'models':{k:summarize(gather(errors,v).mean(0), mask, sites) for k,v in probes.items()},
                'oracle_turn_vs_oracle_all':compare(gather(errors,best_turn),rows['oracle_best_six'],mask,sites,clips)}
            refname = 'all_1482' if name=='all_turns' else 'turn_55'
            original=ref99['action_diagnostics']['known_turn_direction'][refname]['full']['accuracy']
            assert abs(original*100-block['retrospective_known_turn']['action_side_accuracy_pct']) < .0011
        result['groups'][name] = block
    assert np.isfinite(native_turn).all()
    assert np.all(bundle['onset'][turn_ids, np.where(bundle['ya'][turn_ids, 2],2,3)] >= 0)
    result['turn55_geometry'] = {name:turn_geometry(bundle,native_turn,idx[:,turn_ids],bundle['onset'])
        for name,idx in [('true_named_side',truth_side),('lowest_ade_of_all',best),('primary',primary),('highest_score',top)]}
    result['turn55_example']=plot_window(bundle,native_turn[0],errors[0,turn_ids],ordering[0,turn_ids])
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('staged',type=Path)
    p.add_argument('checkpoints',type=Path)
    opts=p.parse_args()
    torch.set_num_threads(1)
    report=run(opts.staged,opts.checkpoints)
    destination=ROOT/'results/wave105_candidate_selection.json'
    destination.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for k,group in report['groups'].items():
        print(k,[(arm,m['ade_cm']) for arm,m in group['models'].items()],group['pooled_near_best_pct'])
