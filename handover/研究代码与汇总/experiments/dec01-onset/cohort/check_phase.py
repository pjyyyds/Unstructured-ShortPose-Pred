"""Audit raw-first-frame phase and event overlap without transferring visual labels to later events."""
from collections import defaultdict,Counter
import itertools,json
import numpy as np
from collect import OUT,REPO,W,hashfile,flag
from src.data.actions import compute_action_labels

def main():
    with np.load(OUT/'motion.npz') as z:d={k:z[k] for k in z}
    first={(str(c),int(p)):(int(t),str(v)) for c,p,t,v in zip(d['clip'],d['person_id'],d['t0'],d['visual_category']) if v!='unreviewed'}
    assert len(first)==241
    phase=[]; later=[]; complete=0; missing=Counter()
    for path in sorted((W/'pinns_metadata/labels').glob('*.txt')):
        clip=path.stem
        rows=defaultdict(dict)
        for line in path.read_text().splitlines():
            a=line.split()
            if a[1]!='Person':continue
            t=int(a[0]); p=int(a[2]);assert t not in rows[p]
            rows[p][t]=([float(a[8]),float(a[9])],float(a[6]),float(a[7]))
        for actor,track in rows.items():
            for _,g in itertools.groupby(enumerate(sorted(track)),lambda a:a[1]-a[0]):
                t=[r for j,r in g]; origin=t[0]; reviewed=(clip,actor) in first and origin==min(track)
                if len(t)<103:
                    if reviewed:missing['less_than_103_consecutive_rows']+=1
                    continue
                raw=origin+3*np.arange(35)
                assert raw[-1] in track
                if min(min(track[k][1:]) for k in raw)<=0:
                    if reviewed:missing['invalid_box']+=1
                    continue
                xy=np.array([track[k][0] for k in raw]); h=xy[:5]-xy[4]; y=xy[5:]-xy[4]
                elig,delay=flag(xy)
                off,_=compute_action_labels(h,np.ones(5),y,np.ones(30))
                assert (delay>0)==bool(off[0])
                case=dict(clip=clip,actor=actor,start_raw=origin,track_first=(origin==min(track)),
                          low=np.linalg.norm(np.diff(h,axis=0),axis=-1).sum()<.5,eligible=elig,positive=delay>0,delay_ticks=delay)
                if reviewed:
                    t0,lab=first[clip,actor];case.update(label=lab,offset=3*(t0-4)+1-origin)
                    assert case['offset'] in (0,1,2)
                    phase.append(case)
                elif elig and delay>0:later.append(case)
                complete+=1
    def counts(rows):
        return dict(n=len(rows),low=sum(r['low'] for r in rows),eligible=sum(r['eligible'] for r in rows),starts=sum(r['positive'] for r in rows),
           low_starts=sum(r['positive'] and r['low'] for r in rows),unique_people=len({(r['clip'],r['actor']) for r in rows}))
    sub=[r for r in phase if r['label'] in ('veh','pers','static')]
    legacy=np.load(W/'pinns_matched_histories.npz')
    old={}
    for i,(c,p,t) in enumerate(zip(legacy['clip'],legacy['person_id'],legacy['t0'])):
        xy=np.concatenate([legacy['history_20_xy'][i,-5:],legacy['future_30_xy'][i]])
        eligible,delay=flag(xy)
        if delay>0:old[c,p,t+delay]=int(t)
    starts=lambda m:set(zip(d['clip'][m&d['is_start']],d['person_id'][m&d['is_start']],d['event_tick'][m&d['is_start']]))
    ev=starts(d['mask_first_stationary']); cases=starts(d['mask_case'])
    same_episode=lambda k:any(a==k[0] and b==k[1] and abs(t-k[2])<=2 for a,b,t in old)
    out=dict(registered=hashfile(OUT/'phase-sensitivity.md'),all_reconstructed_onsets=complete,reviewed_missing=dict(missing),
             reviewed_all=counts(phase),reviewed_physical=counts(sub),physical_offsets=dict(Counter(r['offset'] for r in sub)),
             physically_reviewed_positives=[r for r in sub if r['positive']],all_unreviewed_or_reentry_positives=later,
             new_onsets_after_first_video_row=[r for r in later if r['start_raw']>1],unreviewed_clip_start=sum(r['start_raw']<=1 for r in later),
             archive_original_kinematic_starts=len(old),
             standing_events_equal_archived=sum(k in old for k in ev),case_events_equal_archived=sum(k in old for k in cases),
             all_unique_new_events_over_exact_legacy=len((ev|cases)-set(old)),
             all_unique_new_events_over_legacy_within_two_ticks=sum(not same_episode(k) for k in ev|cases))
    def enc(x):return x.item() if isinstance(x,np.generic) else x
    (OUT/'phase-and-overlap.json').write_text(json.dumps(out,default=enc,indent=2,allow_nan=False)+'\n')
    for k,v in out.items():print(k,len(v) if isinstance(v,list) else v)
if __name__=='__main__':main()
