"""Predict from five observed ground positions in metres and their timestamps in seconds."""
import argparse
import json
from pathlib import Path

import numpy as np

from evaluate import METHODS, velocities


def forecast(history_xy_m, timestamps_s, horizons_s, method='five_point'):
    positions=np.asarray(history_xy_m,dtype=float)
    times=np.asarray(timestamps_s,dtype=float)
    horizons=np.asarray(horizons_s,dtype=float)
    if positions.shape!=(5,2) or times.shape!=(5,) or not np.isfinite(positions).all() or not np.isfinite(times).all():
        raise ValueError('Supply exactly five finite (x,y) metre positions and five timestamps in seconds.')
    if np.any(np.diff(times)<=0):
        raise ValueError('Observed timestamps must strictly increase.')
    if horizons.ndim!=1 or not len(horizons) or not np.isfinite(horizons).all() or (horizons<0).any():
        raise ValueError('Forecast offsets must be a nonempty array of finite, nonnegative seconds.')
    if method not in METHODS:
        raise ValueError('Method must be one of '+', '.join(METHODS))
    # Relative coordinates reduce numerical cancellation when a world-coordinate origin is far away.
    v,uses_last=velocities((positions-positions[-1])[None],(times-times[-1])[None])
    used=('last_pair' if uses_last[0] else 'five_point') if method=='adaptive' else method
    velocity=v[method][0]
    prediction=positions[-1]+horizons[:,None]*velocity
    return dict(method=method,velocity_estimator=used,velocity_m_s=velocity.tolist(),
                horizons_s=horizons.tolist(),forecast_xy_m=prediction.tolist())

def forecast_with_pose_fallback(history_xy_m, timestamps_s, horizons_s, joint_confidence,
                                ranked_xy_m=None, anchor='five_point'):
    """Keep a ranked path at these query times, or use the same anchor if all joints are missing."""
    if anchor not in ('five_point','last_pair'):
        raise ValueError('Choose a fixed anchor family before inference.')
    hconf=np.asarray(joint_confidence,dtype=float)
    if hconf.shape!=(5,17):
        raise ValueError('Supply five frames of 17 joint confidence values.')
    if not np.any(np.isfinite(hconf) & (hconf>0)):
        result=forecast(history_xy_m,timestamps_s,horizons_s,anchor)
        return dict(source='velocity_fallback',forecast_xy_m=result['forecast_xy_m'])
    qs=np.asarray(horizons_s,dtype=float)
    ranked=np.asarray(ranked_xy_m,dtype=float)
    if qs.ndim!=1 or not len(qs) or not np.isfinite(qs).all() or (qs<0).any():
        raise ValueError('Supply finite nonnegative forecast offsets in seconds.')
    if ranked.shape!=(len(qs),2) or not np.isfinite(ranked).all():
        raise ValueError('A valid ranked path in the same world frame is required when pose is available.')
    return dict(source='ranked_path',forecast_xy_m=ranked.tolist())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('observation_json',type=Path,help='JSON with history_xy_m, timestamps_s and optional horizons_s')
    p.add_argument('--method',choices=METHODS,default='five_point')
    args=p.parse_args()
    d=json.loads(args.observation_json.read_bytes())
    offsets=d.get('horizons_s',np.arange(1,31)/10)
    if 'joint_confidence' in d:
        result=forecast_with_pose_fallback(d['history_xy_m'],d['timestamps_s'],offsets,
                                           d['joint_confidence'],d.get('ranked_xy_m'),args.method)
    else:
        result=forecast(d['history_xy_m'],d['timestamps_s'],offsets,args.method)
    print(json.dumps(result,ensure_ascii=False))
