"""Independently match each retained SinD person and every stored state to the official CSV."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/"outputs/dec01-optimize/actions"))
from fit_actions import event_flags

with np.load(HERE/"sind-inputs.npz") as source:
    d=dict(source)
with (ROOT/"work/dec01-site-extension/Ped_smoothed_tracks.csv").open() as handle:
    records={(r["track_id"],int(r["frame_id"])):list(map(float,(r["x"],r["y"],r["timestamp_ms"]))) for r in csv.DictReader(handle)}
valid, flag=event_flags(d["history"],d["future"])
assert valid[:,0].all()
np.testing.assert_array_equal(flag[:,0],d["start"])
keys=set()
for i,(who,t) in enumerate(zip(d["actor"],d["decision_frame"])):
    raw=np.array([records[(who,idx)] for idx in range(t-4,t+31)])
    got=np.concatenate((d["history"][i],d["future"][i]))
    np.testing.assert_array_equal(raw[:,:2]-raw[4,:2],got)
    np.testing.assert_array_equal(raw[:,2],d["timestamps_ms"][i])
    for tick in range(t-4,t+31):
        assert (who,tick) not in keys
        keys.add((who,tick))
info={"selected_windows":len(d["start"]),"disjoint_person_times_checked":len(keys),"published_xy_clock_mismatches":0,
      "original_event_flags_mismatches":0,"positives":int(flag[:,0].sum())}
(HERE/"verification.json").write_text(json.dumps(info,indent=2)+"\n")
print(info)
