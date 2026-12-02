"""Audit original fixed action alarms by the observed time of the start in each positive."""
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

def counts(selected, motion, pose):
    return {
        "n":int(selected.sum()),
        "both_called":int((selected & motion & pose).sum()),
        "only_motion":int((selected & motion & ~pose).sum()),
        "only_pose":int((selected & ~motion & pose).sum()),
        "both_missed":int((selected & ~motion & ~pose).sum()),
    }

def main():
    with np.load(ROOT/"cohort/cohort-uniform.npz") as source, np.load(ROOT/"paired/new-features.npz") as features:
        indices=features["rows"]
        np.testing.assert_array_equal(source["t0"][indices],features["t"])
        np.testing.assert_array_equal(source["person_id"][indices],features["actor"])
        np.testing.assert_array_equal(source["clip"][indices],features["clip"])
        natural=features["mask_first_stationary"]
        y=features["y"];delay=source["delay_ticks"][indices]
        np.testing.assert_array_equal((delay>0), y)
        np.testing.assert_array_equal(delay[y],features["onset"][y]+1)
        other=features["site"]!="america_crossroad"
    archive=ROOT/"kaggle-receipts/paired-direction-v10-376576927.zip"
    with ZipFile(archive) as z, np.load(io.BytesIO(z.read("onset-direction/transfer.npz"))) as scores:
        motion=scores["alarm_motion"];pose=scores["alarm_pose"]
    results={}
    for name, mask in [("all", natural),("other_three_sites", natural & other)]:
        groups={}
        for lo,hi in ((1,10),(11,20),(21,30)):
            active = mask & y & (delay>=lo) & (delay<=hi)
            groups[f"{lo}-{hi}_ticks"]=counts(active,motion,pose)
        assert sum(r["n"] for r in groups.values())==sum(mask&y)
        results[name]=groups
    out=Path(__file__).with_name("results.json")
    out.write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps(results))
if __name__=="__main__":
    main()
