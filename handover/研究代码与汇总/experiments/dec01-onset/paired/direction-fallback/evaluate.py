"""Keep the five-point direction and use the existing pose predictor upon abstention."""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent

def apply_fallback(motion, pose):
    return np.where((np.linalg.norm(motion, axis=1) > 0.5)[:, None], motion, pose)

def counts(headings, select, data, predictions):
    active = select & (np.linalg.norm(headings, axis=1) > 0.5)
    real = data["direction"][active]
    pred = headings[active]
    cross = pred[:, 0]*real[:, 1] - pred[:, 1]*real[:, 0]
    dot = (pred*real).sum(axis=1)
    angles = np.degrees(np.arctan2(abs(cross), dot))
    good = angles <= 45
    return {"targets":int(select.sum()), "covered":int(active.sum()), "abstain":int((select & ~active).sum()),
            "within45":int(good.sum()), "over90":int((angles>90).sum()),
            "mean_deg":float(angles.mean()) if len(angles) else None,
            "motion_trigger_and_within45":int((predictions["alarm_motion"][active] & good).sum()),
            "pose_trigger_and_within45":int((predictions["alarm_pose"][active] & good).sum())}

def compare(data, predictions, mask):
    valid = mask & data["direction_valid"]
    old = predictions["heading_slope"]
    pose = predictions["heading_pose"]
    new = apply_fallback(old, pose)
    existing = np.linalg.norm(old, axis=1) > 0.5
    admitted = (~existing) & (np.linalg.norm(pose, axis=1)>0.5)
    np.testing.assert_array_equal(old[existing], new[existing])
    result = {"motion":counts(old,valid,data,predictions), "pose":counts(pose,valid,data,predictions),
              "motion_then_pose":counts(new,valid,data,predictions),
              "extra_pose_only":counts(new,valid & admitted,data,predictions)}
    for k in ("covered","within45","over90","motion_trigger_and_within45","pose_trigger_and_within45"):
        assert result["motion_then_pose"][k] == result["motion"][k] + result["extra_pose_only"][k]
    return result

def main():
    results = {}
    for key, filename in [("original","features"),("transfer","new-features"),("phase","phase-features")]:
        with np.load(BASE/(filename+".npz")) as data, np.load(BASE/"local"/(key+".npz")) as preds:
            if key=="original":
                panels = {"all":np.ones(len(data["y"]), bool), "core":data["core"]}
            else:
                primary = data["mask_first_stationary"]
                panels = {"episode":primary, "new_keys":primary & ~data["mask_legacy"], "aligned":data["mask_case"], "core":data["core"]}
            results[key] = {k:compare(data,preds,m) for k,m in panels.items()}
    (HERE/"results.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    for k, v in results["transfer"].items():
        print(k, v["motion_then_pose"], v["extra_pose_only"])
if __name__=="__main__":
    main()
