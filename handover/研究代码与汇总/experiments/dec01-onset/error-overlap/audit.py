"""Compare the already-issued alarms of the four held-site models on the same rows."""
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
PAIRED = HERE.parent / "paired"
RECEIPTS = HERE.parent / "kaggle-receipts"
GROUPS = ("both", "pose_only", "motion_only", "neither")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def counts(y, motion, pose, selection):
    crossed = (motion & pose, pose & ~motion, motion & ~pose, ~motion & ~pose)
    sums = {}
    for name, condition in (("start", y), ("nonstart", ~y)):
        sums[name] = {k: int(np.sum(selection & condition & member)) for k, member in zip(GROUPS, crossed)}
        assert sum(sums[name].values()) == (condition & selection).sum()
    rules = {"motion": motion, "pose": pose, "parallel_either": motion | pose, "serial_both": motion & pose}
    sums["decisions"] = {
        name: {"tp": int((alarm & selection & y).sum()), "fp": int((alarm & selection & ~y).sum())}
        for name, alarm in rules.items()
    }
    assert sums["decisions"]["parallel_either"]["tp"] == int(np.sum(selection & y)) - sums["start"]["neither"]
    return sums


def audit(name, data, pred, weights):
    y, site = data["y"], data["site"]
    motion, pose = pred["alarm_motion"], pred["alarm_pose"]
    for arm in ("motion", "pose"):
        cuts = np.array([float(weights[f"{s}_{arm}_5"]) for s in site])
        np.testing.assert_array_equal(pred["score_" + arm] >= cuts, pred["alarm_" + arm])
    with np.load(PAIRED / "local" / f"{name}.npz") as local:
        for arm in ("motion", "pose"):
            np.testing.assert_array_equal(local["alarm_" + arm], pred["alarm_" + arm])
    if name == "original":
        masks = {"original178": np.ones(len(y), bool)}
    else:
        main = data["mask_first_stationary"]
        masks = {"main192": main, "new_decisions141": main & ~data["mask_legacy"],
                 "outside_america": main & (site != "america_crossroad")}
    result = {}
    for key, select in masks.items():
        masks_by_site = {s: select & (site == s) for s in sorted(set(site[select]))}
        subgroups = {"all": select, "history_exactly_stationary": select & data["exact_stationary"],
                     "history_some_motion": select & ~data["exact_stationary"],
                     "scoreable_direction_given_start": select & data["direction_valid"],
                     "start_direction_unscoreable": select & y & ~data["direction_valid"]}
        # Sample index zero is the first future speed interval ending at +0.1 s.
        # These fixed one-second bins are outcome diagnostics; the gate reads no future.
        for second in (1, 2, 3):
            onset = data["onset"]
            subgroups[f"true_start_second_{second}"] = select & y & (onset >= 10 * (second - 1)) & (onset < 10 * second)
        result[key] = {"subgroups": {k: counts(y, motion, pose, v) for k, v in subgroups.items()},
                       "sites": {k: counts(y, motion, pose, v) for k, v in masks_by_site.items()}}
        assert not np.any(data["direction_valid"] & ~y)
        assert sum(int(subgroups[f"true_start_second_{s}"].sum()) for s in (1, 2, 3)) == int((select & y).sum())
        for truth in ("start","nonstart"):
            for label in GROUPS:
                assert sum(v[truth][label] for v in result[key]["sites"].values()) == result[key]["subgroups"]["all"][truth][label]
    return result


def main():
    receipt = json.loads((RECEIPTS / "verified-runs.json").read_text())["paired_direction"]
    assert receipt["status"] == "Successful" and receipt["script_version_id"] == 376576927
    cloud = RECEIPTS / "paired-direction-v10-376576927.zip"
    files = [cloud, PAIRED / "features.npz", PAIRED / "new-features.npz"]
    out = {"inputs_sha256": {str(p.relative_to(HERE.parent)): digest(p) for p in files}, "cohorts": {}}
    with ZipFile(cloud) as archive:
        def get(key):
            with np.load(io.BytesIO(archive.read("onset-direction/" + key + ".npz"))) as arr:
                return dict(arr)
        weights = get("weights")
        for run, path in zip(("original", "transfer"), files[1:]):
            with np.load(path) as data:
                out["cohorts"].update(audit(run, data, get(run), weights))
    expected = {"original178": (49,129), "main192": (91,101), "outside_america": (18,45), "new_decisions141": (80,61)}
    for k, totals in expected.items():
        observed = out["cohorts"][k]["subgroups"]["all"]
        assert tuple(sum(observed[f].values()) for f in ("start","nonstart")) == totals
    (HERE/"results.json").write_text(json.dumps(out, indent=2)+"\n")
    for k, group in out["cohorts"].items():
        print(k, group["subgroups"]["all"])
        if k=="main192":
            for label, value in (group["sites"] | group["subgroups"]).items():
                print(label, value["start"], value["nonstart"])
if __name__ == "__main__":
    main()
