"""Prepare the unchanged 29-dimensional history features from the reviewed Beijing data."""
import importlib.util
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PACKAGE = ROOT / "work/dec01-beijing-onset/frozen/actions"
sys.path.insert(0, str(PACKAGE / "bundle"))
spec = importlib.util.spec_from_file_location("frozen_rank", PACKAGE/"bundle/run.py")
rank = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rank)

def main():
    torch.set_num_threads(1)
    rank.check_bundle(PACKAGE/"bundle")
    with np.load(ROOT/"work/dec01-beijing-onset/inputs.npz") as raw:
        labels = {k:raw[k] for k in ("eligible","event","primary","case","control","prior_overlap")}
        x = {}
        for site in rank.SITES:
            obs=rank.proposals(PACKAGE/"bundle",site,raw["xy"][:,:5],raw["joints"],raw["height"])
            for key,extra in zip(("motion","pose"),obs[3:5]):
                matrix=np.column_stack((obs[2][:,:-6],extra))
                if key in x:
                    np.testing.assert_array_equal(matrix,x[key])
                else:
                    x[key]=matrix
    np.savez_compressed(HERE/"beijing-29.npz",**labels,**x)

if __name__=="__main__":
    main()
