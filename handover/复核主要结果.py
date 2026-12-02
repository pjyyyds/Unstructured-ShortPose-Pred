"""Replay seven frozen analyses in an isolated copy. Source files are read-only inputs."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

STEPS = (
    ("episode-training/evaluate.py", "episode-training/results.json"),
    ("episode-training/calibration-split/compare.py", "episode-training/calibration-split/results.json"),
    ("episode-training/paired_changes.py", "episode-training/paired-changes.json"),
    ("source-budgets/evaluate.py", "source-budgets/results.json"),
    ("lead-time/fit_one_second.py", "lead-time/one-second.json"),
    ("site-extension/motion-transfer/transfer.py", "site-extension/motion-transfer/results.json"),
    ("site-extension/motion-transfer/bearing.py", "site-extension/motion-transfer/bearing.json"),
)


def compare(actual, expected, where="result"):
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and actual.keys() == expected.keys(), where
        for key, value in expected.items():
            compare(actual[key], value, f"{where}.{key}")
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), where
        for i, value in enumerate(expected):
            compare(actual[i], value, f"{where}[{i}]")
    elif type(expected) is float:
        assert math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-11), where
    else:
        assert type(actual) is type(expected) and actual == expected, where


def replay(root):
    if not __debug__:
        raise RuntimeError("Run the verifier without -O")
    rel = Path("outputs/dec01-onset")
    key = Path("work/dec01-first-second-review/private-key.json")
    source = root / rel
    with tempfile.TemporaryDirectory(prefix="shortpose-replay-") as temp:
        base = Path(temp)
        copy = base / rel
        shutil.copytree(source, copy)
        (base / key.parent).mkdir(parents=True)
        shutil.copy2(root / key, base / key)
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                   PYTHONDONTWRITEBYTECODE="1")
        for script, target in STEPS:
            (copy / target).unlink()
            job = subprocess.run([sys.executable, str(copy / script)], cwd=base,
                                 env=env, capture_output=True, text=True)
            if job.returncode:
                raise RuntimeError(f"{script}\n{job.stdout}\n{job.stderr}")
            compare(json.loads((copy / target).read_text()), json.loads((source / target).read_text()), target)
            print(f"通过  {target}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent,
                        help="Directory containing outputs/ and work/")
    replay(parser.parse_args().root.resolve())
