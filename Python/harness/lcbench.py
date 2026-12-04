# lcbench.py
"""
LCBench (Zimmer, Lindauer and Hutter, 2021). It covers 35 OpenML tabular datasets, each with the same
2000 random MLP configurations, every one trained once. The networks are Auto-PyTorch's funnel-shaped
MLP, trained with SGD, cosine annealing and class-weighted cross-entropy. Stage P of the testing
roadmap (bo/CLAUDE.md) replays BO over these curves.

Raw data: the lightweight JSON `data_2k_lw.json` (~1 GB, unzipped from figshare file 21188598,
`data_2k_lw.zip`). It is kept outside the repo, by default in ~/hpo_cache/lcbench/; override this with
the LCBENCH_RAW environment variable or the `raw` argument. `convert()` reads it once (~25 s) and
writes one compact file per dataset, Data/lcbench/<name>.npz:

  V         (2000, 7)  configuration values, columns in SPACE order
  U         (2000, 7)  the same as unit coordinates under SPACE
  val_bal, val_ce, test_bal, test_ce, time : (2000, 52) per-epoch curves (float32)
  instances, classes, features, task_id : dataset facts

Curves are indexed by e = 0..51:
  - e = 0 is the untrained network, at time 0;
  - e = 1..51 follow each training epoch, and e = 51 (FINAL) equals the stored `final_*` results;
  - time is cumulative seconds.
`Train/test_result` is test *accuracy* in %, not balanced accuracy, so it is not stored.

Sampling scales, checked on the 2000 configurations: learning rate, batch size, max units and
momentum are log-uniform; weight decay and dropout are uniform; num_layers is an integer in 1..4.
The bounds are those of the LCBench search space.
"""
import json
import os
from pathlib import Path

import numpy as np

from bo.space import Param, SearchSpace
from paths import DATA

SPACE = SearchSpace([
    Param("batch_size", 16, 512, log=True, integer=True),
    Param("learning_rate", 1e-4, 1e-1, log=True),
    Param("momentum", 0.1, 0.99, log=True),
    Param("weight_decay", 1e-5, 1e-1),
    Param("num_layers", 1, 4, integer=True),
    Param("max_units", 64, 1024, log=True, integer=True),
    Param("max_dropout", 0.0, 1.0),
])

FINAL = 51                                   # curve index of the final epoch (the target)
OUT = DATA / "lcbench"
_CURVES = {"val_bal": "Train/val_balanced_accuracy", "val_ce": "Train/val_cross_entropy",
           "test_bal": "Train/test_balanced_accuracy", "test_ce": "Train/test_cross_entropy",
           "time": "time"}


def raw_path(raw=None):
    """The raw JSON: the argument, else $LCBENCH_RAW, else ~/hpo_cache/lcbench/data_2k_lw.json."""
    if raw is not None:
        return Path(raw)
    if os.environ.get("LCBENCH_RAW"):
        return Path(os.environ["LCBENCH_RAW"])
    return Path.home() / "hpo_cache" / "lcbench" / "data_2k_lw.json"


def convert(raw=None, out=OUT):
    """Read the raw JSON once and write Data/lcbench/<name>.npz for every dataset. Returns the names."""
    path = raw_path(raw)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download https://ndownloader.figshare.com/files/21188598 "
            "(data_2k_lw.zip), unzip it there, or set LCBENCH_RAW.")
    with open(path) as fh:
        data = json.load(fh)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ref = None
    for name, runs in data.items():
        keys = sorted(runs, key=int)
        V = np.array([[runs[k]["config"][p] for p in SPACE.names] for k in keys], dtype=float)
        if ref is None:
            ref = V
        elif not np.array_equal(V, ref):
            raise ValueError(f"{name}: configurations differ from the first dataset's.")
        U = SPACE.to_unit(V)
        if U.min() < -1e-9 or U.max() > 1 + 1e-9:
            raise ValueError(f"{name}: a configuration falls outside SPACE's bounds.")
        curves = {c: np.array([runs[k]["log"][f] for k in keys], dtype=np.float32) for c, f in _CURVES.items()}
        res = runs[keys[0]]["results"]
        np.savez_compressed(out / f"{name}.npz", V=V, U=np.clip(U, 0, 1), **curves,
                            instances=res["instances"], classes=res["classes"],
                            features=res["features"], task_id=res["OpenML_task_id"])
    return list(data)


def names(out=OUT):
    """The converted datasets, sorted case-insensitively."""
    return sorted((p.stem for p in Path(out).glob("*.npz")), key=str.lower)


def load(name, out=OUT):
    """One dataset as a dict of arrays (see the module docstring); scalars come back as Python ints."""
    with np.load(Path(out) / f"{name}.npz") as z:
        return {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}


def balanced_error(ds, split="val"):
    """1 - balanced accuracy, (2000, 52): the objective (split 'val') or the reported outcome ('test')."""
    return 1.0 - ds[f"{split}_bal"].astype(float)
