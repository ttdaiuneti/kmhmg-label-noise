"""Grids and reducer factories of the tuned methods (verbatim from run_static_tuned.py)."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import sys, time, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import datasets
DATA = os.path.join(HERE, "..", "data", "uci")
from datasets import STATIC_DATASETS
from wknrs import make_wknrs_reduct_fn
from shu2020 import make_shu2020_reduct_fn
from xinyang2022 import make_xinyang_reduct_fn

GRIDS = {
    "shu": [(dl,) for dl in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]],
    "xinyang": [(r, a) for r in [0.1, 0.15, 0.2, 0.25, 0.3] for a in [0.8, 0.9, 1.0]],
    "wknrs": [(k, a) for k in [3, 5, 7, 10] for a in [0.01, 0.05, 0.1]],
}


FACT = {"shu": lambda p: make_shu2020_reduct_fn(p[0]),
        "xinyang": lambda p: make_xinyang_reduct_fn(p[0], p[1]),
        "wknrs": lambda p: make_wknrs_reduct_fn(p[0], alpha=p[1])}


def inject(y, eta, rng):  # identical to run_full.inject
    y2 = np.array(y, copy=True); cls = np.unique(y)
    if len(cls) < 2 or eta <= 0: return y2
    for i in rng.choice(len(y), int(round(eta * len(y))), replace=False):
        y2[i] = rng.choice(cls[cls != y2[i]])
    return y2
