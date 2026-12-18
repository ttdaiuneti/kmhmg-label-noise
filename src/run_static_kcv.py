"""Shared helpers of the runs (verbatim from run_static_kcv.py): label noise and evaluation."""
import os, sys, time, warnings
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


def inject(y, eta, rng):  # identical to run_full.inject (copied: importing run_static_tuned sets OMP_NUM_THREADS=1)
    y2 = np.array(y, copy=True); cls = np.unique(y)
    if len(cls) < 2 or eta <= 0: return y2
    for i in rng.choice(len(y), int(round(eta * len(y))), replace=False):
        y2[i] = rng.choice(cls[cls != y2[i]])
    return y2


def evaluate(Xr, tf, ytrain, Xte, yte):
    a3 = KNeighborsClassifier(3).fit(Xr, ytrain).score(tf(Xte), yte)
    asv = SVC(kernel="rbf").fit(Xr, ytrain).score(tf(Xte), yte)
    return a3, asv
