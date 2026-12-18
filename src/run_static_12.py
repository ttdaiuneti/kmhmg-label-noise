"""Loader for the three data sets outside data/uci (verbatim _patch; load_extra reads data/extra and
encodes the nominal attributes of Heart one-hot, as in the final runs)."""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
COMMONS = os.path.join(HERE, "..", "data", "extra")
EXTRA = ["heart-statlog", "med-wpbc", "diabetes"]


def load_extra(name):
    if name == "heart-statlog":
        from heart_onehot import load_heart_onehot
        return load_heart_onehot()
    d = pd.read_csv(os.path.join(COMMONS, name + ".csv"))
    return d.drop(columns="label").values.astype(float), d["label"].values.astype(int)


def _patch():
    import datasets
    orig = datasets.load
    if getattr(orig, "_extra", False): return
    def load(n):
        return load_extra(n) if n in EXTRA else orig(n)
    load._extra = True
    datasets.load = load
