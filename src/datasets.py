"""Unified loader for all 12 UCI benchmarks used in the k-MHMG paper.

Handles: Dermatology (drops 1 row with non-integer label 2.3),
         Urban (LabelEncodes string labels),
         Arrhythmia (drops classes with < 5 samples for StratifiedKFold safety).
"""
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "uci")

ALL_12 = [
    ("wine",        "1.csv"),
    ("parkinsons",  "10.csv"),
    ("sonar",       "5.csv"),
    ("ionosphere",  "3.csv"),
    ("dermatology", "4.csv"),
    ("arrhythmia",  "8.csv"),
    ("musk",        "7.csv"),
    ("wdbc",        "2.csv"),
    ("urban",       "6.csv"),
    ("spambase",    "9.csv"),
    ("isolet",      "11.csv"),
    ("letter",      "12.csv"),
]

STATIC_DATASETS = ALL_12[:9]
DYNAMIC_CONFIGS = [
    ("wine",        "1.csv",  100),
    ("parkinsons",  "10.csv", 100),
    ("sonar",       "5.csv",  100),
    ("ionosphere",  "3.csv",  200),
    ("dermatology", "4.csv",  200),
    ("arrhythmia",  "8.csv",  200),
    ("musk",        "7.csv",  200),
    ("wdbc",        "2.csv",  300),
    ("urban",       "6.csv",  300),
    ("spambase",    "9.csv",  600),
    ("isolet",      "11.csv", 600),
    ("letter",      "12.csv", 800),
]


def load(name_or_file):
    f = name_or_file if name_or_file.endswith(".csv") else dict(ALL_12)[name_or_file]
    df = pd.read_csv(os.path.join(DATA_DIR, f), header=None)
    basename = os.path.splitext(f)[0]

    Xdf = df.iloc[:, :-1].replace("?", np.nan)
    for col in Xdf.columns:
        Xdf[col] = pd.to_numeric(Xdf[col], errors="coerce")
    if Xdf.isnull().any().any():
        Xdf = Xdf.fillna(Xdf.median())
    X = Xdf.values.astype(float)
    y_raw = df.iloc[:, -1].values

    if basename == "4":
        mask = np.array([not (isinstance(v, float) and not float(v).is_integer())
                         for v in y_raw])
        X, y_raw = X[mask], y_raw[mask]

    if y_raw.dtype.kind in ("U", "S", "O"):
        y = LabelEncoder().fit_transform(y_raw)
    else:
        y = np.asarray(y_raw)
        if y.dtype.kind == "f":
            y = y.astype(int)

    if basename == "8":
        _, counts = np.unique(y, return_counts=True)
        cls_map = dict(zip(*np.unique(y, return_counts=True)))
        mask = np.array([cls_map[yi] >= 5 for yi in y])
        X, y = X[mask], y[mask]

    return X, y
