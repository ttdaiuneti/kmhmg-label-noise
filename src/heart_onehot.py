"""Heart (Statlog) with its three multi-valued nominal attributes one-hot encoded (PREREG_review_fixes.md, R2).
chest pain type (4 values), resting electrocardiographic results (3), thal (3) -> 10 indicator columns that replace
them in place; the other 10 attributes are unchanged. 270 objects, 20 attributes. Same rows and labels as the commons
file, so the stratified folds and the label-noise stream are unchanged.
install() replaces run_static_12.load_extra in the current process, which all runners use for 'heart-statlog'."""
import os
import numpy as np, pandas as pd

COMMONS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "extra")
NOMINAL = ["chest", "resting_electrocardiographic_results", "thal"]


def load_heart_onehot():
    d = pd.read_csv(os.path.join(COMMONS, "heart-statlog.csv"))
    cols = []
    for c in d.columns[:-1]:
        if c in NOMINAL:
            for v in np.unique(d[c]):
                cols.append((d[c].values == v).astype(float))
        else:
            cols.append(d[c].values.astype(float))
    return np.column_stack(cols), d["label"].values.astype(int)


def install():
    import run_static_12 as R12
    if getattr(R12.load_extra, "_onehot", False): return
    orig = R12.load_extra
    def load_extra(name):
        return load_heart_onehot() if name == "heart-statlog" else orig(name)
    load_extra._onehot = True
    R12.load_extra = load_extra


if __name__ == "__main__":
    X, y = load_heart_onehot(); print(X.shape, np.bincount(y), sorted({len(np.unique(X[:, j])) for j in range(X.shape[1])}))
