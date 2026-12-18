"""Numerical check of the label-flip bracket (draft Theorem: flip bracket of the k-radius and the core).

Fixed attribute set B, object x_i whose own label is not flipped. Clean enemy distances e_1 <= e_2 <= ...
(e_j = inf if fewer than j clean enemies); H^{(j)} = clean friends strictly inside e_j (x_i included).
  A_i = flipped objects that were friends of x_i and are now enemies;
  B_i = flipped objects that were enemies of x_i and now carry y_i.
  a_i = |A_i ∩ {d < e_k}|;   b_i = min{b >= 0 : |B_i ∩ {d <= e_{k+b}}| <= b}.
Claims checked:
  (upper, unconditional)  e~_k <= e_{k+b_i}  and  |H~^{(k)}| <= |H^{(k+b_i)}| + b_i
  (lower, if a_i < k)     e~_k >= e_{k-a_i}  and  |H~^{(k)}| >= |H^{(k-a_i)}| - a_i
Also the cruder single-count version (t_i over all flips F, needs t_i < k) for comparison.
Violations must be 0. Coverage = share of unflipped objects with a_i < k (lower bound applies).
Noise injection identical to run_static_kcv.inject, eta = 0.2, seed 42, one noisy copy of each full
dataset, all attributes, min-max scaled. Datasets: the 12 of the final run.
"""
import os, sys
import numpy as np, pandas as pd
from scipy.spatial.distance import cdist
from sklearn.preprocessing import MinMaxScaler

HERE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.join(HERE, "..", "src")
sys.path.insert(0, PILOT)
import run_static_kcv as K, run_static_12 as R12  # noqa: E402  (same loader and path map as run_final.py)
R12._patch(); K.datasets.DATA_DIR = K.DATA
datasets = K.datasets

DATASETS = ['arrhythmia', 'dermatology', 'diabetes', 'heart-statlog', 'ionosphere', 'med-wpbc', 'musk',
            'parkinsons', 'sonar', 'urban', 'wdbc', 'wine']
KS = [1, 2, 3, 5, 7, 10]
ETA = 0.2


def inject(y, eta, rng):  # copy of run_static_kcv.inject
    y2 = np.array(y, copy=True); cls = np.unique(y)
    if len(cls) < 2 or eta <= 0: return y2
    for i in rng.choice(len(y), int(round(eta * len(y))), replace=False):
        y2[i] = rng.choice(cls[cls != y2[i]])
    return y2


def kth(sorted_d, j):
    return sorted_d[j - 1] if 1 <= j <= len(sorted_d) else np.inf


def check(D, y, yn, k):
    F = yn != y
    v_up = v_lo = v_crude = 0; cov = cov_crude = tot = 0; core_loss = []
    for i in np.where(~F)[0]:
        tot += 1
        d = D[i]
        e = np.sort(d[y != y[i]]); en = np.sort(d[yn != y[i]])
        fr = d[y == y[i]]; frn = d[yn == y[i]]
        A = F & (y == y[i]) & (yn != y[i]); Bm = F & (y != y[i]) & (yn == y[i])
        r = kth(en, k); h = np.sum(frn < r)
        # upper (unconditional)
        b = 0
        while np.sum(d[Bm] <= kth(e, k + b)) > b: b += 1
        rh = kth(e, k + b)
        v_up += int(not (r <= rh and h <= np.sum(fr < rh) + b))
        # lower (a < k)
        a = int(np.sum(d[A] < kth(e, k)))
        if a < k:
            cov += 1
            rl = kth(e, k - a); hl = np.sum(fr < rl) - a
            v_lo += int(not (r >= rl and h >= hl))
            core_loss.append(np.log2(np.sum(fr < kth(e, k)) + 1) - np.log2(h + 1))
        # crude single-count version
        t = 0
        while np.sum(d[F] <= kth(e, k + t)) > t: t += 1
        if t < k:
            cov_crude += 1
            ok = (kth(e, k - t) <= r <= kth(e, k + t)) and \
                 (np.sum(fr < kth(e, k - t)) - t <= h <= np.sum(fr < kth(e, k + t)) + t)
            v_crude += int(not ok)
    return dict(viol_upper=v_up, viol_lower=v_lo, viol_crude=v_crude, unflipped=tot,
                coverage=cov / tot, coverage_crude=cov_crude / tot)


def toy():
    """Six objects on a line: x1..x4 class 0 at 0, 0.1, 0.2, 0.3; x5, x6 class 1 at 0.5, 0.6.
    Flip x2 (at 0.1) to class 1. Radius and core of x1 at k = 1, 2, clean and noisy."""
    X = np.array([[0.0], [0.1], [0.2], [0.3], [0.5], [0.6]]); y = np.array([0, 0, 0, 0, 1, 1])
    yn = y.copy(); yn[1] = 1
    D = cdist(X, X)[0]
    out = []
    for k in (1, 2):
        for lab, yy in (("clean", y), ("noisy", yn)):
            r = kth(np.sort(D[yy != yy[0]]), k); h = int(np.sum((D < r) & (yy == yy[0])))
            out.append((k, lab, round(float(r), 3), h, round(float(np.log2(h + 1)), 3)))
    return out


if __name__ == "__main__":
    rows = []
    for name in DATASETS:
        X, y = datasets.load(name)[:2]
        X = MinMaxScaler().fit_transform(np.asarray(X, float)); y = np.asarray(y)
        yn = inject(y, ETA, np.random.default_rng(42)); D = cdist(X, X)
        for k in KS:
            rows.append(dict(dataset=name, k=k, **check(D, y, yn, k)))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(HERE, "flip_bracket_check.csv"), index=False)
    print("Total violations: upper", int(df.viol_upper.sum()), "lower", int(df.viol_lower.sum()),
          "crude", int(df.viol_crude.sum()))
    print("Mean coverage over 12 datasets by k (lower bound applies: a_i < k; crude: t_i < k):")
    print(df.groupby("k")[["coverage", "coverage_crude"]].mean().round(3).to_string())
    print("\nToy example (k, labels, radius of x1, |core|, log2(|core|+1)):")
    for r in toy(): print(" ", r)
