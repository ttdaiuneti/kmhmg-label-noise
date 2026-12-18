"""PREREG_noise_sweep.md: Algorithm 1 at every k in {1,2,3,5,7,10}, eta in {0,0.1,0.2,0.3,0.4}, 12 data sets,
3 seeds x 5 folds; controls FULL / MAJ / RAND; theory coverage (observed vs binomial) on the training fold.
Resumable: one part file per (dataset, seed, fold, eta) in noise_sweep_parts/. Usage: python run_noise_sweep.py [--smoke]"""
import os, sys, time, json, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.abspath(os.path.join(HERE, "..", "src")); sys.path.insert(0, PILOT)
PARTS = os.path.join(HERE, "noise_sweep_parts")
SEEDS = [42, 7, 123]; ETAS = [0.0, 0.1, 0.2, 0.3, 0.4]; KS = [1, 2, 3, 5, 7, 10]


def half_gain_k(gk):  # identical to run_final.half_gain_k
    thr = gk[1] + 0.5 * (gk[10] - gk[1])
    return min(k for k in KS if gk[k] >= thr - 1e-12)


def coverage(Xs, y_clean, y_obs, eta):
    """Observed share of unflipped objects with a_i < k, and binomial prediction, for every k (all attributes)."""
    from scipy.spatial.distance import cdist
    from scipy.stats import binom
    D = cdist(Xs, Xs); F = y_obs != y_clean; idx = np.where(~F)[0]
    obs = {k: 0 for k in KS}; pred = {k: 0.0 for k in KS}
    for i in idx:
        d = D[i]; e = np.sort(d[y_clean != y_clean[i]]); same = y_clean == y_clean[i]
        A = F & same                                   # clean friends whose observed label differs from y_i
        for k in KS:
            ek = e[k - 1] if len(e) >= k else np.inf
            a = int(np.sum(d[A] < ek)); h = int(np.sum(same & (d < ek)))
            obs[k] += a < k
            pred[k] += float(binom.cdf(k - 1, h - 1, eta)) if h >= 1 else 1.0
    n = max(len(idx), 1)
    return {k: obs[k] / n for k in KS}, {k: pred[k] / n for k in KS}


def task(ds, seed, fold, eta):
    out = os.path.join(PARTS, f"{ds}_{seed}_{fold}_{eta}.csv")
    if os.path.exists(out): return out
    sys.path.insert(0, PILOT)
    import run_static_kcv as K, run_static_12 as R12, rerun_backward as RB
    R12._patch(); K.datasets.DATA_DIR = K.DATA
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import MinMaxScaler
    from kmhmg import make_kmhmg_reduct_fn, _gamma_k
    X, y = K.datasets.load(ds)
    splits = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)); tr, te = splits[fold - 1]
    rng = np.random.default_rng(seed + int(eta * 100))
    for f in range(1, fold + 1):
        ytr = K.inject(y[splits[f - 1][0]], eta, rng)
    sc = MinMaxScaler().fit(X[tr]); Xs = sc.transform(X[tr]); _, c = np.unique(ytr, return_counts=True)
    Kd = float(np.sum(c * np.log2(c + 1.0)))
    gk = {k: float(_gamma_k(Xs, ytr, Kd, k)) for k in KS}; kh = half_gain_k(gk)
    cov_obs, cov_bin = coverage(Xs, y[tr], ytr, eta)
    rows = []
    base = dict(dataset=ds, seed=seed, fold=fold, noise_eta=eta, k_hat=kh, gamma_k_C=json.dumps(gk))
    size1 = None
    for k in KS:
        t0 = time.perf_counter(); Xr, tf, sel = make_kmhmg_reduct_fn(k, backward=True)(X[tr], ytr); fit_s = time.perf_counter() - t0
        S_ok, N_ok = RB.check_SN(X[tr], ytr, list(sel), k=k)
        if not (S_ok and N_ok): raise RuntimeError(f"(S)/(N) violated {ds} {seed} {fold} {eta} k={k}")
        a3, asv = K.evaluate(Xr, tf, ytr, X[te], y[te])
        if k == 1: size1 = len(sel)
        rows.append(dict(base, method=f"k{k}", k=k, acc_3nn=a3, acc_svm_rbf=asv, n_features_reduced=len(sel), fit_s=fit_s,
                         reduct=" ".join(map(str, sel)), cov_obs=cov_obs[k], cov_bin=cov_bin[k]))
    # controls
    sel_all = list(range(X.shape[1]))
    a3, asv = K.evaluate(Xs, lambda Z: sc.transform(Z), ytr, X[te], y[te])
    rows.append(dict(base, method="FULL", k=np.nan, acc_3nn=a3, acc_svm_rbf=asv, n_features_reduced=len(sel_all), fit_s=0.0, reduct=""))
    rr = np.random.default_rng(1000 * seed + 10 * fold + int(eta * 100))
    for r in range(5):  # five random subsets of the k=1 reduct size; accuracies averaged in the analysis
        sel = sorted(rr.choice(X.shape[1], size1, replace=False).tolist())
        a3, asv = K.evaluate(Xs[:, sel], (lambda Z, s=sel: sc.transform(Z)[:, s]), ytr, X[te], y[te])
        rows.append(dict(base, method=f"RAND{r}", k=np.nan, acc_3nn=a3, acc_svm_rbf=asv, n_features_reduced=size1, fit_s=0.0,
                         reduct=" ".join(map(str, sel))))
    vals, cnt = np.unique(ytr, return_counts=True); maj = vals[np.argmax(cnt)]
    rows.append(dict(base, method="MAJ", k=np.nan, acc_3nn=float(np.mean(y[te] == maj)), acc_svm_rbf=float(np.mean(y[te] == maj)),
                     n_features_reduced=0, fit_s=0.0, reduct=""))
    pd.DataFrame(rows).to_csv(out + ".tmp", index=False); os.replace(out + ".tmp", out); return out


if __name__ == "__main__":
    sys.path.insert(0, PILOT); import run_static_kcv as K, run_static_12 as R12
    os.makedirs(PARTS, exist_ok=True)
    if "--smoke" in sys.argv:
        f = task("wine", 42, 1, 0.2); print(pd.read_csv(f)[["method", "acc_3nn", "n_features_reduced", "cov_obs", "cov_bin"]]); sys.exit()
    dsl = [d for d, _ in K.STATIC_DATASETS] + R12.EXTRA
    heavy = {"musk": 1, "urban": 2, "arrhythmia": 3}
    jobs = sorted([(d, s, f, e) for d in dsl for e in ETAS for s in SEEDS for f in range(1, 6)], key=lambda j: -heavy.get(j[0], 0))
    t0 = time.time()
    files = Parallel(n_jobs=9, verbose=5)(delayed(task)(*j) for j in jobs)
    pd.concat([pd.read_csv(f) for f in files]).to_csv(os.path.join(HERE, "noise_sweep.csv"), index=False)
    print(f"done {len(files)} in {time.time() - t0:.0f}s", flush=True)
