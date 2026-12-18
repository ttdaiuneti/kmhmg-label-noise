"""PREREG_final.md: k-MHMG (half-gain k, minimality pass) and k=1 ablation on the 12-dataset static protocol."""
import os, sys, time, json, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.abspath(os.path.join(HERE, "..", "src")); sys.path.insert(0, PILOT)
PARTS = os.path.join(HERE, "final_parts")
SEEDS = [42, 7, 123]; ETAS = [0.0, 0.20]; KS = [1, 2, 3, 5, 7, 10]


def half_gain_k(gk):
    thr = gk[1] + 0.5 * (gk[10] - gk[1])
    return min(k for k in KS if gk[k] >= thr - 1e-12)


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
    Xs = MinMaxScaler().fit_transform(X[tr]); _, c = np.unique(ytr, return_counts=True)
    Kd = float(np.sum(c * np.log2(c + 1.0)))
    gk = {k: float(_gamma_k(Xs, ytr, Kd, k)) for k in KS}; kh = half_gain_k(gk)
    rows = []
    for method, k in (("kMHMG_halfgain", kh), ("kMHMG_k1", 1)):
        t0 = time.perf_counter(); Xr, tf, sel = make_kmhmg_reduct_fn(k, backward=True)(X[tr], ytr); fit_s = time.perf_counter() - t0
        S_ok, N_ok = RB.check_SN(X[tr], ytr, list(sel), k=k)
        if not (S_ok and N_ok): raise RuntimeError(f"(S)/(N) violated {ds} {seed} {fold} {eta} {method}")
        a3, asv = K.evaluate(Xr, tf, ytr, X[te], y[te])
        rows.append(dict(dataset=ds, seed=seed, fold=fold, noise_eta=eta, method=method, k=k, acc_3nn=a3, acc_svm_rbf=asv,
                         n_features_reduced=len(sel), fit_s=fit_s, reduct=" ".join(map(str, sel)), gamma_k_C=json.dumps(gk)))
    pd.DataFrame(rows).to_csv(out + ".tmp", index=False); os.replace(out + ".tmp", out); return out


if __name__ == "__main__":
    sys.path.insert(0, PILOT); import run_static_kcv as K, run_static_12 as R12
    os.makedirs(PARTS, exist_ok=True)
    dsl = [d for d, _ in K.STATIC_DATASETS] + R12.EXTRA
    heavy = {"musk": 1, "urban": 2, "arrhythmia": 3}
    jobs = sorted([(d, s, f, e) for d in dsl for e in ETAS for s in SEEDS for f in range(1, 6)], key=lambda j: -heavy.get(j[0], 0))
    seq = [j for j in jobs if j[0] == "dermatology"]; par = [j for j in jobs if j[0] != "dermatology"]
    t0 = time.time()
    files = [task(*j) for j in seq] + Parallel(n_jobs=9, verbose=5)(delayed(task)(*j) for j in par)
    pd.concat([pd.read_csv(f) for f in files]).to_csv(os.path.join(HERE, "final_kmhmg.csv"), index=False)
    print(f"done {len(files)} in {time.time() - t0:.0f}s", flush=True)
