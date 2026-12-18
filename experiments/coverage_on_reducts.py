"""PREREG_review_fixes.md, R3 (report only). Final run, eta = 0.2: on each training fold, the share of unflipped objects
with a_i < k computed on the columns of the selected reduct (k-hat reduct at k = k-hat, k=1 reduct at k = 1), and the
same share on all attributes. Uses run_noise_sweep.coverage (unchanged) and the Heart one-hot loader.
Output: coverage_on_reducts.csv."""
import os, sys
import numpy as np, pandas as pd
from joblib import Parallel, delayed
HERE = os.path.dirname(os.path.abspath(__file__)); PILOT = os.path.abspath(os.path.join(HERE, "..", "src"))


def task(ds, seed, fold, rows):
    for p in (PILOT, HERE):
        if p not in sys.path: sys.path.insert(0, p)
    import heart_onehot; heart_onehot.install()
    import run_static_kcv as K, run_static_12 as R12
    from run_noise_sweep import coverage
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import MinMaxScaler
    R12._patch(); K.datasets.DATA_DIR = K.DATA
    eta = 0.2
    X, y = K.datasets.load(ds)
    splits = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)); tr = splits[fold - 1][0]
    rng = np.random.default_rng(seed + int(eta * 100))
    for f in range(1, fold + 1):
        ytr = K.inject(y[splits[f - 1][0]], eta, rng)
    Xs = MinMaxScaler().fit_transform(X[tr]); out = []
    full_obs, _ = coverage(Xs, y[tr], np.asarray(ytr), eta)
    for method, k, red in rows:
        cols = [int(c) for c in str(red).split()] if isinstance(red, str) and red.strip() else []
        rec = dict(dataset=ds, seed=seed, fold=fold, method=method, k=k, size=len(cols), cov_all=full_obs[k])
        rec["cov_reduct"] = coverage(Xs[:, cols], y[tr], np.asarray(ytr), eta)[0][k] if cols else np.nan
        out.append(rec)
    return out


if __name__ == "__main__":
    fin = pd.read_csv(os.path.join(HERE, "final_kmhmg.csv")); fin = fin[fin.noise_eta == 0.2]
    jobs = [(ds, int(s), int(f), [(r.method, int(r.k), r.reduct) for r in g.itertuples()])
            for (ds, s, f), g in fin.groupby(["dataset", "seed", "fold"])]
    res = Parallel(n_jobs=9, verbose=2)(delayed(task)(*j) for j in jobs)
    df = pd.DataFrame([r for rs in res for r in rs]); df.to_csv(os.path.join(HERE, "coverage_on_reducts.csv"), index=False)
    print(df.groupby("method")[["cov_all", "cov_reduct"]].mean().round(3), "\nempty reducts:", int(df.cov_reduct.isna().sum()))
