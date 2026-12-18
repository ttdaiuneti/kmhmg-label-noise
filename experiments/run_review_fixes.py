"""PREREG_review_fixes.md. Usage:
  python run_review_fixes.py heart    # R2: Heart one-hot reruns of k-MHMG (final), S-AKNRS and the noise sweep
  python run_review_fixes.py nested   # R1: fully nested tuning of GEFS, WKNRS, NIAR on all 12 data sets (Heart one-hot)
SHA-locked runners are not edited: inside each worker, run_static_12.load_extra is replaced (heart_onehot.install)
and the module's PARTS directory is redirected to review_out/. Resumable: finished parts are never re-run."""
import os, sys, time, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); PILOT = os.path.abspath(os.path.join(HERE, "..", "src"))
OUT = os.path.join(HERE, "review_out")
SEEDS = [42, 7, 123]; HEART = "heart-statlog"


def _setup():
    for p in (PILOT, HERE):
        if p not in sys.path: sys.path.insert(0, p)
    import heart_onehot; heart_onehot.install()


def heart_job(kind, seed, fold, eta):
    _setup()
    if kind == "final":
        import run_final as M
    elif kind == "sweep":
        import run_noise_sweep as M
    else:
        import run_static_aknrs as M
    M.PARTS = os.path.join(OUT, f"{kind}_heart_parts"); os.makedirs(M.PARTS, exist_ok=True)
    return M.task(HEART, seed, fold, eta)


def nested_task(ds, seed, fold, eta, m):
    out = os.path.join(OUT, "nested_parts", f"{ds}_{seed}_{fold}_{eta}_{m}.csv")
    if os.path.exists(out): return out
    os.makedirs(os.path.dirname(out), exist_ok=True)
    _setup()
    os.environ["OMP_NUM_THREADS"] = "1"
    import run_static_kcv as K, run_static_12 as R12, run_static_tuned as T
    R12._patch(); K.datasets.DATA_DIR = K.DATA
    from sklearn.model_selection import StratifiedKFold
    from sklearn.neighbors import KNeighborsClassifier
    X, y = K.datasets.load(ds)
    splits = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)); tr, te = splits[fold - 1]
    rng = np.random.default_rng(seed + int(eta * 100))
    for f in range(1, fold + 1):
        ytr = T.inject(y[splits[f - 1][0]], eta, rng)            # same stream as run_static_tuned.task
    Xtr = X[tr]; ytr = np.asarray(ytr)
    nf = min(5, int(np.unique(ytr, return_counts=True)[1].min()))
    inner = list(StratifiedKFold(nf, shuffle=True, random_state=0).split(Xtr, ytr)) if nf >= 2 else []
    grid = T.GRIDS[m]; t_start = time.perf_counter(); scores, errors = [], 0
    for p in grid:
        accs = []
        for itr, iva in inner:
            try:
                Xr, tf, sel = T.FACT[m](p)(Xtr[itr], ytr[itr])
            except Exception:
                errors += 1; accs = None; break
            if len(sel) == 0:
                v, c = np.unique(ytr[itr], return_counts=True); accs.append(float(np.mean(ytr[iva] == v[np.argmax(c)])))
            else:
                accs.append(KNeighborsClassifier(3).fit(Xr, ytr[itr]).score(tf(Xtr[iva]), ytr[iva]))
        scores.append(np.nan if accs is None or not accs else float(np.mean(accs)))
    sc = np.array(scores)
    gi = int(np.nanargmax(sc)) if np.isfinite(sc).any() else 0   # first maximum = first grid point on ties
    t0 = time.perf_counter(); Xr, tf, sel = T.FACT[m](grid[gi])(Xtr, ytr); fit_s = time.perf_counter() - t0
    if len(sel) == 0:
        v, c = np.unique(ytr, return_counts=True); a3 = asv = float(np.mean(y[te] == v[np.argmax(c)]))
    else:
        a3, asv = K.evaluate(Xr, tf, ytr, X[te], y[te])
    tune_s = time.perf_counter() - t_start
    pd.DataFrame([dict(dataset=ds, seed=seed, fold=fold, noise_eta=eta, method=m, gi=gi, param=str(grid[gi]), inner_folds=nf,
                       inner_score=sc[gi], inner_errors=errors, acc_3nn=a3, acc_svm_rbf=asv, n_features_reduced=len(sel),
                       fit_s=fit_s, tune_s=tune_s, reduct=" ".join(map(str, sel)))]).to_csv(out + ".tmp", index=False)
    os.replace(out + ".tmp", out); return out


if __name__ == "__main__":
    mode = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    if mode == "heart":
        jobs = [("final", s, f, e) for e in (0.0, 0.2) for s in SEEDS for f in range(1, 6)] + \
               [("aknrs", s, f, e) for e in (0.0, 0.2) for s in SEEDS for f in range(1, 6)] + \
               [("sweep", s, f, e) for e in (0.0, 0.1, 0.2, 0.3, 0.4) for s in SEEDS for f in range(1, 6)]
        files = Parallel(n_jobs=9, verbose=5)(delayed(heart_job)(*j) for j in jobs)
        print("heart parts:", len(files))
    elif mode == "nested":
        os.makedirs(os.path.join(OUT, "nested_parts"), exist_ok=True)
        _setup(); import run_static_kcv as K, run_static_12 as R12
        dsl = [d for d, _ in K.STATIC_DATASETS] + R12.EXTRA
        heavy = {"arrhythmia": 3, "musk": 2, "urban": 2, "dermatology": 1}
        jobs = sorted([(d, s, f, e, m) for d in dsl for e in (0.0, 0.2) for m in ("shu", "wknrs", "xinyang")
                       for s in SEEDS for f in range(1, 6)], key=lambda j: -heavy.get(j[0], 0))
        files = Parallel(n_jobs=9, verbose=5)(delayed(nested_task)(*j) for j in jobs)
        pd.concat([pd.read_csv(f) for f in files]).to_csv(os.path.join(HERE, "nested_tuned.csv"), index=False)
        print("nested rows:", len(files))
