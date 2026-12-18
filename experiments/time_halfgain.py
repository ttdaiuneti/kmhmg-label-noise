"""Supplementary timing (2026-12-17): cost of the half-gain order (Algorithm 2), which the final run did not
time (fit_s in final_kmhmg.csv covers the reducer only). Same folds and noise as run_final.task, seed 42,
5 folds, eta in {0, 0.2}, run sequentially. Times gamma_k(C) for k in {1,2,3,5,7,10} exactly as in
run_final (six calls of kmhmg._gamma_k) and checks that k-hat equals the k recorded in final_kmhmg.csv.
Also checks min over training folds of (n_train - largest class size), i.e. every object has at least
that many enemies (gamma_k(empty) = 0 needs >= k = 10). Output: time_halfgain.csv."""
import os, sys, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.abspath(os.path.join(HERE, "..", "src")); sys.path.insert(0, PILOT)
import run_static_kcv as K, run_static_12 as R12  # noqa: E402
R12._patch(); K.datasets.DATA_DIR = K.DATA
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.preprocessing import MinMaxScaler  # noqa: E402
from kmhmg import _gamma_k  # noqa: E402
sys.path.insert(0, HERE)
from run_final import half_gain_k, KS  # noqa: E402

fin = pd.read_csv(os.path.join(HERE, "final_kmhmg.csv")); fin = fin[fin.method == "kMHMG_halfgain"]
rows = []
for ds in sorted(fin.dataset.unique()):
    X, y = K.datasets.load(ds)
    seed = 42
    splits = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y))
    for eta in (0.0, 0.2):
        rng = np.random.default_rng(seed + int(eta * 100))
        for fold in range(1, 6):
            tr = splits[fold - 1][0]
            ytr = K.inject(y[tr], eta, rng)   # same draw order as run_final: folds 1..fold in sequence
            Xs = MinMaxScaler().fit_transform(X[tr]); _, c = np.unique(ytr, return_counts=True)
            Kd = float(np.sum(c * np.log2(c + 1.0)))
            t0 = time.perf_counter(); gk = {k: float(_gamma_k(Xs, ytr, Kd, k)) for k in KS}; kh = half_gain_k(gk)
            t = time.perf_counter() - t0
            krec = int(fin[(fin.dataset == ds) & (fin.seed == seed) & (fin.fold == fold) & (fin.noise_eta == eta)].k.iloc[0])
            rows.append(dict(dataset=ds, seed=seed, fold=fold, noise_eta=eta, halfgain_s=t, k_hat=kh, k_recorded=krec,
                             min_enemies=int(len(ytr) - c.max())))
            print(ds, eta, fold, round(t, 3), kh, krec, flush=True)
df = pd.DataFrame(rows); df.to_csv(os.path.join(HERE, "time_halfgain.csv"), index=False)
print("k-hat mismatches:", int((df.k_hat != df.k_recorded).sum()), "| min enemies over folds:", int(df.min_enemies.min()))
