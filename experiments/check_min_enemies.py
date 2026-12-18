"""Minimum number of enemies of any training object over all 12 data sets x 3 seeds x 5 folds x eta in
{0,.1,.2,.3,.4} (noise as run_final/run_noise_sweep). gamma_k(empty)=0 needs >= k (<=10). Writes min_enemies.txt."""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); PILOT = os.path.abspath(os.path.join(HERE, "..", "src")); sys.path.insert(0, PILOT)
import run_static_kcv as K, run_static_12 as R12
R12._patch(); K.datasets.DATA_DIR = K.DATA
from sklearn.model_selection import StratifiedKFold
mn = 10 ** 9
for d in [d for d, _ in K.STATIC_DATASETS] + R12.EXTRA:
    X, y = K.datasets.load(d)
    for seed in (42, 7, 123):
        sp = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y))
        for eta in (0.0, 0.1, 0.2, 0.3, 0.4):
            rng = np.random.default_rng(seed + int(eta * 100))
            for f in range(5):
                ytr = K.inject(y[sp[f][0]], eta, rng); c = np.unique(ytr, return_counts=True)[1]; mn = min(mn, len(ytr) - c.max())
open(os.path.join(HERE, "min_enemies.txt"), "w").write(f"{mn}\n"); print(mn)
