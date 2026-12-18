"""Supplementary measurement (2026-12-17): number of iterations of the minimality pass of Algorithm 1, which the
final run did not log. Re-implements kmhmg.make_kmhmg_reduct_fn(k, backward=True) with counters (same control flow
and tie rules as kmhmg.py, which is SHA-locked and not edited) and checks that the reduct equals the stored one in
final_kmhmg.csv. All 12 data sets x 3 seeds x 5 folds x eta in {0, 0.2}, at k-hat and k=1.
Output: minimality_iterations.csv (forward steps, minimality iterations, removals, additions, match flag)."""
import os, sys
import numpy as np, pandas as pd
from joblib import Parallel, delayed
HERE = os.path.dirname(os.path.abspath(__file__)); PILOT = os.path.abspath(os.path.join(HERE, "..", "src"))


def reduce_counted(Xs, y, k, gamma_k):
    _, counts = np.unique(y, return_counts=True); K_d = float(np.sum(counts * np.log2(counts + 1.0)))
    G = lambda cols: gamma_k(Xs[:, cols], y, K_d, k)
    B, g_best, rem, fwd = [], 0.0, list(range(Xs.shape[1])), 0
    while rem:                                            # forward pass, as kmhmg.make_kmhmg_reduct_fn
        g_loc, bf = -1.0, None
        for f in rem:
            g = G(B + [f])
            if g > g_loc: g_loc, bf = g, f
        if g_loc > g_best: B.append(bf); rem.remove(bf); g_best = g_loc; fwd += 1
        else: break
    it = rm = ad = 0
    if B:                                                 # minimality pass, as kmhmg._backward_minimality
        g = G(B); allf = list(range(Xs.shape[1]))
        while True:
            it += 1
            gm = [(G([f for f in B if f != a]), -i, a) for i, a in enumerate(B)]
            bg, _, ba = max(gm)
            if bg >= g and len(B) > 1: B.remove(ba); g = bg; rm += 1; continue
            out = [f for f in allf if f not in B]
            if out:
                gp = [(G(B + [f]), -i, f) for i, f in enumerate(out)]
                bg, _, bf = max(gp)
                if bg > g: B.append(bf); g = bg; ad += 1; continue
            break
    return B, fwd, it, rm, ad


def task(ds, seed, fold, eta, k, stored):
    sys.path.insert(0, PILOT)
    import run_static_kcv as K, run_static_12 as R12
    R12._patch(); K.datasets.DATA_DIR = K.DATA
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import MinMaxScaler
    from kmhmg import _gamma_k
    X, y = K.datasets.load(ds)
    splits = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)); tr = splits[fold - 1][0]
    rng = np.random.default_rng(seed + int(eta * 100))
    for f in range(1, fold + 1): ytr = K.inject(y[splits[f - 1][0]], eta, rng)
    Xs = MinMaxScaler().fit_transform(X[tr])
    B, fwd, it, rm, ad = reduce_counted(Xs, np.asarray(ytr), k, _gamma_k)
    return dict(dataset=ds, seed=seed, fold=fold, noise_eta=eta, k=k, m=X.shape[1], forward_steps=fwd, min_iterations=it,
                removals=rm, additions=ad, size=len(B), match=" ".join(map(str, B)) == str(stored))


if __name__ == "__main__":
    fin = pd.read_csv(os.path.join(HERE, "final_kmhmg.csv"))
    jobs = [(r.dataset, int(r.seed), int(r.fold), float(r.noise_eta), int(r.k), r.reduct) for r in fin.itertuples()]
    rows = Parallel(n_jobs=9, verbose=2)(delayed(task)(*j) for j in jobs)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(HERE, "minimality_iterations.csv"), index=False)
    print("reducts matching final_kmhmg.csv:", int(df.match.sum()), "/", len(df))
    print("minimality iterations: max", df.min_iterations.max(), "median", df.min_iterations.median(),
          "| removals max", df.removals.max(), "| additions max", df.additions.max(), "| runs with any change", int(((df.removals + df.additions) > 0).sum()))
