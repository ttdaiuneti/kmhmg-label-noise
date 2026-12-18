"""Analysis fixed in PREREG_noise_sweep.md (written before results). Input noise_sweep.csv. Output: printed report
(redirected to noise_sweep_analysis.txt)."""
import os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr, page_trend_test
HERE = os.path.dirname(os.path.abspath(__file__))
KS = [1, 2, 3, 5, 7, 10]; ETAS = [0.0, 0.1, 0.2, 0.3, 0.4]
df = pd.read_csv(os.path.join(HERE, "noise_sweep.csv"))
KEY = ["dataset", "seed", "fold", "noise_eta"]
assert df.groupby(KEY).ngroups == 12 * 3 * 5 * 5, df.groupby(KEY).ngroups
km = df[df.method.str.match(r"^k\d+$")].copy()


def holm(ps):
    o = np.argsort(ps); r = 0; a = np.empty(len(ps))
    for i, j in enumerate(o): r = max(r, (len(ps) - i) * ps[j]); a[j] = min(1, r)
    return a


# reproducibility vs final run
fin = pd.read_csv(os.path.join(HERE, "final_kmhmg.csv"))
mis = 0; tot = 0
for _, r in fin.iterrows():
    k = r.k
    s = km[(km.dataset == r.dataset) & (km.seed == r.seed) & (km.fold == r.fold) & (km.noise_eta == r.noise_eta) & (km.k == k)]
    tot += 1; mis += int(not (len(s) == 1 and abs(s.acc_3nn.iloc[0] - r.acc_3nn) < 1e-12 and str(s.reduct.iloc[0]) == str(r.reduct)))
print(f"Reproducibility vs final_kmhmg.csv: {tot - mis}/{tot} rows identical")

# per-dataset means
def dmean(sub, col="acc_3nn"):
    return sub.groupby(["noise_eta", "dataset"])[col].mean()

acc = {k: dmean(km[km.k == k]) for k in KS}
kh = km[km.k == km.k_hat]; acc["khat"] = dmean(kh)
rand = dmean(df[df.method.str.startswith("RAND")]); full = dmean(df[df.method == "FULL"]); maj = dmean(df[df.method == "MAJ"])

print("\n=== Positive control: mean over data sets of acc(k=1) - acc(RAND, same size), 3-NN")
ok_eta = []
for e in ETAS:
    d = (acc[1].loc[e] - rand.loc[e]).mean(); passed = d >= 0.02; ok_eta += [e] if passed else []
    print(f"  eta={e}: {d:+.4f} -> {'pass' if passed else 'FAIL (report only)'}")

print("\n=== Mean 3-NN accuracy over 12 data sets")
print("  eta   " + "  ".join(f"k={k:<3}" for k in KS) + "  k-hat   FULL    RAND    MAJ")
for e in ETAS:
    print(f"  {e:.1f}  " + "  ".join(f"{acc[k].loc[e].mean():.4f}" for k in KS) +
          f"  {acc['khat'].loc[e].mean():.4f}  {full.loc[e].mean():.4f}  {rand.loc[e].mean():.4f}  {maj.loc[e].mean():.4f}")

print("\n=== Delta_k(eta) = mean[acc(k) - acc(1)] (points), W/L over data sets")
for k in KS[1:] + ["khat"]:
    cells = []
    for e in ETAS:
        d = acc[k].loc[e] - acc[1].loc[e]; cells.append(f"{100 * d.mean():+.2f} ({(d > 0).sum()}/{(d < 0).sum()})")
    print(f"  k={k!s:5s} " + "  ".join(cells))

print("\n=== A1: Page trend test (one-sided, increasing in eta), 12 data sets")
for k in (5, "khat"):
    M = np.array([[acc[k].loc[e, d] - acc[1].loc[e, d] for e in ETAS] for d in sorted(acc[1].loc[0.0].index)])
    p_all = page_trend_test(M, ranked=False).pvalue
    msg = f"  k={k}: all levels p={p_all:.4f}"
    if len(ok_eta) < len(ETAS) and len(ok_eta) >= 3:
        cols = [ETAS.index(e) for e in ok_eta]; msg += f"; passing levels {ok_eta} p={page_trend_test(M[:, cols]).pvalue:.4f}"
    print(msg + ("  -> A1 holds" if p_all < 0.05 else "  -> A1 does not hold"))
ps = []
for e in ETAS:
    d = acc[5].loc[e] - acc[1].loc[e]; ps.append(wilcoxon(d).pvalue if (d != 0).any() else 1.0)
print("  Wilcoxon Delta_5 per eta, Holm: " + ", ".join(f"{e}: {p:.3f}" for e, p in zip(ETAS, holm(np.array(ps)))))

print("\n=== A2: observed coverage vs binomial prediction (eta > 0), mean over folds then data sets")
cv = km[km.noise_eta > 0].groupby(["noise_eta", "k", "dataset"])[["cov_obs", "cov_bin"]].mean()
print("  mean |obs - bin| over (data set, eta, k): {:.4f}".format((cv.cov_obs - cv.cov_bin).abs().mean()))
g = cv.groupby(level=[0, 1]).mean()
for e in ETAS[1:]:
    print(f"  eta={e}: " + "  ".join(f"k={k} {g.loc[(e, k), 'cov_obs']:.3f}/{g.loc[(e, k), 'cov_bin']:.3f}" for k in KS))

print("\n=== A3: Spearman between coverage gain [Cov_obs(5) - Cov_obs(1)] and Delta_5, cells (data set, eta > 0)")
c5 = cv.xs(5, level="k").cov_obs; c1 = cv.xs(1, level="k").cov_obs
dc = (c5 - c1); da = pd.concat({e: acc[5].loc[e] - acc[1].loc[e] for e in ETAS[1:]}, names=["noise_eta", "dataset"])
dc = dc.reindex(da.index)
r = spearmanr(dc.values, da.values); print(f"  rho={r.statistic:.3f}, p={r.pvalue:.4f}, n={len(da)} -> {'A3 holds' if (r.statistic > 0 and r.pvalue < 0.05) else 'A3 does not hold'}")

print("\n=== Specificity: reduct size difference k=5 minus k=1 vs Delta_5, cells (data set, eta > 0)")
sz = {k: dmean(km[km.k == k], "n_features_reduced") for k in KS}
ds_ = pd.concat({e: sz[5].loc[e] - sz[1].loc[e] for e in ETAS[1:]}, names=["noise_eta", "dataset"]).reindex(da.index)
r = spearmanr(ds_.values, da.values); print(f"  rho={r.statistic:.3f}, p={r.pvalue:.4f}")
print("  mean reduct size by eta: " + "; ".join(f"{e}: " + ", ".join(f"k{k} {sz[k].loc[e].mean():.1f}" for k in KS) for e in ETAS))

print("\n=== Report only: SVM Delta_5 and Delta_khat (points)")
sv = {k: dmean(km[km.k == k], "acc_svm_rbf") for k in KS}; svh = dmean(kh, "acc_svm_rbf")
print("  " + "  ".join(f"eta={e}: {100 * (sv[5].loc[e] - sv[1].loc[e]).mean():+.2f} / {100 * (svh.loc[e] - sv[1].loc[e]).mean():+.2f}" for e in ETAS))
print("  k-hat counts:", km[km.k == 1].groupby("noise_eta").k_hat.value_counts().sort_index().to_dict())
print("  selection time (s) by k:", km.groupby("k").fit_s.mean().round(2).to_dict())
