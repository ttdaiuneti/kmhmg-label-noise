"""Statistics of the main comparison. Inputs (this folder): final_kmhmg.csv, nested_tuned.csv (Wang2023 = WKNRS, Shu2020 = GEFS, Yang2022 = NIAR), aknrs_final.csv."""
import os, numpy as np, pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare, rankdata, studentized_range
HERE = os.path.dirname(os.path.abspath(__file__)); PILOT = os.path.join(HERE, "..", "src")
K = ["dataset", "seed", "fold", "noise_eta"]
fin = pd.read_csv(os.path.join(HERE, "final_kmhmg.csv")); assert len(fin) == 720
tun = pd.read_csv(os.path.join(HERE, "nested_tuned.csv"))
tun["method"] = tun.method.map({"wknrs": "Wang2023", "shu": "Shu2020", "xinyang": "Yang2022"})
ak = pd.read_csv(os.path.join(HERE, "aknrs_final.csv")); ak["method"] = "S-AKNRS"
cols = K + ["method", "acc_3nn", "acc_svm_rbf", "n_features_reduced", "fit_s"]
fin["method"] = fin.method.map({"kMHMG_halfgain": "k-MHMG", "kMHMG_k1": "k-MHMG (k=1)"})
allr = pd.concat([fin[cols], tun[cols], ak[cols]], ignore_index=True)
assert allr.groupby("method").size().eq(360).all(), allr.groupby("method").size()
allr.to_csv(os.path.join(HERE, "final_all_methods_folds.csv"), index=False)
M = ["k-MHMG", "Wang2023", "Shu2020", "Yang2022", "S-AKNRS"]; OPP = M[1:]


def holm(ps):
    o = np.argsort(ps); r = 0; a = np.empty(len(ps))
    for i, j in enumerate(o): r = max(r, (len(ps) - i) * ps[j]); a[j] = min(1, r)
    return a


for metric in ("acc_3nn", "acc_svm_rbf"):
    for eta in (0.0, 0.2):
        t = allr[allr.noise_eta == eta].groupby(["dataset", "method"])[metric].mean().unstack()
        sd = allr[allr.noise_eta == eta].groupby(["dataset", "method"])[metric].std().unstack()
        print(f"\n=== {metric}, eta={eta}: mean over 12 datasets (fold std averaged)")
        print("  " + "  ".join(f"{m} {t[m].mean():.4f}±{sd[m].mean():.3f}" for m in M + ["k-MHMG (k=1)"]))
        fr = friedmanchisquare(*[t[m] for m in M]); rk = pd.DataFrame([rankdata(-r) for r in t[M].values], columns=M).mean()
        cd = studentized_range.ppf(0.95, len(M), np.inf) / np.sqrt(2) * np.sqrt(len(M) * (len(M) + 1) / (6 * len(t)))
        print(f"  Friedman chi2={fr.statistic:.2f} p={fr.pvalue:.4f}; mean ranks " + ", ".join(f"{m} {rk[m]:.2f}" for m in M) + f"; CD={cd:.2f}")
        ps = []; rows = []
        for o in OPP:
            d = t["k-MHMG"] - t[o]; ps.append(wilcoxon(d).pvalue if (d != 0).any() else 1.0)
            rows.append((o, d.median(), (d > 0).sum(), (d < 0).sum(), t["k-MHMG"].mean() - t[o].mean()))
        for (o, med, w, l, md), p in zip(rows, holm(np.array(ps))):
            k1 = "" if metric != "acc_3nn" else ("  K1 ok" if med >= -0.01 and not (p < 0.05 and md < 0) else "  K1 FAIL")
            print(f"  vs {o:9s}: median {med:+.4f}, mean {md:+.4f}, W/L {w}/{l}, Holm {p:.4f}{k1}")
        if metric == "acc_3nn":
            print(t[M + ["k-MHMG (k=1)"]].round(4).to_string())
# K2 reduct size at eta=0.2
r = allr[allr.noise_eta == 0.2].groupby(["dataset", "method"]).n_features_reduced.mean().unstack()
print("\n=== reduct size, eta=0.2 (mean per dataset)"); print(r[M + ["k-MHMG (k=1)"]].round(1).to_string())
for o in OPP:
    ratio = (r["k-MHMG"] / r[o]).median(); print(f"  K2 median size ratio k-MHMG/{o}: {ratio:.3f} -> {'ok' if ratio <= 1 else 'FAIL'}")
r0 = allr[allr.noise_eta == 0.0].groupby(["dataset", "method"]).n_features_reduced.mean().unstack()
print("  [report] eta=0 mean sizes: " + ", ".join(f"{m} {r0[m].mean():.1f}" for m in M))
# K3 k effect
for eta in (0.0, 0.2):
    t = allr[allr.noise_eta == eta].groupby(["dataset", "method"]).acc_3nn.mean().unstack(); d = t["k-MHMG"] - t["k-MHMG (k=1)"]
    print(f"  K3 eta={eta}: k-hat {t['k-MHMG'].mean():.4f} vs k=1 {t['k-MHMG (k=1)'].mean():.4f}, W/L {(d>0).sum()}/{(d<0).sum()}, p {wilcoxon(d).pvalue:.4f}")
print("  k-hat counts:", fin[fin.method == "k-MHMG"].groupby("noise_eta").k.value_counts().sort_index().to_dict())
ft = allr.groupby(["method", "noise_eta"]).fit_s.agg(["mean", "std"]).round(3); print("\n[report] selection time (s):"); print(ft.to_string())
