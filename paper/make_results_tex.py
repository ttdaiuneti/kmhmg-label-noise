"""Generate every number and table of Section 5 from raw results. Do not edit the outputs by hand.
Inputs: ../experiments/final_all_methods_folds.csv (all methods, per fold), ../experiments/final_kmhmg.csv
(k-hat per fold), ../experiments/time_halfgain.csv, ../theory/flip_bracket_check.csv, dataset loader.
Outputs: generated/numbers.tex (macros), generated/tab_*.tex."""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare, rankdata, studentized_range

HERE = os.path.dirname(os.path.abspath(__file__)); EXP = os.path.join(HERE, "..", "experiments")
GEN = os.path.join(HERE, "generated"); os.makedirs(GEN, exist_ok=True)
PILOT = os.path.join(HERE, "..", "src"); sys.path.insert(0, PILOT)

allr = pd.read_csv(os.path.join(EXP, "final_all_methods_folds.csv"))
fin = pd.read_csv(os.path.join(EXP, "final_kmhmg.csv"))
th = pd.read_csv(os.path.join(EXP, "time_halfgain.csv"))
fb = pd.read_csv(os.path.join(HERE, "..", "theory", "flip_bracket_check.csv"))
M = ["k-MHMG", "Wang2023", "Shu2020", "Yang2022", "S-AKNRS"]; OPP = M[1:]
HEAD = {"k-MHMG": "$k$-MHMG", "Wang2023": "WKNRS", "Shu2020": "GEFS", "Yang2022": "NIAR", "S-AKNRS": "S-AKNRS",
        "k-MHMG (k=1)": "$k{=}1$"}
DSN = {"arrhythmia": "Arrhythmia", "dermatology": "Dermatology", "diabetes": "Diabetes", "heart-statlog": "Heart",
       "ionosphere": "Ionosphere", "med-wpbc": "WPBC", "musk": "Musk", "parkinsons": "Parkinsons", "sonar": "Sonar",
       "urban": "Urban", "wdbc": "WDBC", "wine": "Wine"}
DS = sorted(allr.dataset.unique(), key=lambda d: DSN[d])
assert len(DS) == 12 and allr.groupby("method").size().eq(360).all()
mac = []


def m_(name, val):
    mac.append(f"\\newcommand{{\\{name}}}{{{val}}}")


def holm(ps):
    o = np.argsort(ps); r = 0; a = np.empty(len(ps))
    for i, j in enumerate(o): r = max(r, (len(ps) - i) * ps[j]); a[j] = min(1, r)
    return a


def pct(x): return f"{100 * x:.2f}"


def tab_metric(metric, eta, label, caption):
    sub = allr[allr.noise_eta == eta]
    mu = sub.groupby(["dataset", "method"])[metric].mean().unstack().loc[DS]
    sd = sub.groupby(["dataset", "method"])[metric].std().unstack().loc[DS]
    ranks = pd.DataFrame([rankdata(-r) for r in mu[M].round(6).values], columns=M, index=DS)
    L = ["\\begin{table}[pos=htbp]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
         "\\small", "\\begin{tabular}{l" + "c" * len(M) + "}", "\\toprule",
         "Data set & " + " & ".join(HEAD[x] for x in M) + "\\\\", "\\midrule"]
    for d in DS:
        best = mu.loc[d, M].round(4).max(); cells = []
        for x in M:
            s = f"{pct(mu.loc[d, x])}$\\pm${100 * sd.loc[d, x]:.2f}"
            cells.append(f"\\textbf{{{s}}}" if round(mu.loc[d, x], 4) == best else s)
        L.append(f"{DSN[d]} & " + " & ".join(cells) + "\\\\")
    L.append("\\midrule")
    avg = mu[M].mean(); bavg = avg.round(4).max()
    L.append("Average & " + " & ".join((f"\\textbf{{{pct(avg[x])}}}" if round(avg[x], 4) == bavg else pct(avg[x])) for x in M) + "\\\\")
    L.append("Avg.\\ rank & " + " & ".join(f"{ranks[x].mean():.2f}" for x in M) + "\\\\")
    wdl = []
    for x in M:
        if x == "k-MHMG": wdl.append("--"); continue
        d = (mu["k-MHMG"] - mu[x]).round(4)
        wdl.append(f"{(d > 0).sum()}/{(d == 0).sum()}/{(d < 0).sum()}")
    L.append("W/D/L & " + " & ".join(wdl) + "\\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    open(os.path.join(GEN, f"{label.replace(':', '_')}.tex"), "w").write("\n".join(L) + "\n")
    return mu, ranks


def stats(metric, eta, tag):
    mu = allr[allr.noise_eta == eta].groupby(["dataset", "method"])[metric].mean().unstack().loc[DS]
    fr = friedmanchisquare(*[mu[x] for x in M])
    cd = studentized_range.ppf(0.95, len(M), np.inf) / np.sqrt(2) * np.sqrt(len(M) * (len(M) + 1) / (6 * len(DS)))
    m_(f"Fr{tag}P", f"{fr.pvalue:.2f}" if fr.pvalue >= 0.01 else f"{fr.pvalue:.4f}"); m_(f"Fr{tag}Chi", f"{fr.statistic:.2f}")
    if not any(x.startswith("\\newcommand{\\CDvalue}") for x in mac): m_("CDvalue", f"{cd:.2f}")
    ps, meds = [], []
    for o in OPP:
        d = mu["k-MHMG"] - mu[o]; ps.append(wilcoxon(d).pvalue); meds.append(d.median())
    hp = holm(np.array(ps))
    for o, p, md in zip(OPP, hp, meds):
        key = {"Wang2023": "Wang", "Shu2020": "Shu", "Yang2022": "Yang", "S-AKNRS": "Akn"}[o]
        m_(f"Holm{tag}{key}", f"{p:.2f}" if p >= 0.01 else f"{p:.3f}")
        m_(f"Med{tag}{key}", f"{100 * md:+.2f}".replace("+", "$+$").replace("-", "$-$"))
    m_(f"MinHolm{tag}", f"{hp.min():.2f}" if hp.min() >= 0.01 else f"{hp.min():.3f}")
    return mu


# dataset table
import run_static_kcv as K, run_static_12 as R12  # noqa: E402
sys.path.insert(0, EXP); import heart_onehot; heart_onehot.install()  # Heart with one-hot nominal attributes (PREREG_review_fixes)
R12._patch(); K.datasets.DATA_DIR = K.DATA
L = ["\\begin{table}[pos=htbp]", "\\centering", "\\caption{Data sets.}", "\\label{tab:datasets}", "\\small",
     "\\begin{tabular}{lrrr}", "\\toprule", "Data set & Objects & Attributes & Classes\\\\", "\\midrule"]
for d in DS:
    X, y = K.datasets.load(d)[:2]
    L.append(f"{DSN[d]} & {X.shape[0]} & {X.shape[1]} & {len(np.unique(y))}\\\\")
L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
open(os.path.join(GEN, "tab_datasets.tex"), "w").write("\n".join(L) + "\n")

# accuracy tables and statistics
for metric, mt in (("acc_3nn", "Knn"), ("acc_svm_rbf", "Svm")):
    for eta, et in ((0.0, "Clean"), (0.2, "Noisy")):
        lab = f"tab:{mt.lower()}_{et.lower()}"
        cap = (f"{'3-NN' if mt == 'Knn' else 'SVM'} accuracy (\\%, mean $\\pm$ standard deviation over 15 folds) "
               f"{'with clean training labels' if eta == 0 else 'with 20\\% of the training labels flipped'}. "
               "Best value per row in bold; W/D/L counts the data sets where $k$-MHMG is better, equal or worse.")
        mu, rk = tab_metric(metric, eta, lab, cap)
        stats(metric, eta, mt + et)
        for x in M + ["k-MHMG (k=1)"]:
            key = {"k-MHMG": "Kmhmg", "Wang2023": "Wang", "Shu2020": "Shu", "Yang2022": "Yang", "S-AKNRS": "Akn",
                   "k-MHMG (k=1)": "KOne"}[x]
            v = allr[(allr.noise_eta == eta) & (allr.method == x)].groupby("dataset")[metric].mean().mean()
            m_(f"Acc{mt}{et}{key}", pct(v))
            if x in M: m_(f"Rank{mt}{et}{key}", f"{rk[x].mean():.2f}")

# reduct size
for eta, et in ((0.0, "Clean"), (0.2, "Noisy")):
    sz = allr[allr.noise_eta == eta].groupby(["dataset", "method"]).n_features_reduced.mean().unstack().loc[DS]
    for x in M + ["k-MHMG (k=1)"]:
        key = {"k-MHMG": "Kmhmg", "Wang2023": "Wang", "Shu2020": "Shu", "Yang2022": "Yang", "S-AKNRS": "Akn",
               "k-MHMG (k=1)": "KOne"}[x]
        m_(f"Size{et}{key}", f"{sz[x].mean():.1f}")
    for o in OPP:
        key = {"Wang2023": "Wang", "Shu2020": "Shu", "Yang2022": "Yang", "S-AKNRS": "Akn"}[o]
        m_(f"Ratio{et}{key}", f"{(sz['k-MHMG'] / sz[o]).median():.2f}")
        m_(f"SmallerCount{et}{key}", f"{int((sz['k-MHMG'] < sz[o]).sum())}")
szc = allr[allr.noise_eta == 0.0].groupby(["dataset", "method"]).n_features_reduced.mean().unstack().loc[DS]
szn = allr[allr.noise_eta == 0.2].groupby(["dataset", "method"]).n_features_reduced.mean().unstack().loc[DS]
L = ["\\begin{table}[pos=htbp]", "\\centering",
     "\\caption{Mean reduct size over 15 folds, with clean labels and with 20\\% of the labels flipped. Smallest value per row and setting in bold.}",
     "\\label{tab:size}", "\\footnotesize\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{l" + "c" * len(M) + "c" + "c" * len(M) + "}", "\\toprule",
     " & \\multicolumn{%d}{c}{Clean labels} && \\multicolumn{%d}{c}{20\\%% flipped}\\\\" % (len(M), len(M)),
     "\\cmidrule{2-%d}\\cmidrule{%d-%d}" % (len(M) + 1, len(M) + 3, 2 * len(M) + 2),
     "Data set & " + " & ".join(HEAD[x] for x in M) + " && " + " & ".join(HEAD[x] for x in M) + "\\\\", "\\midrule"]


def cells(row):
    b = row[M].round(1).min()
    return [(f"\\textbf{{{row[x]:.1f}}}" if round(row[x], 1) == b else f"{row[x]:.1f}") for x in M]


for d in DS:
    L.append(f"{DSN[d]} & " + " & ".join(cells(szc.loc[d])) + " && " + " & ".join(cells(szn.loc[d])) + "\\\\")
L.append("\\midrule")
L.append("Average & " + " & ".join(cells(szc[M].mean())) + " && " + " & ".join(cells(szn[M].mean())) + "\\\\")
L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
open(os.path.join(GEN, "tab_size.tex"), "w").write("\n".join(L) + "\n")

# effect of k: k-hat vs k=1, k-hat distribution
for eta, et in ((0.0, "Clean"), (0.2, "Noisy")):
    t = allr[allr.noise_eta == eta].groupby(["dataset", "method"]).acc_3nn.mean().unstack().loc[DS]
    d = t["k-MHMG"] - t["k-MHMG (k=1)"]
    m_(f"KhatVsOne{et}W", f"{(d > 0).sum()}"); m_(f"KhatVsOne{et}L", f"{(d < 0).sum()}")
    m_(f"KhatVsOne{et}P", f"{wilcoxon(d).pvalue:.3f}")
    m_(f"KhatVsOne{et}Gain", f"{100 * d.mean():.2f}")
    kc = fin[(fin.method == "kMHMG_halfgain") & (fin.noise_eta == eta)].k.value_counts()
    for k in (1, 2, 3, 5, 7, 10): m_(f"Khat{et}Count{['', 'One', 'Two', 'Three', '', 'Five', '', 'Seven', '', '', 'Ten'][k]}", f"{int(kc.get(k, 0))}")
m_("NFolds", f"{len(fin[(fin.method == 'kMHMG_halfgain') & (fin.noise_eta == 0.2)])}")
# per-dataset k-hat vs k=1 under noise, for the text
t = allr[allr.noise_eta == 0.2].groupby(["dataset", "method"]).acc_3nn.mean().unstack().loc[DS]
dd = (t["k-MHMG"] - t["k-MHMG (k=1)"]).sort_values()
m_("KhatBestGainData", DSN[dd.index[-1]]); m_("KhatBestGain", f"{100 * dd.iloc[-1]:.2f}")

# theory check: coverage of a_i < k
cov = fb.groupby("k").coverage.mean()
for k, nm in ((1, "One"), (2, "Two"), (3, "Three"), (5, "Five"), (7, "Seven"), (10, "Ten")):
    m_(f"Cov{nm}", f"{100 * cov[k]:.1f}")
m_("CovViol", f"{int(fb.viol_upper.sum() + fb.viol_lower.sum())}")
L = ["\\begin{table}[pos=htbp]", "\\centering",
     "\\caption{Share of unflipped training objects (\\%) for which Theorem~\\ref{thm:flipbracket}(ii) applies ($a_i<k$), all attributes, 20\\% of the labels flipped.}",
     "\\label{tab:coverage}", "\\small", "\\begin{tabular}{lcccccc}", "\\toprule",
     "Data set & $k{=}1$ & $k{=}2$ & $k{=}3$ & $k{=}5$ & $k{=}7$ & $k{=}10$\\\\", "\\midrule"]
pv = fb.pivot(index="dataset", columns="k", values="coverage").loc[DS]
for d in DS: L.append(f"{DSN[d]} & " + " & ".join(f"{100 * pv.loc[d, k]:.1f}" for k in (1, 2, 3, 5, 7, 10)) + "\\\\")
L += ["\\midrule", "Average & " + " & ".join(f"{100 * cov[k]:.1f}" for k in (1, 2, 3, 5, 7, 10)) + "\\\\",
      "\\bottomrule", "\\end{tabular}", "\\end{table}"]
open(os.path.join(GEN, "tab_coverage.tex"), "w").write("\n".join(L) + "\n")

# runtime (selection time per run, seconds), both noise levels pooled
ft = allr.groupby(["dataset", "method"]).fit_s.agg(["mean", "std"])
hg = th.groupby("dataset").halfgain_s.agg(["mean", "std"])
L = ["\\begin{table}[pos=htbp]", "\\centering",
     "\\caption{Selection time (s). Rows of data sets: one run (mean $\\pm$ standard deviation over 30 runs), at the selected grid point for the tuned methods and at $\\hat k$ for $k$-MHMG; the last column is the cost of choosing $\\hat k$. Last row: whole selection per fold, including tuning and the choice of $\\hat k$.}",
     "\\label{tab:time}", "\\small", "\\begin{tabular}{l" + "c" * (len(M) + 1) + "}", "\\toprule",
     "Data set & " + " & ".join(HEAD[x] for x in M) + " & Choice of $\\hat k$\\\\", "\\midrule"]
for d in DS:
    L.append(f"{DSN[d]} & " + " & ".join(f"{ft.loc[(d, x), 'mean']:.2f}$\\pm${ft.loc[(d, x), 'std']:.2f}" for x in M)
             + f" & {hg.loc[d, 'mean']:.3f}\\\\")
# whole selection per fold: nested tuning for the tuned methods; choice of k-hat + reducer for k-MHMG; one run for S-AKNRS
nest = pd.read_csv(os.path.join(EXP, "nested_tuned.csv")); tune = nest.groupby("method").tune_s.mean()
whole = {"Wang2023": tune["wknrs"], "Shu2020": tune["shu"], "Yang2022": tune["xinyang"],
         "k-MHMG": allr[allr.method == "k-MHMG"].fit_s.mean() + th.halfgain_s.mean(), "S-AKNRS": allr[allr.method == "S-AKNRS"].fit_s.mean()}
L += ["\\midrule", "Whole selection & " + " & ".join(f"{whole[x]:.2f}" for x in M) + " & \\\\"]
L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
open(os.path.join(GEN, "tab_time.tex"), "w").write("\n".join(L) + "\n")
mt = allr.groupby("method").fit_s.mean()
for x in M:
    key = {"k-MHMG": "Kmhmg", "Wang2023": "Wang", "Shu2020": "Shu", "Yang2022": "Yang", "S-AKNRS": "Akn"}[x]
    m_(f"Time{key}", f"{mt[x]:.2f}")
m_("TimeHalfgainMax", f"{hg['mean'].max():.2f}"); m_("TimeHalfgainMaxData", DSN[hg['mean'].idxmax()])
m_("MinEnemies", open(os.path.join(EXP, "min_enemies.txt")).read().strip())
m_("NData", "12")
# 3-NN: loss from clean to noisy per method (points), spread of the five noisy means, clean gain vs mean of others
t3 = allr.groupby(["noise_eta", "dataset", "method"]).acc_3nn.mean().unstack()
mm = t3.groupby(level=0).mean()
loss = (mm.loc[0.0] - mm.loc[0.2])[M]
m_("LossMin", f"{100 * loss.min():.1f}"); m_("LossMax", f"{100 * loss.max():.1f}")
m_("NoisySpread", f"{100 * (mm.loc[0.2][M].max() - mm.loc[0.2][M].min()):.1f}")
cg = (t3.loc[0.0]["k-MHMG"] - t3.loc[0.0][OPP].mean(axis=1)).sort_values()
top = [DSN[d] for d in cg.index[::-1][:3]]; m_("CleanGainTopData", f"{top[0]}, {top[1]} and {top[2]}")
m_("CleanLossData", " and ".join(DSN[d] for d in cg.index[:2]))
# S-AKNRS fidelity: our implementation vs the 3-NN accuracy reported by Ma et al. (Table 2), in-fold selection, 10-fold
fid = pd.read_csv(os.path.join(EXP, "aknrs_fidelity_check.csv"))
gap = fid.paper - fid.ours
m_("FidGapMin", f"{gap.min():.1f}"); m_("FidGapMax", f"{gap.max():.1f}"); m_("FidNData", f"{len(fid)}")

# ---- noise sweep (PREREG_noise_sweep.md): when does an order above 1 help
from scipy.stats import page_trend_test, spearmanr
sw = pd.read_csv(os.path.join(EXP, "noise_sweep.csv")); ETS = [0.0, 0.1, 0.2, 0.3, 0.4]
kmw = sw[sw.method.str.match(r"^k\d+$")]
def dm(sub, col="acc_3nn"): return sub.groupby(["noise_eta", "dataset"])[col].mean()
A = {k: dm(kmw[kmw.k == k]) for k in (1, 2, 3, 5, 7, 10)}; A["h"] = dm(kmw[kmw.k == kmw.k_hat])
FU = dm(sw[sw.method == "FULL"]); RA = dm(sw[sw.method.str.startswith("RAND")])
cvw = kmw[kmw.noise_eta > 0].groupby(["noise_eta", "k", "dataset"])[["cov_obs", "cov_bin"]].mean()
cg = cvw.groupby(level=[0, 1]).mean()
L = ["\\begin{table}[pos=htbp]", "\\centering",
     "\\caption{Effect of the noise rate $\\eta$. Mean 3-NN accuracy (\\%) over the 12 data sets for $k=1$, $k=5$, the chosen order $\\hat k$ and all attributes; $\\Delta_5$ is the difference between $k=5$ and $k=1$ (points, data sets better/worse). The last two columns give the share of unflipped objects with $a_i<5$, measured and predicted by \\eqref{eq:coverage}.}",
     "\\label{tab:sweep}", "\\small", "\\begin{tabular}{lcccccccc}", "\\toprule",
     "$\\eta$ & $k{=}1$ & $k{=}5$ & $\\hat k$ & All attributes & $\\Delta_5$ & W/L & \\multicolumn{2}{c}{$a_i<5$ (\\%)}\\\\",
     "\\cmidrule{8-9} & & & & & & & measured & predicted\\\\", "\\midrule"]
for e in ETS:
    d = A[5].loc[e] - A[1].loc[e]
    co = f"{100 * cg.loc[(e, 5), 'cov_obs']:.1f} & {100 * cg.loc[(e, 5), 'cov_bin']:.1f}" if e > 0 else "-- & --"
    L.append(f"{e:.1f} & {pct(A[1].loc[e].mean())} & {pct(A[5].loc[e].mean())} & {pct(A['h'].loc[e].mean())} & {pct(FU.loc[e].mean())} & "
             f"{100 * d.mean():+.2f} & {(d > 0).sum()}/{(d < 0).sum()} & {co}\\\\".replace("+", "$+$").replace("& -0", "& $-$0").replace("& -1", "& $-$1"))
L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
open(os.path.join(GEN, "tab_sweep.tex"), "w").write("\n".join(L) + "\n")
for k, nm in ((5, "Five"), ("h", "Hat")):
    Mx = np.array([[A[k].loc[e, d] - A[1].loc[e, d] for e in ETS] for d in sorted(A[1].loc[0.0].index)])
    m_(f"PageP{nm}", f"{page_trend_test(Mx).pvalue:.2f}")
D5 = {e: 100 * (A[5].loc[e] - A[1].loc[e]).mean() for e in ETS}
m_("SweepDeltaZero", f"{D5[0.0]:.2f}".replace("-", "$-$")); m_("SweepDeltaMin", f"{min(D5[e] for e in ETS[1:]):.2f}"); m_("SweepDeltaMax", f"{max(D5[e] for e in ETS[1:]):.2f}")
m_("CovAbsDiff", f"{(cvw.cov_obs - cvw.cov_bin).abs().mean():.3f}")
c5 = cvw.xs(5, level="k").cov_obs; c1 = cvw.xs(1, level="k").cov_obs
da = pd.concat({e: A[5].loc[e] - A[1].loc[e] for e in ETS[1:]}, names=["noise_eta", "dataset"])
r = spearmanr((c5 - c1).reindex(da.index).values, da.values); m_("CovGainRho", f"{r.statistic:.2f}".replace("-", "$-$")); m_("CovGainP", f"{r.pvalue:.2f}")
S = {k: dm(kmw[kmw.k == k], "n_features_reduced") for k in (1, 5)}
ds_ = pd.concat({e: S[5].loc[e] - S[1].loc[e] for e in ETS[1:]}, names=["noise_eta", "dataset"]).reindex(da.index)
r = spearmanr(ds_.values, da.values); m_("SizeGainRho", f"{r.statistic:.2f}"); m_("SizeGainP", "0.001" if r.pvalue < 0.001 else f"{r.pvalue:.3f}")
m_("NCells", f"{len(da)}")
m_("FullNoisy", pct(FU.loc[0.2].mean())); m_("FullClean", pct(FU.loc[0.0].mean()))
m_("PosCtrlMin", f"{100 * min((A[1].loc[e] - RA.loc[e]).mean() for e in ETS):.1f}")
m_("CovBinFiveTwo", f"{100 * cg.loc[(0.2, 5), 'cov_bin']:.1f}")

# minimality pass iterations (experiments/count_minimality.py; reducts re-derived and matched to the final run)
mi = pd.read_csv(os.path.join(EXP, "minimality_iterations.csv")); assert mi.match.all() and len(mi) == 720
m_("MinIterMax", f"{int(mi.min_iterations.max())}"); m_("MinIterMaxData", DSN[mi.loc[mi.min_iterations.idxmax(), "dataset"]])
m_("MinIterMaxM", f"{int(mi.loc[mi.min_iterations.idxmax(), 'm'])}")
m_("MinIterMedian", f"{mi.min_iterations.median():.0f}"); m_("MinChangedRuns", f"{int(((mi.removals + mi.additions) > 0).sum())}")
m_("MinRuns", f"{len(mi)}")

open(os.path.join(GEN, "numbers.tex"), "w").write("% generated by make_results_tex.py; do not edit\n" + "\n".join(mac) + "\n")
print(len(mac), "macros")
