"""Tai lap XinYang2022 (NIAR) — neighborhood-based probabilistic rough set, chen/xoa object.

Nguon: Xin Yang et al., "A unified incremental updating framework of attribute reduction
for two-dimensionally time-evolving data", Inf. Sci. 601 (2022) 287-305.
Cai dat Def 1-3, Def 10 (Q), Alg 1 (NIAR). Chi object insert/delete (ΔC=∅), Euclidean,
min-max [0,1]. Tham so: r (ban kinh), alpha (nguong POS). beta khong can cho Q.
Incremental (Thm 1/2) — them sau.
"""
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.preprocessing import MinMaxScaler


def approx_quality(Xsub, y, r, alpha):
    """Q = |POS|/|U|, POS = {x_i : max_j P(δ(x_i)|D_j) >= alpha}. B=∅ -> granule=U."""
    n = Xsub.shape[0]
    if Xsub.shape[1] == 0:
        D = np.zeros((n, n))
    else:
        D = cdist(Xsub, Xsub)
    nb = D <= r
    classes = np.unique(y)
    gsize = nb.sum(axis=1)                          # |δ(x_i)|
    npos = 0
    for i in range(n):
        gi = gsize[i]
        if gi == 0:
            continue
        best = max(np.sum(nb[i] & (y == c)) for c in classes) / gi
        if best >= alpha - 1e-12:
            npos += 1
    return npos / n


def niar_reduct(Xs, y, r, alpha, round_dp=None):
    """Alg 1 (NIAR): core (Q doi khi bo feature) + forward greedy toi khi Q_red >= Q_C.
    round_dp: if set, quantise Q before core/greedy comparisons."""
    def Q(cols):
        q = approx_quality(Xs[:, cols] if cols else Xs[:, []], y, r, alpha)
        return round(q, round_dp) if round_dp is not None else q

    n_features = Xs.shape[1]
    allf = list(range(n_features))
    Q_full = Q(allf)        # Q_C

    red = []
    for i in allf:                                  # core: bo i lam Q khac Q_C
        rest = [f for f in allf if f != i]
        if abs(Q(rest) - Q_full) > (0 if round_dp is not None else 1e-12):
            red.append(i)

    remaining = [f for f in allf if f not in red]
    while remaining and Q(red) < Q_full - (0 if round_dp is not None else 1e-12):
        best_f, best_Q = None, -1.0
        for f in remaining:
            q = Q(red + [f])
            if q > best_Q:
                best_Q, best_f = q, f
        red.append(best_f); remaining.remove(best_f)

    if not red:
        red = [0]
    return red


class XinYangQMaintainer:
    """Duy trì Q=|POS|/|U| (B co dinh) duoi chen/xoa 1 object — Thm 1/2 (object, ΔC=∅).
    Cung dem granule (g_i, a[i,j]) nhu Shu; chi khac readout: Q thay vi entropy."""
    def __init__(self, XB, y, ids, r, alpha):
        self.r = r; self.alpha = alpha
        self.X = XB.astype(float).copy()
        self.y = np.asarray(y).copy()
        self.ids = list(ids)
        self.pos = {i: p for p, i in enumerate(self.ids)}
        self.classes = list(np.unique(self.y))
        self.cidx = {c: j for j, c in enumerate(self.classes)}
        nb = cdist(self.X, self.X) <= self.r
        self.g = nb.sum(axis=1).astype(float)
        self.a = np.zeros((len(self.ids), len(self.classes)))
        for j, c in enumerate(self.classes):
            self.a[:, j] = nb[:, self.y == c].sum(axis=1)

    def quality(self):
        n = len(self.ids)
        if n == 0:
            return 0.0
        g = self.g.copy(); g[g == 0] = 1
        conf = self.a.max(axis=1) / g                 # max_j P(δ|D_j)
        return int(np.sum((self.g > 0) & (conf >= self.alpha - 1e-12))) / n

    def insert(self, x_new, y_new, id_new):
        d = cdist(x_new[None, :], self.X)[0]
        within = d <= self.r
        j_new = self.cidx[y_new]
        self.g[within] += 1; self.a[within, j_new] += 1
        g_new = int(within.sum()) + 1
        a_new = np.array([int(np.sum(within & (self.y == c))) for c in self.classes], float)
        a_new[j_new] += 1
        self.X = np.vstack([self.X, x_new[None, :]]); self.y = np.append(self.y, y_new)
        self.ids.append(int(id_new)); self.pos = {i: p for p, i in enumerate(self.ids)}
        self.g = np.append(self.g, g_new); self.a = np.vstack([self.a, a_new])

    def delete(self, id_del):
        p = self.pos[id_del]; j_del = self.cidx[self.y[p]]
        within = cdist(self.X[p][None, :], self.X)[0] <= self.r
        within[p] = False
        self.g[within] -= 1; self.a[within, j_del] -= 1
        keep = [q for q in range(len(self.ids)) if q != p]
        self.X = self.X[keep]; self.y = self.y[keep]
        self.g = self.g[keep]; self.a = self.a[keep]
        self.ids = [self.ids[q] for q in keep]
        self.pos = {i: pp for pp, i in enumerate(self.ids)}


def make_xinyang_reduct_fn(r=0.2, alpha=1.0, round_dp=None):
    def reduct_fn(X_train, y_train):
        scaler = MinMaxScaler().fit(X_train)
        Xs = scaler.transform(X_train)
        sel = niar_reduct(Xs, np.asarray(y_train), r, alpha, round_dp=round_dp)

        def transform_fn(X_test):
            return scaler.transform(X_test)[:, sel]
        return Xs[:, sel], transform_fn, sel
    return reduct_fn
