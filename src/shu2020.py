"""Tai lap Shu2020 (IFSS) — neighborhood-entropy feature selection, chen+xoa object.

Nguon: Wenhao Shu, Wenbin Qian, Yonghong Xie, "Incremental feature selection for
dynamic hybrid data using neighborhood rough set", KBS 194 (2020) 105516.
Cai dat DUNG cong thuc (Def 1,3; Alg 1 GEFS). Chi phan NUMERICAL (bo categorical/missing
cua bai goc — 12 UCI cua ta toan so). log2 (base khong doi argmax reduct).

Ngoai pham vi P1: dung nguong delta TOAN CUC (tham so) — day chinh la diem k-MHMG hon
(parameter-free). Incremental entropy (Thm 2/3) them sau khi GEFS sanity-check xong.
"""
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.preprocessing import MinMaxScaler


def neighborhood_entropy(Xsub, y, delta):
    """Returns |U| * H_U(D|B), where H_U(D|B) = -(1/|U|) Σ_i Σ_j (|δ(x_i)∩Y_j|/|U|) log2(|δ(x_i)∩Y_j|/|δ(x_i)|).
    The constant factor |U| does not change the greedy order; on all 270 tuned static folds the
    reduct is identical with and without it (reviews/shu_factor_check.py, 2026-12-16).
    δ(x_i) = {y: dist ≤ delta} (gom chinh no). Quy uoc 0·log0 = 0."""
    n = Xsub.shape[0]
    if Xsub.shape[1] == 0:
        # B=∅: moi khoang cach = 0 -> granule = toan U -> entropy CUC DAI (khong phai 0)
        D = np.zeros((n, n))
    else:
        D = cdist(Xsub, Xsub)
    nb = D <= delta                                  # n x n boolean: granule membership
    classes = np.unique(y)
    H = 0.0
    for i in range(n):
        gi = nb[i]
        gsize = gi.sum()
        if gsize == 0:
            continue
        for c in classes:
            inter = np.sum(gi & (y == c))
            if inter > 0:
                H -= (inter / n) * np.log2(inter / gsize)
    return H


def gefs_reduct(Xs, y, delta, round_dp=None):
    """Alg 1 (GEFS): core (Steps 3-6) + forward greedy (Steps 7-11).
    round_dp: if set, quantise H_U(D|B) before core/greedy comparisons."""
    def H(cols):
        h = neighborhood_entropy(Xs[:, cols] if cols else Xs[:, []], y, delta)
        return round(h, round_dp) if round_dp is not None else h

    n_features = Xs.shape[1]
    allf = list(range(n_features))
    H_full = H(allf)      # H_U(D|C)

    # core: feature ma bo khoi C lam entropy TANG (indispensable)
    red = []
    for i in allf:
        rest = [f for f in allf if f != i]
        if H(rest) - H_full > (0 if round_dp is not None else 1e-12):
            red.append(i)

    # forward greedy: them feature giam entropy nhieu nhat toi khi = H_full
    remaining = [f for f in allf if f not in red]
    tol = 0.0 if round_dp is not None else 1e-9
    while remaining and H(red) - H_full > tol:
        best_f, best_H = None, np.inf
        for f in remaining:
            h = H(red + [f])
            if h < best_H:
                best_H, best_f = h, f
        red.append(best_f); remaining.remove(best_f)

    if not red:
        red = [0]
    return red


class ShuEntropyMaintainer:
    """Duy trì H_U(D|B) (B co dinh) duoi chen/xoa 1 object — Thm 2/3.
    Giu dem granule g_i=|δ(x_i)|, a[i,j]=|δ(x_i)∩Y_j|. Moi op: 1 luot dist O(n·d)
    + cap nhat dem, roi entropy tu dem O(n·c) — tranh recompute ma tran O(n²·d)."""
    def __init__(self, XB, y, ids, delta):
        self.d = delta
        self.X = XB.astype(float).copy()
        self.y = np.asarray(y).copy()
        self.ids = list(ids)
        self.pos = {i: p for p, i in enumerate(self.ids)}
        self.classes = list(np.unique(self.y))
        self.cidx = {c: j for j, c in enumerate(self.classes)}
        D = cdist(self.X, self.X)
        nb = D <= self.d
        self.g = nb.sum(axis=1).astype(float)
        self.a = np.zeros((len(self.ids), len(self.classes)))
        for j, c in enumerate(self.classes):
            self.a[:, j] = nb[:, self.y == c].sum(axis=1)

    def entropy(self):
        n = len(self.ids)
        if n == 0:
            return 0.0
        H = 0.0
        for i in range(n):
            gi = self.g[i]
            if gi <= 0:
                continue
            row = self.a[i]
            nz = row[row > 0]
            H -= np.sum((nz / n) * np.log2(nz / gi))
        return H

    def insert(self, x_new, y_new, id_new):
        d = cdist(x_new[None, :], self.X)[0]          # O(n·d)
        within = d <= self.d
        j_new = self.cidx[y_new]
        self.g[within] += 1
        self.a[within, j_new] += 1
        # dem cho x_new (gom chinh no: dist 0 <= delta)
        g_new = int(within.sum()) + 1
        a_new = np.zeros(len(self.classes))
        for j, c in enumerate(self.classes):
            a_new[j] = int(np.sum(within & (self.y == c)))
        a_new[j_new] += 1                              # chinh no
        self.X = np.vstack([self.X, x_new[None, :]])
        self.y = np.append(self.y, y_new)
        self.ids.append(int(id_new)); self.pos = {i: p for p, i in enumerate(self.ids)}
        self.g = np.append(self.g, g_new)
        self.a = np.vstack([self.a, a_new])

    def delete(self, id_del):
        p = self.pos[id_del]; y_del = self.y[p]; j_del = self.cidx[y_del]
        d = cdist(self.X[p][None, :], self.X)[0]
        within = d <= self.d
        within[p] = False                              # khong tu tru chinh no o buoc chung
        self.g[within] -= 1
        self.a[within, j_del] -= 1
        keep = [q for q in range(len(self.ids)) if q != p]
        self.X = self.X[keep]; self.y = self.y[keep]
        self.g = self.g[keep]; self.a = self.a[keep]
        self.ids = [self.ids[q] for q in keep]
        self.pos = {i: pp for pp, i in enumerate(self.ids)}


def make_shu2020_reduct_fn(delta=0.2, round_dp=None):
    """reduct_fn tuong thich protocol.py (GEFS tinh, dung cho so accuracy)."""
    def reduct_fn(X_train, y_train):
        scaler = MinMaxScaler().fit(X_train)
        Xs = scaler.transform(X_train)
        sel = gefs_reduct(Xs, np.asarray(y_train), delta, round_dp=round_dp)

        def transform_fn(X_test):
            return scaler.transform(X_test)[:, sel]
        return Xs[:, sel], transform_fn, sel
    return reduct_fn
