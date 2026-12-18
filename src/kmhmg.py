"""k-MHMG batch reducer (D2 pilot).

Tong quat MHMG-RS (HMMG_Reducer.MHTG_Reducer) sang k ke thu gan nhat:
- Ban kinh = ke thu gan THU k (thong ke thu tu), k=1 -> MHMG goc.
- Loi dong nhat H^(k): CHI dem ban (cung lop) trong ban kinh -> tai k=1 trung khit
  granule goc (moi diem trong delta deu la ban).
- Energy E_k = sum log2(|H^(k)|+1); K_d = sum_c m_c log2(m_c+1) (nhu ban goc);
  gamma_k = E_k / K_d.
- Forward-greedy, real-valued gamma (no 2-decimal quantisation). Stop when no
  unused attribute strictly raises gamma_k --- Algorithm 1 / condition (S).
  The published batch MHMG-RS code rounded gamma to 2 d.p.; that is a hidden
  tolerance of ~0.005 and is NOT used here.

Tra ve reduct_fn tuong thich research-commons/eval_harness/protocol.py:
    reduct_fn(X_train, y_train) -> (X_train_reduced, transform_fn, selected_indices)
Scaler MinMax fit tren TRAIN (leakage-free), transform_fn ap dung len test.
"""
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.preprocessing import MinMaxScaler


def _pairwise(X):
    return cdist(X, X, metric="euclidean")


def _gamma_k(Xsub, y, K_d, k):
    """gamma_k tren mot tap thuoc tinh (Xsub da chuan hoa)."""
    n = Xsub.shape[0]
    if Xsub.shape[1] == 0 or K_d == 0:
        return 0.0
    D = _pairwise(Xsub)
    core = np.empty(n)
    for i in range(n):
        enemy = y != y[i]
        ed = D[i][enemy]
        if len(ed) >= k:
            delta = np.partition(ed, k - 1)[k - 1]   # ke thu gan thu k (0-based k-1)
        else:
            delta = np.inf                            # < k ke thu -> quy uoc inf
        friend_in = (D[i] < delta) & (y == y[i])      # LOI thuan: chi dem ban
        core[i] = np.sum(friend_in)
    E_k = np.sum(np.log2(core + 1.0))
    return E_k / K_d


def _delta_gap(ed_sorted, rho, k_max):
    """Chon ban kinh per-object bang KHE HO trong day khoang cach ke thu da sap.
    Tra ve (delta, k_i). Neu ke thu dan dau cum bat thuong sat nhau (nhieu/va cham),
    co khe e[j]/e[j-1] > rho -> nhay ban kinh qua cum, k_i=j+1. Khong co khe -> k_i=1
    (= MHMG thuan). e[j-1]=0 (zero-margin) + e[j]>0 cung tinh la khe (cuu suy bien)."""
    M = len(ed_sorted)
    if M == 0:
        return np.inf, 1
    cap = min(k_max, M)
    for j in range(1, cap):
        if ed_sorted[j] > rho * ed_sorted[j - 1] + 1e-12:
            return ed_sorted[j], j + 1          # skip j ke thu dan dau
    return ed_sorted[0], 1                        # khong khe -> k=1


def _gamma_auto(Xsub, y, K_d, rho, k_max, return_kbar=False):
    n = Xsub.shape[0]
    if Xsub.shape[1] == 0 or K_d == 0:
        return (0.0, 0.0) if return_kbar else 0.0
    D = _pairwise(Xsub)
    core = np.empty(n)
    ks = np.empty(n)
    for i in range(n):
        enemy = y != y[i]
        ed = np.sort(D[i][enemy])
        delta, k_i = _delta_gap(ed, rho, k_max)
        ks[i] = k_i
        core[i] = np.sum((D[i] < delta) & (y == y[i]))
    E_k = np.sum(np.log2(core + 1.0))
    g = E_k / K_d
    return (g, float(np.mean(ks))) if return_kbar else g


def make_kmhmg_auto_reduct_fn(rho=2.0, k_max=7):
    """k-MHMG auto per-object: k_i chon bang khe ho (rho scale-free), k=1 khi sach."""
    def reduct_fn(X_train, y_train):
        scaler = MinMaxScaler().fit(X_train)
        Xs = scaler.transform(X_train)
        y = np.asarray(y_train)
        n_features = Xs.shape[1]
        _, counts = np.unique(y, return_counts=True)
        K_d = float(np.sum(counts * np.log2(counts + 1.0)))

        reduct, gamma_best, remaining = [], 0.0, list(range(n_features))
        while remaining:
            g_local, best_f = -1.0, None
            for f in remaining:
                g = _gamma_auto(Xs[:, reduct + [f]], y, K_d, rho, k_max)
                if g > g_local:
                    g_local, best_f = g, f
            if g_local > gamma_best:
                reduct.append(best_f); remaining.remove(best_f); gamma_best = g_local
            else:
                break
        if not reduct:
            reduct = [0]
        selected = list(reduct)

        def transform_fn(X_test):
            return scaler.transform(X_test)[:, selected]
        return Xs[:, selected], transform_fn, selected
    return reduct_fn


def mean_autok_on_subset(X_train, y_train, selected, rho=2.0, k_max=7):
    """Chan doan: k_i trung binh chon tren reduct da chon (de xem sach->~1, nhieu->>1)."""
    scaler = MinMaxScaler().fit(X_train)
    Xs = scaler.transform(X_train)[:, selected]
    y = np.asarray(y_train)
    _, counts = np.unique(y, return_counts=True)
    K_d = float(np.sum(counts * np.log2(counts + 1.0)))
    _, kbar = _gamma_auto(Xs, y, K_d, rho, k_max, return_kbar=True)
    return kbar


def _backward_minimality(reduct, Xs, y, K_d, k, round_dp=None):
    """Make B satisfy both (S) and (N) of the k-reduct definition (fix 2026-12-16).
    Alternates: remove the a in B with the largest gamma(B - {a}) while sig^-_k(a,B) <= 0;
    then add the outside f with the largest gamma(B + {f}) if it strictly raises gamma.
    (gamma, -|B|) increases lexicographically at every step, so the loop terminates.
    gamma(empty) = 0 (all distances 0, every core empty). The forward pass adds an attribute only if it
    raises gamma above gamma(empty) and this pass never lowers gamma, so a singleton always has
    sig^-_k > 0. An empty input (no attribute raises gamma) is returned unchanged: the empty set is
    then the k-reduct (Algorithm 1; PREREG_backward_AMEND1.md)."""
    def G(cols):
        g = _gamma_k(Xs[:, cols], y, K_d, k)
        return round(g, round_dp) if round_dp is not None else g
    B = list(reduct)
    if not B:
        return B
    g = G(B); allf = list(range(Xs.shape[1]))
    while True:
        if len(B) >= 1:
            gm = [(G([f for f in B if f != a]), -i, a) for i, a in enumerate(B)]
            best_g, _, best_a = max(gm)
            if best_g >= g and len(B) > 1:          # sig^- <= 0: remove
                B.remove(best_a); g = best_g; continue
            assert not (len(B) == 1 and best_g >= g), "singleton with sig^- <= 0 cannot occur"
        out = [f for f in allf if f not in B]
        if out:
            gp = [(G(B + [f]), -i, f) for i, f in enumerate(out)]
            best_g, _, best_f = max(gp)
            if best_g > g:                          # (S) violated: add
                B.append(best_f); g = best_g; continue
        return B


def make_kmhmg_reduct_fn(k, round_dp=None, backward=False):
    """Factory: tra ve reduct_fn cho gia tri k cho truoc.
    round_dp: if set (e.g. 2), quantise gamma_k before the greedy comparison.
    None = real-valued gamma (Algorithm 1 / paper default).
    backward: if True, run optional minimality pass (condition (N))."""
    def reduct_fn(X_train, y_train):
        scaler = MinMaxScaler().fit(X_train)
        Xs = scaler.transform(X_train)
        y = np.asarray(y_train)
        n_features = Xs.shape[1]

        _, counts = np.unique(y, return_counts=True)
        K_d = float(np.sum(counts * np.log2(counts + 1.0)))

        reduct = []
        gamma_best = 0.0
        remaining = list(range(n_features))
        while remaining:
            g_local, best_f = -1.0, None
            for f in remaining:
                g = _gamma_k(Xs[:, reduct + [f]], y, K_d, k)
                if round_dp is not None:
                    g = round(g, round_dp)
                if g > g_local:
                    g_local, best_f = g, f
            if g_local > gamma_best:
                reduct.append(best_f)
                remaining.remove(best_f)
                gamma_best = g_local
            else:
                break

        if not reduct and not backward:
            reduct = [0]          # legacy: backward=False reproduces the pre-2026-12-16 runs
        if backward:
            reduct = _backward_minimality(reduct, Xs, y, K_d, k, round_dp)
        selected = list(reduct)

        def transform_fn(X_test):
            return scaler.transform(X_test)[:, selected]

        return Xs[:, selected], transform_fn, selected

    return reduct_fn
