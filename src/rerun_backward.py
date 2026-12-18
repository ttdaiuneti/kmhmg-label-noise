"""Check of conditions (S) and (N) (verbatim check_SN from rerun_backward.py)."""
import numpy as np


def check_SN(X_train, y_train, sel, k=1):
    """Return (S_ok, N_ok) for the selected set on the training data."""
    from sklearn.preprocessing import MinMaxScaler
    from kmhmg import _gamma_k
    Xs = MinMaxScaler().fit(X_train).transform(X_train); y = np.asarray(y_train)
    _, c = np.unique(y, return_counts=True); Kd = float(np.sum(c * np.log2(c + 1.0)))
    g = _gamma_k(Xs[:, sel], y, Kd, k)
    # (N) for every attribute, singletons included (gamma of the empty set is computed); AMEND1
    N_ok = all(g - _gamma_k(Xs[:, [f for f in sel if f != a]], y, Kd, k) > 0 for a in sel)
    S_ok = all(_gamma_k(Xs[:, sel + [f]], y, Kd, k) - g <= 0 for f in range(Xs.shape[1]) if f not in sel)
    return S_ok, N_ok
