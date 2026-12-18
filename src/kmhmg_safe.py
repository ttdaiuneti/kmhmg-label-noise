"""Checked entry point for the k-MHMG reducer.

`kmhmg.make_kmhmg_reduct_fn` (the code used for the reported results, left unchanged) starts its forward pass from
gamma = 0. Algorithm 1 of the paper starts from gamma_k(empty set), which equals 0 exactly when every object has at
least k enemies (objects of another class). This wrapper checks that condition on the training labels and refuses to
run otherwise. In all reported runs every training object had at least 36 enemies and k <= 10.
"""
import numpy as np
from kmhmg import make_kmhmg_reduct_fn


def min_enemies(y):
    _, c = np.unique(np.asarray(y), return_counts=True)
    return int(len(y) - c.max())


def kmhmg_reduct(X_train, y_train, k):
    """Return (X_reduced, transform, selected attribute indices) of Algorithm 1 at order k (minimality pass on)."""
    m = min_enemies(y_train)
    if m < k:
        raise ValueError(f"every object needs at least k={k} enemies for gamma_k(empty)=0; the smallest number here is {m}")
    return make_kmhmg_reduct_fn(k, backward=True)(X_train, y_train)
