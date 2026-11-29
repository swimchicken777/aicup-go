import numpy as np
from scipy.optimize import linear_sum_assignment

def sinkhorn(S, temp=0.02, iters=50):
    """Doubly-normalise exp(S/temp): soft 1:1 constraint. Returns log-probabilities (higher=better)."""
    L = (S - S.max()) / temp
    for _ in range(iters):
        L = L - np.logaddexp.reduce(L, axis=1, keepdims=True)
        L = L - np.logaddexp.reduce(L, axis=0, keepdims=True)
    return L

def hungarian_rerank(S):
    """Put the Hungarian-assigned candidate at rank 1, keep the rest of the ranking from S."""
    r, c = linear_sum_assignment(-S)
    out = S.copy(); out[r, c] = S.max() + 10
    return out

def final_rank(S, temp=0.01):
    """Rank 1 = Hungarian assignment, ranks 2..5 from Sinkhorn-normalised scores."""
    L = sinkhorn(S, temp)
    r, c = linear_sum_assignment(-S)
    L[r, c] = L.max() + 10
    return L
