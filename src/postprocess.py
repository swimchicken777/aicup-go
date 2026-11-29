"""Shared scoring utilities for the v2 test set: player profiles, CSLS hubness correction,
capped Sinkhorn normalisation and the HD (handicap) likelihood term."""
import numpy as np
from common import CACHE


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def profiles(E, group, n):
    """Mean of L2-normalised game embeddings per group (player or question), re-normalised."""
    P = np.zeros((n, E.shape[1]), np.float32)
    np.add.at(P, group, E.astype(np.float32))
    return norm(P)


def load_emb(tag, name):
    """Per-game embeddings written by dump_emb.py."""
    return np.load(f"{CACHE}/E2_{tag}_{name}.npy").astype(np.float32)


def csls(S, k=5):
    """Cross-domain similarity local scaling: penalise candidates that are close to many questions."""
    return 2 * S - np.sort(S, 0)[-k:].mean(0)[None, :]


def sinkhorn(S, tau=0.1, iters=3, col_cap=1.0):
    """Rows are normalised to 1; a column is scaled down only when its mass exceeds col_cap.
    Soft version of 'each candidate answers about one question' that still allows repeated answers."""
    K = np.exp((S - S.max()) / tau)
    for _ in range(iters):
        K /= K.sum(1, keepdims=True)
        cs = K.sum(0, keepdims=True)
        K /= np.maximum(cs / col_cap, 1.0)
    return np.log(K + 1e-30)


def hd_loglik(cand, query, a=2.0):
    """Bernoulli log-likelihood of the query games' HD=1 flags under each candidate's (smoothed) HD=1 rate."""
    x = (cand["hd"] == 1).astype(float); p = cand["player"]; n = p.max() + 1
    rate = (np.bincount(p, weights=x, minlength=n) + a * x.mean()) / (np.bincount(p, minlength=n) + a)
    xq = (query["hd"] == 1).astype(float)
    nq = query["question"].max() + 1
    h1 = np.bincount(query["question"], weights=xq, minlength=nq)
    h0 = np.bincount(query["question"], minlength=nq) - h1
    return h1[:, None] * np.log(rate)[None] + h0[:, None] * np.log(1 - rate)[None]
