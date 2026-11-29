"""Validation on the real test candidate pool: per player, 80 games as candidates, 5/10/15/20 of the
remaining 20 as query. Mirrors test players' difficulty without labels."""
import numpy as np
from common import load, subset

def make_selfval(split="public", seed=0, n_cand=80):
    c = load(f"cand_{split}"); rng = np.random.default_rng(seed); p = c["player"]
    nq = np.repeat([5, 10, 15, 20], 100); rng.shuffle(nq)
    ci, qi, qq = [], [], []
    for j in range(400):
        g = rng.permutation(np.where(p == j)[0]); k = nq[j]
        ci += list(g[:n_cand]); qi += list(g[n_cand:n_cand + k]); qq += [j] * k
    cand = subset(c, np.array(ci)); query = subset(c, np.array(qi))
    query["question"] = np.array(qq, np.int32); query["answer"] = np.arange(400); query["num_games"] = nq
    return cand, query
