"""Training-free stylometry: hashed sparse features per game -> TF-IDF -> player centroid -> cosine."""
import sys
import numpy as np
import scipy.sparse as sp
from common import load, make_val, report, write_submission

D = 1 << 21
GROUPS = ["pos10", "pos50", "posall", "open", "ngram", "resp", "hd"]


def h(*a):
    return hash(a) & (D - 1)


def game_tokens(mv, hd, own=0):
    """Token ids grouped by feature family. own=0 -> black's moves are even indices."""
    t = {g: [] for g in GROUPS}
    n = len(mv)
    t["hd"].append(h("hd", int(hd)))
    t["hd"].append(h("len", min(n // 20, 20)))
    k = 0
    for i in range(own, n, 2):
        p = int(mv[i])
        if k < 10: t["pos10"].append(h("p10", k // 2, p))
        if k < 50: t["pos50"].append(h("p50", p))
        t["posall"].append(h("pa", p))
        if k < 8: t["open"].append(h("op", k, p))
        if i > 0:
            q = int(mv[i - 1])
            dy, dx = p // 19 - q // 19, p % 19 - q % 19
            near = max(abs(dx), abs(dy)) <= 3
            t["resp"].append(h("r", dx, dy) if near else h("rf", min(i // 40, 6)))
            if k < 30: t["resp"].append(h("rq", q, p))
        k += 1
    for L in (2, 3, 4, 6, 8):
        if n >= L:
            t["ngram"].append(h("ng", L, tuple(int(x) for x in mv[:L])))
    return t


def build(d, weights):
    mv, off, hd = d["moves"], d["offsets"], d["hd"]
    rows, cols, vals = [], [], []
    for gi in range(len(off) - 1):
        t = game_tokens(mv[off[gi]:off[gi + 1]], hd[gi])
        for g, toks in t.items():
            w = weights.get(g, 0.0)
            if w == 0 or not toks: continue
            v = w / np.sqrt(len(toks))
            rows += [gi] * len(toks); cols += toks; vals += [v] * len(toks)
    return sp.csr_matrix((vals, (rows, cols)), shape=(len(off) - 1, D), dtype=np.float32)


def aggregate(X, group, n):
    G = sp.csr_matrix((np.ones(len(group), np.float32), (group, np.arange(len(group)))), shape=(n, len(group)))
    return G @ X


def l2(X):
    nr = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel()) + 1e-9
    return sp.diags(1 / nr) @ X


def similarity(cand, query, weights, sub_idf=True):
    Xc, Xq = build(cand, weights), build(query, weights)
    nc, nq = cand["player"].max() + 1, query["question"].max() + 1
    Pc, Pq = aggregate(Xc, cand["player"], nc), aggregate(Xq, query["question"], nq)
    if sub_idf:  # idf over candidate players (how many players use this token)
        df = np.asarray((Pc > 0).sum(0)).ravel()
        idf = np.log((nc + 1) / (df + 1)) + 1
        Pc, Pq = Pc @ sp.diags(idf.astype(np.float32)), Pq @ sp.diags(idf.astype(np.float32))
    # sublinear tf
    Pc.data = np.log1p(Pc.data); Pq.data = np.log1p(Pq.data)
    return (l2(Pq) @ l2(Pc).T).toarray()


W0 = dict(pos10=1.0, pos50=1.0, posall=0.5, open=1.0, ngram=1.0, resp=1.0, hd=0.3)

if __name__ == "__main__":
    cand, query, _ = make_val(seed=0)
    if "--ablate" in sys.argv:
        report(similarity(cand, query, W0), query, "all")
        for g in GROUPS:
            w = dict(W0); w[g] = 0
            report(similarity(cand, query, w), query, f"-{g}")
        for g in GROUPS:
            report(similarity(cand, query, {g: 1.0}), query, f"only {g}")
    else:
        report(similarity(cand, query, W0), query, "feat")
