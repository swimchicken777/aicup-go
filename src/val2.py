"""Validation for the v2 test set, built from the real v2 candidate pools (600 players x 10 games, both colours).
400 of the 600 players each give k in {1,2,3,5} games as the query; the rest of their games stay in the pool.
The other 200 players are distractors. No 1:1 structure is used."""
import numpy as np
from common import load, subset, score_matrix

SEEDS = (0, 1, 2)


def make_val2(split="public", seed=0):
    c = load(f"cand2_{split}"); rng = np.random.default_rng(100 + seed); p = c["player"]
    nq = np.repeat([1, 2, 3, 5], 100); rng.shuffle(nq)
    qp = rng.choice(p.max() + 1, 400, replace=False)
    qset = {}
    for qi, j in enumerate(qp):
        g = rng.permutation(np.where(p == j)[0]); qset[qi] = g[:nq[qi]]
    qidx = np.concatenate([qset[i] for i in range(400)])
    cidx = np.setdiff1d(np.arange(len(p)), qidx)
    cand = subset(c, cidx); query = subset(c, qidx)
    query["question"] = np.concatenate([[i] * nq[i] for i in range(400)]).astype(np.int32)
    query["answer"] = qp; query["num_games"] = nq; query["src_idx"] = qidx
    return cand, query


def all_vals():
    return [(sp, s, *make_val2(sp, s)) for sp in ("public", "private") for s in SEEDS]


def evaluate(sim_fn, name, vals=None, verbose=False):
    """sim_fn(cand, query) -> S (n_questions x n_candidates). Prints pooled score and by-num_games."""
    vals = vals or all_vals()
    sc, by = [], {k: [] for k in (1, 2, 3, 5)}
    for sp, s, c, q in vals:
        S = sim_fn(c, q)
        top = np.argsort(-S, 1)[:, :5]; hit = top == q["answer"][:, None]
        r = np.where(hit.any(1), hit.argmax(1), 99); v = np.where(r < 5, np.exp(-r.astype(float)), 0)
        sc.append(v)
        for k in by: by[k].append(v[q["num_games"] == k])
        if verbose: print(f"   {sp} s{s}: {v.mean():.4f}")
    sc = np.concatenate(sc)
    print(f"[{name}] score={sc.mean():.4f} ±{sc.std() / np.sqrt(len(sc)):.4f} | "
          + " ".join(f"{k}g:{np.concatenate(v).mean():.3f}" for k, v in by.items()), flush=True)
    return sc.mean()


def make_val2_repeat(split="public", seed=0, n_rep=60):
    """Stress test: n_rep players answer two questions each (their 10 games split between both queries + pool)."""
    c = load(f"cand2_{split}"); rng = np.random.default_rng(200 + seed); p = c["player"]
    nq = np.repeat([1, 2, 3, 5], 100); rng.shuffle(nq)
    players = rng.choice(p.max() + 1, 400 - n_rep, replace=False)
    qp = np.concatenate([players, players[:n_rep]]); rng.shuffle(qp)
    used = {j: list(rng.permutation(np.where(p == j)[0])) for j in set(qp)}
    qset = {}
    for qi, j in enumerate(qp):
        k = min(nq[qi], len(used[j]) - 3); k = max(k, 1); nq[qi] = k
        qset[qi] = [used[j].pop() for _ in range(k)]
    qidx = np.concatenate([qset[i] for i in range(400)])
    cidx = np.setdiff1d(np.arange(len(p)), qidx)
    cand = subset(c, cidx); query = subset(c, qidx)
    query["question"] = np.concatenate([[i] * len(qset[i]) for i in range(400)]).astype(np.int32)
    query["answer"] = qp; query["num_games"] = nq
    return cand, query
