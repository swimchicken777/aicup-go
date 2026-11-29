import os, csv
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "cache")
SUB = os.path.join(ROOT, "submissions")


def load(name):
    d = dict(np.load(os.path.join(CACHE, name + ".npz")))
    pf = os.path.join(CACHE, f"pf_{name}.npy")
    if os.environ.get("AICUP_PF") and os.path.exists(pf):   # per-move policy features (policy.py)
        d["pf"] = np.load(pf, mmap_mode="r")
    return d


def games(d):
    """List of int16 move arrays."""
    mv, off = d["moves"], d["offsets"]
    return [mv[off[i]:off[i + 1]] for i in range(len(off) - 1)]


def subset(d, idx):
    """Take games idx from a cache dict (re-packs moves/offsets)."""
    g = games(d)
    sel = [g[i] for i in idx]
    out = {k: v[idx] for k, v in d.items() if k not in ("moves", "offsets", "pf") and len(v) == len(d["hd"])}
    if "pf" in d:
        off = d["offsets"]; out["pf"] = np.concatenate([np.asarray(d["pf"][off[i]:off[i + 1]]) for i in idx]) if len(idx) else d["pf"][:0]
    out["moves"] = np.concatenate(sel) if sel else np.zeros(0, np.int16)
    out["offsets"] = np.concatenate([[0], np.cumsum([len(x) for x in sel])]).astype(np.int64)
    return out


def make_val(seed=0, n_players=400, n_cand=100, min_games=120, exclude=None):
    """Simulate the test protocol from training data: black, HD<=1 games only.
    Returns (cand, query, val_players) where cand['player'] / query['question'] index 0..n_players-1
    and query['answer'] gives the true candidate index per question."""
    tr = load("train")
    rng = np.random.default_rng(seed)
    m = (tr["color"] == 0) & (tr["hd"] <= 1)
    cnt = np.bincount(tr["player"][m], minlength=tr["player"].max() + 1)
    elig = np.where(cnt >= min_games)[0]
    if exclude is not None:
        elig = np.setdiff1d(elig, exclude)
    players = rng.choice(elig, n_players, replace=False)
    nq = np.repeat([5, 10, 15, 20], n_players // 4); rng.shuffle(nq)
    cand_idx, cand_p, q_idx, q_q, ans = [], [], [], [], []
    for j, p in enumerate(players):
        gi = rng.permutation(np.where(m & (tr["player"] == p))[0])
        cand_idx += list(gi[:n_cand]); cand_p += [j] * n_cand
    order = rng.permutation(n_players)  # question j asks about player order[j]
    for qi, j in enumerate(order):
        p = players[j]
        gi = rng.permutation(np.where(m & (tr["player"] == p))[0])[n_cand:n_cand + nq[qi]]
        q_idx += list(gi); q_q += [qi] * len(gi); ans.append(j)
    cand = subset(tr, np.array(cand_idx)); cand["player"] = np.array(cand_p, np.int32)
    query = subset(tr, np.array(q_idx)); query["question"] = np.array(q_q, np.int32)
    query["answer"] = np.array(ans); query["num_games"] = nq
    return cand, query, players


def score_matrix(S, ans):
    """S: (n_questions, n_candidates) higher = better. Official metric exp(-(r-1)) for r<=5."""
    top = np.argsort(-S, axis=1)[:, :5]
    hit = top == ans[:, None]
    r = np.where(hit.any(1), hit.argmax(1), 99)
    sc = np.where(r < 5, np.exp(-r.astype(float)), 0.0)
    return dict(score=sc.mean(), top1=(r == 0).mean(), top5=(r < 5).mean())


def report(S, query, name=""):
    ans = query["answer"]; out = score_matrix(S, ans)
    by = {n: score_matrix(S[query["num_games"] == n], ans[query["num_games"] == n])["score"] for n in (5, 10, 15, 20)}
    print(f"[{name}] score={out['score']:.4f} top1={out['top1']:.3f} top5={out['top5']:.3f} | by n: "
          + " ".join(f"{k}:{v:.3f}" for k, v in by.items()), flush=True)
    return out


def write_submission(S_pub, S_priv, fname):
    rows = []
    for split, S in (("public", S_pub), ("private", S_priv)):
        q = load(f"query_{split}"); c = load(f"cand_{split}")
        names = c["player_names"]
        top = np.argsort(-S, axis=1)[:, :5]
        for qi, qid in enumerate(q["question_ids"]):
            rows.append([qid] + [names[k] for k in top[qi]])
    os.makedirs(SUB, exist_ok=True)
    path = os.path.join(SUB, fname)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"]); w.writerows(rows)
    validate_submission(path)
    return path


def validate_submission(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    sample = [r["question_id"] for r in csv.DictReader(open(os.path.join(ROOT, "tests", "sample_submission_player.csv"), encoding="utf-8"))]
    assert [r["question_id"] for r in rows] == sample, "question ids/order differ from sample"
    pools = {p: set(load(f"cand_{s}")["player_names"]) for p, s in (("pub_", "public"), ("priv_", "private"))}
    for r in rows:
        pre = "pub_" if r["question_id"].startswith("pub_") else "priv_"
        t = [r[f"top_{i}"] for i in range(1, 6)]
        assert len(set(t)) == 5 and all(x in pools[pre] for x in t), r
    print("submission OK:", path, len(rows), "rows")
