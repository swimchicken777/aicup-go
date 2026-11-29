"""Local validation of the v2 pipeline on val2 seed 0 (both candidate pools, 800 questions).
Only models trained with --cand2 (seed-0 query games held out) can be evaluated; the fin* models saw these games.
  python evaluate_val.py"""
import numpy as np
from val2 import make_val2
from postprocess import profiles, load_emb, csls, sinkhorn, hd_loglik

VAL_WEIGHTS = {**{t: 0.1 for t in ["nn13", "nn14", "nn16", "nn17", "nn19", "nn20"]},
               "nn21": 0.1, "nn22": 0.1, "nn8": 0.1, "nn9": 0.1}


def score(S, ans):
    top = np.argsort(-S, 1)[:, :5]; hit = top == ans[:, None]
    return np.where(hit.any(1), np.exp(-hit.argmax(1).astype(float)), 0.0)


def raw_sim(t, split, c, q):
    E = load_emb(t, f"cand2_{split}"); ci = np.setdiff1d(np.arange(len(E)), q["src_idx"])
    return profiles(E[q["src_idx"]], q["question"], 400) @ profiles(E[ci], c["player"], 600).T


if __name__ == "__main__":
    data = []
    for split in ("public", "private"):
        c, q = make_val2(split, 0)
        S = {t: raw_sim(t, split, c, q) for t in VAL_WEIGHTS}
        data.append((S, 0.02 * hd_loglik(c, q), q))
    steps = {
        "single model nn19": lambda S, H: csls(S["nn19"]),
        "ensemble, raw cosine": lambda S, H: sum(w * S[t] for t, w in VAL_WEIGHTS.items()),
        "ensemble + CSLS": lambda S, H: csls(sum(w * S[t] for t, w in VAL_WEIGHTS.items())),
        "ensemble + CSLS + HD": lambda S, H: csls(sum(w * S[t] for t, w in VAL_WEIGHTS.items())) + H,
        "ensemble + CSLS + HD + Sinkhorn": lambda S, H: sinkhorn(csls(sum(w * S[t] for t, w in VAL_WEIGHTS.items())) + H),
    }
    for name, f in steps.items():
        sc = [score(f(S, H), q["answer"]) for S, H, q in data]
        allv = np.concatenate(sc); ng = np.concatenate([q["num_games"] for *_, q in data])
        print(f"{name:34s} {allv.mean():.4f}  (public {sc[0].mean():.4f}, private {sc[1].mean():.4f}) | "
              + " ".join(f"{k}g {allv[ng == k].mean():.3f}" for k in (1, 2, 3, 5)))
