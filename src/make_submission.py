"""Build the final 1,600-row submission (= submissions/v2_sub30_fin13.csv).

v1 questions (pub_/priv_): cache/S_ens_<split>.npy from v1_similarity.py, rank 1 by Hungarian assignment, ranks 2-5 by Sinkhorn.
v2 questions (pub2_/priv2_): weighted sum of per-model profile cosines -> CSLS -> + 0.02 * HD log-likelihood -> capped Sinkhorn.
Per-game embeddings must exist in cache/ (dump_emb.py <tags>).
  python make_submission.py [output.csv]"""
import csv, os, sys
import numpy as np
from common import load, ROOT, SUB, CACHE
from assign import final_rank
from postprocess import profiles, load_emb, csls, sinkhorn, hd_loglik

# Ensemble weights (order matters only for float rounding). They sum to 1.48, which also sets the effective
# Sinkhorn temperature (0.1 / 1.48) and HD weight relative to the similarity scale; the version rescaled to sum 1 scored lower.
WEIGHTS = {
    **{t: 0.2 / 6 for t in ["nn13", "nn14", "nn16", "nn17", "nn19", "nn20"]},          # Encoder4 + Muon, validated
    "nn21": 0.04, "nn22": 0.04,                                                       # Encoder4 + policy-net move features
    **{t: 0.48 / 5 for t in ["fin1", "fin2", "fin3", "fin4", "fin7",
                             "fin9", "fin10", "fin11", "fin12", "fin13"]},            # Encoder4 trained on all candidate games
    "nn8": 0.02, "nn9": 0.02,                                                         # Encoder3, validated
    "fin6": 0.1, "fin8": 0.1,                                                         # Encoder3 trained on all candidate games
}
HD_WEIGHT = 0.02


def v2_scores(split):
    c, q = load(f"cand2_{split}"), load(f"query2_{split}")
    S = sum(w * profiles(load_emb(t, f"query2_{split}"), q["question"], 400)
            @ profiles(load_emb(t, f"cand2_{split}"), c["player"], 600).T for t, w in WEIGHTS.items())
    return sinkhorn(csls(S) + HD_WEIGHT * hd_loglik(c, q), tau=0.1, iters=3, col_cap=1.0)


def top5_rows(S, qfile, cfile):
    qids, names = load(qfile)["question_ids"], load(cfile)["player_names"]
    top = np.argsort(-S, 1)[:, :5]
    return [[qid] + [names[k] for k in top[i]] for i, qid in enumerate(qids)]


def validate(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    sample = {r["question_id"] for r in csv.DictReader(open(os.path.join(ROOT, "tests", "sample_submission_player_v2.csv"), encoding="utf-8"))}
    ids = [r["question_id"] for r in rows]
    assert len(ids) == 1600 and set(ids) == sample, "question ids differ from the sample submission"
    pools = {"pub_": "cand_public", "priv_": "cand_private", "pub2_": "cand2_public", "priv2_": "cand2_private"}
    pools = {k: set(load(v)["player_names"]) for k, v in pools.items()}
    for r in rows:
        top = [r[f"top_{i}"] for i in range(1, 6)]
        assert len(set(top)) == 5 and all(x in pools[r["question_id"].split("q_")[0]] for x in top), r


if __name__ == "__main__":
    path = os.path.join(SUB, sys.argv[1] if len(sys.argv) > 1 else "submission.csv")
    rows = []
    for split in ("public", "private"):
        rows += top5_rows(final_rank(np.load(f"{CACHE}/S_ens_{split}.npy") / 50), f"query_{split}", f"cand_{split}")
    for split in ("public", "private"):
        rows += top5_rows(v2_scores(split), f"query2_{split}", f"cand2_{split}")
    os.makedirs(SUB, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"]); w.writerows(rows)
    validate(path)
    print("wrote", path)
