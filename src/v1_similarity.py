"""v1 test set (pub_/priv_): question x candidate similarity = 0.7 * NN + 0.3 * n-gram features (both row-standardised).
Writes cache/S_ens_<split>.npy, which make_submission.py ranks with Hungarian (rank 1) + Sinkhorn (ranks 2-5).
  python v1_similarity.py            (needs cache/nn4.pt from: python train_nn.py --tag nn4)"""
import sys
import numpy as np, torch
sys.argv = sys.argv[:1]
import train_nn as T
from common import load, CACHE
from feat2 import similarity, W2

L, DIM, LAYERS = 160, 256, 6


def zrow(S):
    return (S - S.mean(1, keepdims=True)) / S.std(1, keepdims=True)


if __name__ == "__main__":
    model = T.Encoder(DIM, LAYERS, L).to("cuda")
    model.load_state_dict(torch.load(f"{CACHE}/nn4.pt")); model.eval()
    for sp in ("public", "private"):
        c, q = load(f"cand_{sp}"), load(f"query_{sp}")
        S_nn = T.player_sim(T.embed(model, c, L), c["player"], T.embed(model, q, L), q["question"])
        S_ft = similarity(c, q, W2)
        np.save(f"{CACHE}/S_ens_{sp}.npy", 0.7 * zrow(S_nn) + 0.3 * zrow(S_ft))
        print(sp, "done", flush=True)
