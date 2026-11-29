"""Inference helpers for Encoder3 models (train_nn3.py)."""
import numpy as np, torch
import train_nn3 as T3
from common import CACHE
_models = {}
def get_model(tag, dim=256, layers=6, L=256, r=3):
    if tag not in _models:
        m = T3.Encoder3(dim, layers, L, r=r).to("cuda"); m.load_state_dict(torch.load(f"{CACHE}/{tag}.pt")); m.eval()
        _models[tag] = (m, L)
    return _models[tag]
def embed(tag, d, **kw):
    m, L = get_model(tag, **kw); return T3.embed(m, d, L)
def similarity(tag, cand, query, **kw):
    return T3.profiles(embed(tag, query, **kw), query["question"], query["question"].max() + 1) @ \
        T3.profiles(embed(tag, cand, **kw), cand["player"], cand["player"].max() + 1).T
