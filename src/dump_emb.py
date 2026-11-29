"""Dump per-game embeddings of cand2/query2 (both splits) for each model -> cache/E2_<tag>_<name>.npy (float16).
Val2 seed-0 cand/query are subsets of cand2, so these cover validation and test.
  python dump_emb.py tag1 tag2 ...      (set AICUP_PF=1 for pf models)"""
import os, sys, numpy as np
import nnlib3, train_nn3 as T3, train_nn4 as T4
from common import load, CACHE

# tag: (model family, constructor kwargs, max moves). e3 = Encoder3 (train_nn3.py), e4 = Encoder4 (train_nn4.py).
CFG = {"nn8": ("e3", {}, 256), "nn9": ("e3", dict(layers=8, r=4), 256),
       "nn13": ("e4", {}, 256), "nn14": ("e4", dict(r=4), 256), "nn16": ("e4", {}, 256),
       "nn17": ("e4", dict(dim=384, layers=8), 256), "nn19": ("e4", dict(L=320), 320), "nn20": ("e4", {}, 256),
       "nn21": ("e4", dict(L=320, pf=12), 320), "nn22": ("e4", dict(pf=12), 256),
       "fin1": ("e4", {}, 256), "fin2": ("e4", {}, 256), "fin3": ("e4", dict(r=4), 256), "fin4": ("e4", dict(L=320), 320),
       "fin7": ("e4", dict(dim=384, layers=8), 256), "fin9": ("e4", {}, 256), "fin10": ("e4", {}, 256),
       "fin11": ("e4", {}, 256), "fin12": ("e4", {}, 256), "fin13": ("e4", dict(r=4), 256),
       "fin6": ("e3", {}, 256), "fin8": ("e3", dict(layers=8, r=4), 256)}
NAMES = ["cand2_public", "query2_public", "cand2_private", "query2_private"]

if __name__ == "__main__":
    data = {n: load(n) for n in NAMES}
    for t in sys.argv[1:]:
        kind, kw, L = CFG[t]
        if all(os.path.exists(f"{CACHE}/E2_{t}_{n}.npy") for n in NAMES): continue
        if kind == "e3": f = lambda d: nnlib3.embed(t, d, **kw)
        else:
            m = T4.get_model(t, **{k: v for k, v in kw.items()}); f = lambda d, m=m: T3.embed(m, d, L)
        for n in NAMES: np.save(f"{CACHE}/E2_{t}_{n}.npy", f(data[n]).astype(np.float16))
        print("dumped", t, flush=True)
