"""Extended hashed features (adds own-move sequence context)."""
import numpy as np
import feat
from feat import h

_orig = feat.game_tokens
GROUPS2 = feat.GROUPS + ["seq", "ctx2", "open12"]

def game_tokens2(mv, hd, own=0, rq_k=30, seq_k=20):
    t = _orig(mv, hd, own)
    t["seq"], t["ctx2"], t["open12"] = [], [], []
    n = len(mv); prev = -1; k = 0
    for i in range(own, n, 2):
        p = int(mv[i])
        if k < seq_k and prev >= 0: t["seq"].append(h("sq", prev, p))
        if k < 12: t["open12"].append(h("o12", k, p))
        if i > 1 and k < 60:
            q, r = int(mv[i - 1]), int(mv[i - 2])
            t["ctx2"].append(h("c2", r, q, p))
        prev = p; k += 1
    return t

feat.GROUPS[:] = GROUPS2
feat.game_tokens = game_tokens2

_g2 = feat.game_tokens
def game_tokens3(mv, hd, own=0):
    t = _g2(mv, hd, own); t["selfrel"] = []; t["ctx3"] = []
    prev = None; k = 0
    for i in range(own, len(mv), 2):
        p = int(mv[i])
        if prev is not None:
            dy, dx = p // 19 - prev // 19, p % 19 - prev % 19
            t["selfrel"].append(h("sr", dx, dy) if max(abs(dx), abs(dy)) <= 4 else h("srf", min(k // 20, 8)))
        if i > 2 and k < 25: t["ctx3"].append(h("c3", int(mv[i-3]), int(mv[i-2]), int(mv[i-1]), p))
        prev = p; k += 1
    return t
feat.game_tokens = game_tokens3; feat.GROUPS += ["selfrel", "ctx3"]
W2 = {**feat.W0, "seq": 1.0, "ctx2": 2.0, "open12": 1.0, "resp": 2.0, "selfrel": 1.0, "ctx3": 1.0}
similarity = feat.similarity
