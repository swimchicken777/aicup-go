"""Encoder3: Transformer over the move sequence with per-move tactical features, a 7x7 local shape patch and
move-delta embeddings (vs the opponent's last move and the own last move); sub-center ArcFace over players.
Batches are built on the fly (numba, background thread) from compact int16 moves -> low RAM."""
import argparse, math, os, time, threading, queue
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from numba import njit
from scipy.optimize import linear_sum_assignment
from common import load, CACHE
from boardfeat2 import all_features, NF, CARD, PS, R as RMAX
from val2 import make_val2

ap = argparse.ArgumentParser()
ap.add_argument("--maxlen", type=int, default=256)
ap.add_argument("--dim", type=int, default=256)
ap.add_argument("--layers", type=int, default=6)
ap.add_argument("--epochs", type=int, default=14)
ap.add_argument("--bs", type=int, default=256)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--margin", type=float, default=0.25)
ap.add_argument("--cand2", action="store_true")
ap.add_argument("--cand2_all", action="store_true")
ap.add_argument("--cand2_rep", type=int, default=3)
ap.add_argument("--pl", default="", help="pseudo-labels cache/{pl}_{split}.npz (src, idx, label, conf)")
ap.add_argument("--pl_thr", type=float, default=0.5)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--r", type=int, default=3, help="patch radius (<=4)")
ap.add_argument("--tag", default="nn8")
ap.add_argument("--resume", action="store_true", help="continue from cache/{tag}_last.pt")
args = ap.parse_args() if __name__ == "__main__" else ap.parse_args([])
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True


@njit(cache=True, nogil=True)
def _gather(moves, offsets, idx, L):
    X = np.zeros((len(idx), L), np.int64)
    for k in range(len(idx)):
        g = idx[k]; s = offsets[g]; n = min(offsets[g + 1] - s, L)
        for t in range(n): X[k, t] = moves[s + t] + 1
    return X


@njit(cache=True, nogil=True)
def _gather_pf(pf, offsets, idx, L):
    X = np.zeros((len(idx), L, pf.shape[1]), np.int8)
    for k in range(len(idx)):
        g = idx[k]; s = offsets[g]; n = min(offsets[g + 1] - s, L)
        for t in range(n):
            for j in range(pf.shape[1]): X[k, t, j] = pf[s + t, j]
    return X


PF = None   # concatenated per-move policy features for build_data sources (set when AICUP_PF)


def make_batch(moves, offsets, idx, colour, L, pf=None):
    idx = np.asarray(idx, np.int64)
    X = _gather(moves, offsets, idx, L)
    O = np.zeros((len(idx), L), bool)
    for c in (0, 1): O[colour == c, c::2] = True
    Fb, P = all_features(moves, offsets, idx, L)
    if pf is not None: return X, O, Fb, P, _gather_pf(pf, offsets, idx, L)
    return X, O, Fb, P


class Encoder3(nn.Module):
    def __init__(self, dim, layers, L, out=256, r=3):
        super().__init__()
        keep = [(i // (2 * RMAX + 1) - RMAX, i % (2 * RMAX + 1) - RMAX) for i in range(PS)]
        self.register_buffer("pidx", torch.tensor([i for i, (a, b) in enumerate(keep) if abs(a) <= r and abs(b) <= r]), persistent=False)
        ps = (2 * r + 1) ** 2
        self.tok = nn.Embedding(363, dim, padding_idx=0)
        self.side = nn.Embedding(2, dim)
        self.pos = nn.Embedding(L, dim)
        self.row = nn.Embedding(20, dim); self.colm = nn.Embedding(20, dim)
        self.feats = nn.ModuleList([nn.Embedding(c, dim) for c in CARD])
        self.patch = nn.Sequential(nn.Linear(ps * 4, dim), nn.GELU(), nn.Linear(dim, dim))
        self.d1 = nn.Embedding(226, dim); self.d2 = nn.Embedding(226, dim)
        layer = nn.TransformerEncoderLayer(dim, 8, dim * 4, 0.1, batch_first=True, norm_first=True, activation="gelu")
        self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(nn.Linear(dim * 2, dim), nn.GELU(), nn.Linear(dim, out))

    @staticmethod
    def delta(r, c, lag):
        rp = F.pad(r, (lag, 0))[:, :-lag]; cp = F.pad(c, (lag, 0))[:, :-lag]
        d = ((r - rp).clamp(-7, 7) + 7) * 15 + (c - cp).clamp(-7, 7) + 7
        return torch.where(rp > 0, d, 225)

    def forward(self, X, O, Fb, P):
        p = (X - 1).clamp(min=0)
        r = torch.where(X > 0, p // 19 + 1, 0); c = torch.where(X > 0, p % 19 + 1, 0)
        ar = torch.arange(X.shape[1], device=X.device)
        h = self.tok(X) + self.side(O.long()) + self.pos(ar)[None] + self.row(r) + self.colm(c)
        Fb = Fb.long()
        for j, emb in enumerate(self.feats): h = h + emb(Fb[..., j])
        h = h + self.patch(F.one_hot(P[..., self.pidx].long(), 4).flatten(-2).to(h.dtype))
        h = h + self.d1(self.delta(r, c, 1)) + self.d2(self.delta(r, c, 2))
        pad = X == 0
        h = self.norm(self.tf(h, src_key_padding_mask=pad))
        m_own = (O & ~pad).unsqueeze(-1).float(); m_all = (~pad).unsqueeze(-1).float()
        a = (h * m_own).sum(1) / m_own.sum(1).clamp(min=1); b = (h * m_all).sum(1) / m_all.sum(1).clamp(min=1)
        return F.normalize(self.head(torch.cat([a, b], -1)), dim=-1)


class SubCenterArc(nn.Module):
    def __init__(self, emb, n, k=3, s=30.0, m=0.25):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n * k, emb) * 0.01); self.n, self.k, self.s, self.m = n, k, s, m; self.m_cur = 0.0

    def forward(self, e, y):
        cos = (e @ F.normalize(self.W, dim=-1).T).view(-1, self.n, self.k).max(-1).values
        th = torch.acos(cos.clamp(-1 + 1e-6, 1 - 1e-6))
        logits = torch.where(F.one_hot(y, self.n).bool(), torch.cos(th + self.m_cur), cos) * self.s
        return F.cross_entropy(logits, y)


def to_dev(*a): return [torch.from_numpy(x).to(dev, non_blocking=True) for x in a]


@torch.no_grad()
def embed(model, d, L, bs=512):
    model.eval(); out = []
    col = d.get("color", np.zeros(len(d["hd"]), np.int8)).astype(np.int64)
    mv = d["moves"].astype(np.int64); off = d["offsets"].astype(np.int64); n = len(d["hd"])
    for s in range(0, n, bs):
        idx = np.arange(s, min(n, s + bs))
        with torch.autocast("cuda", torch.bfloat16):
            out.append(model(*to_dev(*make_batch(mv, off, idx, col[idx], L, d.get("pf")))).float().cpu())
    model.train()
    return torch.cat(out).numpy()


def profiles(E, g, n):
    P = np.zeros((n, E.shape[1]), np.float32); np.add.at(P, g, E)
    return P / np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-9)


def score(S, ans):
    top = np.argsort(-S, 1)[:, :5]; hit = top == ans[:, None]
    r = np.where(hit.any(1), hit.argmax(1), 99); return np.where(r < 5, np.exp(-r.astype(float)), 0).mean()


def csls(S, k=5):
    return 2 * S - np.sort(S, 0)[-k:].mean(0)[None, :]


def build_data():
    """returns concatenated moves (int16), offsets, and sample table (game, label, colour)."""
    tr = load("train")
    m = tr["hd"] <= 1
    cnt = np.bincount(tr["player"][m], minlength=tr["player"].max() + 1)
    keep = np.where(cnt >= 5)[0]
    pm = -np.ones(cnt.size, np.int64); pm[keep] = np.arange(len(keep))
    srcs = [tr]; G, Y, C = [], [], []
    idx = np.where(m & (pm[tr["player"]] >= 0))[0]
    G.append(idx); Y.append(pm[tr["player"][idx]]); C.append(tr["color"][idx].astype(np.int64))
    ncls = len(keep)
    base = [0]; nb = len(tr["hd"])
    def add_src(d):
        nonlocal nb
        srcs.append(d); base.append(nb); nb += len(d["hd"]); return base[-1]
    for sp in ("public", "private"):
        c = load(f"cand_{sp}"); q = load(f"query_{sp}")
        S = np.load(f"{CACHE}/S_ens_{sp}.npy"); a = linear_sum_assignment(-S)[1]
        bc = add_src(c); bq = add_src(q)
        G.append(bc + np.arange(len(c["hd"]))); Y.append(c["player"].astype(np.int64) + ncls); C.append(np.zeros(len(c["hd"]), np.int64))
        G.append(bq + np.arange(len(q["hd"]))); Y.append(a[q["question"]].astype(np.int64) + ncls); C.append(np.zeros(len(q["hd"]), np.int64))
        ncls += 400
    if args.cand2 or args.cand2_all:
        for sp in ("public", "private"):
            c2 = load(f"cand2_{sp}"); b2 = add_src(c2)
            ii = np.arange(len(c2["hd"]))
            if not args.cand2_all: ii = np.setdiff1d(ii, make_val2(sp, 0)[1]["src_idx"])
            for _ in range(args.cand2_rep):
                G.append(b2 + ii); Y.append(c2["player"][ii].astype(np.int64) + ncls); C.append(c2["color"][ii].astype(np.int64))
            if args.pl:
                z = np.load(f"{CACHE}/{args.pl}_{sp}.npz"); m = z["conf"] > args.pl_thr
                if str(z["src"]) == "cand2": bs_, ds_ = b2, c2
                else: ds_ = load(f"{z['src']}_{sp}"); bs_ = add_src(ds_)
                gi = z["idx"][m]; print(f"PL {sp}: {m.sum()} games from {z['src']}", flush=True)
                for _ in range(args.cand2_rep):
                    G.append(bs_ + gi); Y.append(z["label"][m].astype(np.int64) + ncls); C.append(ds_["color"][gi].astype(np.int64))
            ncls += 600
    global PF
    if all("pf" in d for d in srcs): PF = np.concatenate([np.asarray(d["pf"]) for d in srcs]); print("policy features", PF.shape, flush=True)
    moves = np.concatenate([d["moves"].astype(np.int16) for d in srcs])
    lens = np.concatenate([np.diff(d["offsets"]) for d in srcs])
    offsets = np.zeros(len(lens) + 1, np.int64); offsets[1:] = np.cumsum(lens)
    return moves, offsets, np.concatenate(G), np.concatenate(Y), np.concatenate(C), ncls


def loader(moves, offsets, G, Y, C, perm, bs, L, spe):
    qq = queue.Queue(maxsize=6)
    def work():
        for b in range(spe):
            bi = perm[b * bs:(b + 1) * bs]
            qq.put((*make_batch(moves, offsets, G[bi], C[bi], L, PF), Y[bi]))
        qq.put(None)
    for _ in range(1): threading.Thread(target=work, daemon=True).start()
    while True:
        item = qq.get()
        if item is None: return
        yield item


if __name__ == "__main__":
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    moves, offsets, G, Y, C, ncls = build_data()
    moves64 = moves  # numba handles int16 directly
    N = len(Y)
    print(f"classes {ncls} games {N} moves {moves.nbytes / 2**20:.0f}MB", flush=True)
    vals = [make_val2("public", 0), make_val2("private", 0)]
    model = Encoder3(args.dim, args.layers, args.maxlen, r=args.r).to(dev)
    arc = SubCenterArc(256, ncls, m=args.margin).to(dev)
    opt = torch.optim.AdamW([{"params": model.parameters(), "weight_decay": 0.05},
                             {"params": arc.parameters(), "weight_decay": 0.0}], lr=args.lr)
    spe = N // args.bs; steps = args.epochs * spe; warm = 1000
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    step = 0; best = -1; ep0 = 0
    last = os.path.join(CACHE, f"{args.tag}_last.pt")
    if args.resume and os.path.exists(last):
        ck = torch.load(last, weights_only=False)
        model.load_state_dict(ck["model"]); arc.load_state_dict(ck["arc"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        step, best, ep0 = ck["step"], ck["best"], ck["ep"] + 1
        np.random.set_state(ck["np_rng"]); torch.set_rng_state(ck["torch_rng"])
        print(f"resumed after ep{ck['ep']} step {step} best {best:.4f}", flush=True)
    for ep in range(ep0, args.epochs):
        perm = np.random.permutation(N); t0 = time.time(); tot = 0
        for b, (X, O, Fb, P, y) in enumerate(loader(moves, offsets, G, Y, C, perm, args.bs, args.maxlen, spe)):
            arc.m_cur = arc.m * min(1.0, step / (2 * spe))
            X, O, Fb, P, y = to_dev(X, O, Fb, P, y)
            if np.random.rand() < 0.5:
                cut = np.random.randint(40, args.maxlen); X = X.clone(); X[:, cut:] = 0
            with torch.autocast("cuda", torch.bfloat16):
                loss = arc(model(X, O, Fb, P).float(), y)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); step += 1
            tot += loss.item()
            if step % 1000 == 0:
                print(f"  step {step} loss {tot / (b + 1):.3f} {(b + 1) / (time.time() - t0):.1f} it/s mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G", flush=True)
        res = []
        for c, q in vals:
            S = profiles(embed(model, q, args.maxlen), q["question"], 400) @ profiles(embed(model, c, args.maxlen), c["player"], c["player"].max() + 1).T
            res.append((score(S, q["answer"]), score(csls(S), q["answer"])))
        raw = np.mean([r[0] for r in res]); cs = np.mean([r[1] for r in res])
        print(f"[{args.tag} ep{ep}] val2 raw={raw:.4f} csls={cs:.4f} loss {tot / spe:.3f} {time.time() - t0:.0f}s", flush=True)
        if cs > best:
            best = cs; torch.save(model.state_dict(), os.path.join(CACHE, f"{args.tag}.pt"))
        torch.save({"model": model.state_dict(), "arc": arc.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "step": step, "best": best, "ep": ep, "np_rng": np.random.get_state(), "torch_rng": torch.get_rng_state()}, last + ".tmp")
        os.replace(last + ".tmp", last)
    print("best", best)
