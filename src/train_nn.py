"""Game encoder (Transformer over move sequence) trained with sub-center ArcFace over training players.
Player vector = mean of L2-normalised game embeddings (behavioural stylometry, McIlroy-Young et al. 2021)."""
import argparse, math, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from common import load, CACHE, report
from selfval import make_selfval

ap = argparse.ArgumentParser()
ap.add_argument("--maxlen", type=int, default=192)
ap.add_argument("--dim", type=int, default=384)
ap.add_argument("--layers", type=int, default=6)
ap.add_argument("--epochs", type=int, default=12)
ap.add_argument("--bs", type=int, default=512)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--min_games", type=int, default=5)
ap.add_argument("--tag", default="nn1")
args = ap.parse_args()
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True


def pack(d, idx, L, own=None):
    """Return (tokens[N,L] int64 with 0=pad, point+1 otherwise; own[N,L] bool for the player's own moves)."""
    mv, off = d["moves"], d["offsets"]
    X = np.zeros((len(idx), L), np.int64)
    for k, i in enumerate(idx):
        g = mv[off[i]:off[i + 1]][:L]; X[k, :len(g)] = g.astype(np.int64) + 1
    O = np.zeros((len(idx), L), bool)
    col = np.zeros(len(idx), np.int64) if own is None else own
    for c in (0, 1):
        O[col == c, c::2] = True
    return X, O


class Encoder(nn.Module):
    def __init__(self, dim, layers, L, out=256):
        super().__init__()
        self.tok = nn.Embedding(363, dim, padding_idx=0)
        self.side = nn.Embedding(2, dim)
        self.pos = nn.Embedding(L, dim)
        self.row = nn.Embedding(20, dim); self.colm = nn.Embedding(20, dim)
        layer = nn.TransformerEncoderLayer(dim, 8, dim * 4, 0.1, batch_first=True, norm_first=True, activation="gelu")
        self.tf = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(nn.Linear(dim * 2, dim), nn.GELU(), nn.Linear(dim, out))

    def forward(self, X, O):
        p = (X - 1).clamp(min=0)
        r = torch.where(X > 0, p // 19 + 1, 0); c = torch.where(X > 0, p % 19 + 1, 0)
        ar = torch.arange(X.shape[1], device=X.device)
        h = self.tok(X) + self.side(O.long()) + self.pos(ar)[None] + self.row(r) + self.colm(c)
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


@torch.no_grad()
def embed(model, d, L, own=None, bs=2048):
    model.eval(); out = []
    idx = np.arange(len(d["offsets"]) - 1)
    for s in range(0, len(idx), bs):
        X, O = pack(d, idx[s:s + bs], L, None if own is None else own[s:s + bs])
        with torch.autocast("cuda", torch.bfloat16):
            out.append(model(torch.from_numpy(X).to(dev), torch.from_numpy(O).to(dev)).float().cpu())
    model.train()
    return torch.cat(out).numpy()


def player_sim(Ec, cp, Eq, qq):
    nc, nq = cp.max() + 1, qq.max() + 1
    Pc = np.zeros((nc, Ec.shape[1]), np.float32); np.add.at(Pc, cp, Ec)
    Pq = np.zeros((nq, Eq.shape[1]), np.float32); np.add.at(Pq, qq, Eq)
    Pc /= np.linalg.norm(Pc, axis=1, keepdims=True); Pq /= np.linalg.norm(Pq, axis=1, keepdims=True)
    return Pq @ Pc.T


if __name__ == "__main__":
    tr = load("train")
    # black games, HD<=1, as in the test set; also white games of the same players as extra signal
    m = (tr["hd"] <= 1)
    cnt = np.bincount(tr["player"][m & (tr["color"] == 0)], minlength=tr["player"].max() + 1)
    keep_p = np.where(cnt >= args.min_games)[0]
    pm = -np.ones(tr["player"].max() + 1, np.int64); pm[keep_p] = np.arange(len(keep_p))
    idx = np.where(m & (pm[tr["player"]] >= 0))[0]
    y_all = pm[tr["player"][idx]]; own_all = tr["color"][idx].astype(np.int64)
    print(f"classes {len(keep_p)} games {len(idx)} (black {np.sum(own_all == 0)})", flush=True)
    X_all, O_all = pack(tr, idx, args.maxlen, own_all)
    X_all, O_all, y_t = torch.from_numpy(X_all), torch.from_numpy(O_all), torch.from_numpy(y_all)

    vals = {sp: make_selfval(sp) for sp in ("public",)}
    model = Encoder(args.dim, args.layers, args.maxlen).to(dev)
    arc = SubCenterArc(256, len(keep_p)).to(dev)
    opt = torch.optim.AdamW([{'params': model.parameters(), 'weight_decay': 0.05}, {'params': arc.parameters(), 'weight_decay': 0.0, 'lr': args.lr}], lr=args.lr)
    steps = args.epochs * (len(idx) // args.bs); warm = 500
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    step = 0; best = -1
    for ep in range(args.epochs):
        perm = torch.randperm(len(idx)); t0 = time.time(); tot = 0
        for b in range(len(idx) // args.bs):
            bi = perm[b * args.bs:(b + 1) * args.bs]
            arc.m_cur = arc.m * min(1.0, step / (2 * (len(idx) // args.bs)))
            X, O, y = X_all[bi].to(dev, non_blocking=True), O_all[bi].to(dev), y_t[bi].to(dev)
            # random truncation: robustness to game length
            if np.random.rand() < 0.5:
                cut = np.random.randint(40, args.maxlen); X = X.clone(); X[:, cut:] = 0
            with torch.autocast("cuda", torch.bfloat16):
                loss = arc(model(X, O).float(), y)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); step += 1
            tot += loss.item()
            if step % 200 == 0:
                print(f'  step {step} loss {tot/(b+1):.3f} {(b+1)/(time.time()-t0):.1f} it/s mem {torch.cuda.max_memory_allocated()/2**30:.1f}G', flush=True)
        msg = f"ep {ep} loss {tot / (b + 1):.3f} {time.time() - t0:.0f}s"
        for sp, (c, q) in vals.items():
            S = player_sim(embed(model, c, args.maxlen), c["player"], embed(model, q, args.maxlen), q["question"])
            r = report(S, q, f"{args.tag} ep{ep} selfval {sp}")
            if r["score"] > best:
                best = r["score"]; torch.save(model.state_dict(), os.path.join(CACHE, f"{args.tag}.pt"))
        print(msg, flush=True)
    print("best", best)
