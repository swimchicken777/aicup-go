"""Encoder4: modernised Encoder3 backbone (same inputs / data / loss as train_nn3.py).
  RMSNorm + QK-norm, SwiGLU FFN, RoPE (+ absolute pos for game phase), SDPA (flash) attention,
  mean + multi-query attention pooling, optional Muon optimiser for hidden matrices, EMA weights for eval."""
import argparse, copy, math, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import train_nn3 as T3
from boardfeat2 import CARD, PS, R as RMAX
from val2 import make_val2

ap = argparse.ArgumentParser()
ap.add_argument("--maxlen", type=int, default=256)
ap.add_argument("--dim", type=int, default=256)
ap.add_argument("--layers", type=int, default=6)
ap.add_argument("--heads", type=int, default=8)
ap.add_argument("--r", type=int, default=3)
ap.add_argument("--epochs", type=int, default=14)
ap.add_argument("--bs", type=int, default=256)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--muon", action="store_true")
ap.add_argument("--muon_lr", type=float, default=0.02)
ap.add_argument("--ema", type=float, default=0.999)
ap.add_argument("--margin", type=float, default=0.25)
ap.add_argument("--cand2", action="store_true")
ap.add_argument("--cand2_all", action="store_true")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--tag", default="nn12")
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--drop", type=float, default=0.1)
ap.add_argument("--cand2_rep", type=int, default=3)
ap.add_argument("--init", default="", help="start from cache/{init}.pt and {init}_arc.pt (fine-tune)")
ap.add_argument("--frac", type=float, default=1.0, help="fraction of the data per epoch")
ap.add_argument("--tokdrop", type=float, default=0.0, help="prob. of dropping each move token (train aug)")
ap.add_argument("--spandrop", type=float, default=0.0, help="prob. of dropping one random span (<=30%% of the game)")
ap.add_argument("--pk", type=int, default=0, help="games per class per batch (0 = random batches)")
ap.add_argument("--set_w", type=float, default=0.5, help="weight of set-level losses (with --pk)")
ap.add_argument("--pl", default="")
ap.add_argument("--pl_thr", type=float, default=0.5)
ap.add_argument("--mv", type=int, default=0, help="multi-vector: M per-game vectors (one per pooling query), shared ArcFace")
ap.add_argument("--set_t", type=float, default=0.05, help="InfoNCE temperature for set losses")
args = ap.parse_args() if __name__ == "__main__" else ap.parse_args([])
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__(); self.w = nn.Parameter(torch.ones(d)); self.eps = eps
    def forward(self, x):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.w


def rope_cache(L, hd, base=10000.0):
    inv = 1.0 / base ** (torch.arange(0, hd, 2).float() / hd)
    f = torch.outer(torch.arange(L).float(), inv)
    return torch.cos(f), torch.sin(f)


def apply_rope(x, cos, sin):  # x [B,H,L,hd]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = cos[None, None, :x.shape[2]].to(x.dtype), sin[None, None, :x.shape[2]].to(x.dtype)
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)


class Block(nn.Module):
    def __init__(self, d, h, drop=0.1):
        super().__init__()
        self.h = h; self.p = drop; self.hd = d // h
        self.n1 = RMSNorm(d); self.n2 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False); self.o = nn.Linear(d, d, bias=False)
        self.qn = RMSNorm(self.hd); self.kn = RMSNorm(self.hd)
        hid = int(d * 8 / 3 / 32 + 0.5) * 32
        self.w12 = nn.Linear(d, 2 * hid, bias=False); self.w3 = nn.Linear(hid, d, bias=False)
        self.drop = nn.Dropout(drop)

    def forward(self, x, mask, cos, sin):
        B, L, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(self.qn(q), cos, sin), apply_rope(self.kn(k), cos, sin)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.o(a.transpose(1, 2).reshape(B, L, D)))
        g, u = self.w12(self.n2(x)).chunk(2, -1)
        return x + self.drop(self.w3(F.silu(g) * u))


class Encoder4(nn.Module):
    def __init__(self, dim, layers, L, heads=8, out=256, r=3, nq=4, drop=0.1, pf=0, mv=0):
        super().__init__()
        self.pf = pf; self.mv = mv
        if mv: nq = mv
        if pf: self.pfp = nn.Sequential(nn.Linear(pf, dim), nn.GELU(), nn.Linear(dim, dim))
        keep = [(i // (2 * RMAX + 1) - RMAX, i % (2 * RMAX + 1) - RMAX) for i in range(PS)]
        self.register_buffer("pidx", torch.tensor([i for i, (a, b) in enumerate(keep) if abs(a) <= r and abs(b) <= r]), persistent=False)
        ps = (2 * r + 1) ** 2
        self.tok = nn.Embedding(363, dim, padding_idx=0)
        self.side = nn.Embedding(2, dim); self.pos = nn.Embedding(L, dim)
        self.row = nn.Embedding(20, dim); self.colm = nn.Embedding(20, dim)
        self.feats = nn.ModuleList([nn.Embedding(c, dim) for c in CARD])
        self.patch = nn.Sequential(nn.Linear(ps * 4, dim), nn.GELU(), nn.Linear(dim, dim))
        self.d1 = nn.Embedding(226, dim); self.d2 = nn.Embedding(226, dim)
        self.blocks = nn.ModuleList([Block(dim, heads, drop) for _ in range(layers)])
        self.norm = RMSNorm(dim)
        cos, sin = rope_cache(L, dim // heads)
        self.register_buffer("cos", cos, persistent=False); self.register_buffer("sin", sin, persistent=False)
        self.pq = nn.Parameter(torch.randn(nq, dim) * 0.02)
        self.head = nn.Sequential(nn.Linear(dim * (2 + nq), dim), nn.GELU(), nn.Linear(dim, out))
        if mv: self.mvh = nn.ModuleList([nn.Sequential(nn.Linear(dim * 3, dim), nn.GELU(), nn.Linear(dim, out)) for _ in range(mv)])

    def forward(self, X, O, Fb, P, PF=None):
        p = (X - 1).clamp(min=0)
        r = torch.where(X > 0, p // 19 + 1, 0); c = torch.where(X > 0, p % 19 + 1, 0)
        ar = torch.arange(X.shape[1], device=X.device)
        h = self.tok(X) + self.side(O.long()) + self.pos(ar)[None] + self.row(r) + self.colm(c)
        if self.pf: h = h + self.pfp(PF.to(h.dtype) / 100)
        Fb = Fb.long()
        for j, emb in enumerate(self.feats): h = h + emb(Fb[..., j])
        h = h + self.patch(F.one_hot(P[..., self.pidx].long(), 4).flatten(-2).to(h.dtype))
        h = h + self.d1(T3.Encoder3.delta(r, c, 1)) + self.d2(T3.Encoder3.delta(r, c, 2))
        pad = X == 0
        mask = (~pad)[:, None, None, :]
        for b in self.blocks: h = b(h, mask, self.cos, self.sin)
        h = self.norm(h)
        own = O & ~pad
        m_own = own.unsqueeze(-1).to(h.dtype); m_all = (~pad).unsqueeze(-1).to(h.dtype)
        a = (h * m_own).sum(1) / m_own.sum(1).clamp(min=1); b_ = (h * m_all).sum(1) / m_all.sum(1).clamp(min=1)
        att = torch.einsum("bld,qd->bql", h, self.pq.to(h.dtype)) / math.sqrt(h.shape[-1])
        att = att.masked_fill(~own[:, None, :], float("-inf")).softmax(-1).nan_to_num(0.0)
        pooled = torch.einsum("bql,bld->bqd", att, h)
        if self.mv:   # M vectors, each L2-normalised; concatenated / sqrt(M) so cosine of concat = mean per-vector cosine
            vs = [F.normalize(hd(torch.cat([a, b_, pooled[:, i]], -1)).float(), dim=-1) for i, hd in enumerate(self.mvh)]
            return torch.cat(vs, -1) / math.sqrt(self.mv)
        pooled = pooled.flatten(1)
        return F.normalize(self.head(torch.cat([a, b_, pooled], -1)).float(), dim=-1)


# ---------------- Muon (Keller Jordan) ----------------
def newton_schulz(G, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16(); tr = X.size(0) > X.size(1)
    if tr: X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T; B = b * A + c * A @ A; X = a * X + B @ X
    return (X.T if tr else X).to(G.dtype)


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, wd=0.01):
        super().__init__(params, dict(lr=lr, momentum=momentum, wd=wd))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None: continue
                st = self.state[p]
                if "buf" not in st: st["buf"] = torch.zeros_like(p.grad)
                buf = st["buf"]; buf.mul_(g["momentum"]).add_(p.grad)
                u = newton_schulz(p.grad.add(buf, alpha=g["momentum"]))
                p.mul_(1 - g["lr"] * g["wd"])
                p.add_(u, alpha=-g["lr"] * max(1, p.size(0) / p.size(1)) ** 0.5)


def pk_perm(G, Y, K, rng):
    """Each class's games shuffled and chunked into groups of K (short groups padded by resampling);
    upsampled duplicates (same game listed several times) become extra passes. Groups are shuffled."""
    order = np.argsort(Y, kind="stable"); ys = Y[order]
    cuts = np.flatnonzero(np.diff(ys)) + 1; groups = []
    for idx in np.split(order, cuts):
        _, first = np.unique(G[idx], return_index=True); u = idx[first]
        for _ in range(max(1, len(idx) // len(u))):
            sh = rng.permutation(u)
            for i in range(0, len(sh), K):
                g = sh[i:i + K]
                if len(g) < K:
                    rest = np.setdiff1d(u, g); need = K - len(g)
                    g = np.concatenate([g, rng.choice(rest, need, replace=False) if len(rest) >= need else rng.choice(u, need)])
                groups.append(g)
    groups = np.stack(groups); return groups[rng.permutation(len(groups))].reshape(-1)


def set_losses(e, y, arc, K, temp):
    """e [B,D] normalised, batch = P groups of K games of one class. Random n in {1,2,3,5}:
    query = mean of n games, support = mean of the rest. ArcFace on query means + InfoNCE query->support."""
    P = e.shape[0] // K; e = e.view(P, K, -1); yc = y.view(P, K)[:, 0]
    n = int(np.random.choice([1, 2, 3, 5]))
    q = F.normalize(e[:, :n].mean(1), dim=-1); s = F.normalize(e[:, n:].mean(1), dim=-1)
    same = yc[:, None] == yc[None, :]
    logits = (q @ s.T) / temp
    logits = logits.masked_fill(same & ~torch.eye(P, dtype=torch.bool, device=e.device), float("-inf"))
    tgt = torch.arange(P, device=e.device)
    return arc(q, yc) + 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt))


def get_model(tag, dim=256, layers=6, L=256, r=3, heads=8, pf=0, mv=0):
    m = Encoder4(dim, layers, L, heads=heads, r=r, pf=pf, mv=mv).to(dev)
    m.load_state_dict(torch.load(os.path.join(T3.CACHE, f"{tag}.pt"))); m.eval(); return m


if __name__ == "__main__":
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    T3.args.cand2, T3.args.cand2_all, T3.args.cand2_rep = args.cand2, args.cand2_all, args.cand2_rep
    T3.args.pl, T3.args.pl_thr = args.pl, args.pl_thr
    moves, offsets, G, Y, C, ncls = T3.build_data()
    N = len(Y)
    if args.smoke: N = 256 * 300
    N = int(N * args.frac)
    print(f"classes {ncls} games {N}", flush=True)
    vals = [make_val2("public", 0), make_val2("private", 0)]
    pfd = 0 if T3.PF is None else T3.PF.shape[1]
    if os.environ.get("AICUP_PF"): assert pfd, "AICUP_PF set but policy features missing for some source"
    model = Encoder4(args.dim, args.layers, args.maxlen, heads=args.heads, r=args.r, drop=args.drop, pf=pfd, mv=args.mv).to(dev)
    ema = copy.deepcopy(model).eval()
    for q in ema.parameters(): q.requires_grad_(False)
    arc = T3.SubCenterArc(256, ncls, m=args.margin).to(dev)
    if args.init:
        model.load_state_dict(torch.load(os.path.join(T3.CACHE, f"{args.init}.pt")))
        ema.load_state_dict(model.state_dict())
        a0 = torch.load(os.path.join(T3.CACHE, f"{args.init}_arc.pt")); assert a0["ncls"] == ncls
        with torch.no_grad(): arc.W.copy_(a0["W"])
        arc.m_cur = arc.m
    print("params", sum(p.numel() for p in model.parameters()) / 1e6, "M", flush=True)
    hidden = [p for n, p in model.named_parameters() if n.startswith("blocks.") and p.ndim == 2]
    other = [p for n, p in model.named_parameters() if not (n.startswith("blocks.") and p.ndim == 2)]
    opts = []
    if args.muon:
        opts.append(Muon(hidden, lr=args.muon_lr))
        opts.append(torch.optim.AdamW([{"params": other, "weight_decay": 0.05}, {"params": arc.parameters(), "weight_decay": 0.0}], lr=args.lr))
    else:
        opts.append(torch.optim.AdamW([{"params": model.parameters(), "weight_decay": 0.05}, {"params": arc.parameters(), "weight_decay": 0.0}], lr=args.lr))
    spe = N // args.bs; steps = args.epochs * spe; warm = min(1000, steps // 10) if not args.init else 50
    lam = lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))
    scheds = [torch.optim.lr_scheduler.LambdaLR(o, lam) for o in opts]
    step = 0; best = -1
    for ep in range(args.epochs):
        perm = (pk_perm(G, Y, args.pk, np.random.default_rng(args.seed * 100 + ep)) if args.pk else np.random.permutation(len(Y)))[:N]
        t0 = time.time(); tot = 0
        for b, batch in enumerate(T3.loader(moves, offsets, G, Y, C, perm, args.bs, args.maxlen, spe)):
            arc.m_cur = arc.m if args.init else arc.m * min(1.0, step / (2 * spe))
            *inp, y = T3.to_dev(*batch); X = inp[0]
            if np.random.rand() < 0.5:
                cut = np.random.randint(40, args.maxlen); X = X.clone(); X[:, cut:] = 0
            if args.tokdrop or args.spandrop:
                X = X.clone(); B_, L_ = X.shape
                if args.tokdrop:
                    X[(torch.rand(B_, L_, device=X.device) < args.tokdrop) & (torch.arange(L_, device=X.device) > 0)] = 0
                if args.spandrop:
                    ar = torch.arange(L_, device=X.device)[None]
                    st = torch.randint(1, L_, (B_, 1), device=X.device); ln = (torch.rand(B_, 1, device=X.device) * 0.3 * L_).long()
                    on = torch.rand(B_, 1, device=X.device) < args.spandrop
                    X[on & (ar >= st) & (ar < st + ln)] = 0
            with torch.autocast("cuda", torch.bfloat16):
                e = model(X, *inp[1:]).float()
                if args.mv:
                    ev = e.view(e.shape[0], args.mv, -1) * math.sqrt(args.mv)
                    loss = sum(arc(ev[:, i], y) for i in range(args.mv)) / args.mv
                else: loss = arc(e, y)
                if args.pk: loss = loss + args.set_w * set_losses(e, y, arc, args.pk, args.set_t)
            for o in opts: o.zero_grad(set_to_none=True)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for o in opts: o.step()
            for s_ in scheds: s_.step()
            step += 1; tot += loss.item()
            with torch.no_grad():
                d = min(args.ema, (1 + step) / (10 + step))
                for pe, pm in zip(ema.parameters(), model.parameters()): pe.lerp_(pm, 1 - d)
            if step % 1000 == 0 or (args.smoke and step % 100 == 0):
                print(f"  step {step} loss {tot / (b + 1):.3f} {(b + 1) / (time.time() - t0):.1f} it/s mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G", flush=True)
        line = []
        for name, m in (("live", model), ("ema", ema)):
            res = []
            for c, q in vals:
                S = T3.profiles(T3.embed(m, q, args.maxlen), q["question"], 400) @ T3.profiles(T3.embed(m, c, args.maxlen), c["player"], c["player"].max() + 1).T
                res.append(T3.score(T3.csls(S), q["answer"]))
            cs = float(np.mean(res)); line.append(f"{name}={cs:.4f}")
            if cs > best:
                best = cs; torch.save(m.state_dict(), os.path.join(T3.CACHE, f"{args.tag}.pt"))
                torch.save({"W": arc.W.detach().cpu(), "ncls": ncls, "k": arc.k}, os.path.join(T3.CACHE, f"{args.tag}_arc.pt"))
        ema.eval()
        print(f"[{args.tag} ep{ep}] val2 csls {' '.join(line)} loss {tot / spe:.3f} {time.time() - t0:.0f}s", flush=True)
    print("best", best)
