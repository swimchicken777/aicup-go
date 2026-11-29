"""Rank-conditioned human move predictor (Maia-like ResNet on genfeat planes) + per-move features.
  python policy.py train --fold F   : trains on players with player % 2 == F (HD<=1 games, the player's own moves)
  python policy.py feat             : train games of fold f get net(1-f) (out-of-sample); test sets use net0
Per-move features, int8 = round(100 * v), aligned with d['moves'] -> cache/pf_<name>.npy
  0-9  log p_r(move) / 20 (clamped at -20) for rank heads D,C,B,A,1D..6D
  10   entropy of the rank-averaged distribution / 5
  11   log2(1 + #points more likely than the move under the averaged distribution) / 8.5"""
import argparse, os, time, threading, queue
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
from genfeat import batch_positions, NP
from common import load, CACHE

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["train", "feat", "bench"])
ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--blocks", type=int, default=8)
ap.add_argument("--ch", type=int, default=128)
ap.add_argument("--steps", type=int, default=12000)
ap.add_argument("--games", type=int, default=256, help="games per batch")
ap.add_argument("--per", type=int, default=16, help="positions per game")
ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--only", default="", help="feat: comma list of dataset names")
args = ap.parse_args() if __name__ == "__main__" else ap.parse_args(["bench"])
dev = "cuda"
NF = 12
torch.backends.cudnn.benchmark = True


class Res(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False); s.b1 = nn.BatchNorm2d(c)
        s.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False); s.b2 = nn.BatchNorm2d(c)

    def forward(s, x): return F.relu(x + s.b2(s.c2(F.relu(s.b1(s.c1(x))))))


class PolicyNet(nn.Module):
    def __init__(s, blocks=8, ch=128, nr=10):
        super().__init__()
        s.inp = nn.Sequential(nn.Conv2d(NP, ch, 5, padding=2, bias=False), nn.BatchNorm2d(ch), nn.ReLU())
        s.body = nn.Sequential(*[Res(ch) for _ in range(blocks)])
        s.out = nn.Conv2d(ch, nr, 1)

    def forward(s, x):
        """x float planes [B,NP,19,19] -> log-probs [B,nr,361], occupied points masked."""
        lg = s.out(s.body(s.inp(x))).flatten(2).float()
        lg = lg.masked_fill((x[:, 2].flatten(1) == 0)[:, None, :], -1e4)
        return lg.log_softmax(-1)


def sym_tables():
    idx = torch.arange(361).view(1, 1, 19, 19); inv = []
    for k in range(8):
        t = apply_sym(idx, k).flatten(); iv = torch.empty_like(t); iv[t] = torch.arange(361); inv.append(iv)
    return torch.stack(inv)


def apply_sym(x, k):
    if k & 4: x = x.flip(-1)
    return torch.rot90(x, k & 3, (-2, -1))


def sampler(tr, games, rng, out_q):
    mv = tr["moves"]; off = tr["offsets"].astype(np.int64); col = tr["color"]; rank = tr["rank"]
    while True:
        g = rng.choice(games, args.games).astype(np.int64); ts, cnt = [], []
        for gi in g:
            own = np.arange(col[gi], off[gi + 1] - off[gi], 2); k = min(args.per, len(own))
            ts.append(np.sort(rng.choice(own, k, replace=False))); cnt.append(k)
        P, y = batch_positions(mv, off, g, np.concatenate(ts).astype(np.int64), np.array(cnt, np.int64))
        out_q.put((P, y, np.repeat(rank[g], cnt).astype(np.int64)))


def train():
    tr = load("train")
    ok = (tr["hd"] <= 1) & (tr["player"] % 2 == args.fold)
    rng = np.random.default_rng(args.fold); games = rng.permutation(np.where(ok)[0])
    val_g, games = games[:3000], games[3000:]
    print(f"fold {args.fold}: {len(games)} train games", flush=True)
    q = queue.Queue(maxsize=24)
    for i in range(6): threading.Thread(target=sampler, args=(tr, games, np.random.default_rng(100 * args.fold + i), q), daemon=True).start()
    vq = queue.Queue(maxsize=4); threading.Thread(target=sampler, args=(tr, val_g, np.random.default_rng(999), vq), daemon=True).start()
    val = [vq.get() for _ in range(4)]
    net = PolicyNet(args.blocks, args.ch).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    warm = 500
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(s, args.steps) / args.steps)))
    INV = sym_tables().to(dev); t0 = time.time(); tot = 0; acc = 0
    for step in range(1, args.steps + 1):
        P, y, r = q.get()
        x = torch.from_numpy(P).to(dev, non_blocking=True).float(); y = torch.from_numpy(y).to(dev); r = torch.from_numpy(r).to(dev)
        k = np.random.randint(8); x = apply_sym(x, k).contiguous(memory_format=torch.channels_last); y = INV[k][y]
        with torch.autocast("cuda", torch.bfloat16):
            lp = net(x)
        lr_ = lp[torch.arange(len(r), device=dev), r]
        loss = F.nll_loss(lr_, y)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
        tot += loss.item(); acc += (lr_.argmax(-1) == y).float().mean().item()
        if step % 500 == 0:
            net.eval(); va, vl, vm = [], [], []
            with torch.no_grad():
                for P, y, r in val:
                    x = torch.from_numpy(P).to(dev).float().contiguous(memory_format=torch.channels_last)
                    y = torch.from_numpy(y).to(dev); r = torch.from_numpy(r).to(dev)
                    with torch.autocast("cuda", torch.bfloat16):
                        lp = net(x)
                    own = lp[torch.arange(len(r), device=dev), r]
                    va.append((own.argmax(-1) == y).float().mean().item()); vl.append(F.nll_loss(own, y).item())
                    vm.append((lp.gather(2, y[:, None, None].expand(-1, 10, 1))[..., 0].argmax(1) == r).float().mean().item())
            net.train()
            print(f"step {step} loss {tot / 500:.3f} acc {acc / 500:.3f} | val nll {np.mean(vl):.3f} acc {np.mean(va):.3f} "
                  f"rank-head-argmax=rank {np.mean(vm):.3f} | {500 * len(y) / (time.time() - t0):.0f} pos/s", flush=True)
            tot = acc = 0; t0 = time.time()
            torch.save(net.state_dict(), f"{CACHE}/policy_f{args.fold}.pt")


def load_net(f):
    net = PolicyNet(args.blocks, args.ch).to(dev).to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(f"{CACHE}/policy_f{f}.pt")); net.eval(); return net


@torch.no_grad()
def feats(net, P, y):
    out = []
    for s in range(0, len(y), 8192):
        x = torch.from_numpy(P[s:s + 8192]).to(dev).float().contiguous(memory_format=torch.channels_last)
        t = torch.from_numpy(y[s:s + 8192]).to(dev)
        with torch.autocast("cuda", torch.bfloat16):
            lp = net(x)                                                    # [B,10,361]
        own = lp.gather(2, t[:, None, None].expand(-1, 10, 1))[..., 0].clamp(min=-20) / 20
        mlp = torch.logsumexp(lp, 1) - np.log(10.0)                         # averaged distribution
        ent = -(mlp.exp() * mlp.clamp(min=-30)).sum(-1) / 5
        mt = mlp.gather(1, t[:, None]); rk = torch.log2(1 + (mlp > mt).sum(-1).float()) / 8.5
        v = torch.cat([own, ent[:, None], rk[:, None]], 1)
        out.append((v * 100).round().clamp(-127, 127).to(torch.int8).cpu().numpy())
    return np.concatenate(out)


def feat_dataset(name, nets, which=None):
    d = load(name); mv = d["moves"]; off = d["offsets"].astype(np.int64); n = len(off) - 1
    which = np.zeros(n, np.int64) if which is None else which
    out = np.zeros((len(mv), NF), np.int8); t0 = time.time()
    for f in np.unique(which):
        gl = np.where(which == f)[0]; chunks = [gl[i:i + 256] for i in range(0, len(gl), 256)]
        def build(g):
            cnt = (off[g + 1] - off[g]).astype(np.int64)
            t = np.concatenate([np.arange(c) for c in cnt]).astype(np.int64)
            P, y = batch_positions(mv, off, g.astype(np.int64), t, cnt); return g, P, y
        with ThreadPoolExecutor(8) as ex:
            futs = [ex.submit(build, chunks[i]) for i in range(min(16, len(chunks)))]
            for i in range(len(chunks)):
                g, P, y = futs[i].result(); futs[i] = None
                if i + 16 < len(chunks): futs.append(ex.submit(build, chunks[i + 16]))
                v = feats(nets[f], P, y); s = 0
                for gi in g:
                    L = off[gi + 1] - off[gi]; out[off[gi]:off[gi + 1]] = v[s:s + L]; s += L
                if i % 200 == 0: print(f"  {name} net{f} chunk {i}/{len(chunks)} {time.time() - t0:.0f}s", flush=True)
    np.save(f"{CACHE}/pf_{name}.npy", out); print(name, "done", out.shape, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    if args.mode == "train": train()
    elif args.mode == "bench":
        net = PolicyNet(args.blocks, args.ch).to(dev).to(memory_format=torch.channels_last)
        x = torch.randn(4096, NP, 19, 19, device=dev).contiguous(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters())
        for i in range(13):
            if i == 3: torch.cuda.synchronize(); t0 = time.time()
            with torch.autocast("cuda", torch.bfloat16): l = net(x)[:, 0, 0].mean()
            opt.zero_grad(); l.backward(); opt.step()
        torch.cuda.synchronize(); print("train pos/s", 10 * 4096 / (time.time() - t0))
        tr = load("train"); off = tr["offsets"].astype(np.int64); g = np.arange(256, dtype=np.int64)
        cnt = (off[g + 1] - off[g]); t = np.concatenate([np.arange(c) for c in cnt]).astype(np.int64)
        batch_positions(tr["moves"], off, g[:2], t[:cnt[:2].sum()], cnt[:2])
        t0 = time.time(); P, y = batch_positions(tr["moves"], off, g, t, cnt); print("planes pos/s (1 thread)", len(y) / (time.time() - t0))
    else:
        nets = [load_net(0), load_net(1)]
        names = args.only.split(",") if args.only else ["cand2_public", "query2_public", "cand2_private", "query2_private",
                                                         "cand_public", "query_public", "cand_private", "query_private", "train"]
        for nm in names:
            if nm == "train":
                tr = load("train"); feat_dataset("train", nets, which=1 - (tr["player"] % 2)); del tr
            else:
                feat_dataset(nm, nets)
