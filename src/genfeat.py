"""Board planes for the style-conditioned policy network (policy.py).
For requested move indices t of a game, emits the position BEFORE move t from the mover's view:
  0 own  1 opp  2 empty  3-5 own groups with 1/2/3+ libs  6-8 opp groups with 1/2/3+ libs
  9-12 moves t-1..t-4 (one-hot)  13 ones (on-board)  14 mover is black
Target = move t."""
import numpy as np
from numba import njit
from boardfeat2 import _group, _remove

NP = 15


@njit(cache=True, nogil=True)
def _libmap(board, out_own, out_opp, me, mark, stamp, stack, libv):
    # liberty count per stone via flood fill once per group
    for p in range(361):
        libv[p] = 0
    seen = np.zeros(361, np.int8)
    for p in range(361):
        v = board[p]
        if v == 0 or seen[p]:
            continue
        stamp += 1
        sz, lb = _group(board, p, v, mark, stamp, stack)
        for q in range(361):
            if mark[q] == stamp:
                seen[q] = 1; libv[q] = lb
    return stamp


@njit(cache=True, nogil=True)
def game_positions(mv, ts, planes, targets):
    """ts: sorted move indices (< len(mv)); fills planes[k] (NP,19,19) and targets[k]."""
    board = np.zeros(361, np.int8)
    mark = np.zeros(361, np.int32); stamp = 0
    stack = np.zeros(400, np.int32); libv = np.zeros(361, np.int32)
    k = 0; nT = len(ts)
    for i in range(len(mv)):
        while k < nT and ts[k] == i:
            me = 1 if i % 2 == 0 else 2; op = 3 - me
            stamp = _libmap(board, planes, planes, me, mark, stamp, stack, libv)
            for p in range(361):
                r = p // 19; c = p % 19; v = board[p]
                if v == me:
                    planes[k, 0, r, c] = 1
                    planes[k, 3 + min(libv[p], 3) - 1, r, c] = 1
                elif v == op:
                    planes[k, 1, r, c] = 1
                    planes[k, 6 + min(libv[p], 3) - 1, r, c] = 1
                else:
                    planes[k, 2, r, c] = 1
                planes[k, 13, r, c] = 1
                if me == 1:
                    planes[k, 14, r, c] = 1
            for back in range(1, 5):
                if i - back >= 0:
                    q = mv[i - back]; planes[k, 8 + back, q // 19, q % 19] = 1
            targets[k] = mv[i]
            k += 1
        if k >= nT:
            break
        # play move i
        p = mv[i]; me = 1 if i % 2 == 0 else 2; op = 3 - me
        if board[p] != 0:
            continue
        board[p] = me
        r = p // 19; c = p % 19
        for d in range(4):
            if d == 0:
                if r == 0: continue
                q = p - 19
            elif d == 1:
                if r == 18: continue
                q = p + 19
            elif d == 2:
                if c == 0: continue
                q = p - 1
            else:
                if c == 18: continue
                q = p + 1
            if board[q] == op:
                stamp += 1; sz, lb = _group(board, q, op, mark, stamp, stack)
                if lb == 0:
                    _remove(board, q, op, stack)
        stamp += 1; sz, lb = _group(board, p, me, mark, stamp, stack)
        if lb == 0:
            _remove(board, p, me, stack)   # suicide (rare/illegal) -> remove
    return k


@njit(cache=True, nogil=True)
def batch_positions(moves, offsets, gidx, tidx, counts):
    """gidx[i] game, tidx[sum(counts[:i]):...] its sorted move indices. Returns planes, targets."""
    n = counts.sum()
    planes = np.zeros((n, NP, 19, 19), np.int8); targets = np.zeros(n, np.int64)
    s = 0
    for i in range(len(gidx)):
        g = gidx[i]; m = counts[i]
        game_positions(moves[offsets[g]:offsets[g + 1]], tidx[s:s + m], planes[s:s + m], targets[s:s + m])
        s += m
    return planes, targets


if __name__ == "__main__":
    import time
    from common import load
    d = load("cand2_public"); mv = d["moves"]; off = d["offsets"].astype(np.int64)
    g = np.arange(64, dtype=np.int64); cnt = np.full(64, 8, np.int64)
    rng = np.random.default_rng(0)
    t = np.concatenate([np.sort(rng.choice(off[i + 1] - off[i], 8, replace=False)) for i in range(64)]).astype(np.int64)
    batch_positions(mv, off, g[:2], t[:16], cnt[:2])
    t0 = time.time(); P, y = batch_positions(mv, off, g, t, cnt); print("512 positions", time.time() - t0, "s", P.shape)
    k = 40; print("move", t[5], "target", y[5]); print((P[5, 0] - P[5, 1]).astype(int)); print("last move plane", np.argwhere(P[5, 9]))
    assert P[5, 2].reshape(-1)[y[5]] == 1, "target must be empty"
    print("targets empty:", np.mean([P[i, 2].reshape(-1)[y[i]] for i in range(len(y))]))
