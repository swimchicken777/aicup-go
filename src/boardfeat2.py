"""boardfeat + 7x7 local shape patch before each move (0 empty, 1 own, 2 opp, 3 off-board).
Per-move tactical features from a full board simulation (numba). For each move, from the mover's view:
  0 captures made        (0,1,2,3+)            -> 4
  1 liberties of own group after move (1,2,3,4+) -> 4
  2 puts an opponent group in atari (0/1)     -> 2
  3 own / opponent adjacent stones before move: own*5+opp (0..24) -> 25
  4 nearest stone distance (Chebyshev) before move: 1,2,3,4+, empty board -> 5
  5 was own group in atari before the move and this move touches it (saving) -> 2
"""
import numpy as np
from numba import njit

NF = 6
CARD = (4, 4, 2, 25, 5, 2)
R = 4  # simulator always emits 9x9; models crop to their own radius
PS = (2 * R + 1) ** 2


@njit(cache=True, nogil=True)
def _group(board, start, color, mark, stamp, stack):
    """flood fill; returns (size, liberties). marks stones with stamp."""
    n = 0; libs = 0
    sp = 0; stack[sp] = start; sp += 1; mark[start] = stamp
    libmark = np.zeros(361, np.int8)
    while sp > 0:
        sp -= 1; p = stack[sp]; n += 1
        r = p // 19; c = p % 19
        for k in range(4):
            if k == 0:
                if r == 0: continue
                q = p - 19
            elif k == 1:
                if r == 18: continue
                q = p + 19
            elif k == 2:
                if c == 0: continue
                q = p - 1
            else:
                if c == 18: continue
                q = p + 1
            v = board[q]
            if v == 0:
                if libmark[q] == 0:
                    libmark[q] = 1; libs += 1
            elif v == color and mark[q] != stamp:
                mark[q] = stamp; stack[sp] = q; sp += 1
    return n, libs


@njit(cache=True, nogil=True)
def _remove(board, start, color, stack):
    sp = 0; stack[sp] = start; sp += 1; board[start] = 0; n = 0
    while sp > 0:
        sp -= 1; p = stack[sp]; n += 1
        r = p // 19; c = p % 19
        for k in range(4):
            if k == 0:
                if r == 0: continue
                q = p - 19
            elif k == 1:
                if r == 18: continue
                q = p + 19
            elif k == 2:
                if c == 0: continue
                q = p - 1
            else:
                if c == 18: continue
                q = p + 1
            if board[q] == color:
                board[q] = 0; stack[sp] = q; sp += 1
    return n


@njit(cache=True, nogil=True)
def game_features(mv, L, out, patch):
    """mv: moves of one game; writes out[:min(len,L), NF]."""
    board = np.zeros(361, np.int8)
    mark = np.zeros(361, np.int32); stamp = 0
    stack = np.zeros(400, np.int32)
    n = min(len(mv), L)
    nstones = 0
    for i in range(n):
        p = mv[i]; me = 1 if i % 2 == 0 else 2; op = 3 - me
        r = p // 19; c = p % 19
        j = 0
        for dr in range(-R, R + 1):
            for dc in range(-R, R + 1):
                rr = r + dr; cc = c + dc
                if rr < 0 or rr > 18 or cc < 0 or cc > 18:
                    patch[i, j] = 3
                else:
                    v = board[rr * 19 + cc]
                    patch[i, j] = 0 if v == 0 else (1 if v == me else 2)
                j += 1
        # adjacency before move, saving-from-atari
        own_adj = 0; opp_adj = 0; saving = 0
        for k in range(4):
            if k == 0:
                if r == 0: continue
                q = p - 19
            elif k == 1:
                if r == 18: continue
                q = p + 19
            elif k == 2:
                if c == 0: continue
                q = p - 1
            else:
                if c == 18: continue
                q = p + 1
            if board[q] == me:
                own_adj += 1
                stamp += 1; sz, lb = _group(board, q, me, mark, stamp, stack)
                if lb == 1: saving = 1
            elif board[q] == op:
                opp_adj += 1
        # nearest stone distance
        dist = 4
        if nstones == 0:
            dist = 4  # bucket 4 = empty board
        else:
            dist = 3
            found = False
            for d in range(1, 4):
                for rr in range(max(0, r - d), min(18, r + d) + 1):
                    for cc in range(max(0, c - d), min(18, c + d) + 1):
                        if board[rr * 19 + cc] != 0:
                            found = True
                if found:
                    dist = d - 1
                    break
        # play and capture
        if board[p] != 0:
            # occupied (should not happen in legal data) -> skip simulation
            out[i, 0] = 0; out[i, 1] = 3; out[i, 2] = 0; out[i, 3] = min(own_adj, 4) * 5 + min(opp_adj, 4); out[i, 4] = dist; out[i, 5] = saving
            continue
        board[p] = me; nstones += 1
        caps = 0; atari = 0
        for k in range(4):
            if k == 0:
                if r == 0: continue
                q = p - 19
            elif k == 1:
                if r == 18: continue
                q = p + 19
            elif k == 2:
                if c == 0: continue
                q = p - 1
            else:
                if c == 18: continue
                q = p + 1
            if board[q] == op:
                stamp += 1; sz, lb = _group(board, q, op, mark, stamp, stack)
                if lb == 0:
                    removed = _remove(board, q, op, stack); caps += removed; nstones -= removed
        for k in range(4):
            if k == 0:
                if r == 0: continue
                q = p - 19
            elif k == 1:
                if r == 18: continue
                q = p + 19
            elif k == 2:
                if c == 0: continue
                q = p - 1
            else:
                if c == 18: continue
                q = p + 1
            if board[q] == op:
                stamp += 1; sz, lb = _group(board, q, op, mark, stamp, stack)
                if lb == 1: atari = 1
        stamp += 1; sz, mylib = _group(board, p, me, mark, stamp, stack)
        out[i, 0] = min(caps, 3); out[i, 1] = min(max(mylib, 1), 4) - 1; out[i, 2] = atari
        out[i, 3] = min(own_adj, 4) * 5 + min(opp_adj, 4); out[i, 4] = dist; out[i, 5] = saving


@njit(cache=True, nogil=True)
def all_features(moves, offsets, idx, L):
    out = np.zeros((len(idx), L, NF), np.int8)
    patch = np.zeros((len(idx), L, PS), np.int8)
    for k in range(len(idx)):
        g = idx[k]
        game_features(moves[offsets[g]:offsets[g + 1]], L, out[k], patch[k])
    return out, patch


if __name__ == "__main__":
    import time
    from common import load
    q = load("cand2_public"); mv = q["moves"].astype(np.int64)
    all_features(mv, q["offsets"], np.arange(4, dtype=np.int64), 256)
    t = time.time(); F, P = all_features(mv, q["offsets"], np.arange(256, dtype=np.int64), 256)
    print("256 games", time.time() - t, "s", F.shape, P.shape)
    print(P[0, 10].reshape(7, 7))
    import boardfeat
    F0 = boardfeat.all_features(mv, q["offsets"], np.arange(256, dtype=np.int64), 256)
    print("matches old features:", (F0 == F).all())
