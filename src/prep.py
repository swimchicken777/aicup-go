"""Parse all CSVs into compact numpy caches under cache/.

Each game set is stored as:
  moves   int16  concatenated move points (y*19+x), colors alternate B,W starting at B
  offsets int64  len = n_games+1
  hd      int8
plus per-set metadata (player index, color, rank, question index, ...).
"""
import csv, glob, os, re
import numpy as np

csv.field_size_limit(10**9)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "cache")
RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
MV = re.compile(r";[BW]\[([a-s])([a-s])\]")
HD = re.compile(r"HD\[(\d+)\]")


def parse(s):
    return [(ord(b) - 97) * 19 + (ord(a) - 97) for a, b in MV.findall(s)], int(HD.search(s).group(1))


class Builder:
    def __init__(self):
        self.moves, self.off, self.hd = [], [0], []

    def add(self, s):
        m, h = parse(s)
        self.moves.extend(m); self.off.append(len(self.moves)); self.hd.append(h)

    def arrays(self):
        return dict(moves=np.array(self.moves, np.int16), offsets=np.array(self.off, np.int64),
                    hd=np.array(self.hd, np.int8))


def prep_train():
    b = Builder(); pid, color, rank = [], [], []
    pmap = {}
    for r_i, rk in enumerate(RANKS):
        f = os.path.join(ROOT, "aicup2026-go-dataset", "training", f"train_{rk}.csv")
        for r in csv.DictReader(open(f, encoding="utf-8", newline="")):
            b.add(r["sgf_content"])
            pid.append(pmap.setdefault(r["player_id"], len(pmap)))
            color.append(0 if r["color"] == "B" else 1); rank.append(r_i)
        print("train", rk, len(pid))
    np.savez(os.path.join(CACHE, "train.npz"), **b.arrays(), player=np.array(pid, np.int32),
             color=np.array(color, np.int8), rank=np.array(rank, np.int8),
             player_names=np.array(list(pmap)))


def prep_test(split):
    b = Builder(); pid = []; pmap = {}
    f = os.path.join(ROOT, "tests", f"player_identification_candidates_{split}.csv")
    for r in csv.DictReader(open(f, encoding="utf-8", newline="")):
        b.add(r["sgf_content"]); pid.append(pmap.setdefault(r["player_id"], len(pmap)))
    np.savez(os.path.join(CACHE, f"cand_{split}.npz"), **b.arrays(), player=np.array(pid, np.int32),
             player_names=np.array(list(pmap)))
    b = Builder(); q = []; qids = []
    f = os.path.join(ROOT, "tests", f"player_identification_test_{split}.csv")
    for r in csv.DictReader(open(f, encoding="utf-8", newline="")):
        for i in range(1, int(r["num_games"]) + 1):
            b.add(r[f"sgf_{i}"]); q.append(len(qids))
        qids.append(r["question_id"])
    np.savez(os.path.join(CACHE, f"query_{split}.npz"), **b.arrays(), question=np.array(q, np.int32),
             question_ids=np.array(qids))
    print(split, "done", len(pid), len(q))


if __name__ == "__main__":
    os.makedirs(CACHE, exist_ok=True)
    prep_test("public"); prep_test("private"); prep_train()


def prep_test2(split):
    """New test set (v2): candidates have 10 games, both colours; queries 1/2/3/5 games, both colours."""
    b = Builder(); pid = []; col = []; pmap = {}
    f = os.path.join(ROOT, "tests", f"player_identification_candidates2_{split}.csv")
    for r in csv.DictReader(open(f, encoding="utf-8", newline="")):
        b.add(r["sgf_content"]); pid.append(pmap.setdefault(r["player_id"], len(pmap))); col.append(0 if r["color"] == "B" else 1)
    np.savez(os.path.join(CACHE, f"cand2_{split}.npz"), **b.arrays(), player=np.array(pid, np.int32),
             color=np.array(col, np.int8), player_names=np.array(list(pmap)))
    b = Builder(); q = []; qids = []; col = []; ng = []
    f = os.path.join(ROOT, "tests", f"player_identification_test2_{split}.csv")
    for r in csv.DictReader(open(f, encoding="utf-8", newline="")):
        n = int(r["num_games"]); ng.append(n)
        for i in range(1, n + 1):
            b.add(r[f"sgf_{i}"]); q.append(len(qids)); col.append(0 if r[f"color_{i}"] == "B" else 1)
        qids.append(r["question_id"])
    np.savez(os.path.join(CACHE, f"query2_{split}.npz"), **b.arrays(), question=np.array(q, np.int32),
             color=np.array(col, np.int8), question_ids=np.array(qids), num_games=np.array(ng))
    print(split, "v2 done", len(pid), len(q))
