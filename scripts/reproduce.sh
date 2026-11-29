#!/usr/bin/env bash
# Full pipeline, run from src/. Models were trained on one RTX 5090 (two or three runs in parallel);
# a 10-epoch Encoder4 run takes about 2-3 h alone.
set -e
cd "$(dirname "$0")/../src"
PY=${PY:-python}

# 1. Parse the CSVs into cache/*.npz
$PY prep.py

# 2. v1 test set: NN (Transformer + ArcFace) + hashed n-gram features
$PY train_nn.py --tag nn4 --maxlen 160 --dim 256 --layers 6 --bs 256 --lr 3e-4 --epochs 10
$PY v1_similarity.py                      # -> cache/S_ens_{public,private}.npy (also used as v1 pseudo-labels in step 4)

# 3. Policy network and per-move policy features (inputs of nn21 / nn22)
$PY policy.py train --fold 0
$PY policy.py train --fold 1
$PY policy.py feat                        # -> cache/pf_<set>.npy

# 4. v2 encoders
#    --cand2     : v2 candidate games are training classes, val2 seed-0 query games held out (can be validated)
#    --cand2_all : all v2 candidate games used (cannot be validated)
$PY train_nn3.py --tag nn8  --cand2 --seed 2
$PY train_nn3.py --tag nn9  --cand2 --seed 3 --r 4 --layers 8 --epochs 16
$PY train_nn3.py --tag fin6 --cand2_all --seed 26 --epochs 14
$PY train_nn3.py --tag fin8 --cand2_all --r 4 --layers 8 --seed 28 --epochs 14

$PY train_nn4.py --tag nn13 --muon --cand2 --seed 7 --epochs 12
$PY train_nn4.py --tag nn14 --muon --cand2 --seed 8 --r 4 --epochs 10
$PY train_nn4.py --tag nn16 --muon --cand2 --seed 10 --epochs 10
$PY train_nn4.py --tag nn17 --muon --cand2 --seed 11 --dim 384 --layers 8 --epochs 10
$PY train_nn4.py --tag nn19 --muon --cand2 --seed 13 --maxlen 320 --epochs 10
$PY train_nn4.py --tag nn20 --muon --cand2 --seed 14 --epochs 10
AICUP_PF=1 $PY train_nn4.py --tag nn21 --muon --cand2 --seed 13 --maxlen 320 --epochs 10
AICUP_PF=1 $PY train_nn4.py --tag nn22 --muon --cand2 --seed 14 --epochs 10

$PY train_nn4.py --tag fin1  --muon --cand2_all --seed 21 --epochs 10
$PY train_nn4.py --tag fin2  --muon --cand2_all --seed 22 --epochs 10
$PY train_nn4.py --tag fin3  --muon --cand2_all --seed 23 --r 4 --epochs 10
$PY train_nn4.py --tag fin4  --muon --cand2_all --seed 24 --maxlen 320 --epochs 10
$PY train_nn4.py --tag fin7  --muon --cand2_all --seed 27 --dim 384 --layers 8 --epochs 10
$PY train_nn4.py --tag fin9  --muon --cand2_all --seed 24 --epochs 10
$PY train_nn4.py --tag fin10 --muon --cand2_all --seed 25 --epochs 10
$PY train_nn4.py --tag fin11 --muon --cand2_all --seed 26 --epochs 10
$PY train_nn4.py --tag fin12 --muon --cand2_all --seed 27 --epochs 10
$PY train_nn4.py --tag fin13 --muon --cand2_all --seed 28 --r 4 --epochs 10

# 5. Per-game embeddings for the v2 pools
$PY dump_emb.py nn8 nn9 nn13 nn14 nn16 nn17 nn19 nn20 fin1 fin2 fin3 fin4 fin6 fin7 fin8 fin9 fin10 fin11 fin12 fin13
AICUP_PF=1 $PY dump_emb.py nn21 nn22

# 6. Local validation and final submission
$PY evaluate_val.py
$PY make_submission.py v2_sub30_fin13.csv
