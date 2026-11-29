# AI CUP 2026 圍棋棋手辨識

給定一組棋譜（查詢），從候選棋手中找出下這些棋的人，每題輸出前 5 名。
評分：正解排在第 r 名得 exp(-(r-1)) 分（r ≤ 5），否則 0 分。

最終 Public 成績 **0.87565**（第 18 名 / 126 隊）。

## 題目的兩部分

| | v1（`pub_` / `priv_`） | v2（`pub2_` / `priv2_`） |
|---|---|---|
| 候選人 | 每池 400 人，每人 100 盤 | 每池 600 人，每人 10 盤（黑白混合） |
| 查詢 | 400 題，每題 5 / 10 / 15 / 20 盤 | 400 題，每題 1 / 2 / 3 / 5 盤 |
| 結構 | 一題對一人，一對一 | 不保證一對一，同一位候選人可能是多題的答案 |
| 本隊分數 | 約 1.0 | 約 0.75 |

提交檔共 1,600 列，總分 = (v1 + v2) / 2。
v1 靠一對一結構用 Hungarian 指派幾乎可以全對，所以名次主要由 v2 決定，以下大部分內容都是 v2。

## 方法

```
棋譜 ──> 逐手特徵 ──> Transformer 編碼器 ──> 每盤一個 256 維向量
                                              │
     每位候選人 / 每題：把各盤向量平均成一個向量（profile）
                                              │
     22 個模型的 cosine 相似度加權平均
                                              │
     CSLS ──> + HD 似然項 ──> Sinkhorn（欄位上限 1） ──> 排序取前 5
```

### 1. 訓練資料

- 官方訓練集：100 萬盤、8,007 位棋手。只用 HD ≤ 1 的棋局，且棋手至少要有 5 盤。
- v1 候選人也當成訓練類別。v1 的查詢棋譜則用 v1 的 Hungarian 指派結果當標籤一起訓練。
- v2 候選人的棋譜也加入訓練，重複 3 次。有兩種模式：
  - `--cand2`：保留 val2 seed 0 的查詢棋局不訓練，所以可以在本地驗證。
  - `--cand2_all`：全部候選棋局都拿來訓練，比較強，但無法驗證。這類模型命名為 `fin*`。
- 合計 9,858 個類別、約 108 萬筆訓練樣本。

### 2. 逐手輸入特徵

每一手棋都由以下幾種特徵相加組成（`boardfeat2.py`、`train_nn3.py`）：

- 落點 token、行列 embedding、黑白方、手數位置
- 盤面模擬得到的戰術特徵：提子數、落子後己方棋串的氣數、是否叫吃、周圍敵我子數、與最近棋子的距離、是否在救被叫吃的棋串
- 落子前以落點為中心的 7×7 或 9×9 局部棋形
- 與對手上一手、自己上一手的相對位移
- （nn21 / nn22 才有）policy 網路給出的逐手特徵，例如各段位模型對這手的預測機率、預測分布的熵（`policy.py`）

### 3. 編碼器

- **Encoder3**（`train_nn3.py`）：標準 Transformer，用己方棋步的平均和全部棋步的平均當作棋局向量。
- **Encoder4**（`train_nn4.py`）：在 Encoder3 的基礎上改用 RMSNorm、QK-norm、SwiGLU、RoPE，再加 4 個可學習 query 的注意力池化。
- 損失函數：sub-center ArcFace（每類 3 個 sub-center，s = 30，m = 0.25）。
- 優化器：Transformer 區塊內的權重矩陣用 Muon，其餘參數和 ArcFace 用 AdamW；訓練時維護 EMA 權重，用 bf16 訓練。
- 改用 Muon 是最大的單項進步：同樣架構下 val 從 0.635 提升到 0.682。

### 4. 比對與後處理（`postprocess.py`、`make_submission.py`）

1. **Profile**：每位候選人、每題各自把棋局向量平均後再 L2 正規化，然後算 cosine 相似度。
2. **加權 ensemble**：22 個模型，權重見 `make_submission.py`。fin 系列佔大部分權重。
3. **CSLS（k = 5）**：扣掉每位候選人與最相近 5 題的平均相似度，壓低那些跟很多題都很像的「熱門」候選人。
4. **HD 項**：每位棋手 HD = 1 的比例不同，把查詢棋局在該比例下的 Bernoulli 對數似然乘以 0.02 加上去。
5. **Sinkhorn**：每列正規化成 1；某位候選人被分到的總量超過 1 時才往下壓，迭代 3 次，溫度 0.1。效果是軟性地傾向「一人一題」，但仍允許同一人回答多題。

### 5. v1

`v1_similarity.py`：0.7 × NN 相似度 + 0.3 × hashed n-gram 棋風特徵（`feat.py`、`feat2.py`，TF-IDF 加 cosine），兩者都先逐列標準化。
第 1 名用 Hungarian 指派決定，第 2～5 名用 Sinkhorn 排序（`assign.py`）。

## 驗證

`val2.py` 用真實的 v2 候選池模擬測試：每池抽 400 人，各拿出 1 / 2 / 3 / 5 盤當查詢，其他 200 人當干擾者。兩池合計 800 題。

只有 `--cand2` 模型能驗證（fin 模型看過這些棋局）。執行 `evaluate_val.py` 的結果：

| 設定 | val2 | 1 盤 | 2 盤 | 3 盤 | 5 盤 |
|---|---|---|---|---|---|
| 最佳單一模型 nn19 + CSLS | 0.686 | 0.461 | 0.709 | 0.768 | 0.805 |
| 10 個模型 ensemble，原始 cosine | 0.668 | 0.456 | 0.702 | 0.763 | 0.749 |
| + CSLS | 0.715 | 0.481 | 0.741 | 0.810 | 0.828 |
| + HD 項 | 0.721 | 0.484 | 0.753 | 0.821 | 0.824 |
| + Sinkhorn | 0.726 | 0.493 | 0.762 | 0.825 | 0.821 |

- 只有 1 盤棋的題目最難，目前約 0.49 分。
- 本地 val 和排行榜上的 v2 分數方向一致，但排行榜一直比本地高約 0.03～0.04。

## 排行榜紀錄（Public）

| 提交 | 內容 | 總分 |
|---|---|---|
| sub3 | 早期 Transformer（2 個模型） | 0.8007 |
| sub5 | Encoder3（nn8） | 0.8445 |
| sub8 | Encoder4（Muon / AdamW）+ Encoder3 共 4 個模型 | 0.8610 |
| sub15 | 6 個 Encoder4 + 2 個 Encoder3，首次加入 fin 模型（fin1～3） | 0.8689 |
| sub18 | fin 模型增加到 7 個（含 Encoder3 版的 fin6 / fin8） | 0.8703 |
| sub20 | + nn21 / nn22（policy 特徵）+ HD 項 | 0.8727 |
| sub26 | + Sinkhorn | 0.8745 |
| sub29 | fin 組增加到 7 個 | 0.8756 |
| **sub30** | **fin 組增加到 10 個（最終版）** | **0.8757** |

`submissions/` 內含 sub30 與 sub29。
試過但沒有進步的方法，以及各實驗的數字，整理在 [docs/experiments.md](docs/experiments.md)。

## 專案結構

```
src/
  prep.py            CSV -> cache/*.npz
  common.py          資料讀取、v1 驗證工具
  val2.py            v2 本地驗證集
  boardfeat2.py      盤面模擬、逐手戰術特徵、局部棋形（numba）
  train_nn3.py       Encoder3 與共用的訓練資料、ArcFace、批次產生
  train_nn4.py       Encoder4 + Muon + EMA
  nnlib3.py          Encoder3 推論
  genfeat.py         policy 網路的盤面輸入
  policy.py          policy 網路與逐手 policy 特徵
  dump_emb.py        匯出各模型在 v2 棋局上的向量
  postprocess.py     profile、CSLS、Sinkhorn、HD 項
  evaluate_val.py    本地驗證
  make_submission.py 產生最終提交檔
  train_nn.py, selfval.py, feat.py, feat2.py, assign.py, v1_similarity.py   v1
scripts/reproduce.sh 從原始資料到提交檔的完整指令
```

## 重現

1. 把官方資料放在 `aicup2026-go-dataset/training/` 和 `tests/`。
2. 安裝 `requirements.txt` 裡的套件。
3. 執行 `bash scripts/reproduce.sh`。

訓練用一張 RTX 5090，單一 Encoder4 跑 10 個 epoch 約需 2～3 小時。

- `make_submission.py` 已確認能從 `cache/` 中的向量產生與上傳版本完全相同的 sub30。
- v1 部分重新計算時，第 1 名與上傳版一致（800 題全同）。但 n-gram 特徵程式後來有修改，所以第 2～5 名約有三分之一的題目順序不同，對分數幾乎沒有影響。
