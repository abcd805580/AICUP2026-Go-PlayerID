# AI CUP 2026 圍棋競賽一：從圍棋棋譜集辨識玩家（TEAM_10977）

給一組「同一位玩家下的棋譜」，從候選名單列出最可能的 5 位。本 repo 是本隊最終上傳版本（程式碼 **v2026-11-23b**）的完整程式碼：
資料處理、模型訓練、測試集推論、融合權重的選擇（模擬池），以及從權重重現上傳答案的核對腳本。

| 項目 | 內容 |
|---|---|
| 最後一次上傳 | 2026/11/23 17:09，`submission_player__fp_v3_t2_lvl_sty_kata_emb_cnntta_set_disc_pm3tta__20261123_0831.csv`（MD5 `eae2160b7d9e68c0cc209862672926ff`） |
| Public／Private | Public 0.8753；Private 見報告 |
| 方法一句話 | 7 個訊號（行為指紋、風格、序列向量、盤面認人、整組比對、候選間判別、個人化落子）各自比對題目與候選，每題 z 分數後加權相加，取前 5 名 |
| 權重怎麼挑 | 只在「所有模型都沒看過的 794 位保留玩家」做的模擬池上挑；Public 分數從不用來選版本或調權重 |

官方資料**不包含**在本 repo（請到官方下載，見〈2. 資料〉）。訓練好的權重見〈3. 權重〉。

---

## 目錄

```
aicup2026_go/            程式碼（共用程式 v2026-11-19b ＋ 競賽一程式 v2026-11-23b，最後一次預測就是用這一份）
  src/task1_*.py         競賽一的模組（見〈5. 模組的輸入／輸出〉）
  src/                   其餘是兩個競賽共用的程式：sgf_to_packed（打包）、packed_dataset、go_board、
                         train_rank（競賽二的棋力模型，r06／r09／k02 用它訓練）、move_features、kata_setup／kata_model 等
  tests/test_task1.py    競賽一單元測試（171 項，用假資料，CPU 幾分鐘）
  notebooks/AICUP2026_Go_Task1_Colab.ipynb   競賽一 Colab 完整流程（第 0 節安裝、第 2 節資料、第 9 節產生 submission）
  requirements.txt
reproduce/               從頭重現所需、但不在推論程式裡的東西
  REPRODUCE.md           詳細的重現說明（每個模型的指令、參數、時間、權重選擇的依據）
  1_comp2_models/        競賽二模型 r06、r09、k01→k02 的訓練指令（commands.sh）
  2_task1_models/        競賽一模型的訓練腳本（emb_t2_r02、cnnid_r01→r05、kpers3_r01）與保留玩家清單
  3_predict/             產生 submission 的腳本（predict_v23b.py = 最終版）、重現核對（run_verify.py → verify_repro.py）
  4_weight_selection/    模擬池與融合權重的比較腳本、報告用的消融（ablation_v23b.py）
```

---

## 1. 環境

* Google Colab Pro+（Linux），Python 3、PyTorch（CUDA）、NumPy、SciPy、scikit-learn、numba；確切版本見 `aicup2026_go/requirements.txt`，
  以及重現核對紀錄開頭印出的版本（`verify_repro.py` 會印 Python／torch／CUDA／numpy）。
* GPU：訓練用 NVIDIA A100 40GB（`emb_t2_r02` 在 L4 上練）；推論 A100 或 L4 都可以。指紋、SET、DISC 只用 CPU。
* 檔案放在 Google Drive，所有腳本的根目錄固定是 `PROJ = /content/drive/MyDrive/比賽/AICUP2026_Go`（換位置請改腳本開頭的 `PROJ`）。

安裝（Colab）：

```bash
git clone <本 repo> /content/repo
cd /content/repo/aicup2026_go
pip install -q -r requirements.txt numba
python -m tests.test_task1          # 應印出「171 passed, 0 failed」
```

外部資源（由 `python -m src.kata_setup --cache $PROJ/katago` 自動下載並核對）：
* KataGo v1.15.3 的 python 程式（MIT 授權，commit `cd0ed6c0`）：https://github.com/lightvector/KataGo
* KataGo 人類棋風網路 `b18c384nbt-humanv0.ckpt`（KataGo Neural Network License）：https://github.com/lightvector/KataGo/releases/tag/v1.15.0
  —— 本隊在官方訓練資料上微調成 k02（風格特徵之一）。

---

## 2. 資料

| 檔案 | 放置位置 |
|---|---|
| 官方訓練資料 `aicup2026_go_training.tar.xz`（SHA-256 `959ebc602b9638d665cb063a6269e0d5aef73956b77913e725763eb335ced94b`） | notebook 第 2 節會下載、核對、解壓 |
| 官方測試資料 8 個 CSV：`player_identification_{test,candidates}_{public,private}.csv`、`player_identification_{test2,candidates2}_{public,private}.csv` | `$PROJ/raw_official/tests/` |

打包（notebook 第 2 節；約 2 分鐘）：

```bash
python -m src.sgf_to_packed --input /content/raw/training --out /content/data/train
# 核對：1,000,000 盤、8,007 位玩家、平均 221.9 手；再複製一份到 $PROJ/packed/train
python -m src.task1_submit locate  --tests $PROJ/raw_official/tests
python -m src.task1_submit prepare --tests $PROJ/raw_official/tests --work $PROJ/packed
python -m src.task1_submit firstmove --train /content/data/train --work $PROJ/packed
```

保留玩家（所有競賽一模型都不訓練、用來挑權重）：競賽二的 `train_rank` 以 seed 1001 每個等級留 80 位，
`python reproduce/2_task1_models/make_holdout_lists.py $PROJ` 產生 `task1_embed/r09_holdout_games.npy`（17,282 盤）與 `r09_holdout_players.npy`（794 位）。

---

## 3. 權重

最終版用到 6 個訓練過的模型，放在 Google Drive（知道連結即可下載，共約 0.8 GB）：**https://drive.google.com/drive/folders/1OeXTousgOEIGiiGIzcjNJm3IzeB0yVUP**

| 檔案（相對於 `$PROJ`） | 模型 | 用途 |
|---|---|---|
| `checkpoints/r06_policy_ch192_b10_k8_sym8_180k/last.pt` | 競賽二 r06 | 等級機率（最終版融合沒用到，但 predict 以它存在當開關） |
| `checkpoints/r09_policy_ch192_b10_k8_sym8_180k_ho80/last.pt` | 競賽二 r09（排除保留玩家） | 風格特徵；cnnid 的起點；個人化落子的一般人分布與主幹 |
| `checkpoints/k02_kata_b18_ft_ho80/last.pt` | KataGo b18 人類網路微調 | 新增測試集的風格特徵 |
| `checkpoints_task1/emb_t2_r02/last.pt` | 序列向量（Transformer＋CosFace） | 向量訊號 E |
| `checkpoints_task1/cnnid_r05/last.pt` | 盤面認人（r09 主幹接著練） | 盤面訊號 C；SET／DISC 的輸入；個人化落子的第二個主幹 |
| `checkpoints_task1/kpers3_r01/last.pt` | 個人化落子的選項特徵 | PM3t |

下載後照上表的路徑放到 `$PROJ` 底下即可。各模型的完整訓練參數在同資料夾的 `config.json`（訓練時自動寫下）；`kpers3_r01` 沒有 `config.json`，參數見 `reproduce/REPRODUCE.md` 第 2 節第 7 列與 `reproduce/2_task1_models/kpers3.py`。

---

## 4. 產生 submission

### 4.1 從權重重現（約 L4 3 小時；KataGo 測試集特徵另需 L4 約 7 小時、A100 約 2 小時）

notebook `aicup2026_go/notebooks/AICUP2026_Go_Task1_Colab.ipynb` 第 9 節依序執行（已算好的會跳過）：

| 步驟 | 指令 | 輸出 |
|---|---|---|
| 等級機率 r06 | `python -m src.task1_level infer --proj $PROJ --ckpt <r06>` | `$PROJ/task1_level/` |
| 風格 r09 ＋ KataGo k02 | `python -m src.task1_style infer --proj $PROJ`、`infer-kata --proj $PROJ` | `$PROJ/task1_style/` |
| 序列向量 | `python -m src.task1_embed embed-tests --proj $PROJ --ckpt <emb_t2_r02> --out-dir $PROJ/task1_embed/t2r02` | `emb_{cand,query}_{split}.npy` |
| 盤面認人（8 向平均） | `python -m src.task1_cnnid embed-tests --proj $PROJ --ckpt <cnnid_r05> --out-dir $PROJ/task1_embed/cnnid_r05_tta --tta 8` | 同上 |
| 個人化落子（8 向平均） | `python -m src.task1_kpers tests --proj $PROJ --r09 <r09> --data /content/data/train --games <r09_holdout_games.npy> --head <kpers3_r01> --id-ckpt <cnnid_r05> --out-dir $PROJ/task1_kpers/kpers3_r01_tta --tta 8` | `pm_{split}.npy`（題目 × 候選） |
| 融合與輸出 | `python -m src.task1_submit predict --train /content/data/train --tests $PROJ/raw_official/tests --work $PROJ/packed --out <submission.csv> --level-dir … --style-dir … --emb-dir … --cnnid-dir … --kpers-dir …` | 1,600 列的 submission |
| 上傳前檢查 | `python -m src.task1_submit check --tests $PROJ/raw_official/tests --submission <submission.csv>` | 「全部通過」 |

`reproduce/3_predict/predict_v23b.py` 是同一串指令的腳本版（最後一次上傳就是用它產生的）。
`reproduce/3_predict/run_verify.py` 會把每個訊號重算到新的資料夾（不覆蓋原本的檔案）、產生一份新的 submission，並和上傳的那一份逐題比較（`compare.json`）。

### 4.2 從頭重新訓練（約 35 個 A100 小時）

依序：競賽二 r06、r09、k01→k02（`reproduce/1_comp2_models/commands.sh`）→ 保留玩家清單 → `emb_run_r02.py` → `cnnid_run.py`、`cnnid_run_r02.py`～`r05.py` → `kpers3.py $PROJ train`。
每個腳本的參數、時間與依賴關係見 `reproduce/REPRODUCE.md` 第 2 節。訓練每 1,000～2,000 步存檔，中斷後同一行再跑會續訓。

---

## 5. 模組的輸入／輸出（`aicup2026_go/src/`）

| 模組 | 做什麼 | 輸入 | 輸出 |
|---|---|---|---|
| `task1_submit` | 測試題打包、檢查、融合、輸出 submission | 官方測試 CSV、打包好的訓練資料、各訊號的資料夾 | `packed/task1_{cand,query}_{split}`、submission CSV |
| `task1_fingerprint`、`task1_patterns` | 行為指紋 F：開局 token、棋形 3×3／5×5／9×9、落點與相對位移、37 維風格統計 → 每種 token 的平滑對數似然比／TF-IDF 餘弦，子分數用條件 logit 加權 | 題目與候選的棋譜 | 題目 × 候選分數矩陣（CPU） |
| `task1_style` | 風格：r09（與 k02）每盤 186 維特徵 → LDA 12 維 → 兩層高斯模型（玩家間／玩家內）的對數似然 | 棋譜、r09／k02 權重、保留玩家的特徵 | 每盤特徵 `.npz`、分數矩陣 |
| `task1_level` | 每盤 10 個等級的機率（r06） | 棋譜、r06 權重 | `.npz`（最終版只當開關） |
| `task1_embed` | 序列向量：前 128 手 → Transformer（6 層、d=256）→ 256 維；訓練用 CosFace | 棋譜 | `emb_*.npy`（每盤一列，已正規化） |
| `task1_cnnid` | 盤面認人：r09 主幹在落點那格 192 維＋全盤平均 192 維＋10 等級 log 機率 → MLP → 每盤平均 → 256 維；`--tta 8` = 8 向對稱平均 | 棋譜、cnnid 權重 | `emb_*.npy`、`manifest.json`（含 tta） |
| `task1_set` | 整組比對：每盤 [風格、E、C、手數／執色] → 128 維，整組平均比餘弦；predict 時在保留玩家上以 InfoNCE 練 10 個種子（CPU） | 各訊號的每盤特徵 | 題目 × 候選分數（每題 z 分數） |
| `task1_disc` | 候選間判別：每份測試集在自己的候選名單上訓練多類別邏輯迴歸（L2，C=1），題目各盤 log 機率相加 | 候選的每盤特徵與身分 | 同上 |
| `task1_kpers` | 個人化落子：每一手 17 個選項（實際那手＋一般人前 16 手），P_c(j) ∝ exp(b_j + φ_j·z_c)，φ 由 r09 與 cnnid_r05 主幹 → MLP → 64 維，z_c 由候選自己的棋擬合；`--tta 8` = φ 與 b 在 8 個方向平均 | 棋譜、r09／cnnid_r05／kpers3_r01 權重 | `pm_{split}.npy`、`manifest.json` |
| `task1_sim` | 模擬池：從保留玩家照測試集結構出題（候選 × 10 盤，1／2／3／5 盤題各 100 題） | 保留玩家的棋譜 | 模擬池 JSON |
| `task1_version` | 競賽一程式的版本號 | — | `TASK1_VERSION = "2026-11-23b"` |

最終融合（新增測試集 public2／private2）：
`S(q,c) = z(F_t2) + 10·z(STY) + z(E) + z(C) + 2·SET + 2·DISC + 6·PM3t`；
原測試集（public／private）：`S = z(F_v3) + 1[題目盤數 ≤ 7]·(4·z(STY_r09) + 0.5·z(E))`。

---

## 6. 權重的選擇（模擬池）

`reproduce/4_weight_selection/`：每個模擬池 = 400 位候選（各 10 盤）＋ 400 題（1／2／3／5 盤各 100 題），全部來自 794 位保留玩家。
原本 4 池（seed 9000～9003）挑權重，全新 8 池（seed 9100～9103、9200～9203）只用來確認；採用規則是看結果之前寫好的：
全新 8 池逐題配對的進步要大於 2 個標準誤才採用。`ablation_v23b.py` 產生報告裡的消融表（每個訊號單獨、拿掉一個、依序加上、分題目盤數）。

---

## 7. 生成式 AI 的使用

本專案使用 Anthropic 的 Claude（claude.ai）協助撰寫與除錯程式碼、設計實驗與分析結果、操作 Colab 執行訓練與預測、撰寫說明文件；
隊員訂定目標與限制（不依 Public 調參、只用候選名單校正、不混用 Public 與 Private、每次上傳前確認），審查結果並做最後決定。
AI 沒有接觸任何測試題答案，上傳的結果沒有人工修正。詳見報告。
