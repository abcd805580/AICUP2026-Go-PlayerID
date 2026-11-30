# 競賽一（從棋譜集辨識玩家）重現說明

最後一次上傳（2026/11/23 17:09，**以這一次排名**）：程式碼 **v2026-11-23b**，
`submission_player__fp_v3_t2_lvl_sty_kata_emb_cnntta_set_disc_pm3tta__20261123_0831.csv`（1,600 列，MD5 `eae2160b7d9e68c0cc209862672926ff`），
Public 0.8753（上傳當時 17/128）。前兩次：v2026-11-20 Public 0.8738、v2026-11-23 Public 0.8762（差異都在 Public 的雜訊內，權重只依模擬池決定）。

這個資料夾補上「競賽一程式碼 zip 裡沒有」的部分：每個模型的訓練腳本、競賽二模型的訓練指令、從權重產生 submission 的腳本、
重現核對腳本，以及挑融合權重用的模擬池與比較腳本。推論程式本身就是 `AICUP2026_Go_task1_code_v2026-11-23b.zip`，這裡沒有改動。

---

## 0. 需要的東西

| 項目 | 版本／位置 |
|---|---|
| 競賽一程式碼 | `AICUP2026_Go_task1_code_v2026-11-23b.zip`（`src/task1_*.py`、`tests/test_task1.py`、notebook 產生器） |
| 共用程式碼（競賽二維護） | `AICUP2026_Go_code_v2026-11-19b.zip`（最後一次預測時裝的版本；`train_rank`、`move_features`、`kata_*`、`sgf_to_packed` 等） |
| notebook | `AICUP2026_Go_Task1_Colab_v2026-11-23b.ipynb`（第 0 節安裝兩個 zip、第 2 節打包並複製訓練資料、第 9 節產生 submission） |
| 執行環境 | Google Colab Pro+；訓練用 A100 40GB（`emb_t2_r02` 是在 L4 上練的），推論 A100 或 L4 都可以，指紋與整組模型只用 CPU。Python／torch／numpy 的確切版本由 `3_predict/verify_repro.py` 印在紀錄開頭 |
| 官方訓練資料 | `https://github.com/AILAB-NDHU/aicup2026-go-dataset/releases/latest/download/aicup2026_go_training.tar.xz`，SHA-256 `959ebc602b9638d665cb063a6269e0d5aef73956b77913e725763eb335ced94b`（100 萬盤、8,007 位玩家） |
| 官方測試資料 | `raw_official/tests/` 的 8 個 CSV：`player_identification_{test,candidates}_{public,private}.csv`、`player_identification_{test2,candidates2}_{public,private}.csv` |
| 外部模型 | KataGo `b18c384nbt-humanv0.ckpt`（KataGo Neural Network License，https://github.com/lightvector/KataGo/releases/tag/v1.15.0）＋ KataGo v1.15.3 的 python 程式（MIT，commit `cd0ed6c0`）；共用程式的 `src.kata_setup` 會下載並核對 |

Drive 上的根目錄固定是 `/content/drive/MyDrive/比賽/AICUP2026_Go`（腳本裡叫 `PROJ`）。

---

## 1. 最終版的預測是怎麼組成的

每一題對每位候選算一個分數，取前 5 名。訊號在每一題內先做 z 分數（減該題平均、除標準差），再加權相加。

**原測試集（public／private：只有黑棋，每份 400 題、400 位候選 × 100 盤）**
* 所有題目：`z(F)`，F = 指紋 fp_v3（開局指紋＋棋形 p3/p5＋9×9 大棋形，條件 logit 學的權重；`src/task1_fingerprint.py`，只用 CPU）
* 盤數 ≤ 7 的 100 題再加：`4·z(風格 r09) + 0.5·z(向量 emb_t2_r02)`（風格特徵候選每人抽 20 盤，`V1_SEED = 2026`）

**新增測試集（public2／private2：黑白都有，每份 400 題、600 位候選 × 10 盤）**
```
z(F_t2) + 10·z(風格 r09＋KataGo k02) + 1·z(向量 emb_t2_r02) + 1·z(盤面認人 cnnid_r05，8 向平均)
        + 2·SET + 2·DISC + 6·PM3t（個人化落子，8 向平均）
```
* 風格：競賽二 r09 與 k02 的每盤 186＋186 維特徵 → 在 794 位保留玩家上估的兩層（玩家間／玩家內）模型（`src/task1_style.py`）
* 向量：同一人判定模型（Transformer 讀落子序列，CosFace；`src/task1_embed.py`）
* 盤面認人：r09 主幹接著練成認人（每手的盤面特徵 → MLP → 平均 → 256 維，CosFace 分 6,655 位訓練玩家；`src/task1_cnnid.py`）。
  v2026-11-23 起推論時每盤轉 8 個方向（D4）各算一次、正規化向量相加再正規化（`--tta 8`；網路不重練，訓練時本來就隨機轉向）
* SET：整組比對（每盤 風格＋兩種向量＋手數 → 128 維，題目／候選整組平均比餘弦；predict 時在 CPU 用 794 位保留玩家對比學習 10 個種子（0～9）；`src/task1_set.py`）
* DISC：候選之間的判別（每份測試集用候選名單與候選棋譜訓練邏輯迴歸，C = 1；只用候選身分；`src/task1_disc.py`）
* PM3：個人化落子（17 個選項 = 實際那手＋一般人前 16 手；選項特徵 φ = MLP([r09 那一格 192, cnnid_r05 主幹那一格 192, 10 等級差]) → 64 維；
  每位候選的偏好 z 用候選自己的棋譜以 L2 λ 擬合（λ 用候選最後 2 盤驗證挑）；分數 = 題目每一手 log P_c − log P_一般人；`src/task1_kpers.py`）。
  v2026-11-23b 起推論時 8 向平均（PM3t，`--tta 8`）：17 個選項照原方向決定，盤面轉 8 個方向各算 φ 與一般人分布 b（選項那一格跟著轉）再平均
* 等級機率（r06，`src/task1_level.py`）：**最終版的融合沒有用到**（有風格訊號時就不加等級訊號），但 notebook／predict 用「等級機率存在」當開關，所以仍要算。

---

## 2. 從頭重現（訓練 → 預測）

### 2.1 資料
1. notebook 第 2 節：下載官方訓練資料、核對 SHA-256、`python -m src.sgf_to_packed --input /content/raw/training --out /content/data/train`，存一份到 Drive `packed/train`。
   核對：盤數 1,000,000、玩家 8,007、平均手數 221.9、每個等級 100,000 盤。
2. notebook 第 9 節第一格：`task1_submit locate／prepare`（官方測試 CSV → `packed/task1_{cand,query}_{split}`；開頭有 BOM 會自動去掉）、`firstmove`（檢查執色，最終版 MODE = ''）。

### 2.2 競賽二的模型（`1_comp2_models/commands.sh`）
| 模型 | 用途 | 訓練 | 時間 |
|---|---|---|---|
| `r06_policy_ch192_b10_k8_sym8_180k` | 等級機率（只當開關） | 依等級模仿落子，180,000 步 × 96 盤 × 8 手 | A100 4.6 h |
| `r09_policy_ch192_b10_k8_sym8_180k_ho80` | 風格特徵；cnnid 的初始主幹；PM 的一般人落子分布與主幹 | r06 的設定 ＋ 每個等級保留 80 位玩家（seed 1001） | A100 4.7 h |
| `k01_kata_b18_frozen_ho80` → `k02_kata_b18_ft_ho80` | 新增測試集的 KataGo 風格特徵 | b18c384nbt-humanv0 主幹，先凍結練頭 3,000 步，再全部微調 60,000 步 × 64 盤 × 8 手 | A100 0.5 h 內 ＋ 9.2 h |

接著算 r09 與 k02 在保留玩家上的每盤特徵（`move_features --split holdout`），它們是風格模型的參考玩家、SET／DISC 的訓練資料、模擬池的來源。

### 2.3 競賽一「不能看的玩家」
`python 2_task1_models/make_holdout_lists.py <PROJ>` → `task1_embed/r09_holdout_games.npy`（17,282 盤）、`r09_holdout_players.npy`（794 位）。
（已核對：和最終版用的兩個檔逐項相同。）

### 2.4 競賽一的模型（`2_task1_models/`；在 Colab 的程式碼資料夾執行，每 1,000～2,000 步存檔，中斷後同一行再跑會續訓）
| 順序 | 腳本 | 產物 | 設定 | 時間 |
|---|---|---|---|---|
| 1 | `emb_run_r02.py` | `checkpoints_task1/emb_t2_r02` | 黑白都用、24,000 步、排除 794 位（862,742 盤、6,655 位） | L4 217.8 分（A100 約 55 分） |
| 2 | `cnnid_run.py` | `cnnid_r01` | 從 r09 起、每批 128 盤 × 8 手、30,000 步、lr 1e-3／主幹 2e-4 | A100 63 分 |
| 3 | `cnnid_run_r02.py` | `cnnid_r02` | 接 r01 到 90,000 步、256 盤 × 4 手（同一條餘弦） | A100 約 2.2 h |
| 4 | `cnnid_run_r03.py` | `cnnid_r03` | 接 r02 到 150,000 步、seed 3 | A100 127 分 |
| 5 | `cnnid_run_r04.py` | `cnnid_r04` | 從 r03 的權重、優化器重開、64 盤 × 32 手、30,000 步、lr 5e-4／主幹 1e-4、seed 4 | A100 118 分 |
| 6 | `cnnid_run_r05.py` | `cnnid_r05`（最終版） | 從 r04 的權重、優化器重開、32 盤 × 64 手、30,000 步、seed 5 | A100 121 分 |
| 7 | `kpers3.py <PROJ> train` | `kpers3_r01`（最終版） | r09 與 cnnid_r05 主幹凍結；φ MLP 394 → 256 → 64；每批 128 盤 × 32 手、20,000 步、lr 1e-3、z 的 L2 1e-4 | A100 97 分 |

每一個 cnnid 腳本練完會自動算保留玩家 17,282 盤（`emb_r09ho.npy`）與新增測試集 4 包的向量；各次的完整參數也在 Drive 各 checkpoint 資料夾的 `config.json`。
最終版的盤面認人向量是 8 向平均（不重練）：`python -m src.task1_cnnid embed --ckpt <cnnid_r05/last.pt> --data /content/data/train --games <r09_holdout_games.npy> --out <PROJ>/task1_embed/cnnid_r05_tta/emb_r09ho.npy --tta 8`
與 `python -m src.task1_cnnid embed-tests --proj <PROJ> --ckpt <cnnid_r05/last.pt> --out-dir <PROJ>/task1_embed/cnnid_r05_tta --tta 8`（L4 約 42＋34 分）；
個人化落子是 `python -m src.task1_kpers tests ... --out-dir <PROJ>/task1_kpers/kpers3_r01_tta --tta 8`（L4 約 1 小時；notebook 第 19 格）。
`kpers3.py` 的 `feats`／`pools` 兩個模式只是挑權重用（第 4 節），正式預測不需要。

### 2.5 產生 submission
notebook 第 9 節依序跑：等級機率（r06）→ 風格特徵（r09）→ 向量（emb_t2_r02）→ 盤面認人（cnnid_r05，8 向）→ 個人化落子（kpers3_r01，8 向）→ KataGo 特徵（k02；L4 約 7 h、A100 約 2 h）→ predict → 上傳前檢查。
已經算好的會自動跳過。`3_predict/predict_v23b.py` 是同一串指令的腳本版（最終版就是用它產生的；`predict_v20.py`、`predict_v23.py` 是前兩次上傳用的）。

---

## 3. 從已訓練好的權重重現（核對用）

`3_predict/verify_repro.py`（Colab GPU，A100 約 1.5 小時、L4 約 3 小時）：把上面每個訊號重算到 `task1_reproduce/check/`（不覆蓋任何原本的檔案），
用新的快取資料夾重算指紋與整組模型，產生 `submission_repro.csv`，再和上傳的那一份比：
* `compare.json`：兩份的 MD5、每份測試集「整列相同／第 1 名相同／前 5 名集合相同」的題數、每個訊號檔和原本的最大差異
* `inputs_md5.json`：所有權重、參考檔、測試 CSV 的 MD5（報告附錄用）

兩項沒有重算、直接複製：等級機率（融合沒用到）；KataGo k02 的測試集特徵（太久）——改用 `infer-kata` 內建的核對，抽 200 盤保留玩家重算並和競賽二的參考檔比。

---

## 4. 融合權重是怎麼挑的（不看 Public）

所有權重都在「模型沒看過的 794 位保留玩家」做成的模擬池上挑，事先寫好採用規則，Public 分數只拿來事後對照。
模擬池（`4_weight_selection/build_sig*.py`）照新增測試集的結構：每池 400 位候選（從 ≥ 15 盤的 690 位抽）× 10 盤、400 題（1／2／3／5 盤各 100 題），題目和候選棋譜互斥；
原本 4 池（seed 9000～9003，`build_sig.py`）與全新 8 池（seed 9100～9103、9200～9203，`build_sig_new.py`、`build_sig_new2.py`）。
計分和官方相同：正解排第 r 名（r ≤ 5）得 e^{−(r−1)}，否則 0。

採用規則（11/19 起）：權重只用原本 4 池挑（三池挑、第四池計分＝誠實估計；四池挑出固定值），**全新 8 池逐題配對的進步要 > 2 個標準誤**才採用。

| 權重 | 值 | 決定於 | 依據 |
|---|---|---|---|
| fp_v3 內部權重 | 條件 logit | v2026-11-05 | 用訓練集模擬考場 s0 調、s1 確認 |
| 原測試集 5 盤題：風格／向量 | 4／0.5 | v2026-11-12e | 原測試集結構的模擬池（只用 794 位保留玩家） |
| 新增測試集：風格／向量／盤面／整組／判別 | 10／1／1／2／2 | v2026-11-16b | 原本 4 池挑；全新模擬池確認 +0.013 ± 0.004 |
| 盤面／整組／判別換成 cnnid_r05 | 權重不變 | v2026-11-19c | `cnn5_all.py` → `comb_r05.py`：全新 8 池 +0.0086（> 2 SE） |
| PM3 | 8 | v2026-11-20 | `run_r06_pm3.py` → `comb_r06.py`：4·PM2 換成 8·PM3，全新 8 池 +0.0061 ± 0.0028（2.2 SE）；`comb_pm3w.py` 往上找（6～32）仍挑到 8 |
| 盤面認人 8 向平均＋SET 10 個種子 | 權重不變 | v2026-11-23 | `run_tta.py`（`tta_r05.py`、`embset_eval_colab_v3.py`）→ `comb_tta.py`：原本 4 池挑到兩者都改（AB），全新 8 池 +0.0057 ± 0.0019（3.0 SE） |
| PM3 換成 8 向平均的 PM3t | 6 | v2026-11-23b | `run_pm3tta.py` → `pm3tta.py`：w ∈ {6,…,16} 原本 4 池挑到 6，全新 8 池 +0.0062 ± 0.0025（2.4 SE）、12 池 +0.0061 ± 0.0021 |

沒有採用的（同樣的規則）：cnnid_r06（每盤 96 手，−0.0003）、反向個人化 PMR、PM3 第二個種子（+0.0022，1.4 SE）、
只改 SET 種子數（−0.0003）、6·PM3t 上重挑盤面／整組／判別權重（挑到 1／1／3，全新 8 池 −0.0010）。

---

## 5. 重新訓練會不會得到一模一樣的結果

* **不會逐位元組相同**：GPU 上的卷積／注意力運算與多執行緒讀資料的順序不是決定性的；`kpers3.py` 也沒有固定 torch 的亂數種子（第二個種子的版本另外固定了）。
* **預期的差異大小**：同設定換種子重練 kpers3（`kpers3_r02`）和最終版的 PM3 分數相關 0.990，融合後在全新 8 池上差 +0.0022 ± 0.0016；
  其他模型沒有做過換種子重練，但各版本之間的差異都記在 README（例如 cnnid_r05 → r06 −0.0003）。
* **決定性的部分**：指紋 F、模擬池、測試題打包、firstmove、DISC 都在 CPU 上、固定種子；SET 的 10 個種子固定（0～9）。
* **8 向平均的檢查**：只取原方向時，盤面認人向量和原本的每盤餘弦 1.00000、個人化落子分數和原本的相關 0.9999（GPU bf16 的差）。
* 推論段的實際差異請看第 3 節 `verify_repro.py` 的 `compare.json`。

---

## 6. 檔案清單

| 檔案 | 原本在 Drive 的位置 | 說明 |
|---|---|---|
| `1_comp2_models/commands.sh` | （整理自競賽二 notebook 14.1、14.2、22.1～22.4 與各 `config.json`） | r06、r09、k01、k02 的訓練與保留玩家特徵 |
| `2_task1_models/make_holdout_lists.py` | 新寫（11/23） | 794 位保留玩家／17,282 盤的清單 |
| `2_task1_models/emb_run_r02.py` | `task1_embed/` | emb_t2_r02 |
| `2_task1_models/cnnid_run.py`、`cnnid_run_r02.py`～`r05.py` | `task1_embed/` | cnnid_r01～r05（`cnnid_run.py` 就是 r01） |
| `2_task1_models/kpers3.py` | `task1_embed/` | kpers3_r01（train／feats／pools） |
| `3_predict/predict_v20.py`、`predict_v23.py`、`predict_v23b.py` | `task1_embed/` | 三次上傳（v2026-11-20、23、23b）用的預測腳本；最終版是 `predict_v23b.py` |
| `3_predict/verify_repro.py` | 新寫（11/23） | 從權重重算全部訊號並和上傳的那一份比 |
| `4_weight_selection/build_sig.py`、`build_sig_new.py`、`build_sig_new2.py` | 本機研究資料夾（`r09/`、`newpools/`、`newpools2/`） | 12 個模擬池與指紋／風格／向量矩陣（路徑寫死在研究機器上，要改成自己的） |
| `4_weight_selection/embset_eval_colab_v3.py` | `task1_embset/` | 換一個盤面認人模型時，12 池的盤面／整組／判別矩陣 |
| `4_weight_selection/cnn5_all.py`、`comb_r05.py` | `task1_embed/`、`task1_embset/` | cnnid_r05 的評估與採用判斷 |
| `4_weight_selection/run_r06_pm3.py`、`comb_r06.py`、`comb_pm3w.py` | `task1_embed/`、`task1_embset/`、`task1_kpers/` | PM3 的評估、權重與採用判斷 |
| `4_weight_selection/ablation_v23b.py` | 新寫（11/23，報告用） | 最終版 v2026-11-23b 在 12 池上的同一套拆解（報告的消融表用這個） |
| `4_weight_selection/ablation_v20.py` | 新寫（11/23，報告用） | v2026-11-20 在 12 池上的「每個訊號單獨／拿掉一個／依序加上去／分盤數」，只讀已算好的矩陣 |
| `4_weight_selection/run_tta.py`、`tta_r05.py`、`comb_tta.py` | `task1_embed/` | 盤面認人 8 向平均、SET 10 個種子的評估與採用判斷（v2026-11-23） |
| `4_weight_selection/run_pm3tta.py`、`pm3tta.py` | `task1_embed/` | 個人化落子 8 向平均的評估、權重與採用判斷（v2026-11-23b） |

挑權重用的中間矩陣（`task1_kprof/*_mats_*.npz`、`task1_embset/n91_mats_*`、`eval_cnn5/`、`eval_cnn5tta_s10/`、`task1_kpers/pm3/`、`task1_kpers/pm3tta/`）在 Drive 上，比較腳本直接讀它們。
