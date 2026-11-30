# 競賽一最終版用到的「競賽二」模型：重新訓練的指令（在 Colab 的共用程式碼資料夾執行；共用程式碼 = AICUP2026_Go_code_v2026-11-19b 以後）
# 參數全部照 Drive 上各 checkpoint 資料夾的 config.json（這裡逐項抄下來）；PROJ=/content/drive/MyDrive/比賽/AICUP2026_Go
# 訓練資料：/content/data/train（官方 aicup2026_go_training.tar.xz 用 src.sgf_to_packed 打包，見 REPRODUCE.md 第 1 節）
# 驗證玩家（每個等級 20 位 × 30 盤）與保留玩家（每個等級 80 位、每人最多 25 盤做特徵，seed 1001）都由 train_rank 依同一套規則切出，
# 三個模型切到的是同一批 800 位保留玩家（101,800 盤；去掉讓子棋後有題目可出的是 794 位 / 17,282 盤）。

set -e
PROJ=/content/drive/MyDrive/比賽/AICUP2026_Go

# ---- r06：等級機率（task1_level）。最終版的融合沒有用到它（有風格訊號時不加等級訊號），只是 predict 的開關條件 ----
# A100 約 4.6 小時
python -m src.train_rank --data /content/data/train \
    --ckpt "$PROJ/checkpoints/r06_policy_ch192_b10_k8_sym8_180k" \
    --steps 180000 --batch-games 96 --k 8 \
    --ch 192 --blocks 10 --lr 1e-3 --soft-alpha 0.3 --loss-level game \
    --model policy --augment d4 --workers 8 \
    --eval-every 2000 --save-every 1000 --max-hours 5.5

# ---- r09：風格特徵（task1_style）、盤面認人模型的初始主幹（task1_cnnid）、個人化落子的一般人落子分布與主幹（task1_kpers） ----
# = r06 的設定 + 每個等級保留 80 位玩家不訓練。A100 約 4.7 小時
python -m src.train_rank --data /content/data/train \
    --ckpt "$PROJ/checkpoints/r09_policy_ch192_b10_k8_sym8_180k_ho80" \
    --steps 180000 --batch-games 96 --k 8 \
    --ch 192 --blocks 10 --lr 1e-3 --soft-alpha 0.3 --loss-level game \
    --model policy --augment d4 --workers 8 \
    --eval-every 2000 --save-every 1000 --max-hours 20 \
    --holdout-per-rank 80 --holdout-games-per-player 25

# r09 的每盤特徵：保留玩家（task1_style 的參考玩家、task1_set／task1_disc 的訓練資料、模擬池的來源）
python -m src.move_features --data /content/data/train \
    --ckpt "$PROJ/checkpoints/r09_policy_ch192_b10_k8_sym8_180k_ho80/last.pt" \
    --out "$PROJ/meta/r09_policy_ch192_b10_k8_sym8_180k_ho80" --split holdout
# → meta/r09_policy_ch192_b10_k8_sym8_180k_ho80/feats_holdout__r09_policy_ch192_b10_k8_sym8_180k_ho80.npz

# ---- k02：KataGo 人類棋風網路 b18c384nbt-humanv0 微調成 10 個等級（task1_style 的 KataGo 特徵，新增測試集） ----
# 外部資源：KataGo v1.15.3 的 python 程式（MIT，commit cd0ed6c0）、b18c384nbt-humanv0.ckpt（KataGo Neural Network License，
# https://github.com/lightvector/KataGo/releases/tag/v1.15.0）。src.kata_setup 會下載、核對並備份到 Drive 的 katago/。
export KATAGO_PY=/content/KataGo/python
python -m src.kata_setup --cache "$PROJ/katago"
python -m src.kata_check --data /content/data/train --kata-ckpt "$PROJ/katago/b18c384nbt-humanv0.ckpt"
# 階段一：主幹凍結，只練新的頭（3,000 步）
python -m src.train_rank --data /content/data/train \
    --ckpt "$PROJ/checkpoints/k01_kata_b18_frozen_ho80" \
    --model kata --kata-ckpt "$PROJ/katago/b18c384nbt-humanv0.ckpt" --kata-unfreeze 0 \
    --steps 3000 --warmup 300 --batch-games 96 --k 8 \
    --lr 1e-3 --soft-alpha 0.3 --loss-level game --augment d4 --workers 8 \
    --eval-every 1000 --save-every 500 --max-hours 1.5 \
    --holdout-per-rank 80 --holdout-games-per-player 25
# 階段二：接著階段一，整個主幹一起練（60,000 步、每步 64 盤 × 8 手；主幹學習率 ×0.2）
python -m src.train_rank --data /content/data/train \
    --ckpt "$PROJ/checkpoints/k02_kata_b18_ft_ho80" --init-from "$PROJ/checkpoints/k01_kata_b18_frozen_ho80/last.pt" \
    --model kata --kata-unfreeze -1 --kata-lr-mult 0.2 \
    --steps 60000 --warmup 2000 --batch-games 64 --k 8 \
    --lr 5e-4 --soft-alpha 0.3 --loss-level game --augment d4 --workers 8 \
    --eval-every 2000 --save-every 1000 --max-hours 12 \
    --holdout-per-rank 80 --holdout-games-per-player 25
# k02 的每盤特徵：保留玩家（task1_style 的 KataGo 參考檔）
python -m src.move_features --data /content/data/train \
    --ckpt "$PROJ/checkpoints/k02_kata_b18_ft_ho80/last.pt" \
    --out "$PROJ/meta/k02_kata_b18_ft_ho80" --split holdout --syms 4
