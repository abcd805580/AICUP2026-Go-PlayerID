"""產生 task1_embed/r09_holdout_games.npy 與 r09_holdout_players.npy（11/23 補進重現包；原本的兩個檔就是這樣來的，已核對逐項相同）。

來源 = 競賽二 r09 的保留玩家每盤特徵檔（commands.sh 的 move_features --split holdout）：
  games  = 檔裡的 games 欄（保留玩家每盤在打包訓練集裡的盤號，17,282 盤；順序 = 特徵檔的列順序）
  players = 這些盤的玩家編號（set_id）去重排序（794 位）
這兩個檔決定了競賽一所有模型「不能看的玩家」：emb_t2_r02、cnnid_r01～r05、kpers3 都用 --exclude-players 排除這 794 位，
風格的參考玩家、整組比對與判別的訓練資料、模擬池都只用這 794 位。

用法：python make_holdout_lists.py <PROJ> [/content/data/train]
"""
import sys
from pathlib import Path

import numpy as np

PROJ = Path(sys.argv[1])
TRAIN = Path(sys.argv[2] if len(sys.argv) > 2 else "/content/data/train")
R09 = "r09_policy_ch192_b10_k8_sym8_180k_ho80"
z = np.load(PROJ / "meta" / R09 / f"feats_holdout__{R09}.npz")
games = np.asarray(z["games"], dtype=np.int64)
players = np.unique(np.asarray(z["player"], dtype=np.int64))
sid = np.load(TRAIN / "set_id.npy")
assert np.array_equal(np.unique(sid[games]), players), "特徵檔的玩家欄和訓練集的 set_id 對不上"
out = PROJ / "task1_embed"
out.mkdir(parents=True, exist_ok=True)
for name, arr in (("r09_holdout_games.npy", games), ("r09_holdout_players.npy", players)):
    dst = out / name
    if dst.exists():
        old = np.load(dst)
        print(f"{name}：已存在，{'和重算的相同' if np.array_equal(old, arr) else '和重算的不同！（不覆蓋）'}")
    else:
        np.save(dst, arr)
        print(f"{name}：{arr.size} 筆 -> {dst}")
