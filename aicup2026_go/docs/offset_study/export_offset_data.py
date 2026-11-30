"""診斷用匯出（scratch，只用 CPU）：把「沒被模型看過的玩家」的棋與模型輸出壓成幾個小檔，供本機分析
「標籤 − 表觀棋力」的固定偏差能不能用棋風／年代／對局型態解釋。不改任何預測。

  python export_offset_data.py <PROJ> [<TRAIN_PACKED>=/content/data/train]
輸出到 <PROJ>/overlap/offset_export/（每個檔 < 8 MB）。
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

PROJ = Path(sys.argv[1])
TR = Path(sys.argv[2]) if len(sys.argv) > 2 else Path('/content/data/train')
OUT = PROJ / 'overlap' / 'offset_export'
OUT.mkdir(parents=True, exist_ok=True)
R06, R09, R10 = ('r06_policy_ch192_b10_k8_sym8_180k', 'r09_policy_ch192_b10_k8_sym8_180k_ho80',
                 'r10_policy_ch256_b12_k8_sym8_240k')

moves = np.load(TR / 'moves.npy', mmap_mode='r')
off = np.load(TR / 'offsets.npy')
lab = np.load(TR / 'labels.npy')
tc = np.load(TR / 'target_color.npy')
sid = np.load(TR / 'set_id.npy')
hd = np.load(TR / 'hd.npy')
gids = json.loads((TR / 'game_ids.json').read_text(encoding='utf-8'))
keys = (json.loads((TR / 'set_keys.json').read_text(encoding='utf-8')) if (TR / 'set_keys.json').exists()
        else [str(i) for i in range(int(sid.max()) + 1)])
num = re.compile(r'(\d+)\D*$')
gnum = np.array([int(m.group(1)) if (m := num.search(g)) else -1 for g in gids], dtype=np.int64)
knum = np.array([int(m.group(1)) if (m := num.search(str(k))) else -1 for k in keys], dtype=np.int64)
print('訓練', len(lab), '盤 /', len(keys), '位；game_id 例', gids[:2], gids[-1], '；player 例', keys[:2], keys[-1], flush=True)


def save(name, **arr):
    p = OUT / name
    np.savez_compressed(p, **arr)
    print(f'  {name}: {p.stat().st_size / 1e6:.2f} MB', flush=True)


def export(tag, feats_path, parts):
    z = np.load(feats_path)
    g = np.asarray(z['games'], np.int64)
    L = np.diff(off)[g]
    o2 = np.concatenate([[0], np.cumsum(L)])
    mv = np.concatenate([np.asarray(moves[off[i]:off[i + 1]]) for i in g]).astype(np.int16)
    save(f'{tag}_meta.npz', games=g, player=sid[g], y=lab[g], hd=hd[g], tc=tc[g], gnum=gnum[g], knum=knum[sid[g]],
         offsets=o2, lp_t=z['lp_target'].astype(np.float16), lp_o=z['lp_opponent'].astype(np.float16),
         names=z['names'], seed=z['seed'], feats_player=z['player'], feats_y=z['y'])
    cut = np.linspace(0, len(g), parts + 1).astype(int)
    X = z['X'].astype(np.float16)
    for i in range(parts):
        a, b = cut[i], cut[i + 1]
        save(f'{tag}_moves_{i}.npz', moves=mv[o2[a]:o2[b]], lo=np.int64(a), hi=np.int64(b))
        save(f'{tag}_X_{i}.npz', X=X[a:b], lo=np.int64(a), hi=np.int64(b))
    print(tag, len(g), '盤 /', len(np.unique(sid[g])), '位玩家', flush=True)


export('hold', PROJ / 'meta' / R09 / f'feats_holdout__{R09}.npz', parts=3)
export('val', PROJ / 'meta' / R10 / f'feats_val__{R10}.npz', parts=1)

# 全部 8007 位玩家的摘要（用他在訓練集的所有棋）
n = len(keys)
cnt = np.bincount(sid, minlength=n).astype(np.int32)
L = np.diff(off).astype(np.float64)
def pmean(v):
    return (np.bincount(sid, weights=v, minlength=n) / np.maximum(cnt, 1)).astype(np.float32)
plab = np.zeros(n, np.int8); plab[sid] = lab
order = np.argsort(sid, kind='stable')
first = np.full(n, -1, np.int64); first[sid[order[::-1]]] = order[::-1]          # 每位玩家第一盤的列號
gmin = np.full(n, np.iinfo(np.int64).max); np.minimum.at(gmin, sid, gnum)
gmax = np.full(n, -1, np.int64); np.maximum.at(gmax, sid, gnum)
last_tgt = ((np.asarray(moves[off[1:] - 1]) // 362 + 1) == tc).astype(np.float64)
save('players_all.npz', label=plab, n_games=cnt, knum=knum, first_row=first, gnum_min=gmin, gnum_max=gmax,
     gnum_mean=pmean(gnum.astype(np.float64)), hd1=pmean((hd == 1).astype(np.float64)), hd2=pmean((hd >= 2).astype(np.float64)),
     black=pmean((tc == 1).astype(np.float64)), length=pmean(L), short=pmean((L < 150).astype(np.float64)),
     last_tgt=pmean(last_tgt))
print('完成 ->', OUT)
