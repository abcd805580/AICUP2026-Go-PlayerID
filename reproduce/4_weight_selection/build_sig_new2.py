"""新增測試集結構的模擬池，只用 r09 沒看過的 794 位保留玩家（競賽二的 feats_holdout，每人最多 25 盤、黑白都有、HD ≤ 1）。
每池 400 位候選（從 >= 15 盤的 690 位抽）各 10 盤；400 題 1/2/3/5 盤各 100 題，正解從候選可重複抽，題目和候選棋譜互斥。
沒被抽進候選的保留玩家（約 394 位）用來估兩層模型的變異。fp 訊號背景 = 完整訓練集排除池內候選。"""
import sys, json, os, time
import numpy as np
sys.path.insert(0, 'work/t1check/code')
from src.task1_fingerprint import Games, background_docs, signal_matrices, v3_config
z = np.load('work/r09/feats.npz')
G = z['games']; P = z['player']
players, cnt = np.unique(P, return_counts=True)
big = players[cnt >= 15]
rows_of = {p: np.nonzero(P == p)[0] for p in players}
pools = []
for k in range(4):
    r = np.random.default_rng(9200 + k)
    pool = r.choice(big, 400, replace=False)
    avail, cand_rows = [], []
    for p in pool:
        g = r.permutation(rows_of[p]); cand_rows.append(np.sort(g[:10]).tolist()); avail.append(list(g[10:]))
    sizes = r.permutation(np.repeat((1, 2, 3, 5), 100)); q_rows, q_true = [], []
    for n in sizes:
        while True:
            j = int(r.integers(len(pool)))
            if len(avail[j]) >= n: break
        q_rows.append(sorted(int(x) for x in avail[j][:n])); avail[j] = avail[j][n:]; q_true.append(j)
    pools.append({'cand_players': [int(x) for x in pool], 'cand_rows': cand_rows, 'q_rows': q_rows,
                  'q_true': q_true, 'q_size': [int(x) for x in sizes]})
json.dump(pools, open('work/newpools2/pools.json', 'w'))
full = Games('work/data/train'); cfg = v3_config()
for i, Pl in enumerate(pools):
    out = f'work/newpools2/sig_pool{i}.npz'
    if os.path.exists(out): continue
    t0 = time.time()
    excl = np.isin(full.set_id, np.array(Pl['cand_players']))
    bg = background_docs(full, excl, cfg.bg_games, cfg.seed)
    cand = [G[np.array(c)] for c in Pl['cand_rows']]; query = [G[np.array(q)] for q in Pl['q_rows']]
    s = signal_matrices(full, cand, query, bg, (0, None), cfg, verbose=False)
    np.savez_compressed(out, **s)
    print('pool', i, f'{time.time() - t0:.0f}s', flush=True)
