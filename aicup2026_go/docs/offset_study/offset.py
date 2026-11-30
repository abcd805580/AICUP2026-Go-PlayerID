"""每位玩家的固定偏差：目標玩家自己的手 vs 對手的手，兩邊的偏差是不是同一個東西？"""
import numpy as np
S = 'scratch/'
def sm(x):
    x = x - x.max(1, keepdims=True); p = np.exp(x); return p / p.sum(1, keepdims=True)
k = np.arange(10)
for R in ('r06_policy_ch192_b10_k8_sym8_180k', 'r10_policy_ch256_b12_k8_sym8_240k'):
    z = np.load(S + f'r10/feats_val__{R}.npz')
    y, pl = z['y'].astype(int), z['player']
    # 用「未壓縮」的刻度：每盤 lp 的重心（溫度放大讓單盤不那麼往中間縮）
    for T in (1.0,):
        et, eo = sm(z['lp_target'].astype(float) * T) @ k, sm(z['lp_opponent'].astype(float) * T) @ k
        rows = []
        for p in np.unique(pl):
            m = np.nonzero(pl == p)[0]
            if len(m) < 16: continue
            rng = np.random.default_rng(int(p)); m = rng.permutation(m); h = len(m) // 2
            a, b = m[:h], m[h:2 * h]
            rows.append((y[m][0], et[a].mean(), et[b].mean(), eo[a].mean(), eo[b].mean(), et[m].var(ddof=1), eo[m].var(ddof=1), len(m)))
        r = np.array(rows)
        lab = r[:, 0].astype(int)
        # 去掉各標籤的平均（同一個標籤的玩家之間比較）
        res = r[:, 1:5].copy()
        for L in np.unique(lab):
            res[lab == L] -= res[lab == L].mean(0)
        c = np.corrcoef(res.T)
        print(R.split('_')[0], f'玩家 {len(r)} 位（每人分兩半，各約 {int(r[:,7].mean()//2)} 盤）')
        print('  同一標籤內，玩家之間的標準差（半份平均）：目標', res[:, 0].std().round(3), '對手', res[:, 2].std().round(3),
              '｜單盤的標準差：目標', np.sqrt(r[:, 5].mean()).round(3), '對手', np.sqrt(r[:, 6].mean()).round(3))
        print('  折半信度（同一位玩家兩半的相關）：目標', c[0, 1].round(3), '對手', c[2, 3].round(3))
        print('  跨通道（A 半的目標 vs B 半的對手）相關', c[0, 3].round(3), '、（B 半目標 vs A 半對手）', c[1, 2].round(3),
              '→ 校正信度後的相關', (np.mean([c[0, 3], c[1, 2]]) / np.sqrt(c[0, 1] * c[2, 3])).round(3))
        # 等級之間的間距（各標籤平均的差）當單位
        mt = np.array([r[lab == L, 1:3].mean() for L in range(10)]); mo = np.array([r[lab == L, 3:5].mean() for L in range(10)])
        print('  各標籤的平均估計等級（目標）', mt.round(2))
        print('  各標籤的平均估計等級（對手）', mo.round(2))
        gap_t, gap_o = np.diff(mt).mean(), np.diff(mo).mean()
        # 真的玩家間變異（扣掉抽樣雜訊）：cov(兩半)
        tv_t = np.cov(res[:, 0], res[:, 1])[0, 1]; tv_o = np.cov(res[:, 2], res[:, 3])[0, 1]
        print(f'  相鄰等級的平均間距：目標 {gap_t:.3f}、對手 {gap_o:.3f}｜玩家固定偏差的標準差（扣掉抽樣雜訊）：目標 {np.sqrt(max(tv_t,0)):.3f}（= {np.sqrt(max(tv_t,0))/gap_t:.2f} 級）、對手 {np.sqrt(max(tv_o,0)):.3f}（= {np.sqrt(max(tv_o,0))/gap_o:.2f} 級）')
