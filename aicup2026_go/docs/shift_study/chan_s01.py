"""強度分數（s01）在玩家層級的固定誤差：和落子似然的誤差是不是同一個東西？"""
import sys, numpy as np
sys.path.insert(0, '.')
S = 'scratch/'
m = np.load(S + 'off/hold_meta.npz'); XH = np.concatenate([np.load(S + f'off/hold_X_{i}.npz')['X'] for i in range(3)]).astype(np.float64)
names = [str(n) for n in m['names']]; col = {n: i for i, n in enumerate(names)}
s = np.load('sfeats_holdout.npz'); sn = [str(n) for n in s['names']]; SX = s['X'].astype(np.float64)
assert np.array_equal(s['games'], m['games']), '盤不一樣'
pl = m['feats_player']; y = m['feats_y'].astype(int)
k = np.arange(10) - 4.5
def sl(sd, b): return np.stack([XH[:, col[f'{sd}_{b}_{j}']] for j in range(10)], 1) @ k
ch = {'t_lp': sl('t', 'lp'), 'o_lp': sl('o', 'lp'), 't_likc': sl('t', 'likc'), 'o_likc': sl('o', 'likc'),
      't_beta': SX[:, sn.index('t_beta')], 'o_beta': SX[:, sn.index('o_beta')],
      't_slp': np.stack([SX[:, sn.index(f't_slp_{j}')] for j in range(10)], 1) @ k, 'o_slp': np.stack([SX[:, sn.index(f'o_slp_{j}')] for j in range(10)], 1) @ k}
up, inv = np.unique(pl, return_inverse=True); cnt = np.bincount(inv); lab = np.array([y[pl == u][0] for u in up]).astype(float)
big = cnt >= 20
M = np.stack([np.bincount(inv, v) / cnt for v in ch.values()], 1)[big]; lb = lab[big]
R = np.stack([lb - np.polyval(np.polyfit(M[:, j], lb, 3), M[:, j]) for j in range(M.shape[1])], 1)
nm = list(ch)
print('保留玩家（≥20 盤）', big.sum(), '位：各通道單獨預測標籤的殘差標準差（級）')
print('  ' + '  '.join(f'{c}:{R[:, j].std():.2f}' for j, c in enumerate(nm)))
C = np.corrcoef(R.T)
print('殘差之間的相關：'); print('         ' + ' '.join(f'{c:>7s}' for c in nm))
for a, c in enumerate(nm): print(f'{c:>8s} ' + ' '.join(f'{C[a, b]:7.2f}' for b in range(len(nm))))
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
def cv_resid(cols):
    Z = (M[:, cols] - M[:, cols].mean(0)) / M[:, cols].std(0); Z = np.concatenate([Z, Z ** 2], 1); pred = np.zeros(len(lb))
    for tr, te in KFold(10, shuffle=True, random_state=0).split(Z): pred[te] = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(Z[tr], lb[tr]).predict(Z[te])
    return (lb - pred).std()
for name, cols in (('落子四通道（lp、likc × 雙方）', [0, 1, 2, 3]), ('強度分數 β（雙方）', [4, 5]), ('s01 的 cls（雙方）', [6, 7]), ('s01 全部', [4, 5, 6, 7]), ('落子四通道 + β', [0, 1, 2, 3, 4, 5]), ('全部 8 個', list(range(8)))):
    print(f'  {name:24s} 10 折殘差標準差 {cv_resid(cols):.3f}')
# 單盤雜訊：同一位玩家各盤之間的標準差（除以等級間距）
for c in ('t_lp', 'o_likc', 't_beta', 'o_beta'):
    v = ch[c]; mu = np.bincount(inv, v) / cnt; gap = np.diff([mu[lab == r].mean() for r in range(10)]).mean()
    print(f'  {c}: 單盤（玩家內）標準差 {np.sqrt(np.bincount(inv, (v - mu[inv]) ** 2).sum() / (len(v) - len(up))) / abs(gap):.2f} 級｜等級間距 {gap:.3f}')
dt = ch['t_beta'] - (np.bincount(inv, ch['t_beta']) / cnt)[inv]; do = ch['o_beta'] - (np.bincount(inv, ch['o_beta']) / cnt)[inv]
print('  同一盤內 目標 β × 對手 β 的偏差相關', np.corrcoef(dt, do)[0, 1].round(3))
