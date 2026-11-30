"""各證據通道在「玩家層級」的固定偏差：彼此有多相關？線性合併後還剩多少？"""
import json, sys, numpy as np
sys.path.insert(0, '.')
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
S = 'scratch/'; D = S + 'r10/'
m = np.load('hold_meta.npz'); pl = m['feats_player']; y = m['feats_y'].astype(int)
X = np.concatenate([np.load(f'hold_X_{i}.npz')['X'] for i in range(3)]).astype(np.float64)
names = [str(n) for n in m['names']]; col = {n: i for i, n in enumerate(names)}
k = np.arange(10) - 4.5
BASES = ('lp', 'likc', 'likc_ph0', 'likc_ph1', 'likc_ph2', 'likc_std', 'best', 'top1', 'ent')
def slopes(X, col):
    out = {}
    for s in 'to':
        for b in BASES:
            out[f'{s}_{b}'] = np.stack([X[:, col[f'{s}_{b}_{j}']] for j in range(10)], 1) @ k
    return out
def players(sl, pl, y, min_games=1):
    up, inv = np.unique(pl, return_inverse=True); cnt = np.bincount(inv)
    M = np.stack([np.bincount(inv, v) / cnt for v in sl.values()], 1)
    lab = np.array([y[pl == u][0] for u in up]).astype(float)
    keep = cnt >= min_games
    return M[keep], lab[keep], cnt[keep], up[keep]
slh = slopes(X, col); Mh, labh, cnth, uph = players(slh, pl, y)
ch = list(slh)
# 每個通道：對標籤做三次擬合 → 以「級」為單位的偏差
def to_dev(M, lab, fits=None):
    R = np.zeros_like(M); F = []
    for j in range(M.shape[1]):
        f = np.polyfit(M[:, j], lab, 3) if fits is None else fits[j]; F.append(f)
        R[:, j] = lab - np.polyval(f, M[:, j])
    return R, F
big = cnth >= 20
Rh, fits = to_dev(Mh[big], labh[big])
print('保留玩家（≥20 盤）', big.sum(), '位：各通道單獨預測標籤的殘差標準差（級）')
print('  ' + '  '.join(f'{c}:{Rh[:, j].std():.2f}' for j, c in enumerate(ch)))
sel = ['t_lp', 'o_lp', 't_likc', 'o_likc', 't_likc_ph1', 'o_likc_ph1', 't_top1', 'o_top1', 't_best', 'o_best']
ix = [ch.index(c) for c in sel]
C = np.corrcoef(Rh[:, ix].T)
print('殘差之間的相關：'); print('          ' + ' '.join(f'{c[:9]:>9s}' for c in sel))
for a, c in enumerate(sel): print(f'{c:>10s}' + ' '.join(f'{C[a, b]:9.2f}' for b in range(len(sel))))
# 線性合併（玩家層級，標準化後 ridge）：殘差標準差
def cv_resid(M, lab, cols, seed=0):
    Z = (M[:, cols] - M[:, cols].mean(0)) / M[:, cols].std(0)
    Z = np.concatenate([Z, Z ** 2], 1)
    pred = np.zeros(len(lab))
    for tr, te in KFold(10, shuffle=True, random_state=seed).split(Z):
        pred[te] = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(Z[tr], lab[tr]).predict(Z[te])
    return (lab - pred).std()
allc = list(range(len(ch)))
for name, cols in (('t_lp', [ch.index('t_lp')]), ('o_lp', [ch.index('o_lp')]), ('t_lp+o_lp', [ch.index('t_lp'), ch.index('o_lp')]), ('o_likc', [ch.index('o_likc')]), ('t_likc', [ch.index('t_likc')]),
                   ('lp+likc（目前 r10 用的）', [ch.index(c) for c in ('t_lp', 'o_lp', 't_likc', 'o_likc')]), ('全部 18 通道', allc)):
    print(f'  {name:26s} 10 折殘差標準差：全部保留玩家 {cv_resid(Mh, labh, cols):.3f}｜≥20 盤 {cv_resid(Mh[big], labh[big], cols):.3f}')
