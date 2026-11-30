import sys, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, '.')
from stylefeat import NAMES
from src.meta_tied import BASES
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
def sm(x):
    x = x - x.max(1, keepdims=True); p = np.exp(x); return p / p.sum(1, keepdims=True)
k = np.arange(10)
def load(tag, parts):
    m = np.load(f'{tag}_meta.npz'); F = np.load(f'{tag}_style.npy')
    if tag == 'hold':
        X = np.concatenate([np.load(f'hold_X_{i}.npz')['X'] for i in range(parts)]).astype(float)
    else:
        X = np.load('../r10/feats_val__r10_policy_ch256_b12_k8_sym8_240k.npz')['X'].astype(float)
    names = [str(n) for n in m['names']]; col = {n: i for i, n in enumerate(names)}
    lp = 0.2 * m['lp_t'].astype(float) + 0.8 * m['lp_o'].astype(float)
    e = sm(lp) @ k
    def lvmean(s, b): return np.stack([X[:, col[f'{s}_{b}_{kk}']] for kk in range(10)], 1).mean(1)
    M = {'t_top1': lvmean('t', 'top1'), 'o_top1': lvmean('o', 'top1'), 't_lik_all': X[:, col['t_lik_all']], 'o_lik_all': X[:, col['o_lik_all']],
         't_ent': lvmean('t', 'ent'), 'o_ent': lvmean('o', 'ent'), 't_best': lvmean('t', 'best'), 'o_best': lvmean('o', 'best'), 'hd1': (m['hd'] == 1).astype(float), 'black': (m['tc'] == 1).astype(float)}
    pl = m['player']; up = np.unique(pl)
    lab = np.array([m['y'][pl == p][0] for p in up]).astype(float)
    app = np.array([e[pl == p].mean() for p in up]); n = np.array([(pl == p).sum() for p in up])
    S = np.array([np.nanmean(F[pl == p], 0) for p in up])
    Mm = np.array([[v[pl == p].mean() for v in M.values()] for p in up])
    off = lab - np.polyval(np.polyfit(app, lab, 3), app)
    return dict(up=up, lab=lab, app=app, n=n, S=S, M=Mm, off=off, mnames=list(M.keys()))
H, V = load('hold', 3), load('val', 1)
print(f"保留玩家 {len(H['up'])} 位（r09 沒看過）偏差 sd {H['off'].std():.3f}｜驗證玩家 {len(V['up'])} 位 偏差 sd {V['off'].std():.3f}")
names = NAMES + H['mnames']
ZH, ZV = np.column_stack([H['S'], H['M']]), np.column_stack([V['S'], V['M']])
def partial(a, b, c):
    ra = a - np.polyval(np.polyfit(c, a, 2), c); rb = b - np.polyval(np.polyfit(c, b, 2), c); return np.corrcoef(ra, rb)[0, 1]
rows = []
for j, nm in enumerate(names):
    rows.append((partial(ZH[:, j], H['lab'], H['app']), partial(ZV[:, j], V['lab'], V['app']), np.corrcoef(ZH[:, j], H['app'])[0, 1], nm))
print('特徵（玩家平均）和標籤的偏相關（控制表觀等級）：保留玩家(se≈0.035) / 驗證玩家(se≈0.07) / 與表觀等級的相關')
for a, b, c, nm in sorted(rows, key=lambda t: -abs(t[0]))[:22]:
    print(f'   {nm:20s} {a:+.3f}  {b:+.3f}   {c:+.3f}')
# 可解釋比例：保留玩家上 CV、以及 保留玩家學 → 驗證玩家測
def r2(y, p): return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
for label, cols in (('棋風特徵(45)', list(range(len(NAMES)))), ('模型純量(10)', list(range(len(NAMES), len(names)))), ('全部', list(range(len(names))))):
    for mname, mk in (('ridge', lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 30)))), ('gbdt', lambda: HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=20))):
        A = np.column_stack([ZH[:, cols], H['app'], H['app'] ** 2]); B = np.column_stack([ZV[:, cols], V['app'], V['app'] ** 2])
        A = np.nan_to_num(A, nan=0.0); B = np.nan_to_num(B, nan=0.0)
        pred = np.zeros(len(A))
        for tr, te in KFold(10, shuffle=True, random_state=0).split(A):
            pred[te] = mk().fit(A[tr], H['off'][tr]).predict(A[te])
        pv = mk().fit(A, H['off']).predict(B)
        print(f'{label:12s} {mname:5s}：保留玩家 10 折 R² {r2(H["off"], pred):+.3f}｜保留玩家學→驗證玩家 R² {r2(V["off"], pv):+.3f}（相關 {np.corrcoef(V["off"], pv)[0,1]:+.3f}）')
