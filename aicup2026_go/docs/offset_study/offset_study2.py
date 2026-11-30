import sys, numpy as np, scipy.sparse as sp
sys.path.insert(0, '.')
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
def sm(x):
    x = x - x.max(1, keepdims=True); p = np.exp(x); return p / p.sum(1, keepdims=True)
k = np.arange(10)
pa = np.load('players_all.npz')
def load(tag, parts):
    m = np.load(f'{tag}_meta.npz'); mv = np.concatenate([np.load(f'{tag}_moves_{i}.npz')['moves'] for i in range(parts)]).astype(np.int64)
    e = sm(0.2 * m['lp_t'].astype(float) + 0.8 * m['lp_o'].astype(float)) @ k
    et, eo = sm(m['lp_t'].astype(float)) @ k, sm(m['lp_o'].astype(float)) @ k
    pl = m['player']; up = np.unique(pl); off = m['offsets']; tc = m['tc'].astype(np.int64)
    lab = np.array([m['y'][pl == p][0] for p in up]).astype(float); app = np.array([e[pl == p].mean() for p in up])
    D = {'sd_e': np.array([e[pl == p].std() for p in up]), 'q10': np.array([np.percentile(e[pl == p], 10) for p in up]), 'q90': np.array([np.percentile(e[pl == p], 90) for p in up]),
         't_minus_o': np.array([(et[pl == p] - eo[pl == p]).mean() for p in up]), 'n_games_all': np.log(pa['n_games'][up].astype(float)),
         'hd1_all': pa['hd1'][up], 'hd2_all': pa['hd2'][up], 'black_all': pa['black'][up], 'len_all': pa['length'][up], 'last_tgt_all': pa['last_tgt'][up]}
    # 開局 token：前 40 手，(第幾手, 座標) 與 (上一手座標, 這一手座標)，分目標／對手
    P = 40; rows, cols = [], []
    pid = {p: i for i, p in enumerate(up)}
    for g in range(len(tc)):
        s = mv[off[g]:off[g] + P]; c = s // 362 + 1; xy = s % 362
        side = (c != tc[g]).astype(np.int64)                 # 0 = 目標, 1 = 對手
        prev = np.concatenate([[361], xy[:-1]])
        t1 = side * 20000 + np.arange(len(s)) * 362 + xy                      # < 40000
        t2 = 40000 + side * 140000 + prev * 362 + xy                           # 40000..320000
        rows += [pid[pl[g]]] * (2 * len(s)); cols += list(t1) + list(t2)
    C = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(up), 330000))
    return dict(up=up, lab=lab, app=app, D=D, C=C, off=lab - np.polyval(np.polyfit(app, lab, 3), app))
H, V = load('hold', 3), load('val', 1)
def partial(a, b, c):
    ra = a - np.polyval(np.polyfit(c, a, 2), c); rb = b - np.polyval(np.polyfit(c, b, 2), c); return np.corrcoef(ra, rb)[0, 1]
print('玩家層級特徵和標籤的偏相關（控制表觀等級）：保留 / 驗證')
for nm in H['D']:
    print(f'   {nm:14s} {partial(H["D"][nm], H["lab"], H["app"]):+.3f}  {partial(V["D"][nm], V["lab"], V["app"]):+.3f}')
print('|偏差| 與活躍度(log 盤數)的相關：保留', np.corrcoef(np.abs(H['off']), H['D']['n_games_all'])[0, 1].round(3), '驗證', np.corrcoef(np.abs(V['off']), V['D']['n_games_all'])[0, 1].round(3))
# 開局 token → 偏差（ridge；保留玩家 CV、保留→驗證）
def prep(C, idf=None):
    X = C.copy().tocsr(); X.data = np.log1p(X.data)
    if idf is None:
        df = np.asarray((C > 0).sum(0)).ravel(); idf = np.where(df >= 5, np.log(C.shape[0] / np.maximum(df, 1)) + 1, 0.0)
    X = X @ sp.diags(idf); nrm = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel()) + 1e-9
    return sp.diags(1 / nrm) @ X, idf
XH, idf = prep(H['C']); XV, _ = prep(V['C'], idf)
def r2(y, p): return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
for a in (0.3, 1, 3, 10):
    pred = np.zeros(len(H['off']))
    for tr, te in KFold(10, shuffle=True, random_state=0).split(XH):
        pred[te] = Ridge(alpha=a).fit(XH[tr], H['off'][tr]).predict(XH[te])
    pv = Ridge(alpha=a).fit(XH, H['off']).predict(XV)
    print(f'開局 token ridge α={a:<4}：保留玩家 10 折 R² {r2(H["off"], pred):+.3f}｜保留→驗證 R² {r2(V["off"], pv):+.3f}（相關 {np.corrcoef(V["off"], pv)[0,1]:+.3f}）')
# 對照：同樣的 token 能不能預測「表觀等級」本身（確認 token 有資訊）
pv = Ridge(alpha=1).fit(XH, H['app']).predict(XV); print('對照：開局 token 預測表觀等級 保留→驗證 R²', round(r2(V['app'], pv), 3))
