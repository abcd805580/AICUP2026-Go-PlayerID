"""玩家固定偏差是「誰來讀都一樣」還是「這個 CNN 特有的」？
拿完全不同的讀法（KataGo 標準網路算每一手損失幾目，只看下得好不好、不看像不像）在驗證玩家上估等級，
看它對每位玩家的偏差和 CNN 的偏差像不像。"""
import json, sys, numpy as np
sys.path.insert(0, '.')
from src.katago_loss import load_loss, game_features, FEATURE_NAMES
from src.meta_blend import blend, log_softmax, member_logits
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
S = 'scratch/'; D = S + 'r10/'
R6, R10, R11 = 'r06_policy_ch192_b10_k8_sym8_180k', 'r10_policy_ch256_b12_k8_sym8_240k', 'r11_policy_ch256_b12_k8_sym8_240k_wd5e-4'
c6 = json.load(open(D + 'm6/meta_tied_choice.json')); c10 = json.load(open(D + 'm10/meta_tied_choice.json'))
zs = [np.load(D + f'feats_val__{R6}.npz'), np.load(D + f'feats_val__{R10}.npz'), np.load(S + f'r11/feats_val__{R11}.npz')]; z = zs[1]
vm = np.load(S + 'off/val_meta.npz'); mv = np.load(S + 'off/val_moves_0.npz')['moves'].astype(np.int64); off = vm['offsets']
assert np.array_equal(vm['games'], z['games']) and off[-1] == len(mv)
names = [str(n) for n in z['names']]; black = z['X'][:, names.index('black')] > 0.5
L = load_loss(S + 'kl_val'); pos = {g: i for i, g in enumerate(L['games'].tolist())}
X = np.full((len(z['games']), len(FEATURE_NAMES)), np.nan)
for r, g in enumerate(z['games'].tolist()):
    i = pos[int(g)]; X[r] = game_features(L['score'][i], L['winrate'][i], mv[off[r]:off[r + 1]], 1 if black[r] else 2)
print('KataGo 每盤特徵缺值比例', np.isnan(X).mean().round(4), '| 目標玩家每手平均損失', np.nanmean(X[:, 0]).round(2), '目')
y, pl = z['y'].astype(int), z['player']; up = np.unique(pl); qall = [np.nonzero(pl == p)[0] for p in up]; lab = np.array([y[q[0]] for q in qall]).astype(float)
Lp = blend([member_logits(c6, zs[0], qall), member_logits(c10, zs[1], qall), member_logits(c10, zs[2], qall)], [1, 1, 1])
cnn = np.exp(log_softmax(Lp)) @ np.arange(10); res_cnn = lab - cnn
P = np.stack([np.nanmean(X[q], 0) for q in qall]); P = (P - P.mean(0)) / (P.std(0) + 1e-9)
def cv_est(F):
    F2 = np.concatenate([F, F ** 2], 1); out = np.zeros(len(lab))
    for tr, te in KFold(10, shuffle=True, random_state=0).split(F2): out[te] = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(F2[tr], lab[tr]).predict(F2[te])
    return out
sets = {'目標玩家的損失（6 個）': [0, 1, 2, 6, 7, 8], '對手的損失（6 個）': [3, 4, 5, 9, 10, 11], '雙方（12 個）': list(range(12))}
print(f'驗證玩家 {len(up)} 位（每人全部的盤）。CNN 合併版：估計 − 標籤 的標準差 {res_cnn.std():.2f} 級')
for nm, ix in sets.items():
    k = cv_est(P[:, ix]); rk = lab - k
    # 折半信度：這個讀法自己的偏差有多少是固定的
    h1 = np.stack([np.nanmean(X[q[::2]], 0) for q in qall]); h2 = np.stack([np.nanmean(X[q[1::2]], 0) for q in qall])
    print(f'  KataGo {nm}：和標籤的相關 {np.corrcoef(k, lab)[0, 1]:.2f}、估計 − 標籤 的標準差 {rk.std():.2f} 級｜'
          f'和 CNN 偏差的相關 {np.corrcoef(rk, res_cnn)[0, 1]:+.2f}｜（KataGo 估計 − CNN 估計）和 CNN 偏差的相關 {np.corrcoef(k - cnn, res_cnn)[0, 1]:+.2f}')
# CNN 自己：目標那一邊 vs 對手那一邊（同樣的做法，供對照）
def side_est(prefix):
    cols = [names.index(f'{prefix}_lp_{j}') for j in range(10)] + [names.index(f'{prefix}_likc_{j}') for j in range(10)]
    F = np.stack([z['X'][q][:, cols].mean(0) for q in qall]); F = (F - F.mean(0)) / (F.std(0) + 1e-9)
    out = np.zeros(len(lab))
    for tr, te in KFold(10, shuffle=True, random_state=0).split(F): out[te] = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(F[tr], lab[tr]).predict(F[te])
    return out
et, eo = side_est('t'), side_est('o')
print(f'  CNN 只看目標玩家的手：偏差標準差 {(lab - et).std():.2f}；只看對手的手：{(lab - eo).std():.2f}；兩邊偏差的相關 {np.corrcoef(lab - et, lab - eo)[0, 1]:+.2f}')
kt = cv_est(P[:, sets['目標玩家的損失（6 個）']])
print(f'  KataGo（目標的損失）偏差 和 CNN（目標的手）偏差 的相關 {np.corrcoef(lab - kt, lab - et)[0, 1]:+.2f}')
# 如果 KataGo 的讀法能補 CNN：兩個估計做最佳線性合併（10 折）後的偏差
both = np.zeros(len(lab)); F = np.column_stack([cnn, cv_est(P[:, list(range(12))])])
for tr, te in KFold(10, shuffle=True, random_state=1).split(F): both[te] = RidgeCV(alphas=np.logspace(-3, 2, 10)).fit(F[tr], lab[tr]).predict(F[te])
one = np.zeros(len(lab))
for tr, te in KFold(10, shuffle=True, random_state=1).split(F): one[te] = RidgeCV(alphas=np.logspace(-3, 2, 10)).fit(F[tr][:, :1], lab[tr]).predict(F[te][:, :1])
print(f'  線性合併後的偏差標準差：只有 CNN {(lab - one).std():.3f} → CNN + KataGo {(lab - both).std():.3f}')
