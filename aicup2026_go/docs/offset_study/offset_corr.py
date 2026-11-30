import sys, numpy as np
sys.path.insert(0, '.')
from src.go_board import encode
from src.katago_loss import game_features, load_loss, FEATURE_NAMES
from src.meta_tied import BASES
S = 'scratch/'; D = S + 'r10/'
R10 = 'r10_policy_ch256_b12_k8_sym8_240k'
z = np.load(D + f'feats_val__{R10}.npz'); e = np.load(D + 'val_end.npz')
names = [str(n) for n in z['names']]; col = {n: i for i, n in enumerate(names)}
X = z['X'].astype(float); y = z['y'].astype(int); pl = z['player']
def sm(x):
    x = x - x.max(1, keepdims=True); p = np.exp(x); return p / p.sum(1, keepdims=True)
k = np.arange(10)
app_g = sm(0.2 * z['lp_target'].astype(float) + 0.8 * z['lp_opponent'].astype(float)) @ k
def lvmean(s, b): return np.stack([X[:, col[f'{s}_{b}_{kk}']] for kk in range(10)], 1).mean(1)
L = load_loss(S + 'kl_val')
K = np.full((len(y), len(FEATURE_NAMES)), np.nan)
for i in range(len(y)):
    T = len(L['score'][i]) - 1
    mv = np.array([encode(0, 1 if t % 2 == 0 else 2) for t in range(T)])
    K[i] = game_features(L['score'][i], L['winrate'][i], mv, int(e['tc'][i]))
kn = {n: i for i, n in enumerate(FEATURE_NAMES)}
G = {'t_top1': lvmean('t', 'top1'), 'o_top1': lvmean('o', 'top1'), 't_lik_all': X[:, col['t_lik_all']], 'o_lik_all': X[:, col['o_lik_all']],
     'kata t_loss': K[:, kn['t_loss']], 'kata o_loss': K[:, kn['o_loss']], 'kata t_big3': K[:, kn['t_big3']], 'kata o_big3': K[:, kn['o_big3']],
     'kata t_loss_ph0': K[:, kn['t_loss_ph0']], 'kata o_loss_ph0': K[:, kn['o_loss_ph0']], 'kata t_final': K[:, kn['t_final']], '手數': e['ln'].astype(float)}
up = np.unique(pl)
lab = np.array([y[pl == p][0] for p in up]); app = np.array([app_g[pl == p].mean() for p in up])
off = lab - np.polyval(np.polyfit(app, lab, 3), app)
P = {n: np.array([np.nanmean(v[pl == p]) for p in up]) for n, v in G.items()}
P['top1 目標−對手'] = P['t_top1'] - P['o_top1']; P['top1 目標+對手'] = P['t_top1'] + P['o_top1']
P['kata 損失 目標−對手'] = P['kata t_loss'] - P['kata o_loss']; P['kata 損失 目標+對手'] = P['kata t_loss'] + P['kata o_loss']
P['kata big3 目標−對手'] = P['kata t_big3'] - P['kata o_big3']; P['kata big3 目標+對手'] = P['kata t_big3'] + P['kata o_big3']
print('198 位驗證玩家；r 的標準誤約 0.07。偏差 = 標籤 − 表觀等級對應的平均標籤')
print(f'{"特徵":24s} {"與偏差 r":>9s} {"與表觀等級 r":>12s} {"控制表觀等級後的偏相關":>14s}')
def partial(a, b, c):
    ra = a - np.polyval(np.polyfit(c, a, 2), c); rb = b - np.polyval(np.polyfit(c, b, 2), c); return np.corrcoef(ra, rb)[0, 1]
for n, v in P.items():
    print(f'{n:24s} {np.corrcoef(v, off)[0,1]:+9.3f} {np.corrcoef(v, app)[0,1]:+12.3f} {partial(v, lab.astype(float), app):+14.3f}')
