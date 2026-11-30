"""偏差修正（等級平移）：在 794 位保留玩家上學係數，到 198 位驗證玩家上誠實計分。"""
import json, sys, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, '.')
from stylefeat import NAMES
from src.meta_blend import member_logits, blend, log_softmax
from src.meta_tied import score, per_player_se, BASES
from src.rank_metric import make_questions
from scipy.optimize import minimize
S = 'scratch/'; D = S + 'r10/'
R6, R10 = 'r06_policy_ch192_b10_k8_sym8_180k', 'r10_policy_ch256_b12_k8_sym8_240k'
c6 = json.load(open(D + 'm6/meta_tied_choice.json')); c10 = json.load(open(D + 'm10/meta_tied_choice.json'))
def sm(x):
    x = x - x.max(1, keepdims=True); p = np.exp(x); return p / p.sum(1, keepdims=True)
kk = np.arange(10)
def per_game(X, names, lp_t, lp_o, F):
    col = {n: i for i, n in enumerate(names)}
    def lvmean(s, b): return np.stack([X[:, col[f'{s}_{b}_{k}']] for k in range(10)], 1).mean(1)
    G = {'t_top1': lvmean('t', 'top1'), 'o_top1': lvmean('o', 'top1'), 't_lik_all': X[:, col['t_lik_all']], 'o_lik_all': X[:, col['o_lik_all']],
         't_ent': lvmean('t', 'ent'), 'o_ent': lvmean('o', 'ent'), 't_minus_o': sm(lp_t) @ kk - sm(lp_o) @ kk}
    for j, n in enumerate(NAMES):
        if n != 'endpass': G['s_' + n] = F[:, j]
    return G
# 保留玩家（r09 特徵，權重 = 第 14 節那組）
hm = np.load('hold_meta.npz'); XH = np.concatenate([np.load(f'hold_X_{i}.npz')['X'] for i in range(3)]).astype(np.float64)
zh = {'X': XH, 'names': hm['names'], 'player': hm['feats_player'], 'y': hm['feats_y'], 'games': hm['games'], 'seed': hm['seed']}
names = [str(n) for n in hm['names']]
GH = per_game(XH, names, hm['lp_t'].astype(float), hm['lp_o'].astype(float), np.load('hold_style.npy'))
yh, ph = zh['y'].astype(int), zh['player']
qh, labh, pqh = make_questions(ph, yh, 40, 'test', seed=1)
Lh = member_logits(c10, zh, qh)
# 驗證玩家（目前交的合併版）
z6, z10 = np.load(D + f'feats_val__{R6}.npz'), np.load(D + f'feats_val__{R10}.npz'); vm = np.load('val_meta.npz')
assert np.array_equal(vm['games'], z10['games'])
GV = per_game(z10['X'].astype(float), names, z10['lp_target'].astype(float), z10['lp_opponent'].astype(float), np.load('val_style.npy'))
yv, pv = z10['y'].astype(int), z10['player']
qv, labv, pqv = make_questions(pv, yv, 80, 'test', seed=int(z10['seed']) + 1009)
Lv_blend = blend([member_logits(c6, z6, qv), member_logits(c10, z10, qv)], [0.5, 0.5]); Lv_r10 = member_logits(c10, z10, qv)
print(f'保留玩家 {len(np.unique(ph))} 位 / {len(qh)} 題：基準 {score(Lh, labh).mean():.4f}｜驗證玩家：r10+H {score(Lv_r10, labv).mean():.4f}、合併版 {score(Lv_blend, labv).mean():.4f}')
mu = {k: np.nanmean(v) for k, v in GH.items()}; sd = {k: np.nanstd(v) + 1e-9 for k, v in GH.items()}
def qfeat(G, qs, fs): return np.stack([np.array([np.nanmean((G[f][q] - mu[f]) / sd[f]) for q in qs]) for f in fs], 1)
ctr = kk - 4.5
def fit(F, L, lab, l2):
    def nll(w):
        Z = log_softmax(L + (F @ w)[:, None] * ctr[None, :]); return -Z[np.arange(len(lab)), lab].mean() + l2 * (w ** 2).sum()
    return minimize(nll, np.zeros(F.shape[1]), method='L-BFGS-B').x
def run(fs, l2=1e-3, show=True):
    Fh, Fv = qfeat(GH, qh, fs), qfeat(GV, qv, fs)
    w = fit(Fh, Lh, labh, l2)
    sh = score(Lh + (Fh @ w)[:, None] * ctr[None, :], labh)
    out = {}
    for nm, Lv in (('r10+H', Lv_r10), ('合併版', Lv_blend)):
        s0 = score(Lv, labv); s1 = score(Lv + (Fv @ w)[:, None] * ctr[None, :], labv)
        out[nm] = (s1.mean() - s0.mean(), per_player_se(s1 - s0, pqv))
    if show:
        print(f'{"+".join(fs)[:58]:58s} 保留(同批) {sh.mean()-score(Lh, labh).mean():+.4f}｜驗證 r10+H {out["r10+H"][0]:+.4f}±{out["r10+H"][1]:.4f}  合併版 {out["合併版"][0]:+.4f}±{out["合併版"][1]:.4f}  w={np.round(w, 2)[:6]}')
    return w, out
for fs in (['t_minus_o'], ['t_top1'], ['t_lik_all'], ['o_lik_all'], ['t_top1', 'o_top1'], ['s_t_contact_mid'], ['s_t_tenuki'], ['s_len'],
           ['t_minus_o', 't_top1', 'o_top1'], ['t_minus_o', 't_lik_all', 'o_lik_all'],
           ['t_minus_o', 't_top1', 'o_top1', 't_lik_all', 'o_lik_all', 't_ent', 'o_ent']):
    run(fs)
allf = [k for k in GH]
for l2 in (1e-3, 1e-2, 1e-1):
    w, out = run(allf, l2, show=False)
    print(f'全部 {len(allf)} 個特徵 L2={l2:g}：驗證 r10+H {out["r10+H"][0]:+.4f}±{out["r10+H"][1]:.4f}  合併版 {out["合併版"][0]:+.4f}±{out["合併版"][1]:.4f}')
    top = np.argsort(-np.abs(w))[:8]; print('    權重最大：', [(allf[i], round(float(w[i]), 2)) for i in top])
