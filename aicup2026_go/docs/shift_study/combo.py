"""小修正合起來：三個合併（B'、r10、r11）＋ 模型純量的等級平移（保留玩家上學），在驗證玩家上比目前交的。"""
import json, sys, numpy as np
sys.path.insert(0, '.')
from src.meta_blend import member_logits, blend, log_softmax
from src.meta_tied import score, per_player_se
from src.rank_metric import make_questions
from scipy.optimize import minimize
S = 'scratch/'; D = S + 'r10/'
R6, R10, R11 = 'r06_policy_ch192_b10_k8_sym8_180k', 'r10_policy_ch256_b12_k8_sym8_240k', 'r11_policy_ch256_b12_k8_sym8_240k_wd5e-4'
c6 = json.load(open(D + 'm6/meta_tied_choice.json')); c10 = json.load(open(D + 'm10/meta_tied_choice.json'))
def sm(x):
    x = x - x.max(1, keepdims=True); p = np.exp(x); return p / p.sum(1, keepdims=True)
kk = np.arange(10); ctr = kk - 4.5
def scalars(X, names, lp_t, lp_o):
    col = {n: i for i, n in enumerate(names)}
    lv = lambda s, b: np.stack([X[:, col[f'{s}_{b}_{k}']] for k in range(10)], 1).mean(1)
    return {'t_top1': lv('t', 'top1'), 'o_top1': lv('o', 'top1'), 't_lik_all': X[:, col['t_lik_all']], 'o_lik_all': X[:, col['o_lik_all']],
            't_ent': lv('t', 'ent'), 'o_ent': lv('o', 'ent'), 't_minus_o': sm(lp_t) @ kk - sm(lp_o) @ kk}
hm = np.load('hold_meta.npz'); XH = np.concatenate([np.load(f'hold_X_{i}.npz')['X'] for i in range(3)]).astype(np.float64)
zh = {'X': XH, 'names': hm['names'], 'player': hm['feats_player'], 'y': hm['feats_y'], 'games': hm['games'], 'seed': hm['seed']}
names = [str(n) for n in hm['names']]
GH = scalars(XH, names, hm['lp_t'].astype(float), hm['lp_o'].astype(float))
yh, ph = zh['y'].astype(int), zh['player']
qh, labh, pqh = make_questions(ph, yh, 40, 'test', seed=1); Lh = member_logits(c10, zh, qh)
z6, z10, z11 = (np.load(D + f'feats_val__{R6}.npz'), np.load(D + f'feats_val__{R10}.npz'), np.load(S + f'r11/feats_val__{R11}.npz'))
yv, pv = z10['y'].astype(int), z10['player']
qv, labv, pqv = make_questions(pv, yv, 80, 'test', seed=int(z10['seed']) + 1009)
L6, L10, L11 = member_logits(c6, z6, qv), member_logits(c10, z10, qv), member_logits(c10, z11, qv)
cur = blend([L6, L10], [.5, .5]); b3 = blend([L6, L10, L11], [1, 1, 1])
G10 = scalars(z10['X'].astype(float), names, z10['lp_target'].astype(float), z10['lp_opponent'].astype(float))
G11 = scalars(z11['X'].astype(float), names, z11['lp_target'].astype(float), z11['lp_opponent'].astype(float))
fs = list(GH); mu = {k: np.nanmean(GH[k]) for k in fs}; sd = {k: np.nanstd(GH[k]) + 1e-9 for k in fs}
qf = lambda G, qs: np.stack([np.array([np.nanmean((G[f][q] - mu[f]) / sd[f]) for q in qs]) for f in fs], 1)
Fh, F10, F11 = qf(GH, qh), qf(G10, qv), qf(G11, qv)
def fit(l2):
    nll = lambda w: -log_softmax(Lh + (Fh @ w)[:, None] * ctr[None, :])[np.arange(len(labh)), labh].mean() + l2 * (w ** 2).sum()
    return minimize(nll, np.zeros(len(fs)), method='L-BFGS-B').x
s0 = score(cur, labv)
def rep(name, L):
    s = score(L, labv); print(f'  {name:44s} {s.mean():.4f}  比目前交的 {s.mean() - s0.mean():+.4f} ± {per_player_se(s - s0, pqv):.4f}')
print(f'驗證玩家 198 位 / {len(qv)} 題；目前交的 {s0.mean():.4f}')
rep('三個合併（B\'、r10、r11 各 1/3）', b3)
for l2 in (1e-3, 1e-2, 3e-2):
    w = fit(l2); sh10 = (F10 @ w)[:, None] * ctr[None, :]; sh = ((F10 + F11) / 2 @ w)[:, None] * ctr[None, :]
    print(f' L2={l2:g} w={np.round(w, 2)}')
    rep('目前交的 + 平移', cur + sh10); rep('三個合併 + 平移（r10、r11 的純量平均）', b3 + sh)
# 保留玩家上的交叉驗證（平移本身的進步，794 位）
up = np.unique(pqh); rng = np.random.default_rng(0); fold = {p: i % 5 for i, p in enumerate(rng.permutation(up))}; fq = np.array([fold[p] for p in pqh])
for l2 in (1e-3, 1e-2, 3e-2):
    out = np.zeros(len(qh))
    for f in range(5):
        tr, te = fq != f, fq == f
        nll = lambda w: -log_softmax(Lh[tr] + (Fh[tr] @ w)[:, None] * ctr[None, :])[np.arange(tr.sum()), labh[tr]].mean() + l2 * (w ** 2).sum()
        w = minimize(nll, np.zeros(len(fs)), method='L-BFGS-B').x
        out[te] = score(Lh[te] + (Fh[te] @ w)[:, None] * ctr[None, :], labh[te])
    b = score(Lh, labh); print(f'保留玩家 5 折（L2={l2:g}）：平移後 {out.mean():.4f}，比不平移 {out.mean() - b.mean():+.4f} ± {per_player_se(out - b, pqh):.4f}')

print('\n題目層級特徵的平均（用保留玩家 r09 的平均／標準差標準化）：', dict(zip(fs, np.round(F10.mean(0), 2))), '| r11', np.round(F11.mean(0), 2))
# 改成各自標準化（每個模型用自己那批棋的平均／標準差）
def qf_own(G, qs):
    m_ = {k: np.nanmean(G[k]) for k in fs}; s_ = {k: np.nanstd(G[k]) + 1e-9 for k in fs}
    return np.stack([np.array([np.nanmean((G[f][q] - m_[f]) / s_[f]) for q in qs]) for f in fs], 1)
O10, O11 = qf_own(G10, qv), qf_own(G11, qv)
for l2 in (1e-3, 1e-2, 3e-2):
    w = fit(l2)
    print(f' L2={l2:g}（各自標準化）')
    rep('目前交的 + 平移', cur + (O10 @ w)[:, None] * ctr[None, :]); rep('三個合併 + 平移', b3 + ((O10 + O11) / 2 @ w)[:, None] * ctr[None, :])
    d0 = cur.argmax(1); d1 = (b3 + ((O10 + O11) / 2 @ w)[:, None] * ctr[None, :]).argmax(1)
    print(f'   驗證題目裡答案改變的比例 {np.mean(d0 != d1):.3f}；平移量（級）的標準差 {((O10 + O11) / 2 @ w).std():.3f}、平均 {((O10 + O11) / 2 @ w).mean():+.3f}')
# 少用幾個純量
for sub in (['t_lik_all', 'o_lik_all', 't_ent'], ['t_top1', 't_lik_all'], ['t_lik_all']):
    ix = [fs.index(f) for f in sub]
    nll = lambda w: -log_softmax(Lh + (Fh[:, ix] @ w)[:, None] * ctr[None, :])[np.arange(len(labh)), labh].mean() + 1e-2 * (w ** 2).sum()
    w = minimize(nll, np.zeros(len(ix)), method='L-BFGS-B').x
    rep(f'三個合併 + 平移 {sub}', b3 + ((O10[:, ix] + O11[:, ix]) / 2 @ w)[:, None] * ctr[None, :])
