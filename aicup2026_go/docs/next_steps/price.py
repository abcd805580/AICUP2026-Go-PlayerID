"""下一步各方向的「定價」：只用現有特徵、CPU。
E1 學合併權重＋平移用的保留玩家數 → 驗證分數（要不要做交叉擬合讓 8,000 位玩家都能用）
E3 各盤合併改成去頭去尾平均／中位數
E4 上限：每題盤數無限多／玩家固定偏差消失
E5 現在的錯誤長什麼樣子
"""
import json, sys, numpy as np
sys.path.insert(0, '.')
from src.meta_blend import blend, log_softmax, member_logits
from src.meta_tied import channels, fit_weights, predict, question_tensor, score, per_player_se
from src.meta_strength import apply, fit_theta
from src.meta_shift import question_scalars, shift_bases, SCALARS
from src.rank_metric import make_questions, bayes_decision, LEVEL_ORDER
S = 'scratch/'; D = S + 'r10/'
R6, R10, R11 = 'r06_policy_ch192_b10_k8_sym8_180k', 'r10_policy_ch256_b12_k8_sym8_240k', 'r11_policy_ch256_b12_k8_sym8_240k_wd5e-4'
c6 = json.load(open(D + 'm6/meta_tied_choice.json')); c10 = json.load(open(D + 'm10/meta_tied_choice.json'))
zh = np.load(S + 'shift/feats_holdout__r09_f16copy.npz')
z6, z10, z11 = np.load(D + f'feats_val__{R6}.npz'), np.load(D + f'feats_val__{R10}.npz'), np.load(S + f'r11/feats_val__{R11}.npz')
Fh, cn = channels(zh); sd = Fh.reshape(-1, Fh.shape[2]).std(0) + 1e-9
USE = [cn.index(k) for k in ('t_lp', 'o_lp', 't_likc', 'o_likc')]; BETA, L2 = 0.25, 1e-3
yh, ph = zh['y'].astype(int), zh['player']
qh, labh, pqh = make_questions(ph, yh, 40, 'test', seed=1); nh = np.array([len(q) for q in qh], float)
Fqh = question_tensor(Fh / sd, qh); Sh = question_scalars([zh], qh)
yv, pv = z10['y'].astype(int), z10['player']
qv, labv, pqv = make_questions(pv, yv, 80, 'test', seed=int(z10['seed']) + 1009); nv = np.array([len(q) for q in qv], float)
F10, F11 = question_tensor(channels(z10)[0] / sd, qv), question_tensor(channels(z11)[0] / sd, qv)
L6 = member_logits(c6, z6, qv); Sv = question_scalars([z6, z10, z11], qv)
ALL7 = list(range(len(SCALARS)))
def pipeline(mask):
    """用 mask 選到的保留玩家的題目學（合併權重 4 個 + 平移 7 個），回傳驗證題的 log 機率（三個合併 + 平移）與（不平移）。"""
    w = fit_weights(Fqh[mask], labh[mask], nh[mask], USE, BETA, L2)
    Lh = log_softmax(predict(Fqh[mask], nh[mask], USE, w, BETA))
    th = fit_theta(Lh, shift_bases(Sh[mask], ALL7), nh[mask], labh[mask], 0.0, 1e-3)
    b3 = blend([L6, log_softmax(predict(F10, nv, USE, w, BETA)), log_softmax(predict(F11, nv, USE, w, BETA))], [1, 1, 1])
    return apply(b3, shift_bases(Sv, ALL7), nv, 0.0, th), b3
full, b3full = pipeline(np.ones(len(qh), bool)); sfull = score(full, labv)
print(f'[基準] 現在交的做法在本機重算：{sfull.mean():.4f}（不平移 {score(b3full, labv).mean():.4f}）')

print('\n== E1 用多少位保留玩家學（合併權重 + 平移）→ 驗證分數 ==')
up = np.unique(ph)
for m in (50, 100, 200, 400, 600):
    res, res0 = [], []
    for seed in range(8):
        sub = np.random.default_rng(seed).choice(up, m, replace=False)
        L, L0 = pipeline(np.isin(pqh, sub)); res.append(score(L, labv).mean()); res0.append(score(L0, labv).mean())
    print(f'  {m:4d} 位：{np.mean(res):.4f} ± {np.std(res):.4f}（8 次抽樣的標準差；不平移 {np.mean(res0):.4f}）')
print(f'   794 位：{sfull.mean():.4f}')

print('\n== E3 各盤合併的方式（r10 單一模型，權重重新在保留玩家上學）==')
def qt(F, qs, how):
    out = []
    for q in qs:
        X = F[q]
        if how == 'mean' or len(q) < 5: out.append(X.mean(0))
        elif how == 'median': out.append(np.median(X, 0))
        else:
            k = max(1, int(round(len(q) * how))); Xs = np.sort(X, 0); out.append(Xs[k:len(q) - k].mean(0))
    return np.stack(out)
Fv10 = channels(z10)[0] / sd
base = None
for how in ('mean', 0.1, 0.2, 'median'):
    A, B = qt(Fh / sd, qh, how), qt(Fv10, qv, how)
    w = fit_weights(A, labh, nh, USE, BETA, L2); s = score(predict(B, nv, USE, w, BETA), labv)
    if base is None: base = s
    print(f'  {str(how):7s} {s.mean():.4f}  比平均 {s.mean() - base.mean():+.4f} ± {per_player_se(s - base, pqv):.4f}')

print('\n== E4 上限（驗證玩家，r10 + 保留玩家權重，單一模型）==')
w = np.array(list(c10['best']['weights'].values()))
Lq = log_softmax(predict(F10, nv, USE, w, BETA)); sq = score(Lq, labv)
upv = np.unique(pv); qall = [np.nonzero(pv == p)[0] for p in upv]; nall = np.array([len(q) for q in qall], float)
laball = np.array([yv[q[0]] for q in qall])
Lall = log_softmax(predict(question_tensor(Fv10, qall), nall, USE, w, BETA)); sall = score(Lall, laball)
lvl = lambda L: np.exp(L) @ np.arange(10)
ep = dict(zip(upv, lvl(Lall))); eq = lvl(Lq); epq = np.array([ep[p] for p in pqv])
print(f'  現在（照測試分布 5／10／15／20 盤）：{sq.mean():.4f}')
print(f'  每位玩家用全部的盤（平均 {nall.mean():.1f} 盤）出一題：{sall.mean():.4f}  ← 每題盤數少的雜訊拿掉')
d = np.clip(np.rint(labv + (eq - epq)), 0, 9).astype(int); so = np.where(d == labv, 1.0, np.where(np.abs(d - labv) == 1, np.exp(-1), 0.0))
print(f'  玩家固定偏差消失（估計 = 標籤 + 這一題和這位玩家全部盤的差）：{so.mean():.4f}  ← 只剩每題盤數少的雜訊')
res_p = lvl(Lall) - laball
print(f'  每位玩家（全部的盤）估計 − 標籤：標準差 {res_p.std():.2f} 級；|差| ≥ 0.5 的玩家 {np.mean(np.abs(res_p) >= 0.5):.0%}、≥ 1 的 {np.mean(np.abs(res_p) >= 1):.0%}')
print(f'  每題估計 − 這位玩家全部盤的估計：標準差 {np.std(eq - epq):.2f} 級（5 盤 {np.std((eq - epq)[nv == 5]):.2f}、10 盤 {np.std((eq - epq)[nv == 10]):.2f}、20 盤 {np.std((eq - epq)[nv == 20]):.2f}）')

print('\n== E5 現在交的（三個合併 + 平移）錯在哪裡 ==')
p = np.exp(full - full.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); dec = bayes_decision(p); err = dec - labv
print(f'  完全對 {np.mean(err == 0):.1%}、差一級 {np.mean(np.abs(err) == 1):.1%}、差兩級以上 {np.mean(np.abs(err) >= 2):.1%}')
for g in (5, 10, 15, 20):
    m = nv == g; print(f'  {g:2d} 盤：{sfull[m].mean():.4f}（完全對 {np.mean(err[m] == 0):.1%}）')
pp = np.array([sfull[pqv == q].mean() for q in upv])
print(f'  玩家分數分布：< 0.4 的玩家 {np.mean(pp < 0.4):.0%}（平均 {pp[pp < 0.4].mean():.2f}）、> 0.9 的 {np.mean(pp > 0.9):.0%}；把 < 0.4 的那些拉到平均，整體會到 {np.where(pp < 0.4, pp.mean(), pp).mean():.4f}')
conf = float(np.mean(p.max(1)))
print(f'  模型自己估的把握（最大機率平均）{conf:.3f}；實際完全對 {np.mean(err == 0):.3f}')
