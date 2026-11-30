"""假說：玩家「下得比標籤好」→ 和同等級的人下會常贏。所以勝率高 → 標籤應該比棋看起來的等級低（往下平移）。
勝負用 KataGo 標準網路對終局盤面的勝率（驗證玩家 4,879 盤，11/10 算好的）。只有驗證玩家有，所以用按玩家分折的交叉驗證。"""
import json, sys, numpy as np
sys.path.insert(0, '.')
from src.katago_loss import load_loss
from src.meta_blend import blend, log_softmax, member_logits
from src.meta_tied import score, per_player_se
from src.meta_strength import apply, fit_theta, cv_fit, nll_of
from src.meta_shift import question_scalars, shift_bases, SCALARS, CTR
from src.rank_metric import make_questions
S = 'scratch/'; D = S + 'r10/'
R6, R10, R11 = 'r06_policy_ch192_b10_k8_sym8_180k', 'r10_policy_ch256_b12_k8_sym8_240k', 'r11_policy_ch256_b12_k8_sym8_240k_wd5e-4'
c6 = json.load(open(D + 'm6/meta_tied_choice.json')); c10 = json.load(open(D + 'm10/meta_tied_choice.json'))
ch = json.load(open(S + 'shift/out/meta_shift_choice.json'))['pick']; use = [SCALARS.index(s) for s in ch['scalars']]; w = np.array(ch['w'])
zs = [np.load(D + f'feats_val__{R6}.npz'), np.load(D + f'feats_val__{R10}.npz'), np.load(S + f'r11/feats_val__{R11}.npz')]; z = zs[1]
names = [str(n) for n in z['names']]; black = z['X'][:, names.index('black')] > 0.5; hd1 = z['X'][:, names.index('hd1')] > 0.5
L = load_loss(S + 'kl_val'); pos = {g: i for i, g in enumerate(L['games'].tolist())}
G = len(z['games']); fw = np.full(G, np.nan); fs = np.full(G, np.nan); T = np.zeros(G, int); last_me = np.full(G, np.nan)
for r, g in enumerate(z['games'].tolist()):
    i = pos.get(int(g))
    if i is None or len(L['winrate'][i]) < 2 or not np.isfinite(L['winrate'][i][-1]): continue
    wr, sc = L['winrate'][i][-1], L['score'][i][-1]; T[r] = len(L['winrate'][i]) - 1
    fw[r] = wr if black[r] else 1 - wr; fs[r] = sc if black[r] else -sc
    last_black = (T[r] % 2 == 1)                      # 黑先（讓先也是黑先）；不考慮虛手
    last_me[r] = float(last_black == black[r])
ok = np.isfinite(fw); print(f'驗證盤 {G}，有 KataGo 終局評估的 {ok.sum()}；讓先 {hd1.mean():.1%}')
win = np.where(ok, (fw > 0.5).astype(float), np.nan)
print(f'目標玩家勝率（KataGo 終局勝率 > 0.5）：{np.nanmean(win):.3f}；勝負明確（勝率 < 0.1 或 > 0.9）的盤 {np.mean((fw[ok] < 0.1) | (fw[ok] > 0.9)):.1%}；'
      f'和「最後一手是自己下的」一致 {np.mean(win[ok] == last_me[ok]):.1%}')
y, pl = z['y'].astype(int), z['player']; up = np.unique(pl)
qall = [np.nonzero(pl == p)[0] for p in up]; lab_p = np.array([y[q[0]] for q in qall])
def three(qs):
    return blend([member_logits(c6, zs[0], qs), member_logits(c10, zs[1], qs), member_logits(c10, zs[2], qs)], [1, 1, 1])
n_all = np.array([len(q) for q in qall], float)
Lp = apply(three(qall), shift_bases(question_scalars(zs, qall), use), n_all, 0.0, w)
est = np.exp(log_softmax(Lp)) @ np.arange(10); res = lab_p - est
wp = np.array([np.nanmean(win[q]) for q in qall]); wp2 = np.array([np.nanmean(fw[q]) for q in qall]); lm = np.array([np.nanmean(last_me[q]) for q in qall])
npl = np.array([np.isfinite(win[q]).sum() for q in qall])
exp_sd = np.sqrt(np.mean(wp * (1 - wp) / npl))
print(f'玩家勝率：平均 {wp.mean():.3f}、標準差 {wp.std():.3f}（純抽樣會有 {exp_sd:.3f}）→ 真實差異約 {np.sqrt(max(wp.var() - exp_sd ** 2, 0)):.3f}')
print(f'各等級的平均勝率：', ' '.join(f'{wp[lab_p == k].mean():.2f}' for k in range(10)))
for nm, v in (('勝率（終局勝率 > 0.5）', wp), ('終局勝率平均', wp2), ('最後一手是自己', lm)):
    print(f'  {nm}：和「標籤 − 估計」的相關 {np.corrcoef(v, res)[0, 1]:+.3f}；和標籤 {np.corrcoef(v, lab_p)[0, 1]:+.3f}；和估計 {np.corrcoef(v, est)[0, 1]:+.3f}')
b = np.polyfit(wp - 0.5, res, 1); print(f'  迴歸：勝率每高 10 個百分點，標籤 − 估計 變 {b[0] / 10:+.3f} 級；解釋的變異 {np.corrcoef(wp, res)[0, 1] ** 2:.1%}')

# 測試分布的題目上：平移項加上「這一題的勝率 − 0.5」，按玩家 5 折交叉驗證（係數在別的玩家上學）
qv, labv, pqv = make_questions(pl, y, 80, 'test', seed=int(z['seed']) + 1009); nv = np.array([len(q) for q in qv], float)
cur = apply(three(qv), shift_bases(question_scalars(zs, qv), use), nv, 0.0, w); s0 = score(cur, labv)
wq = np.array([np.nanmean(win[q]) - 0.5 for q in qv]); wq = np.nan_to_num(wq)
fq = np.array([np.nanmean(fw[q]) - 0.5 for q in qv]); fq = np.nan_to_num(fq)
print(f'\n現在交的（三個合併 + 平移）：{s0.mean():.4f}')
for nm, F in (('勝率', wq[:, None]), ('終局勝率平均', fq[:, None]), ('勝率 × 盤數（√n）', (wq * np.sqrt(nv))[:, None])):
    B = F[:, None, :] * CTR[None, :, None]
    for l2 in (1e-3, 1e-2):
        Lcv = cv_fit(cur, B, nv, labv, pqv, 0.0, l2, 5); s = score(Lcv, labv); th = fit_theta(cur, B, nv, labv, 0.0, l2)
        print(f'  + {nm}（L2={l2:g}）：5 折 {s.mean():.4f}，{s.mean() - s0.mean():+.4f} ± {per_player_se(s - s0, pqv):.4f}｜對數損失 {nll_of(cur, labv):.4f} → {nll_of(Lcv, labv):.4f}｜係數 {th[0]:+.2f}')
for g in (5, 10, 15, 20):
    B = wq[:, None, None] * CTR[None, :, None]; Lcv = cv_fit(cur, B, nv, labv, pqv, 0.0, 1e-3, 5); s = score(Lcv, labv); m = nv == g
    print(f'    {g:2d} 盤：{s[m].mean() - s0[m].mean():+.4f} ± {per_player_se((s - s0)[m], pqv[m]):.4f}')
