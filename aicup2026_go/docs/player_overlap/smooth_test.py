"""把每個通道的 10 個等級分數，沿等級方向投影到低次多項式（去掉「不平滑」的部分），分數會不會變好？"""
import json, sys, numpy as np
sys.path.insert(0, '.')
from src.meta_blend import member_logits, blend
from src.meta_tied import score, per_player_se, BASES
from src.rank_metric import make_questions
S = 'scratch/'; D = S + 'r10/'
R6, R10 = 'r06_policy_ch192_b10_k8_sym8_180k', 'r10_policy_ch256_b12_k8_sym8_240k'
c6 = json.load(open(D + 'm6/meta_tied_choice.json')); c10 = json.load(open(D + 'm10/meta_tied_choice.json'))
hm = np.load('hold_meta.npz'); XH = np.concatenate([np.load(f'hold_X_{i}.npz')['X'] for i in range(3)]).astype(np.float64)
names = [str(n) for n in hm['names']]; col = {n: i for i, n in enumerate(names)}
def proj(deg):
    k = np.arange(10) - 4.5; V = np.stack([k ** d for d in range(deg + 1)], 1); return V @ np.linalg.pinv(V)
def smooth(z, deg, which=BASES):
    X = np.array(z['X'], dtype=np.float64); P = proj(deg)
    for s in 'to':
        for b in which:
            ix = [col[f'{s}_{b}_{j}'] for j in range(10)]; X[:, ix] = X[:, ix] @ P.T
    out = {k: z[k] for k in z} if not isinstance(z, dict) else dict(z)
    out['X'] = X; return out
zh = {'X': XH, 'names': hm['names'], 'player': hm['feats_player'], 'y': hm['feats_y'], 'games': hm['games'], 'seed': hm['seed']}
yh, ph = zh['y'].astype(int), zh['player']
qh, labh, pqh = make_questions(ph, yh, 40, 'test', seed=1)
z6, z10 = np.load(D + f'feats_val__{R6}.npz'), np.load(D + f'feats_val__{R10}.npz')
z6 = {k: z6[k] for k in z6.files}; z10 = {k: z10[k] for k in z10.files}
yv, pv = z10['y'].astype(int), z10['player']
qv, labv, pqv = make_questions(pv, yv, 80, 'test', seed=int(z10['seed']) + 1009)
s0h = score(member_logits(c10, zh, qh), labh); s0v = score(blend([member_logits(c6, z6, qv), member_logits(c10, z10, qv)], [0.5, 0.5]), labv)
s0v10 = score(member_logits(c10, z10, qv), labv)
print(f'原本：保留 {s0h.mean():.4f}｜驗證 r10+H {s0v10.mean():.4f}、合併版 {s0v.mean():.4f}')
for deg in (1, 2, 3, 4, 6):
    for which, nm in ((BASES, '全部通道'), (('likc', 'likc_ph0', 'likc_ph1', 'likc_ph2'), '只平滑 likc'), (('lp',), '只平滑 lp')):
        sh = score(member_logits(c10, smooth(zh, deg, which), qh), labh)
        sv10 = score(member_logits(c10, smooth(z10, deg, which), qv), labv)
        sv = score(blend([member_logits(c6, smooth(z6, deg, which), qv), member_logits(c10, smooth(z10, deg, which), qv)], [0.5, 0.5]), labv)
        print(f'  {deg} 次、{nm:10s}：保留 {sh.mean() - s0h.mean():+.4f} ± {per_player_se(sh - s0h, pqh):.4f}｜驗證 r10+H {sv10.mean() - s0v10.mean():+.4f} ± {per_player_se(sv10 - s0v10, pqv):.4f}、合併版 {sv.mean() - s0v.mean():+.4f} ± {per_player_se(sv - s0v, pqv):.4f}')
