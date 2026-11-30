"""棋風鄰居的等級（style_knn）能不能解釋 CNN 的固定偏差、能不能加分。"""
import json, sys, numpy as np
sys.path.insert(0, '.')
from src.meta_blend import member_logits, blend, log_softmax
from src.meta_tied import score, per_player_se
from src.rank_metric import make_questions
from scipy.optimize import minimize
S = 'scratch/'; D = S + 'r10/'; O = S + 'off/'
R6, R10 = 'r06_policy_ch192_b10_k8_sym8_180k', 'r10_policy_ch256_b12_k8_sym8_240k'
c6 = json.load(open(D + 'm6/meta_tied_choice.json')); c10 = json.load(open(D + 'm10/meta_tied_choice.json'))
z = np.load('style_knn.npz'); kk = np.arange(10)
qp = z['q_player']; grp = z['q_group']; ql = z['q_label']; clab = z['cand_label']
row = {int(p): i for i, p in enumerate(qp)}
def sm(x):
    x = x - x.max(1, keepdims=True); p = np.exp(x); return p / p.sum(1, keepdims=True)
# 玩家層級：CNN 表觀等級與偏差
hm = np.load(O + 'hold_meta.npz'); vm = np.load(O + 'val_meta.npz')
def player_level(m):
    e = sm(0.2 * m['lp_t'].astype(float) + 0.8 * m['lp_o'].astype(float)) @ kk
    pl = m['player']; up = np.unique(pl)
    return up, np.array([e[pl == p].mean() for p in up]), np.array([m['y'][pl == p][0] for p in up]).astype(float)
uh, apph, labh_p = player_level(hm); uv, appv, labv_p = player_level(vm)
fit = np.polyfit(apph, labh_p, 3)
offh, offv = labh_p - np.polyval(fit, apph), labv_p - np.polyval(fit, appv)
def partial(a, b, c):
    ra = a - np.polyval(np.polyfit(c, a, 3), c); rb = b - np.polyval(np.polyfit(c, b, 3), c); return np.corrcoef(ra, rb)[0, 1]
print('玩家層級（保留 794 / 驗證 198）：鄰居等級 nb 與標籤、與 CNN 表觀等級的關係')
for name in ('task1', 'tuned', 'open', 'style', 'abs_rel'):
    for tau in (1.0, 4.0):
        P = z[f'{name}_p_tau{tau}']
        nbh = (P[[row[int(p)] for p in uh]] @ kk); nbv = (P[[row[int(p)] for p in uv]] @ kk)
        print(f'  {name:8s} τ={tau}: corr(nb,標籤) 保留 {np.corrcoef(nbh, labh_p)[0,1]:.3f} 驗證 {np.corrcoef(nbv, labv_p)[0,1]:.3f}｜corr(nb,CNN) {np.corrcoef(nbh, apph)[0,1]:.3f}｜'
              f'偏相關(nb,標籤|CNN) 保留 {partial(nbh, labh_p, apph):+.3f} 驗證 {partial(nbv, labv_p, appv):+.3f}')
    top = z[f'{name}_top']
    for K in (10, 30, 100):
        nbh = clab[top[[row[int(p)] for p in uh], :K]].mean(1); nbv = clab[top[[row[int(p)] for p in uv], :K]].mean(1)
        print(f'  {name:8s} top{K:<3d}: corr(nb,標籤) 保留 {np.corrcoef(nbh, labh_p)[0,1]:.3f} 驗證 {np.corrcoef(nbv, labv_p)[0,1]:.3f}｜corr(nb,CNN) {np.corrcoef(nbh, apph)[0,1]:.3f}｜'
              f'偏相關(nb,標籤|CNN) 保留 {partial(nbh, labh_p, apph):+.3f} 驗證 {partial(nbv, labv_p, appv):+.3f}')
print('CNN：corr(表觀,標籤) 保留', np.corrcoef(apph, labh_p)[0, 1].round(3), '驗證', np.corrcoef(appv, labv_p)[0, 1].round(3))
