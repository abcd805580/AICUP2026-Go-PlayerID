"""讓先方向（讓先的棋裡誰執黑）能不能再修正等級？保留玩家學、驗證玩家誠實計分。只看、不寫 submission。"""
import json, sys, numpy as np
sys.path.insert(0, '.')
from src.meta_blend import blend, member_logits
from src.meta_shift import SCALARS, question_scalars, shift_bases
from src.meta_strength import apply, fit_theta, nll_of, cv_fit
from src.meta_tied import per_player_se, score
from src.rank_metric import make_questions
S = 'scratch/'
ld = lambda p: json.load(open(p))
ck = ld(S + 'k02/mk/meta_tied_choice.json'); prev = ld(S + 'k02/shift_s90_fitK/meta_shift_choice.json')
use = [SCALARS.index(x) for x in prev['pick']['scalars']]; w7 = np.asarray(prev['pick']['w'], float); l2 = prev['pick']['l2']
CTR = np.arange(10) - 4.5

def hd_scalars(z, qs):
    nm = list(z['names']); X = z['X']; hd = X[:, nm.index('hd1')]; bl = X[:, nm.index('black')]
    out = []
    for q in qs:
        s = np.where(bl[q] > 0.5, 1.0, -1.0)
        out.append([np.mean(hd[q] * s), np.mean(s), np.mean(hd[q])])   # 讓先方向、執色、讓先比例
    return np.asarray(out)

# ---- 保留玩家 ----
z = np.load(S + 'k02/feats_holdout__k02_kata_b18_ft_ho80.npz')
q, lab, pq = make_questions(z['player'], z['y'].astype(int), 40, 'test', seed=1)
n = np.array([len(x) for x in q], float)
L = member_logits(ck, z, q)
B7 = shift_bases(question_scalars([z], q), use)
H = hd_scalars(z, q)
print('保留玩家', len(np.unique(pq)), '位', len(q), '題；讓先方向非 0 的題', np.mean(H[:, 0] != 0).round(3), '；執黑的題', np.mean(H[:, 1] > 0).round(3))
# 殘差：label − 期望等級（平移後）
L7 = apply(L, B7, n, 0.0, w7)
p = np.exp(L7 - L7.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); ev = p @ np.arange(10)
res = lab - ev
for j, nmj in enumerate(['讓先方向（讓先比例×執黑+1/執白−1）', '執色', '讓先比例']):
    print(f'  殘差和 {nmj} 的相關 {np.corrcoef(res, H[:, j])[0, 1]:+.3f}')
for lv in range(10):
    m = lab == lv
    if m.sum() > 50:
        print(f'   等級 {lv}: 題 {m.sum():5d}  讓先比例 {H[m, 2].mean():.3f}  殘差 執黑 {res[m & (H[:,1]>0)].mean():+.3f}  執白 {res[m & (H[:,1]<0)].mean():+.3f}  讓先方向相關 {np.corrcoef(res[m], H[m,0])[0,1]:+.3f}')
variants = {'7 個（現在）': B7}
for j, nmj in enumerate(['+讓先方向', '+執色', '+讓先比例']):
    variants[nmj] = np.concatenate([B7, H[:, None, j:j + 1] * CTR[None, :, None]], 2)
variants['+三個'] = np.concatenate([B7, H[:, None, :] * CTR[None, :, None]], 2)
base_cv = score(cv_fit(L, B7, n, lab, pq, 0.0, l2, 5), lab)
fits = {}
for k, B in variants.items():
    Lc = cv_fit(L, B, n, lab, pq, 0.0, l2, 5); sc = score(Lc, lab)
    fits[k] = fit_theta(L, B, n, lab, 0.0, l2)
    print(f'  {k:10s} 交叉驗證 {sc.mean():.4f}（比 7 個 {sc.mean() - base_cv.mean():+.4f} ± {per_player_se(sc - base_cv, pq):.4f}） 對數損失 {nll_of(Lc, lab):.4f}  係數尾 {np.round(fits[k][7:], 3)}')

# ---- 驗證玩家：現在交的四個合併 + 平移，再加讓先方向 ----
mem = [('r10/m6', 'r10/feats_val__r06_policy_ch192_b10_k8_sym8_180k.npz'), ('r10/m10', 'r10/feats_val__r10_policy_ch256_b12_k8_sym8_240k.npz'),
       ('r10/m10', 'r11/feats_val__r11_policy_ch256_b12_k8_sym8_240k_wd5e-4.npz'), ('k02/mk', 'k02/feats_val__k02_kata_b18_ft_ho80.npz')]
zs = [np.load(S + f) for _, f in mem]
qv, labv, pqv = make_questions(zs[0]['player'], zs[0]['y'].astype(int), 80, 'test', seed=int(zs[0]['seed']) + 1009)
nv = np.array([len(x) for x in qv], float)
Lb = blend([member_logits(ld(S + c + '/meta_tied_choice.json'), zz, qv) for (c, _), zz in zip(mem, zs)], prev['weights'])
B7v = shift_bases(question_scalars(zs, qv), use)
Hv = hd_scalars(zs[3], qv)
cur = score(apply(Lb, B7v, nv, 0.0, w7), labv)
print(f'\n驗證玩家 {len(np.unique(pqv))} 位 / {len(qv)} 題；現在交的 {cur.mean():.4f}')
for k, B in variants.items():
    if k == '7 個（現在）':
        continue
    j = {'+讓先方向': [0], '+執色': [1], '+讓先比例': [2], '+三個': [0, 1, 2]}[k]
    Bv = np.concatenate([B7v, Hv[:, None, j] * CTR[None, :, None]], 2)
    s = score(apply(Lb, Bv, nv, 0.0, fits[k]), labv)
    print(f'  {k:10s} {s.mean():.4f}  比現在交的 {s.mean() - cur.mean():+.4f} ± {per_player_se(s - cur, pqv):.4f}')
