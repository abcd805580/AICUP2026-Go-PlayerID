"""等級平移候選的細部檢查：依盤數、依等級的進步；測試題的平移量分布；和目前交的差幾題、差幾級。"""
import json, sys, csv, numpy as np
sys.path.insert(0, '.')
from src.meta_blend import member_logits, blend, test_questions
from src.meta_tied import score, per_player_se
from src.meta_strength import apply
from src.meta_shift import question_scalars, shift_bases, SCALARS
from src.rank_metric import make_questions, bayes_decision, LEVEL_ORDER
S = 'scratch/'; D = S + 'r10/'
R6, R10, R11 = 'r06_policy_ch192_b10_k8_sym8_180k', 'r10_policy_ch256_b12_k8_sym8_240k', 'r11_policy_ch256_b12_k8_sym8_240k_wd5e-4'
c6 = json.load(open(D + 'm6/meta_tied_choice.json')); c10 = json.load(open(D + 'm10/meta_tied_choice.json'))
ch = json.load(open(S + 'shift/out/meta_shift_choice.json')); pick = ch['pick']
use = [SCALARS.index(s) for s in pick['scalars']]; w = np.array(pick['w'])
P = lambda tag: [D + f'feats_{tag}__{R6}.npz', D + f'feats_{tag}__{R10}.npz', S + f'r11/feats_{tag}__{R11}.npz']
zv = [np.load(p) for p in P('val')]; cs = [c6, c10, c10]
yv, pv = zv[0]['y'].astype(int), zv[0]['player']
qv, lab, pq = make_questions(pv, yv, 80, 'test', seed=int(zv[0]['seed']) + 1009)
n = np.array([len(q) for q in qv], float)
Ls = [member_logits(c, z, qv) for c, z in zip(cs, zv)]
cur, b3 = blend(Ls[:2], [1, 1]), blend(Ls, [1, 1, 1])
F = question_scalars(zv, qv); new = apply(b3, shift_bases(F, use), n, 0.0, w)
s0, s1 = score(cur, lab), score(new, lab)
print(f'驗證：目前交的 {s0.mean():.4f} → 候選 {s1.mean():.4f}（{s1.mean()-s0.mean():+.4f} ± {per_player_se(s1-s0, pq):.4f}）')
for g in (5, 10, 15, 20):
    m = n == g; print(f'  {g:2d} 盤：{s0[m].mean():.4f} → {s1[m].mean():.4f}（{s1[m].mean()-s0[m].mean():+.4f} ± {per_player_se((s1-s0)[m], pq[m]):.4f}，{m.sum()} 題）')
for k in range(10):
    m = lab == k; print(f'  {LEVEL_ORDER[k]:>2s}：{s0[m].mean():.4f} → {s1[m].mean():.4f}（{s1[m].mean()-s0[m].mean():+.4f}）')
sh = F[:, use] @ w
print(f'驗證題的平移量（級）：平均 {sh.mean():+.3f}、標準差 {sh.std():.3f}、|最大| {np.abs(sh).max():.2f}；依標籤的平均：', np.round([sh[lab == k].mean() for k in range(10)], 2))
dec = lambda L: bayes_decision(np.exp(L - L.max(1, keepdims=True)) / np.exp(L - L.max(1, keepdims=True)).sum(1, keepdims=True))
d0, d1 = dec(cur), dec(new); print(f'驗證題答案改變 {np.mean(d0 != d1):.3f}；改變的題目裡：變對 {np.mean((np.abs(d1-lab) < np.abs(d0-lab))[d0 != d1]):.3f}、變差 {np.mean((np.abs(d1-lab) > np.abs(d0-lab))[d0 != d1]):.3f}')
allrows = {}
for tag in ('test_public', 'test_private'):
    zs = [np.load(p) for p in P(tag)]; qs, keys = test_questions(zs[0]); nt = np.array([len(q) for q in qs], float)
    Lm = [member_logits(c, z, qs) for c, z in zip(cs, zs)]; Ft = question_scalars(zs, qs)
    sht = Ft[:, use] @ w; c0 = dec(blend(Lm[:2], [1, 1])); c1 = dec(apply(blend(Lm, [1, 1, 1]), shift_bases(Ft, use), nt, 0.0, w)); c3 = dec(blend(Lm, [1, 1, 1]))
    print(f'{tag}：{len(qs)} 題；平移量 平均 {sht.mean():+.3f}、標準差 {sht.std():.3f}、|最大| {np.abs(sht).max():.2f}；和目前交的不同 {np.sum(c0 != c1)} 題（差 1 級 {np.sum(np.abs(c0-c1)==1)}、差 2 級以上 {np.sum(np.abs(c0-c1)>=2)}；往上 {np.sum(c1>c0)}、往下 {np.sum(c1<c0)}）；只有三個合併造成的不同 {np.sum(c0 != c3)} 題')
    print('   候選的答案分布：', np.bincount(c1, minlength=10), '| 目前交的：', np.bincount(c0, minlength=10))
    for k_, d_ in zip(keys, c0): allrows[k_] = LEVEL_ORDER[int(d_)]
# 目前交的重現檢查
import hashlib
sub = list(csv.reader(open(D + 'blend_formal.csv', encoding='utf-8')))[1:]
print('重現目前交的（blend_formal.csv）：', all(allrows[k] == v for k, v in sub), len(sub))
