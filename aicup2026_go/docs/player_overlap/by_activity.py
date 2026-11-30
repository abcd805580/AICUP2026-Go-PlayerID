"""分數和玩家活躍度（訓練集裡的盤數）的關係：保留玩家（r09 特徵）與驗證玩家（合併版）。"""
import json, sys, numpy as np
sys.path.insert(0, '.')
from src.meta_blend import member_logits, blend
from src.meta_tied import score
from src.rank_metric import make_questions
S = 'scratch/'; D = S + 'r10/'
R6, R10 = 'r06_policy_ch192_b10_k8_sym8_180k', 'r10_policy_ch256_b12_k8_sym8_240k'
c6 = json.load(open(D + 'm6/meta_tied_choice.json')); c10 = json.load(open(D + 'm10/meta_tied_choice.json'))
pa = np.load('players_all.npz'); ng = pa['n_games']
hm = np.load('hold_meta.npz'); XH = np.concatenate([np.load(f'hold_X_{i}.npz')['X'] for i in range(3)]).astype(np.float64)
zh = {'X': XH, 'names': hm['names'], 'player': hm['feats_player'], 'y': hm['feats_y'], 'games': hm['games'], 'seed': hm['seed']}
yh, ph = zh['y'].astype(int), zh['player']
qh, labh, pqh = make_questions(ph, yh, 40, 'test', seed=1)
Lh = member_logits(c10, zh, qh); sh = score(Lh, labh); predh = Lh.argmax(1)
z6, z10 = np.load(D + f'feats_val__{R6}.npz'), np.load(D + f'feats_val__{R10}.npz')
yv, pv = z10['y'].astype(int), z10['player']
qv, labv, pqv = make_questions(pv, yv, 80, 'test', seed=int(z10['seed']) + 1009)
Lv = blend([member_logits(c6, z6, qv), member_logits(c10, z10, qv)], [0.5, 0.5]); sv = score(Lv, labv)
def table(name, s, pq, lab):
    print(name, '整體', s.mean().round(4), '題數', len(s))
    n = ng[pq]
    for lo, hi in ((1, 24), (25, 49), (50, 99), (100, 299), (300, 5000)):
        m = (n >= lo) & (n <= hi)
        up = np.unique(pq[m]); per = np.array([s[pq == p].mean() for p in up])
        print(f'   訓練集盤數 {lo:4d}-{hi:<5d} 玩家 {len(up):4d} 位  分數 {per.mean():.4f} ± {per.std() / np.sqrt(max(len(up), 1)):.4f}')
    print('   依等級：', [round(float(s[lab == k].mean()), 3) for k in range(10)])
table('保留玩家（r09 特徵、r10+H 權重）', sh, pqh, labh)
table('驗證玩家（目前交的合併版）', sv, pqv, labv)
print('保留玩家盤數分布', np.percentile(ng[np.unique(ph)], [0, 10, 25, 50, 75, 90, 100]), '驗證', np.percentile(ng[np.unique(pv)], [0, 10, 25, 50, 75, 90, 100]), '全體', np.percentile(ng, [0, 10, 25, 50, 75, 90, 100]))

from src.rank_metric import bayes_decision
def conf(name, L, lab):
    p = np.exp(L - L.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); d = bayes_decision(p)
    C = np.zeros((10, 10), int)
    np.add.at(C, (lab, d), 1)
    print(name, '混淆矩陣（列 = 真實等級，欄 = 預測；每列 %）')
    for k in range(10):
        print('  ', k, ' '.join(f'{100 * x / C[k].sum():5.1f}' for x in C[k]), f'  exact {100*C[k,k]/C[k].sum():.0f}%  平均偏移 {((d[lab==k]-k).mean()):+.2f}  |偏移|≥2 {100*(np.abs(d[lab==k]-k)>=2).mean():.0f}%')
    print('   預測分布', np.bincount(d, minlength=10) / len(d) * 10)
conf('保留玩家', Lh, labh)
conf('驗證玩家', Lv, labv)

print('\n分數 vs 每題盤數')
for name, s, qs, lab, L in (('保留', sh, qh, labh, Lh), ('驗證', sv, qv, labv, Lv)):
    n = np.array([len(q) for q in qs]); d = L.argmax(1)
    print(name, ' '.join(f'{lo}-{hi}盤:{s[(n>=lo)&(n<=hi)].mean():.3f}(exact {100*(d[(n>=lo)&(n<=hi)]==lab[(n>=lo)&(n<=hi)]).mean():.0f}%)' for lo, hi in ((5, 6), (7, 9), (10, 12), (13, 15), (16, 18), (19, 20))))
# 全部盤數都用（每位玩家一題）
for name, z, c, y, p in (('保留(全部盤)', zh, c10, yh, ph),):
    up = np.unique(p); qa = [np.nonzero(p == u)[0] for u in up]; la = np.array([y[q[0]] for q in qa])
    La = member_logits(c, z, qa); print(name, '每位玩家用全部（≤25）盤：', score(La, la).mean().round(4), 'exact', (La.argmax(1) == la).mean().round(3), '平均盤數', np.mean([len(q) for q in qa]).round(1))
