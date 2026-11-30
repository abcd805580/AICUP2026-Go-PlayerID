"""「對手是尺」：目標玩家自己的手 vs 對手的手，誤差怎麼隨盤數下降？每盤誤差拆成「玩家共用」與「每盤獨立」兩部分。
k02 保留玩家（模型沒看過）；權重按玩家 5 折學。只看。"""
import json, sys, numpy as np
sys.path.insert(0, '.')
from src.meta_blend import log_softmax
from src.meta_tied import channels, question_tensor, fit_weights, predict, per_player_se, score
from src.rank_metric import make_questions
S = 'scratch/'
ck = json.load(open(S + 'k02/mk/meta_tied_choice.json'))
z = np.load(S + 'k02/feats_holdout__k02_kata_b18_ft_ho80.npz')
y = z['y'].astype(int); pl = z['player']
F, cn = channels(z); F = F / np.asarray(ck['std'])
q, lab, pq = make_questions(pl, y, 40, 'test', seed=1)
n = np.array([len(x) for x in q], float)
Fq = question_tensor(F, q)
up = np.unique(pq); fmap = {p: i % 5 for i, p in enumerate(np.random.default_rng(0).permutation(up))}
fold = np.array([fmap[p] for p in pq]); gfold = np.array([fmap.get(p, -1) for p in pl])
SUB = {'只看目標自己的落子（文獻的做法）': ['t_likc'], '只看對手的落子': ['o_likc'],
       '目標 lp+likc': ['t_lp', 't_likc'], '對手 lp+likc': ['o_lp', 'o_likc'], '雙方 lp+likc（現在 k02 的做法少 top1）': ['t_lp', 't_likc', 'o_lp', 'o_likc']}
out = {}
for name, ch in SUB.items():
    u = [cn.index(c) for c in ch]
    best = None
    for beta in (0.0, 0.25, 0.5):
        L = np.zeros((len(q), 10)); Lg = np.zeros((len(pl), 10))
        for k in range(5):
            tr, te = fold != k, fold == k
            w = fit_weights(Fq[tr], lab[tr], n[tr], u, beta, 0.001)
            L[te] = log_softmax(predict(Fq[te], n[te], u, w, beta))
            gte = gfold == k
            Lg[gte] = log_softmax(predict(F[gte], np.ones(gte.sum()), u, w, beta))   # 單盤（n=1）
        s = score(L, lab)
        if best is None or s.mean() > best[0].mean(): best = (s, beta, L, Lg)
    s, beta, L, Lg = best
    P = np.exp(Lg); P /= P.sum(1, keepdims=True); e = P @ np.arange(10); r = e - y      # 單盤期望等級的誤差（級）
    # 拆誤差：玩家平均誤差的變異 = 共用 + 每盤/盤數
    ids = np.unique(pl); m = np.array([r[pl == p].mean() for p in ids]); k_ = np.array([(pl == p).sum() for p in ids])
    within = np.mean([r[pl == p].var(ddof=1) for p in ids if (pl == p).sum() > 1])
    shared = max(m.var(ddof=1) - np.mean(within / k_), 0)
    out[name] = s
    byn = '  '.join(f'{k}盤 {s[n == k].mean():.3f}' for k in (5, 10, 15, 20))
    print(f'{name:28s} β={beta:.2f}｜{byn}｜全部 {s.mean():.4f}｜單盤誤差：玩家共用 SD {np.sqrt(shared):.2f} 級、每盤獨立 SD {np.sqrt(within):.2f} 級')
b = out['只看目標自己的落子（文獻的做法）']
for name, s in out.items():
    print(f'  {name:28s} 比「只看目標」 {s.mean() - b.mean():+.4f} ± {per_player_se(s - b, pq):.4f}')
