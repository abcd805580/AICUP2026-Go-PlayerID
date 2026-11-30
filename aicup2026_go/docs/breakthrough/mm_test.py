"""用保留玩家學好的階層模型（k02 單獨 + 平移）對兩份測試題出答案，和現在交的比改了幾題。只寫到 scratchpad，不上傳。"""
import sys, csv, numpy as np, torch, collections
sys.argv = ['x']
src = open('scratch/brk/mm_model.py', encoding='utf-8').read()
exec(src.split("z = np.load(S + 'k02/feats_holdout")[0])
from src.meta_blend import test_questions
from src.rank_metric import LEVEL_ORDER, bayes_decision
torch.manual_seed(0)
z = np.load(S + 'k02/feats_holdout__k02_kata_b18_ft_ho80.npz')
q, lab, pq = make_questions(z['player'], z['y'].astype(int), 40, 'test', seed=1)
n = np.array([len(x) for x in q], float)
data = pack(*per_game(z), q); m = fit(MM(), data, lab)
with torch.no_grad(): Lh = m(*data).numpy()
th = fit_theta(Lh, shift_bases(question_scalars([z], q), use), n, lab, 0.0, l2s)
print('參數：τ_t %.3f τ_o %.3f σ_b %.2f σ_m %.2f δk %.2f δd %.2f' % (np.exp(m.lt.item()), np.exp(m.lo.item()), np.exp(m.lsb.item()), np.exp(m.lsm.item()), m.dk.item(), m.dd.item()))
rows = []
for sp in ('public', 'private'):
    zt = np.load(S + f'k02/feats_test_{sp}__k02_kata_b18_ft_ho80.npz')
    qs, keys = test_questions(zt); nt = np.array([len(x) for x in qs], float)
    with torch.no_grad(): L = m(*pack(*per_game(zt), qs)).numpy()
    L = apply(L, shift_bases(question_scalars([zt], qs), use), nt, 0.0, th)
    p = np.exp(L - L.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    rows += [(k, LEVEL_ORDER[int(d)]) for k, d in zip(keys, bayes_decision(p))]
out = S + 'brk/sub_mm_k02.csv'
with open(out, 'w', newline='', encoding='utf-8') as fh:
    w = csv.writer(fh, lineterminator='\n'); w.writerow(['question_id', 'pred_rank']); w.writerows(rows)
cur = {r[0]: r[1] for r in list(csv.reader(open(S + 'k02/sub_s90_fitK.csv')))[1:]}
new = dict(rows); assert list(cur) == list(new), '題目順序不同'
ch = [k for k in cur if cur[k] != new[k]]
O = list(LEVEL_ORDER)
print('和現在交的不同：', len(ch), '題（public', sum(k.startswith('pub') for k in ch), '、private', sum(k.startswith('priv') for k in ch), '）；差一級', sum(abs(O.index(cur[k]) - O.index(new[k])) == 1 for k in ch))
for pre in ('pub', 'priv'):
    c = collections.Counter(v for k, v in new.items() if k.startswith(pre)); print(pre, [c.get(x, 0) for x in O])
