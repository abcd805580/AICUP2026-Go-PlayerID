"""每個等級加一個常數（10 個截距）修正兩端被往中間拉的現象？保留玩家按玩家 5 折學、驗證玩家誠實計分。只看。"""
import json, sys, numpy as np, torch
sys.path.insert(0, '.')
from src.meta_blend import blend, member_logits
from src.meta_shift import SCALARS, question_scalars, shift_bases
from src.meta_strength import apply, nll_of
from src.meta_tied import per_player_se, score
from src.rank_metric import make_questions
S = 'scratch/'
ld = lambda p: json.load(open(p))
ck = ld(S + 'k02/mk/meta_tied_choice.json'); prev = ld(S + 'k02/shift_s90_fitK/meta_shift_choice.json')
use = [SCALARS.index(x) for x in prev['pick']['scalars']]; w7 = np.asarray(prev['pick']['w'], float)
def fit_b(L, lab, l2):
    Lt = torch.tensor(L); yt = torch.tensor(lab); b = torch.zeros(10, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([b], max_iter=300, line_search_fn='strong_wolfe')
    def cl():
        opt.zero_grad(); loss = torch.nn.functional.cross_entropy(Lt + b, yt) + l2 * (b ** 2).sum(); loss.backward(); return loss
    opt.step(cl); return b.detach().numpy()
z = np.load(S + 'k02/feats_holdout__k02_kata_b18_ft_ho80.npz')
q, lab, pq = make_questions(z['player'], z['y'].astype(int), 40, 'test', seed=1)
n = np.array([len(x) for x in q], float)
L = apply(member_logits(ck, z, q), shift_bases(question_scalars([z], q), use), n, 0.0, w7)
up = np.unique(pq); fmap = {p: i % 5 for i, p in enumerate(np.random.default_rng(0).permutation(up))}; fold = np.array([fmap[p] for p in pq])
s0 = score(L, lab)
for l2 in (0.0, 0.01, 0.1):
    Lc = np.zeros_like(L)
    for k in range(5):
        tr, te = fold != k, fold == k
        Lc[te] = L[te] + fit_b(L[tr], lab[tr], l2)
    s = score(Lc, lab)
    print(f'保留玩家 L2={l2}: {s.mean():.4f}（{s.mean() - s0.mean():+.4f} ± {per_player_se(s - s0, pq):.4f}） 對數損失 {nll_of(L, lab):.4f} → {nll_of(Lc, lab):.4f}')
bfull = fit_b(L, lab, 0.01); print('截距', np.round(bfull - bfull.mean(), 3))
mem = [('r10/m6', 'r10/feats_val__r06_policy_ch192_b10_k8_sym8_180k.npz'), ('r10/m10', 'r10/feats_val__r10_policy_ch256_b12_k8_sym8_240k.npz'),
       ('r10/m10', 'r11/feats_val__r11_policy_ch256_b12_k8_sym8_240k_wd5e-4.npz'), ('k02/mk', 'k02/feats_val__k02_kata_b18_ft_ho80.npz')]
zs = [np.load(S + f) for _, f in mem]
qv, labv, pqv = make_questions(zs[0]['player'], zs[0]['y'].astype(int), 80, 'test', seed=int(zs[0]['seed']) + 1009)
nv = np.array([len(x) for x in qv], float)
Lv = apply(blend([member_logits(ld(S + c + '/meta_tied_choice.json'), zz, qv) for (c, _), zz in zip(mem, zs)], prev['weights']), shift_bases(question_scalars(zs, qv), use), nv, 0.0, w7)
cur = score(Lv, labv); s = score(Lv + bfull, labv)
print(f'驗證玩家：現在交的 {cur.mean():.4f}，加截距 {s.mean():.4f}（{s.mean() - cur.mean():+.4f} ± {per_player_se(s - cur, pqv):.4f}）')
