"""盤數越多越該相信對手：每種盤數（5/10/15/20）各學一組合併權重。k02 保留玩家按玩家 5 折；驗證玩家換掉四個合併裡 k02 那個成員。只看。"""
import json, sys, numpy as np
sys.path.insert(0, '.')
from src.meta_blend import blend, member_logits, log_softmax
from src.meta_shift import SCALARS, question_scalars, shift_bases
from src.meta_strength import apply, cv_fit, fit_theta, nll_of
from src.meta_tied import channels, question_tensor, fit_weights, predict, per_player_se, score
from src.rank_metric import make_questions
S = 'scratch/'
ld = lambda p: json.load(open(p))
ck = ld(S + 'k02/mk/meta_tied_choice.json'); b = ck['best']; beta = b['beta']
prev = ld(S + 'k02/shift_s90_fitK/meta_shift_choice.json'); use = [SCALARS.index(x) for x in prev['pick']['scalars']]; w7 = np.asarray(prev['pick']['w'], float); l2s = prev['pick']['l2']
z = np.load(S + 'k02/feats_holdout__k02_kata_b18_ft_ho80.npz')
F, cn = channels(z); F = F / np.asarray(ck['std'])
q, lab, pq = make_questions(z['player'], z['y'].astype(int), 40, 'test', seed=1)
n = np.array([len(x) for x in q], float); Fq = question_tensor(F, q)
up = np.unique(pq); fmap = {p: i % 5 for i, p in enumerate(np.random.default_rng(0).permutation(up))}; fold = np.array([fmap[p] for p in pq])
CH = {'k02 的 6 個通道': list(b['weights']), '加進全部 18 個': cn}
NS = (5, 10, 15, 20)
BK = lambda v: np.array([min(NS, key=lambda k: abs(k - x)) for x in v])
B7 = shift_bases(question_scalars([z], q), use)
def fit_by_n(Fq_, lab_, n_, u, l2):
    bk = BK(n_); return {k: fit_weights(Fq_[bk == k], lab_[bk == k], n_[bk == k], u, 0.0, l2) for k in NS}
def pred_by_n(Fq_, n_, u, W):
    L = np.zeros((len(n_), 10))
    bk = BK(n_)
    for k in NS:
        m = bk == k
        if m.any(): L[m] = log_softmax(predict(Fq_[m], n_[m], u, W[k], 0.0))
    return L
res = {}
u6 = [cn.index(c) for c in b['weights']]
L0 = np.zeros((len(q), 10))
for k in range(5):
    tr, te = fold != k, fold == k
    L0[te] = log_softmax(predict(Fq[te], n[te], u6, fit_weights(Fq[tr], lab[tr], n[tr], u6, beta, 0.001), beta))
s0 = score(cv_fit(L0, B7, n, lab, pq, 0.0, l2s, 5), lab)
print(f'保留玩家：現在的做法（6 個通道、共用權重、加平移） {s0.mean():.4f}  ' + '  '.join(f'{k}盤 {s0[n == k].mean():.3f}' for k in NS))
for name, chans in CH.items():
    u = [cn.index(c) for c in chans]
    for l2 in (0.001, 0.01):
        L = np.zeros((len(q), 10))
        for k in range(5):
            tr, te = fold != k, fold == k
            L[te] = pred_by_n(Fq[te], n[te], u, fit_by_n(Fq[tr], lab[tr], n[tr], u, l2))
        s = score(cv_fit(L, B7, n, lab, pq, 0.0, l2s, 5), lab)
        res[(name, l2)] = s
        print(f'  每種盤數各學一組：{name} L2={l2}  {s.mean():.4f}（{s.mean() - s0.mean():+.4f} ± {per_player_se(s - s0, pq):.4f}）  ' + '  '.join(f'{k}盤 {s[n == k].mean():.3f}' for k in NS))
W = fit_by_n(Fq, lab, n, u6, 0.001)
for k in NS:
    print(f'   {k:2d} 盤的權重 ' + ' '.join(f'{c}:{x:+.2f}' for c, x in zip(b['weights'], W[k])))
# ---- 驗證玩家 ----
mem = [('r10/m6', 'r10/feats_val__r06_policy_ch192_b10_k8_sym8_180k.npz'), ('r10/m10', 'r10/feats_val__r10_policy_ch256_b12_k8_sym8_240k.npz'),
       ('r10/m10', 'r11/feats_val__r11_policy_ch256_b12_k8_sym8_240k_wd5e-4.npz'), ('k02/mk', 'k02/feats_val__k02_kata_b18_ft_ho80.npz')]
zs = [np.load(S + f) for _, f in mem]; cs = [ld(S + c + '/meta_tied_choice.json') for c, _ in mem]
qv, labv, pqv = make_questions(zs[0]['player'], zs[0]['y'].astype(int), 80, 'test', seed=int(zs[0]['seed']) + 1009)
nv = np.array([len(x) for x in qv], float); B7v = shift_bases(question_scalars(zs, qv), use)
Lm = [member_logits(c, zz, qv) for c, zz in zip(cs, zs)]
print('保留玩家盤數分布', dict(zip(*np.unique(n, return_counts=True))), '驗證', dict(zip(*np.unique(nv, return_counts=True))))
cur = score(apply(blend(Lm, prev['weights']), B7v, nv, 0.0, w7), labv)
Fv, _ = channels(zs[3]); Fv = Fv / np.asarray(ck['std']); Fqv = question_tensor(Fv, qv)
Lk = pred_by_n(Fqv, nv, u6, W)
Lfull = pred_by_n(Fq, n, u6, W); th = fit_theta(Lfull, B7, n, lab, 0.0, l2s)
for wts, nm in ((prev['weights'], '1:1:1:27'), ([0, 0, 0, 1], '只用 k02')):
    s = score(apply(blend(Lm[:3] + [Lk], wts), B7v, nv, 0.0, th), labv)
    print(f'驗證玩家（{nm}，k02 換成每種盤數各一組權重） {s.mean():.4f}  比現在交的 {s.mean() - cur.mean():+.4f} ± {per_player_se(s - cur, pqv):.4f}  ' + '  '.join(f'{k}盤 {s[nv == k].mean():.3f}/{cur[nv == k].mean():.3f}' for k in NS))
