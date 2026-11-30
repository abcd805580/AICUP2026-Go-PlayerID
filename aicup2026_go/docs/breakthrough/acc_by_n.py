import json, sys, numpy as np
sys.path.insert(0, '.')
from src.meta_blend import blend, member_logits
from src.meta_shift import SCALARS, question_scalars, shift_bases
from src.meta_strength import apply
from src.rank_metric import make_questions, bayes_decision
S = 'scratch/'
ld = lambda p: json.load(open(p))
prev = ld(S + 'k02/shift_s90_fitK/meta_shift_choice.json'); use = [SCALARS.index(x) for x in prev['pick']['scalars']]; w7 = np.asarray(prev['pick']['w'], float)
mem = [('r10/m6', 'r10/feats_val__r06_policy_ch192_b10_k8_sym8_180k.npz'), ('r10/m10', 'r10/feats_val__r10_policy_ch256_b12_k8_sym8_240k.npz'),
       ('r10/m10', 'r11/feats_val__r11_policy_ch256_b12_k8_sym8_240k_wd5e-4.npz'), ('k02/mk', 'k02/feats_val__k02_kata_b18_ft_ho80.npz')]
zs = [np.load(S + f) for _, f in mem]
qv, labv, pqv = make_questions(zs[0]['player'], zs[0]['y'].astype(int), 80, 'test', seed=int(zs[0]['seed']) + 1009)
nv = np.array([len(x) for x in qv], float)
L = apply(blend([member_logits(ld(S + c + '/meta_tied_choice.json'), zz, qv) for (c, _), zz in zip(mem, zs)], prev['weights']), shift_bases(question_scalars(zs, qv), use), nv, 0.0, w7)
P = np.exp(L - L.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
d = np.abs(bayes_decision(P) - labv)
for k in (5, 10, 15, 20):
    m = nv == k
    print(f'{k:2d} 盤：完全猜中 {np.mean(d[m] == 0):.3f}  差一級內 {np.mean(d[m] <= 1):.3f}  競賽分數 {np.mean(np.where(d[m]==0,1,np.where(d[m]==1,np.exp(-1),0))):.4f}  題數 {m.sum()}')
print('全部：完全猜中 %.3f 差一級內 %.3f' % (np.mean(d == 0), np.mean(d <= 1)))
