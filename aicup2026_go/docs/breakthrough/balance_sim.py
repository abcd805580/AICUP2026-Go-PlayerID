"""測試題如果每級剛好 40 題：強制每級 40 個答案（指派問題）有沒有用？驗證玩家上模擬 400 題的測試檔。只看。"""
import json, sys, numpy as np
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, '.')
from src.meta_blend import blend, member_logits
from src.meta_shift import SCALARS, question_scalars, shift_bases
from src.meta_strength import apply
from src.rank_metric import make_questions, score_matrix, bayes_decision
S = 'scratch/'
ld = lambda p: json.load(open(p))
prev = ld(S + 'k02/shift_s90_fitK/meta_shift_choice.json')
use = [SCALARS.index(x) for x in prev['pick']['scalars']]; w7 = np.asarray(prev['pick']['w'], float)
mem = [('r10/m6', 'r10/feats_val__r06_policy_ch192_b10_k8_sym8_180k.npz'), ('r10/m10', 'r10/feats_val__r10_policy_ch256_b12_k8_sym8_240k.npz'),
       ('r10/m10', 'r11/feats_val__r11_policy_ch256_b12_k8_sym8_240k_wd5e-4.npz'), ('k02/mk', 'k02/feats_val__k02_kata_b18_ft_ho80.npz')]
zs = [np.load(S + f) for _, f in mem]
qv, labv, pqv = make_questions(zs[0]['player'], zs[0]['y'].astype(int), 80, 'test', seed=int(zs[0]['seed']) + 1009)
nv = np.array([len(x) for x in qv], float)
L = apply(blend([member_logits(ld(S + c + '/meta_tied_choice.json'), zz, qv) for (c, _), zz in zip(mem, zs)], prev['weights']),
          shift_bases(question_scalars(zs, qv), use), nv, 0.0, w7)
P = np.exp(L - L.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
M = score_matrix(10)
E = P @ M.T            # E[q, i] = 期望得分（猜 i）
def sc(pred, lab): return M[pred, lab]
def assign(Eq, cap):
    cost = -np.repeat(Eq, cap, axis=1)          # 每級 cap 個位子
    r, c = linear_sum_assignment(cost); out = np.empty(len(Eq), int); out[r] = c // cap; return out
def em_prior(Pq, it=50):
    pi = np.full(10, 0.1)
    for _ in range(it):
        Q = Pq * (pi / 0.1); Q /= Q.sum(1, keepdims=True); pi = Q.mean(0)
    Q = Pq * (pi / 0.1); return Q / Q.sum(1, keepdims=True)
rng = np.random.default_rng(0)
byl = [np.nonzero(labv == k)[0] for k in range(10)]
for mode in ['每級剛好 40 題', '等級隨機（平均 40）', '偏向（D 多、6D 少）']:
    res = {'貝氏（現在）': [], '強制每級 40': [], 'EM 估先驗': []}
    for t in range(300):
        if mode == '每級剛好 40 題':
            cnt = np.full(10, 40)
        elif mode == '等級隨機（平均 40）':
            cnt = rng.multinomial(400, np.full(10, 0.1))
        else:
            cnt = rng.multinomial(400, np.linspace(0.14, 0.06, 10))
        idx = np.concatenate([rng.choice(byl[k], c, replace=False) for k, c in enumerate(cnt)])
        lab = labv[idx]
        res['貝氏（現在）'].append(sc(E[idx].argmax(1), lab).mean())
        res['強制每級 40'].append(sc(assign(E[idx], 40), lab).mean())
        Q = em_prior(P[idx]); res['EM 估先驗'].append(sc((Q @ M.T).argmax(1), lab).mean())
    b = np.array(res['貝氏（現在）'])
    print(mode + '：' + '；'.join(f'{k} {np.mean(v):.4f}（差 {np.mean(np.array(v) - b):+.4f}，變好的比例 {np.mean(np.array(v) > b):.2f}）' for k, v in res.items()))
