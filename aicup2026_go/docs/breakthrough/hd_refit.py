"""讓先方向挪對手證據之後，k02 的合併權重重新在保留玩家上學（按玩家 5 折），再到驗證玩家上誠實計分。只看。"""
import sys, numpy as np
sys.path.insert(0, 'scratch/brk')
from hdlib import shifted, S, ld, prev, use, w7
from src.meta_blend import blend, member_logits, log_softmax
from src.meta_shift import question_scalars, shift_bases
from src.meta_strength import apply, nll_of, cv_fit, fit_theta
from src.meta_tied import channels, question_tensor, fit_weights, predict, per_player_se, score
from src.rank_metric import make_questions
ck = ld(S + 'k02/mk/meta_tied_choice.json'); b = ck['best']; beta = b['beta']; l2 = b.get('l2', 0.001)
z = np.load(S + 'k02/feats_holdout__k02_kata_b18_ft_ho80.npz')
q, lab, pq = make_questions(z['player'], z['y'].astype(int), 40, 'test', seed=1)
n = np.array([len(x) for x in q], float)
B7 = shift_bases(question_scalars([z], q), use)
up = np.unique(pq); fmap = {p: i % 5 for i, p in enumerate(np.random.default_rng(0).permutation(up))}; fold = np.array([fmap[p] for p in pq])
mem = [('r10/m6', 'r10/feats_val__r06_policy_ch192_b10_k8_sym8_180k.npz'), ('r10/m10', 'r10/feats_val__r10_policy_ch256_b12_k8_sym8_240k.npz'),
       ('r10/m10', 'r11/feats_val__r11_policy_ch256_b12_k8_sym8_240k_wd5e-4.npz'), ('k02/mk', 'k02/feats_val__k02_kata_b18_ft_ho80.npz')]
zs = [np.load(S + f) for _, f in mem]; cs = [ld(S + c + '/meta_tied_choice.json') for c, _ in mem]
qv, labv, pqv = make_questions(zs[0]['player'], zs[0]['y'].astype(int), 80, 'test', seed=int(zs[0]['seed']) + 1009)
nv = np.array([len(x) for x in qv], float)
B7v = shift_bases(question_scalars(zs, qv), use)
res = {}
for dk, dd in [(0, 0), (1 / 3, 0.5), (1 / 3, 1.0), (0.5, 1.0), (1.0, 1.0)]:
    F, cn = channels(shifted(z, dk, dd)); std = F.reshape(-1, F.shape[2]).std(0); F = F / std
    u = [cn.index(k) for k in b['weights']]
    Fq = question_tensor(F, q)
    Lcv = np.zeros((len(q), 10))
    for k in range(5):
        tr, te = fold != k, fold == k
        w = fit_weights(Fq[tr], lab[tr], n[tr], u, beta, l2)
        Lcv[te] = log_softmax(predict(Fq[te], n[te], u, w, beta))
    w = fit_weights(Fq, lab, n, u, beta, l2)
    Lfull = log_softmax(predict(Fq, n, u, w, beta))
    th = fit_theta(Lfull, B7, n, lab, 0.0, prev['pick']['l2'])          # 平移也重學
    Lcv2 = cv_fit(Lcv, B7, n, lab, pq, 0.0, prev['pick']['l2'], 5)
    s_h = score(Lcv2, lab)
    # 驗證：k02 這個成員換成重學的權重 + 挪過的特徵；其他三個成員的對手證據也挪、權重不動
    chk = dict(ck); chk = {**ck, 'std': list(std), 'best': {**b, 'weights': dict(zip(b['weights'], w))}}
    Ls = [member_logits(c, shifted(zz, dk, dd), qv) for c, zz in zip(cs[:3], zs[:3])] + [member_logits(chk, shifted(zs[3], dk, dd), qv)]
    Lv = apply(blend(Ls, prev['weights']), B7v, nv, 0.0, th)
    s_v = score(Lv, labv)
    res[(dk, dd)] = (s_h, s_v)
    h0, v0 = res[(0, 0)]
    print(f'δ 級位 {dk:.2f} 段位 {dd:.1f}｜保留玩家交叉驗證 {s_h.mean():.4f}（{s_h.mean() - h0.mean():+.4f} ± {per_player_se(s_h - h0, pq):.4f}，對數損失 {nll_of(Lcv2, lab):.4f}）'
          f'｜驗證 {s_v.mean():.4f}（{s_v.mean() - v0.mean():+.4f} ± {per_player_se(s_v - v0, pqv):.4f}） 權重 ' + ' '.join(f'{k}:{x:+.2f}' for k, x in zip(b['weights'], w)))
