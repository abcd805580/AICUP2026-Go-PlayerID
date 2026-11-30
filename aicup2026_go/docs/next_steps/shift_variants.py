"""CPU 小實驗（2026-11-12）：等級平移能不能再多學一點？

基準 S0 = 現在交的平移：L[k] + (F·w)(k − 4.5)，F = 7 個每題純量。
變體（都對 θ 是凸的，用同一個 fit_theta）：
  S1  每個純量再加「(k − 4.5)² 」一項：不只整題左右推，還能把分布變尖或變寬
  S2  每個純量對 10 個等級各一個係數（7 x 10，等級不必等距）
  S3  S0 的係數隨題目盤數變（多 7 個 F x log(n/10) 的項）
  S4  多 7 個純量：同一題各盤之間的標準差（各盤一不一致）
  S5  S4 + S1
評估：
  (a) 794 位保留玩家內按玩家分 5 折（r09 單一模型）：合併權重與平移都只用訓練折學
  (b) 198 位驗證玩家：三個合併（r06、r10、r11）+ 平移，平移在全部保留玩家上學（和現在交的流程一樣）
配對差的 ± 是按玩家算的標準誤。
"""
import json, sys, numpy as np
sys.path.insert(0, '.')
from src.meta_blend import blend, log_softmax, member_logits
from src.meta_tied import channels, fit_weights, predict, question_tensor, score, per_player_se
from src.meta_strength import apply, fit_theta
from src.meta_shift import question_scalars, game_scalars, SCALARS, CTR
from src.rank_metric import make_questions
S = 'scratch/'; D = S + 'r10/'
R6, R10, R11 = 'r06_policy_ch192_b10_k8_sym8_180k', 'r10_policy_ch256_b12_k8_sym8_240k', 'r11_policy_ch256_b12_k8_sym8_240k_wd5e-4'
c6 = json.load(open(D + 'm6/meta_tied_choice.json'))
zh = np.load(S + 'shift/feats_holdout__r09_f16copy.npz')
z6, z10, z11 = np.load(D + f'feats_val__{R6}.npz'), np.load(D + f'feats_val__{R10}.npz'), np.load(S + f'r11/feats_val__{R11}.npz')
Fh, cn = channels(zh); sd = Fh.reshape(-1, Fh.shape[2]).std(0) + 1e-9
USE = [cn.index(k) for k in ('t_lp', 'o_lp', 't_likc', 'o_likc')]; BETA, L2W = 0.25, 1e-3
yh, ph = zh['y'].astype(int), zh['player']
qh, labh, pqh = make_questions(ph, yh, 40, 'test', seed=1); nh = np.array([len(q) for q in qh], float)
Fqh = question_tensor(Fh / sd, qh)
yv, pv = z10['y'].astype(int), z10['player']
qv, labv, pqv = make_questions(pv, yv, 80, 'test', seed=int(z10['seed']) + 1009); nv = np.array([len(q) for q in qv], float)
F10, F11 = question_tensor(channels(z10)[0] / sd, qv), question_tensor(channels(z11)[0] / sd, qv)
L6 = member_logits(c6, z6, qv)

def q_mean_std(zs, qs):
    G = [game_scalars(z) for z in zs]
    mean = np.mean([np.stack([g[q].mean(0) for q in qs]) for g in G], 0)
    std = np.mean([np.stack([g[q].std(0) for q in qs]) for g in G], 0)
    return mean, std
Mh, Dh = q_mean_std([zh], qh); Mv, Dv = q_mean_std([z6, z10, z11], qv)
dmu, dsd = Dh.mean(0), Dh.std(0) + 1e-9
Dh, Dv = (Dh - dmu) / dsd, (Dv - dmu) / dsd          # 標準差特徵用保留玩家的平均與標準差標準化
C1 = CTR; C2 = CTR ** 2 - (CTR ** 2).mean()
def bases(M, Dq, n, kind):
    lin = M[:, None, :] * C1[None, :, None]
    if kind == 'S0': return lin
    if kind == 'S1': return np.concatenate([lin, M[:, None, :] * C2[None, :, None]], 2)
    if kind == 'S2':
        Q, J = M.shape; B = np.zeros((Q, 10, J * 10))
        for j in range(J):
            for k in range(10): B[:, k, j * 10 + k] = M[:, j]
        return B
    if kind == 'S3': return np.concatenate([lin, (M * np.log(n / 10.0)[:, None])[:, None, :] * C1[None, :, None]], 2)
    if kind == 'S4': return np.concatenate([lin, Dq[:, None, :] * C1[None, :, None]], 2)
    if kind == 'S5':
        X = np.concatenate([M, Dq], 1)
        return np.concatenate([X[:, None, :] * C1[None, :, None], X[:, None, :] * C2[None, :, None]], 2)
KINDS = ['S0', 'S1', 'S2', 'S3', 'S4', 'S5']
L2S = {'S0': [1e-3], 'S1': [1e-3, 1e-2], 'S2': [1e-2, 3e-2, 1e-1], 'S3': [1e-3, 1e-2], 'S4': [1e-3, 1e-2], 'S5': [1e-2, 3e-2]}

# (a) 保留玩家內 5 折
up = np.unique(ph); lab_p = np.array([yh[ph == p][0] for p in up]); rng = np.random.default_rng(0)
fold_of = {}
for k in range(10):
    ps = rng.permutation(up[lab_p == k])
    for i, p in enumerate(ps): fold_of[p] = i % 5
fq = np.array([fold_of[p] for p in pqh])
oof = {(kd, l2): np.zeros((len(qh), 10)) for kd in KINDS for l2 in L2S[kd]}; oof['none'] = np.zeros((len(qh), 10))
for f in range(5):
    tr, te = fq != f, fq == f
    w = fit_weights(Fqh[tr], labh[tr], nh[tr], USE, BETA, L2W)
    Ltr = log_softmax(predict(Fqh[tr], nh[tr], USE, w, BETA)); Lte = log_softmax(predict(Fqh[te], nh[te], USE, w, BETA))
    oof['none'][te] = Lte
    for kd in KINDS:
        Btr, Bte = bases(Mh[tr], Dh[tr], nh[tr], kd), bases(Mh[te], Dh[te], nh[te], kd)
        for l2 in L2S[kd]:
            th = fit_theta(Ltr, Btr, nh[tr], labh[tr], 0.0, l2)
            oof[(kd, l2)][te] = apply(Lte, Bte, nh[te], 0.0, th)
s_none = score(oof['none'], labh); s0 = score(oof[('S0', 1e-3)], labh)
print(f'(a) 保留玩家 794 位、5 折（r09 單一模型，{len(qh)} 題）：不平移 {s_none.mean():.4f}；S0 現在的平移 {s0.mean():.4f}（{(s0 - s_none).mean():+.4f} ± {per_player_se(s0 - s_none, pqh):.4f}）')
best = {}
for kd in KINDS[1:]:
    for l2 in L2S[kd]:
        s = score(oof[(kd, l2)], labh); d = s - s0
        print(f'    {kd} L2={l2:<6g}（{bases(Mh[:2], Dh[:2], nh[:2], kd).shape[2]:2d} 個係數）：{s.mean():.4f}，比 S0 {d.mean():+.4f} ± {per_player_se(d, pqh):.4f}')
        if kd not in best or s.mean() > best[kd][1]: best[kd] = (l2, s.mean())

# (b) 驗證玩家：三個合併 + 平移（平移在全部保留玩家上學；L2 用 (a) 挑的）
w = fit_weights(Fqh, labh, nh, USE, BETA, L2W)
Lh = log_softmax(predict(Fqh, nh, USE, w, BETA))
b3 = blend([L6, log_softmax(predict(F10, nv, USE, w, BETA)), log_softmax(predict(F11, nv, USE, w, BETA))], [1, 1, 1])
sv = {}
for kd in KINDS:
    l2 = 1e-3 if kd == 'S0' else best[kd][0]
    th = fit_theta(Lh, bases(Mh, Dh, nh, kd), nh, labh, 0.0, l2)
    sv[kd] = score(apply(b3, bases(Mv, Dv, nv, kd), nv, 0.0, th), labv)
s3 = score(b3, labv)
print(f'(b) 驗證玩家 198 位（{len(qv)} 題）：三個合併不平移 {s3.mean():.4f}；S0（現在交的）{sv["S0"].mean():.4f}')
for kd in KINDS[1:]:
    d = sv[kd] - sv['S0']
    print(f'    {kd}（L2={best[kd][0]:g}）：{sv[kd].mean():.4f}，比 S0 {d.mean():+.4f} ± {per_player_se(d, pqv):.4f}')
