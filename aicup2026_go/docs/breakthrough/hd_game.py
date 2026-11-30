"""讓先的棋（HD1）：弱的一方執黑，對手比目標強（目標執黑）或弱（目標執白）一個段級位。
把那幾盤「對手那一方」的證據沿等級方向挪 δ 再合併。δ 在保留玩家上挑，驗證玩家誠實計分。只看。"""
import json, sys, itertools, numpy as np
sys.path.insert(0, '.')
from src.meta_blend import blend, member_logits
from src.meta_shift import SCALARS, question_scalars, shift_bases
from src.meta_strength import apply, nll_of
from src.meta_tied import per_player_se, score
from src.rank_metric import make_questions
S = 'scratch/'
ld = lambda p: json.load(open(p))
prev = ld(S + 'k02/shift_s90_fitK/meta_shift_choice.json')
use = [SCALARS.index(x) for x in prev['pick']['scalars']]; w7 = np.asarray(prev['pick']['w'], float)
LV = np.arange(10.0)

def shifted(z, dk, dd):
    """回傳一份 X 改過的 z：HD1 盤的 o_* 每級證據 v(k) 換成 v(k + s·δ(k))，s = +1 目標執黑（對手較強）、−1 目標執白。"""
    names = [str(n) for n in z['names']]; col = {n: i for i, n in enumerate(names)}
    X = z['X'].astype(np.float64).copy()
    hd = X[:, col['hd1']] > 0.5; sgn = np.where(X[:, col['black']] > 0.5, 1.0, -1.0)
    delta = np.where(LV < 4, dk, dd)                  # D/C/B/A 每級 3 個級位；段位每級 1 段
    rows = np.nonzero(hd)[0]
    bases = sorted({n.rsplit('_', 1)[0] for n in names if n.startswith('o_') and n.rsplit('_', 1)[-1].isdigit()})
    for b in bases:
        idx = [col[f'{b}_{k}'] for k in range(10)]
        V = X[np.ix_(rows, idx)]
        tgt = np.clip(LV[None, :] + sgn[rows, None] * delta[None, :], 0, 9)
        lo = np.floor(tgt).astype(int); hi = np.minimum(lo + 1, 9); f = tgt - lo
        X[np.ix_(rows, idx)] = np.take_along_axis(V, lo, 1) * (1 - f) + np.take_along_axis(V, hi, 1) * f
    d = {k: z[k] for k in z.files}; d['X'] = X
    return d

GRID = [(dk, dd) for dk in (0, 1 / 3, 0.5, 1.0) for dd in (0, 0.5, 1.0)]
# ---- 保留玩家：只用 k02（它沒看過這些人）----
ck = ld(S + 'k02/mk/meta_tied_choice.json')
z = np.load(S + 'k02/feats_holdout__k02_kata_b18_ft_ho80.npz')
q, lab, pq = make_questions(z['player'], z['y'].astype(int), 40, 'test', seed=1)
n = np.array([len(x) for x in q], float)
B7 = shift_bases(question_scalars([z], q), use)
base = None; best = None
print('保留玩家（k02 單獨 + 平移；合併權重、平移係數都沒重學）')
for dk, dd in GRID:
    L = apply(member_logits(ck, shifted(z, dk, dd), q), B7, n, 0.0, w7)
    s = score(L, lab); nl = nll_of(L, lab)
    if base is None: base = s
    print(f'  δ 級位 {dk:.2f} 段位 {dd:.1f}：{s.mean():.4f}（{s.mean() - base.mean():+.4f} ± {per_player_se(s - base, pq):.4f}） 對數損失 {nl:.4f}')
    if best is None or nl < best[0]: best = (nl, dk, dd)
print('  對數損失最低：δ 級位 %.2f 段位 %.1f' % best[1:])
# ---- 驗證玩家：四個合併 + 平移，每個成員的對手證據都挪 ----
mem = [('r10/m6', 'r10/feats_val__r06_policy_ch192_b10_k8_sym8_180k.npz'), ('r10/m10', 'r10/feats_val__r10_policy_ch256_b12_k8_sym8_240k.npz'),
       ('r10/m10', 'r11/feats_val__r11_policy_ch256_b12_k8_sym8_240k_wd5e-4.npz'), ('k02/mk', 'k02/feats_val__k02_kata_b18_ft_ho80.npz')]
zs = [np.load(S + f) for _, f in mem]; cs = [ld(S + c + '/meta_tied_choice.json') for c, _ in mem]
qv, labv, pqv = make_questions(zs[0]['player'], zs[0]['y'].astype(int), 80, 'test', seed=int(zs[0]['seed']) + 1009)
nv = np.array([len(x) for x in qv], float)
B7v = shift_bases(question_scalars(zs, qv), use)
def val(dk, dd):
    return apply(blend([member_logits(c, shifted(zz, dk, dd), qv) for c, zz in zip(cs, zs)], prev['weights']), B7v, nv, 0.0, w7)
cur = score(val(0, 0), labv)
print(f'\n驗證玩家 {len(np.unique(pqv))} 位 / {len(qv)} 題；現在交的 {cur.mean():.4f}')
for dk, dd in [best[1:], (1 / 3, 1.0), (0.5, 1.0), (1.0, 1.0)]:
    s = score(val(dk, dd), labv)
    print(f'  δ 級位 {dk:.2f} 段位 {dd:.1f}：{s.mean():.4f}  比現在交的 {s.mean() - cur.mean():+.4f} ± {per_player_se(s - cur, pqv):.4f}')
