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

