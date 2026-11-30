"""競賽一的備案特徵：落子點周圍的局部棋形。不依賴開局、不依賴執色。

開局指紋（task1_fingerprint 的 o1/o2/o3）在兩種情況會失效：
  * 官方棋譜不是從第 1 手開始（截斷）
  * 題目與候選庫的執色剛好相反（執黑和執白的開局完全不同）
這裡的 token 描述「這個人喜歡下出什麼形狀」，每一手都有，和第幾手、執什麼色無關：

  p3  3x3 鄰域 8 點：空 / 盤外 / 我方子(1、2、3+ 氣) / 對方子(1、2、3+ 氣)
  p5  5x5 鄰域 24 點：空 / 盤外 / 我方 / 對方
  oc  （我的第幾手, 下在哪）：不分黑白的開局習慣，給「執色相反」用

「我方 / 對方」是相對落子的人，所以同一個人執黑、執白的棋形可以直接比。
p3、p5 都對 8 種旋轉翻轉取最小編碼（對稱正規化），同一種形狀不管朝哪個方向都算同一個 token。
每一手都要重播盤面，用 numba 加速（沒有 numba 也能跑，只是慢）。
"""

from __future__ import annotations

import numpy as np

from src.go_board import NEIGH, NN, PASS, STRIDE, _group_libs, njit, play_move

ROBUST_FAMILIES = ("oc", "p3", "p5")
OC_OPEN = 5                    # oc 看自己的前幾手

OFF3 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
OFF5 = [(dr, dc) for dr in range(-2, 3) for dc in range(-2, 3) if (dr, dc) != (0, 0)]


def _sym(dr: int, dc: int, k: int):
    """和 task1_fingerprint.SYM 同一套 8 種對稱。"""
    if k & 4:
        dr, dc = dc, dr
    if k & 1:
        dr = -dr
    if k & 2:
        dc = -dc
    return dr, dc


def _perm(offs) -> np.ndarray:
    """perm[k, i] = 位移 i 經過對稱 k 之後是第幾個位移。"""
    idx = {o: i for i, o in enumerate(offs)}
    P = np.zeros((8, len(offs)), np.int64)
    for k in range(8):
        for i, (dr, dc) in enumerate(offs):
            P[k, i] = idx[_sym(dr, dc, k)]
    return P


OFF3R = np.array([o[0] for o in OFF3], np.int64)
OFF3C = np.array([o[1] for o in OFF3], np.int64)
OFF5R = np.array([o[0] for o in OFF5], np.int64)
OFF5C = np.array([o[1] for o in OFF5], np.int64)
PERM3 = _perm(OFF3)
PERM5 = _perm(OFF5)


@njit(cache=True)
def _canon(st, perm, base):
    best = -1
    for k in range(perm.shape[0]):
        code = 0
        mul = 1
        for i in range(st.shape[0]):
            code += st[perm[k, i]] * mul
            mul *= base
        if best < 0 or code < best:
            best = code
    return best


@njit(cache=True)
def pattern_codes(moves, tcolor, lo, hi, neigh, off3r, off3c, perm3, off5r, off5c, perm5):
    """重播一盤棋，回傳目標玩家在 [lo, hi) 內每一手的 (手數, p3 編碼, p5 編碼)。"""
    T = moves.shape[0]
    board = np.zeros(NN, np.int8)
    out_t = np.empty(T, np.int64)
    out3 = np.empty(T, np.int64)
    out5 = np.empty(T, np.int64)
    st3 = np.zeros(8, np.int64)
    st5 = np.zeros(24, np.int64)
    n = 0
    for t in range(T):
        v = moves[t]
        idx = v % STRIDE
        color = v // STRIDE + 1
        if (tcolor == 0 or color == tcolor) and t >= lo and t < hi and idx < PASS:
            r = idx // 19
            c = idx % 19
            for i in range(8):
                rr = r + off3r[i]
                cc = c + off3c[i]
                if rr < 0 or rr >= 19 or cc < 0 or cc >= 19:
                    st3[i] = 1
                else:
                    b = board[rr * 19 + cc]
                    if b == 0:
                        st3[i] = 0
                    else:
                        libs = _group_libs(board, neigh, rr * 19 + cc)[1]
                        if libs > 3:
                            libs = 3
                        if libs < 1:
                            libs = 1
                        st3[i] = (2 if b == color else 5) + libs - 1
            for i in range(24):
                rr = r + off5r[i]
                cc = c + off5c[i]
                if rr < 0 or rr >= 19 or cc < 0 or cc >= 19:
                    st5[i] = 1
                else:
                    b = board[rr * 19 + cc]
                    st5[i] = 0 if b == 0 else (2 if b == color else 3)
            out_t[n] = t
            out3[n] = _canon(st3, perm3, 8)
            out5[n] = _canon(st5, perm5, 4)
            n += 1
        play_move(board, neigh, idx, color)
    return out_t[:n], out3[:n], out5[:n]


def _phase(t: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.array([50, 150]), t, side="right")


def robust_tokens(mv: np.ndarray, tcolor: int, lo: int, hi: int | None) -> dict:
    """{family: (ctx int64[], tok int64[])}，格式和 task1_fingerprint.game_tokens 相同。"""
    m = np.asarray(mv, dtype=np.int64)
    T = m.size
    hi_ = T if hi is None else min(hi, T)
    t, c3, c5 = pattern_codes(m, int(tcolor), int(lo), int(hi_), NEIGH,
                              OFF3R, OFF3C, PERM3, OFF5R, OFF5C, PERM5)
    ph = _phase(t)
    out = {
        "p3": (ph, ph * (1 << 25) + c3),
        "p5": (ph, ph * (1 << 49) + c5),
    }
    # oc：自己的第 k 手下在哪，不分黑白（黑的第 k 手在第 2k 手，白的在第 2k+1 手）
    xy = m % STRIDE
    col = m // STRIDE + 1
    mine = np.nonzero(col == tcolor)[0] if tcolor > 0 else np.arange(T)
    mine = mine[(mine >= lo) & (mine < hi_) & (xy[mine] < PASS)][:OC_OPEN]
    k = np.arange(mine.size, dtype=np.int64)
    out["oc"] = (k, k * STRIDE + xy[mine])
    return out


VSIZE = {"p3": 1 << 22, "p5": 1 << 30, "oc": STRIDE, "p9": 1 << 40}


# ---------------------------------------------------------------------------
# 大棋形 p9（v2026-11-05，fp_v3 用）：9x9 鄰域 80 點（空 / 盤外 / 我方 / 對方）
#
# 官方測試集候選與題目都只有黑棋（11/04 確認）。在「只留黑棋」的模擬池上，5 盤題的錯誤
# 多半是兩位候選人開局很像；局部棋形能把他們分開，而且棋形越大越好（tfidf 單一訊號，
# 5 盤題：p5 0.49 / 7x7 0.65 / 9x9 0.70）。9x9 有 4^80 種，所以對 8 種對稱各算一個
# 64 位元雜湊再取最小：同一個形狀不管朝哪個方向都是同一個 token（碰撞機率可忽略）。

SHAPE_FAMILIES = ("p9",)
OFF9 = [(dr, dc) for dr in range(-4, 5) for dc in range(-4, 5) if (dr, dc) != (0, 0)]
OFF9R = np.array([o[0] for o in OFF9], np.int64)
OFF9C = np.array([o[1] for o in OFF9], np.int64)
PERM9 = _perm(OFF9)
_MULT9 = np.array([(0x9E3779B97F4A7C15 * (i + 1)) & 0x7FFFFFFFFFFFFFFF for i in range(len(OFF9))], np.int64)


@njit(cache=True)
def _hash_canon(st, perm, mult):
    """8 種對稱各算一次 FNV 式雜湊，取最小值（對稱不變）。"""
    best = -1
    for k in range(perm.shape[0]):
        h = 1469598103934665603
        for i in range(st.shape[0]):
            h = (h ^ ((st[perm[k, i]] + 1) * mult[i])) * 1099511628211
        h = h & 0x1FFFFFFFFFFFFFFF        # 61 位元：第 61、62 位元留給階段（shape_tokens）
        if best < 0 or h < best:
            best = h
    return best


@njit(cache=True)
def shape_codes(moves, tcolor, lo, hi, neigh, offr, offc, perm, mult):
    """重播一盤棋，回傳目標玩家在 [lo, hi) 內每一手的 (手數, 大棋形雜湊)。"""
    T = moves.shape[0]
    K = offr.shape[0]
    board = np.zeros(NN, np.int8)
    out_t = np.empty(T, np.int64)
    out_h = np.empty(T, np.int64)
    st = np.zeros(K, np.int64)
    n = 0
    for t in range(T):
        v = moves[t]
        idx = v % STRIDE
        color = v // STRIDE + 1
        if (tcolor == 0 or color == tcolor) and t >= lo and t < hi and idx < PASS:
            r = idx // 19
            c = idx % 19
            for i in range(K):
                rr = r + offr[i]
                cc = c + offc[i]
                if rr < 0 or rr >= 19 or cc < 0 or cc >= 19:
                    st[i] = 1
                else:
                    b = board[rr * 19 + cc]
                    st[i] = 0 if b == 0 else (2 if b == color else 3)
            out_t[n] = t
            out_h[n] = _hash_canon(st, perm, mult)
            n += 1
        play_move(board, neigh, idx, color)
    return out_t[:n], out_h[:n]


def shape_tokens(mv: np.ndarray, tcolor: int, lo: int, hi: int | None) -> dict:
    """{"p9": (階段, token)}，格式和 robust_tokens 相同。階段＝手數 <50 / <150 / 其餘。"""
    m = np.asarray(mv, dtype=np.int64)
    hi_ = m.size if hi is None else min(hi, m.size)
    t, h = shape_codes(m, int(tcolor), int(lo), int(hi_), NEIGH, OFF9R, OFF9C, PERM9, _MULT9)
    ph = _phase(t)
    return {"p9": (ph, (ph << 61) | h)}
