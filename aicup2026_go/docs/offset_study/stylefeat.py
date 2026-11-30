"""每盤的棋風／年代特徵（只看落子，不用模型）。move = (color-1)*362 + r*19+c，361 = pass。"""
import numpy as np

N = 19
def rc(v):
    i = int(v) % 362
    return (-1, -1) if i == 361 else divmod(i, N)
def edge(r, c):
    a, b = min(r, N - 1 - r) + 1, min(c, N - 1 - c) + 1      # 第幾線（1 起算）
    return (min(a, b), max(a, b))
def corner_of(r, c):
    return (0 if r <= 8 else (1 if r >= 10 else -1), 0 if c <= 8 else (1 if c >= 10 else -1))

NAMES = ['len', 'endpass',
         'b1_star', 'b1_komoku', 'b1_sansan', 'b1_other', 'b1_upright', 'b1_tengenish',
         'w1_star', 'w1_komoku', 'w1_diag', 'b3_star', 'b3_komoku', 'b_sanrensei', 'b_chinese', 'b5_shimari', 'b5_approach',
         'open4_all_corners', 'corner_first8',
         't_sansan_inv', 'o_sansan_inv', 't_contact', 'o_contact', 't_tenuki', 'o_tenuki',
         't_line12', 't_line3', 't_line4', 't_line5p', 'o_line12', 'o_line3', 'o_line4', 'o_line5p',
         't_dist', 'o_dist', 't_contact_mid', 'o_contact_mid', 't_tenuki_mid', 'o_tenuki_mid', 't_line12_mid', 'o_line12_mid',
         't_first_line_mid', 'o_first_line_mid', 't_hane_like', 'o_hane_like']

def game_feats(mv, tcolor):
    T = len(mv)
    col = (np.asarray(mv, np.int64) // 362 + 1)
    pts = [rc(v) for v in mv]
    f = dict.fromkeys(NAMES, np.nan)
    f['len'] = T
    f['endpass'] = float(T >= 2 and pts[-1][0] < 0 and pts[-2][0] < 0)
    bl = [i for i in range(min(T, 12)) if col[i] == 1 and pts[i][0] >= 0]
    wh = [i for i in range(min(T, 12)) if col[i] == 2 and pts[i][0] >= 0]
    def typ(i):
        e = edge(*pts[i]); return 'star' if e == (4, 4) else 'komoku' if e == (3, 4) else 'sansan' if e == (3, 3) else 'other'
    if bl:
        t = typ(bl[0])
        for k in ('star', 'komoku', 'sansan', 'other'): f['b1_' + k] = float(t == k)
        r, c = pts[bl[0]]
        f['b1_upright'] = float(r <= 8 and c >= 10)
        f['b1_tengenish'] = float(edge(r, c)[0] >= 6)
    if wh:
        t = typ(wh[0]); f['w1_star'] = float(t == 'star'); f['w1_komoku'] = float(t == 'komoku')
        if bl:
            cb, cw = corner_of(*pts[bl[0]]), corner_of(*pts[wh[0]])
            f['w1_diag'] = float(-1 not in cb and -1 not in cw and cb[0] != cw[0] and cb[1] != cw[1])
    if len(bl) >= 2:
        t = typ(bl[1]); f['b3_star'] = float(t == 'star'); f['b3_komoku'] = float(t == 'komoku')
    if len(bl) >= 3:
        e3 = edge(*pts[bl[2]]); r3, c3 = pts[bl[2]]
        two_star = typ(bl[0]) == 'star' and typ(bl[1]) == 'star'
        f['b_sanrensei'] = float(two_star and e3 == (4, 10))
        f['b_chinese'] = float(e3 in ((3, 9), (4, 9), (3, 10)) and not (e3 == (4, 10)))
        # 第 5 手：守自己的角（離自己前兩手之一 ≤ 3 路、同一角）或掛對手的角
        def near(i, j, d):
            return max(abs(pts[i][0] - pts[j][0]), abs(pts[i][1] - pts[j][1])) <= d
        f['b5_shimari'] = float(any(near(bl[2], j, 3) for j in bl[:2]))
        f['b5_approach'] = float(any(near(bl[2], j, 3) for j in wh[:2]))
    first4 = [corner_of(*pts[i]) for i in range(min(T, 4)) if pts[i][0] >= 0]
    f['open4_all_corners'] = float(len(set(first4)) == 4 and all(-1 not in x for x in first4))
    f['corner_first8'] = np.mean([edge(*pts[i])[1] <= 5 for i in range(min(T, 8)) if pts[i][0] >= 0]) if T else np.nan
    # 逐手：接觸、脫先、幾線、點三三（不處理提子：前 150 手的近似）
    board = np.zeros((N + 2, N + 2), np.int8)
    acc = {s: {k: [] for k in ('contact', 'tenuki', 'line', 'dist', 'cm', 'tm', 'l12m', 'l1m', 'hane')} for s in 'to'}
    inv = {'t': 0.0, 'o': 0.0}
    prev = None
    for i in range(min(T, 150)):
        r, c = pts[i]
        if r < 0:
            prev = None; continue
        s = 't' if col[i] == tcolor else 'o'
        me, op = col[i], 3 - col[i]
        nb = [board[r + 1 + dr, c + 1 + dc] for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        contact = float(op in nb)
        dg = [board[r + 1 + dr, c + 1 + dc] for dr, dc in ((1, 1), (1, -1), (-1, 1), (-1, -1))]
        hane = float(op in nb and me in dg)
        d = max(abs(r - prev[0]), abs(c - prev[1])) if prev is not None else np.nan
        ln = edge(r, c)[0]
        if i < 60:
            acc[s]['contact'].append(contact); acc[s]['line'].append(ln)
            if i >= 8 and prev is not None: acc[s]['tenuki'].append(float(d > 6)); acc[s]['dist'].append(min(d, 12))
            if i < 40 and edge(r, c) == (3, 3):
                cr, cc = (3 if r <= 8 else 15), (3 if c <= 8 else 15)
                if board[cr + 1, cc + 1] == op and not (board[max(cr - 3, 0) + 1:cr + 5, max(cc - 3, 0) + 1:cc + 5] == me).any():
                    inv[s] = 1.0
        else:
            acc[s]['cm'].append(contact); acc[s]['l12m'].append(float(ln <= 2)); acc[s]['l1m'].append(float(ln == 1)); acc[s]['hane'].append(hane)
            if prev is not None: acc[s]['tm'].append(float(d > 6))
        board[r + 1, c + 1] = me
        prev = (r, c)
    for s in 'to':
        a = acc[s]; m = lambda x: float(np.mean(x)) if len(x) else np.nan
        f[s + '_sansan_inv'] = inv[s]
        f[s + '_contact'] = m(a['contact']); f[s + '_tenuki'] = m(a['tenuki']); f[s + '_dist'] = m(a['dist'])
        L = np.array(a['line']) if a['line'] else np.array([np.nan])
        f[s + '_line12'] = float(np.mean(L <= 2)); f[s + '_line3'] = float(np.mean(L == 3)); f[s + '_line4'] = float(np.mean(L == 4)); f[s + '_line5p'] = float(np.mean(L >= 5))
        f[s + '_contact_mid'] = m(a['cm']); f[s + '_tenuki_mid'] = m(a['tm']); f[s + '_line12_mid'] = m(a['l12m']); f[s + '_first_line_mid'] = m(a['l1m']); f[s + '_hane_like'] = m(a['hane'])
    return np.array([f[k] for k in NAMES], float)

def all_feats(moves, offsets, tc):
    return np.stack([game_feats(moves[offsets[i]:offsets[i + 1]], int(tc[i])) for i in range(len(tc))])
