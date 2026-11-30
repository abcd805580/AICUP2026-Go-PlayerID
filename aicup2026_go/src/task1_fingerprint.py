"""競賽一第一層（保底，只用 CPU）：行為指紋。

一位玩家 = 他下過的棋裡「習慣」的統計。三類訊號：

1. 開局指紋（計畫書第一層 1.）：目標玩家前 N 手，每手記成 token。
   不做旋轉/翻轉的對稱正規化——偏好哪個角起手本身就是身分的一部分。
     o1  (第幾手, 絕對座標)
     o2  (第幾手, 對手上一手座標, 我這一手座標)       回應習慣
     o3  (到上一手為止的整串開局, 我這一手座標)       開局樹上的節點
2. 全局落點習慣：
     abs (階段, 絕對座標)                             哪裡常下
     rel (階段, 相對對手上一手的位移 dx,dy)           跟著下 vs 脫先
3. 風格統計（計畫書第一層 2.）：競賽二 feature_baseline_rank 的 37 維特徵，
   這裡多了「手數視窗」參數，才能做前 30 手 / 去掉前 30 手的對照。

相似度
------
* tfidf：token 計數加總成每位候選人/每題一個文件，TF-IDF 後算 cosine（計畫書版本）。
* lm   ：每位候選人一個 Dirichlet 平滑的條件機率模型 P_c(這一手 | 情境)，
         以全體玩家的分布當先驗，題目的分數 = 對數似然比的總和。
         常見的選擇（例如 55% 的人第一手都下同一點）自動給很少的證據，
         罕見的個人習慣給很多證據；而且證據隨題目盤數累加。
* style：37 維特徵先標準化，再用訓練玩家學一個 LDA（拉開玩家間、壓縮玩家內），cosine。
最後每個訊號在候選人間做 z-normalize，加權相加取前 5 名。

所有「全體分布」「IDF」「LDA」都只用訓練集（已排除模擬池的玩家）估計，不碰測試資料。

用法
----
  python -m src.task1_fingerprint eval --data packed/train \\
      --pool packed/task1_sim_s0 --ckpt-root checkpoints_task1 --name fp_r01
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.feature_baseline_rank import DIST_BINS, EDGE, PHASES, game_features  # noqa: E402
from src.go_board import PASS, STRIDE  # noqa: E402
from src.task1_sim import TRUNC, WINDOWS, Pool, evaluate, record_run, score_by_qsize, zrows  # noqa: E402
from src.task1_patterns import ROBUST_FAMILIES, SHAPE_FAMILIES, robust_tokens, shape_tokens  # noqa: E402
from src.task1_patterns import VSIZE as ROBUST_VSIZE  # noqa: E402

FP_VERSION = 3  # v2: 文件內先合併計數、o3 雜湊不溢位、融合權重調過；v3: 加大棋形 p9 與 fp_v3 設定
NONE = PASS            # 361：沒有上一手
REL_R = 6              # 相對位移 |dx|,|dy| <= 6 才記位移，否則記「遠」
REL_BINS = (2 * REL_R + 1) ** 2 + 1
_MOD = (1 << 52) - 1   # o3 情境雜湊的模數；乘上 362 仍在 int64 內，不會溢位
TOKEN_FAMILIES = ("o1", "o2", "o3", "abs", "rel")


@dataclass
class FPConfig:
    n_open: int = 10                 # 開局指紋看前幾手（全局手數，含對手）
    lm_alpha: dict = field(default_factory=lambda: {"o1": 2.0, "o2": 2.0, "o3": 2.0, "abs": 20.0, "rel": 20.0})
    # 在 task1_sim_s0 上座標搜尋調出來的（s0 0.9774 -> 0.9856；沒參與調參的 s1 0.9697 -> 0.9793）
    weights: dict = field(default_factory=lambda: {"lm_o1": 2.0, "lm_o2": 1.0, "lm_o3": 1.0,
                                                   "lm_abs": 0.5, "lm_rel": 0.5, "style": 1.0,
                                                   "tfidf_o1": 0.25, "style_raw": 0.25})
    bg_games: int = 200_000          # 估全體分布 / IDF / LDA 用的訓練棋譜數
    lda_dim: int = 24
    seed: int = 0
    canon: bool = False              # 每盤先做對稱正規化（保險：測試題若被隨機旋轉/翻轉）
    robust: bool = False             # 加上備案特徵 oc/p3/p5（task1_patterns；截斷或執色相反時用）
    shape: bool = False              # 加上 9x9 大棋形 p9（task1_patterns.shape_tokens；fp_v3 用）


# 備案權重（--fallback）：官方棋譜被截斷、或題目與候選庫執色相反時用。
# 在 s0（截斷 30 手）與 cs0（執色相反）上座標搜尋，s1 / cs1 確認（都是本地模擬）：
#   截斷      fp_v2 0.0163 -> 備案 0.415（s1）
#   執色相反  fp_v2 0.2307 -> 備案 0.764（cs1）
#   正常      fp_v2 0.9793 -> 備案 0.848（s1，誤用時也不會崩）
FALLBACK_WEIGHTS = {"style": 2.0, "style_raw": 0.5, "tfidf_p5": 1.0, "lm_p3": 1.0, "lm_p5": 1.0,
                    "lm_abs": 0.25, "lm_rel": 0.25}


def fallback_config(**kw) -> "FPConfig":
    cfg = FPConfig(robust=True, **kw)
    cfg.weights = dict(FALLBACK_WEIGHTS)
    return cfg


# fp_v3（v2026-11-05 起 predict 的預設）：fp_v2 的訊號再加上局部棋形（p3/p5，task1_patterns）與
# 9x9 大棋形 tfidf_p9，融合權重用「條件 logit」學（每題對 400 位候選做 softmax，最大化正解機率；
# 權重限制非負、L2=1，最大值縮放到 2 再取到 0.25）。
# 官方測試集候選與題目都只有黑棋（11/04）；模擬池也只留黑棋，背景用完整訓練集（和正式 predict 一樣）。
# 權重在 pb5_s2 / pool_black_s0 / pb5_s1 / pb_s3 上學；pb5_s4~s6（各 400 題、全是 5 盤題）完全沒參與：
#   fp_v2 0.9285 / 0.9261 / 0.9233  ->  fp_v3 0.9723 / 0.9662 / 0.9845
V3_WEIGHTS = {"lm_o1": 1.25, "lm_o2": 1.0, "lm_o3": 2.0, "lm_abs": 1.25, "lm_rel": 0.5, "lm_p3": 1.5, "lm_p5": 0.75,
              "tfidf_o1": 0.5, "tfidf_o3": 0.25, "tfidf_p5": 0.25, "tfidf_p9": 1.0, "style": 0.75, "style_raw": 0.5}


def v3_config(**kw) -> "FPConfig":
    cfg = FPConfig(robust=True, shape=True, **kw)
    cfg.weights = dict(V3_WEIGHTS)
    return cfg


# fp_t2（v2026-11-12 起 predict 對 11/11 新增測試集 public2 / private2 的預設）：訊號和 fp_v3 完全一樣，
# 只換融合權重。新增測試集的結構差很多（候選 600 人 × 10 盤、題目 1/2/3/5 盤、黑白混合），
# 所以照這個結構從訓練集做 4 個模擬池（玩家互不重疊，每池每級 60 位候選），同樣用條件 logit 學權重：
# 在 t2_s0 / t2_s1 上學（l2=1，留一池 CV 選），t2_s2 / t2_s3 完全沒參與：
#   fp_v3 0.414 / 0.405  ->  fp_t2 0.434 / 0.426（各 400 題；1 盤題約 0.22～0.24、5 盤題約 0.55～0.64）
T2_WEIGHTS = {"lm_o1": 1.5, "lm_o2": 0.75, "lm_o3": 1.75, "lm_p3": 2.0, "lm_rel": 0.75, "style": 1.75,
              "style_raw": 0.5, "tfidf_abs": 0.5, "tfidf_o1": 0.5, "tfidf_oc": 0.75, "tfidf_p5": 1.25,
              "tfidf_p9": 1.25}


def t2_config(**kw) -> "FPConfig":
    cfg = FPConfig(robust=True, shape=True, **kw)
    cfg.weights = dict(T2_WEIGHTS)
    return cfg


def _sym_maps() -> np.ndarray:
    """8 種盤面對稱（D4）的座標映射，(8, 362)，第 361 欄 = pass 不動。"""
    r, c = np.divmod(np.arange(361), 19)
    maps = []
    for k in range(8):
        rr, cc = (c, r) if k & 4 else (r, c)
        rr = 18 - rr if k & 1 else rr
        cc = 18 - cc if k & 2 else cc
        maps.append(np.append(rr * 19 + cc, PASS))
    return np.stack(maps).astype(np.int64)


SYM = _sym_maps()


def apply_sym(mv: np.ndarray, k: int) -> np.ndarray:
    m = mv.astype(np.int64)
    return (SYM[k][m % STRIDE] + STRIDE * (m // STRIDE)).astype(np.int16)


def canonical_sym(mv: np.ndarray, k_first: int = 12) -> int:
    """選一個對稱，讓前 k_first 手的座標序列字典序最小。

    同一位玩家的同一套開局不論被怎麼旋轉/翻轉，正規化後都會變成同一串，
    所以開局指紋對「測試題被隨機做對稱變換」免疫；代價是失去「偏好哪個角」的資訊。
    """
    xy = (mv[:k_first].astype(np.int64)) % STRIDE
    if xy.size == 0:
        return 0
    cand = SYM[:, xy]
    return int(np.lexsort(cand[:, ::-1].T)[0])


def stress_sym_of(g: int, seed: int) -> int:
    """壓力測試用：模擬主辦方對每盤測試棋譜做隨機對稱變換（決定性）。"""
    return int((g * 2654435761 + seed * 97 + 12345) % 2 ** 32) % 8


def _phase(t: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.array([lo for lo, _ in PHASES[1:]]), t, side="right")


def game_tokens(mv: np.ndarray, tcolor: int, lo: int, hi: int | None, n_open: int) -> dict:
    """一盤棋的 token。回傳 {family: (ctx int64[], tok int64[])}，只含目標玩家的手、視窗內的手。"""
    m = mv.astype(np.int64)
    T = m.size
    hi = T if hi is None else min(hi, T)
    xy = m % STRIDE
    col = m // STRIDE + 1
    t_all = np.arange(T)
    mine = (col == tcolor) if tcolor > 0 else np.ones(T, bool)
    sel = mine & (t_all >= lo) & (t_all < hi) & (xy < PASS)
    t = t_all[sel]
    c = xy[sel]
    prev = np.where(t > 0, xy[np.maximum(t - 1, 0)], NONE)
    out = {}

    # ---- 開局
    o = t < n_open
    to, co, po = t[o], c[o], prev[o]
    out["o1"] = (to, to * STRIDE + co)
    ctx2 = to * STRIDE + po
    out["o2"] = (ctx2, ctx2 * STRIDE + co)
    if to.size:
        h = 0
        hs = np.empty(int(to.max()) + 1, np.int64)
        for k in range(int(to.max()) + 1):
            hs[k] = (h * 64 + k) % _MOD          # 前 k 手的整串（含手數）
            h = (h * 1_000_003 + int(xy[k]) + 1) % _MOD
        ctx3 = hs[to]
        out["o3"] = (ctx3, ctx3 * STRIDE + co)
    else:
        z = np.zeros(0, np.int64)
        out["o3"] = (z, z)

    # ---- 全局落點
    ph = _phase(t)
    out["abs"] = (ph, ph * STRIDE + c)
    r1, c1 = np.divmod(c, 19)
    r0, c0 = np.divmod(np.where(prev < PASS, prev, c), 19)
    dr, dc = r1 - r0, c1 - c0
    near = (np.abs(dr) <= REL_R) & (np.abs(dc) <= REL_R) & (prev < PASS)
    rb = np.where(near, (dr + REL_R) * (2 * REL_R + 1) + (dc + REL_R), REL_BINS - 1)
    out["rel"] = (ph, ph * REL_BINS + rb)
    return out


def style_features(mv: np.ndarray, tcolor: int, lo: int = 0, hi: int | None = None) -> list[float]:
    """feature_baseline_rank.game_features 的視窗版。視窗是整盤時兩者完全相同（有測試）。

    第一維（手數）改成「視窗內的手數」，否則前 30 手的對照會偷看到整盤長度。
    """
    m = mv.astype(np.int32)
    T = len(m)
    hi_ = T if hi is None else min(hi, T)
    col = m // STRIDE + 1
    xy = m % STRIDE
    mine = np.nonzero(col == tcolor)[0] if tcolor > 0 else np.arange(T)
    mine = mine[(mine > 0) & (mine >= lo) & (mine < hi_)]
    ok = (xy[mine] < 361) & (xy[mine - 1] < 361)
    mine = mine[ok]
    e = np.minimum(EDGE[xy[mine]], 5)
    r1, c1 = np.divmod(xy[mine], 19)
    r0, c0 = np.divmod(xy[mine - 1], 19)
    db = np.digitize(np.abs(r1 - r0) + np.abs(c1 - c0), DIST_BINS)
    out = [float(max(hi_ - lo, 0))]
    for plo, phi in PHASES:
        s = (mine >= plo) & (mine < phi)
        n = max(int(s.sum()), 1)
        out += (np.bincount(e[s], minlength=6) / n).tolist()
        out += (np.bincount(db[s], minlength=6) / n).tolist()
    return out


# ---------------------------------------------------------------------------
# 資料

class Games:
    """packed 目錄的輕量讀取（moves 用 mmap）。"""

    def __init__(self, root: str | Path):
        root = Path(root)
        self.root = root
        self.moves = np.load(root / "moves.npy", mmap_mode="r")
        self.offsets = np.load(root / "offsets.npy")
        self.tcolor = np.load(root / "target_color.npy")
        self.set_id = np.load(root / "set_id.npy")
        self.n = self.offsets.size - 1

    def mv(self, g: int) -> np.ndarray:
        return np.asarray(self.moves[self.offsets[g]:self.offsets[g + 1]])


def extract_docs(games: Games, docs: list[np.ndarray], window, n_open: int,
                 canon: bool = False, stress_seed: int | None = None, trunc: int = 0,
                 robust: bool = False, shape: bool = False, base: bool = True):
    """docs[i] = 第 i 個文件的棋譜索引。回傳 (tokens, style)。

    base=False 時不抽開局/落點 token 與風格統計，只抽 robust / shape 指定的家族
    （signal_matrices 分兩趟抽，記憶體峰值才不會疊加）。

    stress_seed 不是 None 時，每盤先做一次隨機對稱變換（模擬測試題被增強過）；
    canon=True 時再做對稱正規化。

    tokens[fam] = (doc_idx, ctx, tok, count) 四個平行陣列（每個文件內已合併）
    style       = (doc_idx, X)  每盤一列 37 維
    """
    lo, hi = window
    fams = (TOKEN_FAMILIES if base else ()) + (ROBUST_FAMILIES if robust else ()) + (SHAPE_FAMILIES if shape else ())
    acc = {f: ([], [], [], []) for f in fams}
    sdoc, sX = [], []
    for d, gs in enumerate(docs):
        per = {f: ([], []) for f in fams}
        for g in gs:
            mv = games.mv(int(g))
            if trunc:
                mv = mv[trunc:]          # 壓力測試：棋譜從第 trunc+1 手才開始
            if stress_seed is not None:
                mv = apply_sym(mv, stress_sym_of(int(g), stress_seed))
            if canon:
                mv = apply_sym(mv, canonical_sym(mv))
            tc = int(games.tcolor[g])
            toks = game_tokens(mv, tc, lo, hi, n_open) if base else {}
            if robust:
                toks.update(robust_tokens(mv, tc, lo, hi))
            if shape:
                toks.update(shape_tokens(mv, tc, lo, hi))
            for f, (ctx, tok) in toks.items():
                if tok.size:
                    per[f][0].append(ctx)
                    per[f][1].append(tok)
            if base:
                sdoc.append(d)
                sX.append(style_features(mv, tc, lo, hi))
        # 文件內先合併成 (token, 次數)：每手一筆的話背景 20 萬盤要好幾 GB
        for f, (cl, tl) in per.items():
            if not tl:
                continue
            ctx, tok = np.concatenate(cl), np.concatenate(tl)
            u, idx, cnt = np.unique(tok, return_index=True, return_counts=True)
            acc[f][0].append(np.full(u.size, d, np.int32))
            acc[f][1].append(ctx[idx])
            acc[f][2].append(u)
            acc[f][3].append(cnt.astype(np.float64))
    tokens = {}
    for f, parts in acc.items():
        if parts[0]:
            tokens[f] = tuple(np.concatenate(x) for x in parts)
        else:
            z = np.zeros(0, np.int64)
            tokens[f] = (z.astype(np.int32), z, z, z.astype(np.float64))
    return tokens, (np.asarray(sdoc, np.int64), np.asarray(sX, np.float64))


class Vocab:
    """把原始 token id 映射到連續欄位；同時記每個 token 屬於哪個情境。"""

    def __init__(self, parts):
        ctx = np.concatenate([p[1] for p in parts])
        tok = np.concatenate([p[2] for p in parts])
        self.tok_ids, first = np.unique(tok, return_index=True)
        self.ctx_ids, tok_ctx = np.unique(ctx[first], return_inverse=True)
        self.tok_ctx = tok_ctx.astype(np.int64)      # 欄位 -> 情境欄位

    def counts(self, part, n_docs: int) -> sp.csr_matrix:
        doc, _, tok, cnt = part
        col = np.searchsorted(self.tok_ids, tok)
        return sp.csr_matrix((cnt, (doc, col)), shape=(n_docs, self.tok_ids.size))

    def ctx_matrix(self) -> sp.csr_matrix:
        V = self.tok_ids.size
        return sp.csr_matrix((np.ones(V), (np.arange(V), self.tok_ctx)),
                             shape=(V, self.ctx_ids.size))


def lm_scores(Q: sp.csr_matrix, C: sp.csr_matrix, bg: np.ndarray, voc: "Vocab",
              alpha: float, vsize: int, gamma: float = 1.0) -> np.ndarray:
    """Dirichlet 平滑條件語言模型的對數似然比。

    P_c(tok | ctx) = (n_c(tok) + a * p_bg(tok|ctx)) / (n_c(ctx) + a)
    p_bg(tok|ctx)  = (n_bg(tok) + g / vsize) / (n_bg(ctx) + g)
    score[q, c]    = sum_tok Q[q,tok] * log P_c(tok|ctx) + 常數(只和 q 有關)
                   = Q @ log(1 + n_c/(a p_bg))^T  -  Qctx @ log(1 + n_c(ctx)/a)^T
    兩項都是稀疏矩陣乘法，400 x 400 一瞬間。
    """
    T = voc.ctx_matrix()
    bg_ctx = np.asarray(T.T @ bg).ravel()
    p_bg = (bg + gamma / vsize) / (bg_ctx[voc.tok_ctx] + gamma)
    A = C.tocoo()
    A = sp.csr_matrix((np.log1p(A.data / (alpha * p_bg[A.col])), (A.row, A.col)), shape=C.shape)
    Cctx = (C @ T).tocoo()
    B = sp.csr_matrix((np.log1p(Cctx.data / alpha), (Cctx.row, Cctx.col)), shape=(C.shape[0], T.shape[1]))
    Qctx = Q @ T
    return np.asarray((Q @ A.T).todense() - (Qctx @ B.T).todense())


def tfidf_scores(Q: sp.csr_matrix, C: sp.csr_matrix, df: np.ndarray, n_df_docs: int) -> np.ndarray:
    idf = np.log((n_df_docs + 1) / (df + 1)) + 1.0

    def vec(M):
        M = M.tocsr(copy=True)
        M.data = 1.0 + np.log(M.data)
        M = M @ sp.diags(idf)
        nrm = np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel())
        return sp.diags(1.0 / np.where(nrm > 0, nrm, 1.0)) @ M

    return np.asarray((vec(Q) @ vec(C).T).todense())


def fit_lda(X: np.ndarray, groups: np.ndarray, dim: int, eps: float = 1e-3):
    """玩家間 / 玩家內散佈的 LDA。回傳 (mu, sd, W)。"""
    from scipy.linalg import eigh

    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-6
    Z = (X - mu) / sd
    uniq, inv = np.unique(groups, return_inverse=True)
    cnt = np.bincount(inv).astype(np.float64)
    means = np.zeros((uniq.size, Z.shape[1]))
    np.add.at(means, inv, Z)
    means /= cnt[:, None]
    R = Z - means[inv]
    Sw = R.T @ R / Z.shape[0] + eps * np.eye(Z.shape[1])
    Mc = means * np.sqrt(cnt[:, None])
    Sb = Mc.T @ Mc / Z.shape[0]
    vals, vecs = eigh(Sb, Sw)
    W = vecs[:, np.argsort(vals)[::-1][:dim]]
    return mu, sd, W


def doc_mean(doc: np.ndarray, X: np.ndarray, n_docs: int) -> np.ndarray:
    S = np.zeros((n_docs, X.shape[1]))
    np.add.at(S, doc, X)
    return S / np.maximum(np.bincount(doc, minlength=n_docs), 1)[:, None]


def cosine(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
    return A @ B.T


# ---------------------------------------------------------------------------
# 主流程：背景統計 + 每個訊號一個相似度矩陣

def background_docs(games: Games, exclude: np.ndarray, n_games: int, seed: int):
    """從訓練集（排除模擬池玩家）抽背景棋譜，按玩家分組成文件。"""
    rng = np.random.default_rng(seed)
    pool = np.nonzero(~exclude)[0]
    pick = np.sort(rng.choice(pool, min(n_games, pool.size), replace=False))
    sid = games.set_id[pick]
    o = np.argsort(sid, kind="stable")
    _, starts = np.unique(sid[o], return_index=True)
    return np.split(pick[o], starts[1:])


def signal_matrices(games: Games, cand_docs, query_docs, bg_docs, window, cfg: FPConfig,
                    verbose: bool = True, stress_seed: int | None = None,
                    games_q: Games | None = None, games_b: Games | None = None,
                    trunc: int = 0) -> dict:
    """回傳 {訊號名: S (n_q x n_c)}。stress_seed 只套在候選與題目（測試端），背景不變。

    模擬時三種文件都來自同一份訓練集；正式推論時候選庫、題目、背景是三個不同的 packed
    目錄，用 games（候選）/ games_q（題目）/ games_b（背景）分開給。
    """
    t0 = time.time()
    games_q = games if games_q is None else games_q
    games_b = games if games_b is None else games_b
    nC, nQ, nB = len(cand_docs), len(query_docs), len(bg_docs)
    out = {}
    vsize = {"o1": STRIDE, "o2": STRIDE, "o3": STRIDE, "abs": STRIDE, "rel": REL_BINS, **ROBUST_VSIZE}

    def family_signals(tok_c, tok_q, tok_b):
        for f in tok_c:
            if tok_c[f][2].size == 0 or tok_q[f][2].size == 0:
                continue
            voc = Vocab([tok_c[f], tok_q[f], tok_b[f]])
            C = voc.counts(tok_c[f], nC)
            Q = voc.counts(tok_q[f], nQ)
            Bd = voc.counts(tok_b[f], nB)
            bg = np.asarray(Bd.sum(axis=0)).ravel()
            out[f"lm_{f}"] = lm_scores(Q, C, bg, voc, cfg.lm_alpha.get(f, 20.0), vsize[f])
            df = np.asarray((Bd > 0).sum(axis=0)).ravel()
            out[f"tfidf_{f}"] = tfidf_scores(Q, C, df, nB)

    # 截斷只套在測試端（候選與題目）：訓練資料是我們自己的，不會被截斷
    tok_c, sty_c = extract_docs(games, cand_docs, window, cfg.n_open, cfg.canon, stress_seed, trunc, cfg.robust)
    tok_q, sty_q = extract_docs(games_q, query_docs, window, cfg.n_open, cfg.canon, stress_seed, trunc, cfg.robust)
    tok_b, sty_b = extract_docs(games_b, bg_docs, window, cfg.n_open, cfg.canon, None, 0, cfg.robust)
    if verbose:
        print(f"    抽特徵 {time.time() - t0:.0f}s", flush=True)
    family_signals(tok_c, tok_q, tok_b)
    del tok_c, tok_q, tok_b
    if cfg.shape:
        # 大棋形另外一趟：背景 20 萬盤的 p9 幾乎每手都是不同 token，和 p5 疊在一起記憶體會爆
        kw = dict(robust=False, shape=True, base=False)
        tc_ = extract_docs(games, cand_docs, window, cfg.n_open, cfg.canon, stress_seed, trunc, **kw)[0]
        tq_ = extract_docs(games_q, query_docs, window, cfg.n_open, cfg.canon, stress_seed, trunc, **kw)[0]
        tb_ = extract_docs(games_b, bg_docs, window, cfg.n_open, cfg.canon, None, 0, **kw)[0]
        if verbose:
            print(f"    大棋形 {time.time() - t0:.0f}s", flush=True)
        family_signals(tc_, tq_, tb_)
        del tc_, tq_, tb_
    # 風格統計：背景玩家學 LDA
    bdoc, bX = sty_b
    cdoc, cX = sty_c
    qdoc, qX = sty_q
    if bX.shape[0] > 100:
        mu, sd, W = fit_lda(bX, bdoc, cfg.lda_dim)
        Pc = doc_mean(cdoc, ((cX - mu) / sd) @ W, nC)
        Pq = doc_mean(qdoc, ((qX - mu) / sd) @ W, nQ)
        out["style"] = cosine(Pq, Pc)
        Zc = doc_mean(cdoc, (cX - mu) / sd, nC)
        Zq = doc_mean(qdoc, (qX - mu) / sd, nQ)
        out["style_raw"] = cosine(Zq, Zc)
    if verbose:
        print(f"    相似度 {time.time() - t0:.0f}s", flush=True)
    return out


def fuse(sig: dict, weights: dict) -> np.ndarray:
    S = None
    for k, w in weights.items():
        if w == 0 or k not in sig:
            continue
        z = w * zrows(sig[k])
        S = z if S is None else S + z
    if S is None:
        raise ValueError("沒有任何可用的訊號")
    return S


def pool_docs(pool: Pool):
    cand = [pool.cand_games[j] for j in range(pool.n_c)]
    query = [pool.q(i) for i in range(pool.n_q)]
    return cand, query


def compute_pool_signals(data: Path, pool_dir: Path, cfg: FPConfig, windows=("all", "first30", "skip30"),
                         cache_dir: Path | None = None, stress_seed: int | None = None) -> dict:
    """每個視窗算一次所有訊號；有 cache_dir 就存/讀 npz（同設定第二次直接讀）。"""
    from src.step_cache import fingerprint
    games = Games(data)
    pool = Pool(pool_dir)
    excl = pool.exclude_mask(games.n)
    res = {}
    for w in windows:
        fp = fingerprint(v=FP_VERSION, pool=pool.meta, data=str(data), w=w, n_open=cfg.n_open,
                         alpha=cfg.lm_alpha, bg=cfg.bg_games, lda=cfg.lda_dim, seed=cfg.seed,
                         canon=cfg.canon, stress=stress_seed, **({"robust": True} if cfg.robust else {}),
                         **({"shape": True} if cfg.shape else {}))
        cpath = None if cache_dir is None else Path(cache_dir) / f"sig_{pool_dir.name}_{w}_{fp}.npz"
        if cpath is not None and cpath.exists():
            z = np.load(cpath)
            res[w] = {k: z[k] for k in z.files}
            print(f"  [{w}] 讀快取 {cpath.name}")
            continue
        print(f"  [{w}] 計算中…", flush=True)
        bg = background_docs(games, excl, cfg.bg_games, cfg.seed)
        cand, query = pool_docs(pool)
        if w in TRUNC:
            res[w] = signal_matrices(games, cand, query, bg, (0, None), cfg, stress_seed=stress_seed,
                                     trunc=TRUNC[w])
        else:
            res[w] = signal_matrices(games, cand, query, bg, WINDOWS[w], cfg, stress_seed=stress_seed)
        if cpath is not None:
            cpath.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cpath, **res[w])
    return res


def cmd_eval(a) -> None:
    cfg = FPConfig(n_open=a.n_open, bg_games=a.bg_games, seed=a.seed, canon=a.canon,
                   robust=a.robust or a.fallback or a.v3, shape=a.shape or a.v3)
    if a.fallback:
        cfg.weights = dict(FALLBACK_WEIGHTS)
    elif a.v3:
        cfg.weights = dict(V3_WEIGHTS)
    if a.weights:
        cfg.weights = json.loads(a.weights)
    t0 = time.time()
    results = {}
    for pdir in a.pool:
        pool = Pool(pdir)
        sigs = compute_pool_signals(a.data, pdir, cfg, windows=a.windows, cache_dir=a.cache,
                                    stress_seed=a.stress_sym)
        for w, sig in sigs.items():
            S = fuse(sig, cfg.weights)
            r = evaluate(S, pool)
            r["by_qsize"] = score_by_qsize(S, pool)
            r["signals"] = {k: evaluate(v, pool)["score"] for k, v in sorted(sig.items())}
            results[f"{pdir.name}:{w}"] = r
            print(f"  {pdir.name:<16} {w:<8} score {r['score']:.4f}  P@1 {r['p1']:.3f}  P@5 {r['p5']:.3f}"
                  f"  按盤數 {r['by_qsize']}")
            print(f"      單一訊號: " + "  ".join(f"{k} {v:.3f}" for k, v in r["signals"].items()))
    results["seconds"] = round(time.time() - t0, 1)
    main_key = f"{a.pool[0].name}:{a.windows[0]}"
    results["all"] = results[main_key]
    if a.ckpt_root and a.name:
        record_run(a.ckpt_root, a.name, {"method": "fingerprint", "version": FP_VERSION, **asdict(cfg),
                                         "pools": [p.name for p in a.pool], "stress_sym": a.stress_sym,
                                         "windows": list(a.windows)}, results)
        print(f"已登記 {a.ckpt_root}/experiments.json -> {a.name}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="競賽一第一層：行為指紋（CPU）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--data", required=True, type=Path)
    e.add_argument("--pool", required=True, nargs="+", type=Path)
    e.add_argument("--n-open", type=int, default=10)
    e.add_argument("--bg-games", type=int, default=200_000)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--weights", default=None, help='JSON，例如 {"lm_o3":1,"style":0.5}')
    e.add_argument("--cache", type=Path, default=None, help="訊號矩陣快取目錄")
    e.add_argument("--windows", nargs="+", default=["all", "first30", "skip30"],
                   choices=list(WINDOWS) + list(TRUNC))
    e.add_argument("--canon", action="store_true", help="每盤先做對稱正規化")
    e.add_argument("--robust", action="store_true", help="加上備案特徵 oc/p3/p5（權重不變）")
    e.add_argument("--fallback", action="store_true",
                   help="備案模式：備案特徵 + 備案權重（官方棋譜被截斷、或題目與候選庫執色相反時用）")
    e.add_argument("--shape", action="store_true", help="加上 9x9 大棋形 p9（權重不變）")
    e.add_argument("--v3", action="store_true", help="fp_v3：備案特徵＋大棋形＋fp_v3 權重")
    e.add_argument("--stress-sym", type=int, default=None,
                   help="壓力測試：候選與題目每盤隨機做對稱變換（給 seed）")
    e.add_argument("--ckpt-root", type=Path, default=None)
    e.add_argument("--name", default=None)
    a = ap.parse_args(argv)
    {"eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
