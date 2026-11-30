"""競賽一「整組比對」訊號（v2026-11-16）：題目那幾盤 vs 候選那 10 盤，用一個小網路一起看。

為什麼：現在的四個訊號（指紋、風格、emb_t2_r02 向量、cnnid_r02 向量）各自算、各自平均再加權。
這裡把每盤已經算好的特徵（風格 r09＋k02、兩種向量、手數／黑白／讓子）一起學成一個 128 維的表示，
整組取平均後比餘弦，用對比學習（InfoNCE）直接練「這幾盤和那 10 盤是不是同一個人」。

做法
  * 訓練資料 = 參考玩家（r09／k02／emb／cnnid 都沒看過的 794 位保留玩家），每人至少 11 盤：
    每批 128 人，每人隨機 10 盤當候選、另外 1/2/3/5 盤當題目；15% 的人留著挑步數（每 100 步看一次）
  * 每盤 -> [風格 Linear、向量 Linear、盤面 Linear、手數等 Linear 相加] -> LayerNorm -> 殘差 MLP -> 128 維
    整組 = 平均 -> 正規化；分數 = 餘弦（11/16 試過「依每盤重要度加權」，沒有比平均好）
  * 5 個種子各練一個（CPU 每個約 40 秒），每個的分數先每題 z 分數再加總，最後再 z 分數一次
  * 最後分數 = z(fp_t2) + 10·z(風格) + 2·z(向量) + 2·z(盤面認人) + 2·z(整組)

模擬（4 個 r09 保留玩家池；每池只用不是候選的約 394 人訓練；三池挑權重、第四池計分）：
  單一種子很不穩（誠實估計 +0.0086、+0.0005、+0.0022、+0.0004、+0.0026）；
  5 個種子平均：整組單獨 0.612（emb_t2_r02 0.548），加進 v2026-11-15 誠實估計 +0.0070 ± 0.0032（四池都挑 10/2/2/2～3）；
  v2026-11-23 改成 10 個種子（CPU 時間加倍，約 6～7 分鐘）：單獨只換種子數在 12 池沒有差別（全新 8 池 −0.0003 ± 0.0009），
  但和盤面認人 8 向 TTA 一起（AB）在原本 4 池平均最好，事先定好的規則挑到 AB；
  其中「只重挑權重」占 +0.0030，整組本身 +0.0040 ± 0.0034。正式版用全部 794 人訓練。

需要的檔案（Drive 上都有）：風格參考檔 feats_holdout__<r09>.npz（要有 games）、task1_style/feats_holdout__<k02>.npz、
<emb-dir>/emb_r09ho.npy、<cnnid-dir>/emb_r09ho.npy（保留玩家每盤向量，列順序 = <emb-dir>/../r09_holdout_games.npy）、
訓練集（算手數）；測試題用的就是新增測試集已有的風格特徵與兩種向量。少任何一個就不加這個訊號（照 v2026-11-15）。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

SET_SEEDS = tuple(range(10))   # v2026-11-23：5 → 10 個種子（和盤面認人 8 向 TTA 一起採用）
SET_STEPS = 1200
SET_BATCH = 128
SET_HID = 128
SET_DROP = 0.2
SET_LR = 1e-3
SET_WD = 1e-2
SET_VAL_FRAC = 0.15
SET_EVAL_EVERY = 100
SET_N_CAND = 10                  # 訓練時每人幾盤當候選（和新增測試集相同）
SET_Q_SIZES = (1, 2, 3, 5)
REF_EMB = "emb_r09ho.npy"        # <emb-dir>、<cnnid-dir> 裡保留玩家的每盤向量
REF_GAMES = "r09_holdout_games.npy"
STYLE_W_SET = 10.0               # 五個訊號都有時：z(fp_t2) + 10·z(風格) + 2·z(向量) + 2·z(盤面) + 2·z(整組)
EMB_W_SET = 2.0
CNNID_W_SET = 2.0
SET_W = 2.0
SET_VERSION = 1


def _torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    return torch, nn, F


def zrows(S: np.ndarray) -> np.ndarray:
    S = np.asarray(S, dtype=np.float64)
    sd = S.std(1, keepdims=True)
    return (S - S.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1.0)


def top5_score(S: np.ndarray, t: np.ndarray) -> np.ndarray:
    r = (S > S[np.arange(len(t)), t][:, None]).sum(1) + 1
    return np.where(r <= 5, np.exp(-(r - 1.0)), 0.0)


def _unit(V: np.ndarray) -> np.ndarray:
    V = np.asarray(V, dtype=np.float32)
    return V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)


def style_inputs(model: dict, X: np.ndarray) -> np.ndarray:
    """風格原始特徵（r09＋k02 接在一起）-> 用風格模型的標準化（只取 use 欄），截在 ±6。"""
    X = np.asarray(X, dtype=np.float64)
    Xc = np.where(np.isfinite(X), X, model["fill"])[:, model["use"]]
    return ((Xc - model["mu"]) / model["sd"]).clip(-6, 6).astype(np.float32)


def meta_inputs(lengths: np.ndarray, X_r09: np.ndarray, names: list[str]) -> np.ndarray:
    """[log 手數 - 5.3、執黑 - 0.5、讓子]；執黑與讓子取 r09 特徵的 black、hd1 欄。"""
    names = list(names)
    black = np.asarray(X_r09[:, names.index("black")], dtype=np.float32)
    hd1 = np.asarray(X_r09[:, names.index("hd1")], dtype=np.float32)
    L = np.maximum(np.asarray(lengths, dtype=np.float32), 1.0)
    return np.stack([np.log(L) - 5.3, black - 0.5, hd1], 1).astype(np.float32)


# ---------------------------------------------------------------------------
# 模型

def build_net(d_s: int, d_e: int, d_c: int, h: int = SET_HID, drop: float = SET_DROP):
    torch, nn, F = _torch()

    class SetNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.ws = nn.Linear(d_s, h)
            self.we = nn.Linear(d_e, h)
            self.wc = nn.Linear(d_c, h)
            self.wm = nn.Linear(3, h)
            self.norm = nn.LayerNorm(h)
            self.mlp = nn.Sequential(nn.GELU(), nn.Dropout(drop), nn.Linear(h, h))
            self.drop = nn.Dropout(drop)
            self.logit_scale = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32))

        def game(self, s, e, c, m):
            x = self.ws(self.drop(s)) + self.we(self.drop(e)) + self.wc(self.drop(c)) + self.wm(m)
            x = self.norm(x)
            return x + self.mlp(x)

        def sets(self, s, e, c, m, seg, n_sets: int):
            """每盤屬於第 seg 組 -> (n_sets, h) 已正規化（組內平均）。"""
            g = self.game(s, e, c, m)
            num = torch.zeros(n_sets, g.shape[1]).index_add_(0, seg, g)
            den = torch.zeros(n_sets).index_add_(0, seg, torch.ones(g.shape[0]))
            return F.normalize(num / den.clamp(min=1.0)[:, None], dim=-1)

    return SetNet()


def _batch(rows_of: dict, players: np.ndarray, rng, B: int):
    ps = rng.choice(players, size=min(B, len(players)), replace=False)
    q_idx, q_seg, c_idx, c_seg = [], [], [], []
    for k, p in enumerate(ps):
        g = rng.permutation(rows_of[p])
        n = min(int(rng.choice(SET_Q_SIZES)), len(g) - SET_N_CAND)
        c_idx.append(g[:SET_N_CAND]); c_seg.append(np.full(SET_N_CAND, k))
        q_idx.append(g[SET_N_CAND:SET_N_CAND + n]); q_seg.append(np.full(n, k))
    return np.concatenate(q_idx), np.concatenate(q_seg), np.concatenate(c_idx), np.concatenate(c_seg), len(ps)


def _t(feats, idx):
    torch, _, _ = _torch()
    return [torch.from_numpy(np.ascontiguousarray(f[idx])) for f in feats]


def train_one(feats: list[np.ndarray], player: np.ndarray, seed: int, steps: int = SET_STEPS, log=None):
    """feats = [風格, 向量, 盤面, meta]（每盤一列）；回傳 (模型, 驗證最好的分數, 那一步)。"""
    torch, nn, F = _torch()
    player = np.asarray(player)
    ps = np.unique(player)
    rows_of = {p: np.nonzero(player == p)[0] for p in ps}
    ok = np.array([p for p in ps if len(rows_of[p]) >= SET_N_CAND + 1])
    if ok.size < 30:
        raise ValueError(f"至少 {SET_N_CAND + 1} 盤的參考玩家只有 {ok.size} 位，不夠練整組模型")
    rng = np.random.default_rng(100 + 1000 * seed)
    rng.shuffle(ok)
    n_val = max(10, int(SET_VAL_FRAC * len(ok)))
    val, tr = ok[:n_val], ok[n_val:]
    torch.manual_seed(1000 * seed)
    net = build_net(feats[0].shape[1], feats[1].shape[1], feats[2].shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=SET_LR, weight_decay=SET_WD)
    vrng = np.random.default_rng(123)
    vb = [_batch(rows_of, val, vrng, len(val)) for _ in range(8)]
    best, best_state, best_step = -1.0, None, 0
    for step in range(1, steps + 1):
        qi, qs, ci, cs, n = _batch(rows_of, tr, rng, SET_BATCH)
        net.train()
        zq = net.sets(*_t(feats, qi), torch.from_numpy(qs), n)
        zc = net.sets(*_t(feats, ci), torch.from_numpy(cs), n)
        loss = F.cross_entropy(net.logit_scale.exp() * zq @ zc.T, torch.arange(n))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % SET_EVAL_EVERY == 0 or step == steps:
            net.eval()
            with torch.no_grad():
                va = float(np.mean([top5_score((net.sets(*_t(feats, a), torch.from_numpy(b), m)
                                                @ net.sets(*_t(feats, c), torch.from_numpy(d), m).T).numpy(), np.arange(m)).mean()
                                    for a, b, c, d, m in vb]))
            if va > best:
                best, best_step = va, step
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            if log:
                log(f"    種子 {seed} step {step}：loss {loss.item():.3f}，驗證 {va:.4f}")
    net.load_state_dict(best_state)
    net.eval()
    return net, best, best_step


def _fingerprint(feats, player, seeds, steps) -> str:
    h = hashlib.md5()
    for a in list(feats) + [np.asarray(player)]:
        a = np.ascontiguousarray(a)
        h.update(str(a.shape).encode()); h.update(str(a.dtype).encode()); h.update(a.tobytes())
    h.update(json.dumps({"v": SET_VERSION, "seeds": list(seeds), "steps": steps, "b": SET_BATCH, "h": SET_HID,
                         "drop": SET_DROP, "lr": SET_LR, "wd": SET_WD, "val": SET_VAL_FRAC}).encode())
    return h.hexdigest()[:16]


def train_models(feats, player, cache: Path | None = None, seeds=None, steps=None, log=print):
    """練全部種子；有 cache 目錄時存下來，下次同樣的輸入直接讀。回傳模型清單。"""
    torch, _, _ = _torch()
    seeds = tuple(SET_SEEDS if seeds is None else seeds)
    steps = SET_STEPS if steps is None else steps
    path = None
    if cache is not None:
        path = Path(cache) / f"set_models_{_fingerprint(feats, player, seeds, steps)}.pt"
        if path.exists():
            states = torch.load(path, map_location="cpu", weights_only=False)
            nets = []
            for st in states:
                net = build_net(feats[0].shape[1], feats[1].shape[1], feats[2].shape[1])
                net.load_state_dict(st)
                nets.append(net.eval())
            log(f"  整組模型：讀快取 {path.name}（{len(nets)} 個種子）")
            return nets
    nets = []
    for s in seeds:
        net, va, bs = train_one(feats, player, s, steps)
        nets.append(net)
        log(f"  整組模型：種子 {s} 練好（驗證最好 {va:.4f}，第 {bs} 步）")
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        torch.save([n.state_dict() for n in nets], tmp)
        tmp.replace(path)
    return nets


def set_scores(nets, feats_c, feats_q, c_docs, q_docs) -> np.ndarray:
    """S[題, 候選] = Σ_種子 z(餘弦) 再 z 一次。"""
    torch, _, _ = _torch()
    ci = np.concatenate([np.asarray(d, dtype=np.int64) for d in c_docs])
    cseg = np.concatenate([np.full(len(d), k) for k, d in enumerate(c_docs)])
    qi = np.concatenate([np.asarray(d, dtype=np.int64) for d in q_docs])
    qseg = np.concatenate([np.full(len(d), k) for k, d in enumerate(q_docs)])
    tot = np.zeros((len(q_docs), len(c_docs)))
    with torch.no_grad():
        for net in nets:
            zc = net.sets(*_t(feats_c, ci), torch.from_numpy(cseg), len(c_docs))
            zq = net.sets(*_t(feats_q, qi), torch.from_numpy(qseg), len(q_docs))
            tot += zrows((zq @ zc.T).numpy().astype(np.float64))
    return zrows(tot)


# ---------------------------------------------------------------------------
# 讀參考玩家與測試題的輸入

def ref_inputs(style_ref: Path, kata_ref: Path, emb_dir: Path, cnnid_dir: Path, train_offsets: np.ndarray, model: dict):
    """參考玩家每盤的 [風格, 向量, 盤面, meta] 與玩家編號；缺檔或對不上時回傳 (None, 原因)。"""
    emb_ref, cid_ref = Path(emb_dir) / REF_EMB, Path(cnnid_dir) / REF_EMB
    games_path = Path(emb_dir).parent / REF_GAMES
    for p in (kata_ref, emb_ref, cid_ref, games_path):
        if not Path(p).exists():
            return None, f"找不到 {Path(p).parent.name}/{Path(p).name}"
    a, b = np.load(style_ref), np.load(kata_ref)
    if "games" not in a.files:
        return None, f"{Path(style_ref).name} 沒有 games 欄"
    games = np.asarray(a["games"], dtype=np.int64)
    if not np.array_equal(games, np.load(games_path).astype(np.int64)):
        return None, f"{games_path.name} 和 {Path(style_ref).name} 的盤順序不一樣"
    E, C = np.load(emb_ref), np.load(cid_ref)
    if E.shape[0] != games.size or C.shape[0] != games.size:
        return None, f"保留玩家向量 {E.shape[0]} / {C.shape[0]} 盤，參考檔 {games.size} 盤"
    if games.max() + 1 >= len(train_offsets):
        return None, "參考檔的盤號超出訓練集"
    names = [str(n) for n in a["names"]]
    X = np.hstack([a["X"], b["X"]])
    lengths = train_offsets[games + 1] - train_offsets[games]
    feats = [style_inputs(model, X), _unit(E), _unit(C), meta_inputs(lengths, a["X"], names)]
    return (feats, np.asarray(a["player"])), ""


def test_inputs(style_dir: Path, emb_dir: Path, cnnid_dir: Path, kind: str, split: str, games, model: dict):
    """測試題某一包（cand / query）每盤的 [風格, 向量, 盤面, meta]，列 = 打包目錄的盤號。"""
    from src import task1_style as sty
    from src import task1_embed as emb
    X9, names, r9 = sty._read_feats(Path(style_dir), kind, split, games.n, sty.R09)
    XK, _, rk = sty._read_feats(Path(style_dir), kind, split, games.n, sty.KATA)
    if not (np.array_equal(r9, np.arange(games.n)) and np.array_equal(rk, np.arange(games.n))):
        raise SystemExit(f"整組模型需要 {kind}_{split} 每盤都有風格特徵")
    E = np.load(emb.vec_path(emb_dir, kind, split))
    C = np.load(emb.vec_path(cnnid_dir, kind, split))
    if E.shape[0] != games.n or C.shape[0] != games.n:
        raise SystemExit(f"{kind}_{split} 的向量盤數和打包目錄不一樣")
    lengths = np.diff(games.offsets)
    return [style_inputs(model, np.hstack([X9, XK])), _unit(E), _unit(C), meta_inputs(lengths, X9, names)]
