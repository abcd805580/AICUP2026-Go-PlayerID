"""競賽一「個人化落子模型」訊號（v2026-11-19）：哪一位候選的習慣，最能預測題目這幾盤每一手實際下的位置。

為什麼：其他訊號都是「每盤先壓成一個摘要（向量、統計量），再比相似度」，壓的時候丟掉的是
「在這個局面、這幾個選項裡，他挑了哪一手」。這裡在同一個局面比：候選 c 的偏好，能不能把實際那一手預測得比一般人更好
（Maia individual 的想法：McIlroy-Young et al., KDD 2022；這裡不微調網路，只替每位候選擬一個小向量）。

做法（網路完全不訓練；只用候選身分，不用題目、不用答案）
  * 競賽二的 r09（每個等級一張落點機率）看「下這手之前」的盤面；一般人的落點分布 b = 10 個等級的平均（混合）。
  * 每一手的選項 = 實際那一手 + 一般人分布的前 16 名（共 17 個）；每個選項的特徵 φ（34 維）=
      r09 主幹在那一格的 192 維 → PCA 24 維（白化；用 r09 保留玩家每 25 盤取 1 盤估）＋ 10 個等級在那一格的 log 機率減掉一般人的
  * 每位候選一個偏好向量 z_c：P_c(選 j) ∝ exp(b_j + φ_j·z_c)（選擇模型，凸的），用他自己的棋每一手擬；
    L2 強度在 LAMS 裡挑：每位候選留最後 2 盤當驗證（只用候選的棋）。
  * 分數 PM[q, c] = Σ 題目每一手 [log P_c(實際那手) − log P_一般人(實際那手)]，每題 z 分數。
v2026-11-19b 起選項特徵改成在訓練玩家身上學（kpers2_r01）：[主幹那一格 192 維, 10 等級 log 機率差] → LayerNorm → MLP → 64 維，
  和 6,655 位訓練玩家各自的偏好向量一起練（r09 凍結；排除 794 位保留玩家）；推論時候選的偏好照舊用自己的棋擬。
  候選留 2 盤驗證：每手 log 似然比一般人好 +0.03（PCA）→ +0.11（學出來的）；12 池單獨 0.15 → 0.29。
  把 v2026-11-19 的 3·PM 換成 4·PM2（w 只用原本 4 池挑）：全新 8 池 +0.0104 ± 0.0025、12 池 +0.0093 ± 0.0021。
v2026-11-20 起選項特徵的輸入再加上「盤面認人主幹」（cnnid_r05 的主幹，凍結）在那一格的 192 維（kpers3_r01，394 → 256 → 64）：
  訓練玩家每手比一般人好 +0.122 → +0.137；候選留 2 盤驗證 +0.11 → +0.12；12 池單獨 0.25～0.33 → 0.36～0.43。
  把 v2026-11-19c 的 4·PM2 換成 8·PM3（w 只用原本 4 池挑，WS 的最大值）：全新 8 池 +0.0061 ± 0.0028（2.2 個標準誤）、
  12 池 +0.0072 ± 0.0024；原本 4 池誠實估計 +0.0056 ± 0.0039。
v2026-11-23b 起推論時 8 向對稱平均（--tta 8；網路都不重練）：17 個選項照原方向決定，盤面轉 8 個方向各算 φ、b（選項那一格跟著轉）再平均。
  r09 與 cnnid_r05 訓練時都有隨機轉向，推論卻只看原方向；12 池單獨 0.36～0.43 → 0.42～0.49（每一池都進步）。
  把 8·PM3 換成 6·PM3t（w ∈ {6,…,16} 只用原本 4 池挑）：全新 8 池 +0.0062 ± 0.0025（2.4 個標準誤）、12 池 +0.0061 ± 0.0021；
  同時重挑盤面／整組／判別的權重沒有進步（全新 8 池 −0.0010 ± 0.0017），維持 1／2／2。
模擬（v2026-11-19 的 PCA 版；12 個模擬池，事先定好權重只用原本 4 池挑）：
  加在 v2026-11-16b 上（w=3）：全新 8 池 +0.0136 ± 0.0028；
  加在「cnnid_r04 全換」上（v2026-11-19 的其他部分）：全新 8 池 +0.0095 ± 0.0025、12 池 +0.0089 ± 0.0020；
  合起來對 v2026-11-16b：全新 8 池 0.7592 → 0.7885（+0.0293 ± 0.0033）。

用法（Colab GPU，在程式碼資料夾）：
  python -m src.task1_kpers tests --proj <PROJ> --r09 <r09 last.pt> --data /content/data/train \
      --games <PROJ>/task1_embed/r09_holdout_games.npy --head <PROJ>/checkpoints_task1/kpers3_r01/last.pt \
      --id-ckpt <PROJ>/checkpoints_task1/cnnid_r05/last.pt --out-dir <PROJ>/task1_kpers/kpers3_r01
      [--tta 8]（v2026-11-23b 起 notebook 用 8 向，out-dir 是 <PROJ>/task1_kpers/kpers3_r01_tta）
  → <out-dir>/pm_<split>.npy（題目 × 候選，已每題 z 分數）、manifest.json（兩個打包目錄的棋譜 md5、tta）；
    不給 --head 就是 v2026-11-19 的 PCA 版（另存 pca.npz）；kpers2_r01（v2026-11-19b）不給 --id-ckpt。
predict 加 --kpers-dir <out-dir>：新增測試集在全部訊號都有時再加 KPERS_W·PM。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

KPERS_RUN = "kpers3_r01"
KPERS_W_ID = 8.0        # 學出來的選項特徵＋盤面認人主幹（kpers3_r01，v2026-11-20；manifest 有 "id"）
KPERS_W = 4.0           # 學出來的選項特徵（kpers2_r01，v2026-11-19b）
KPERS_W_PCA = 3.0       # PCA 版（kpers_r01，v2026-11-19）；manifest 沒寫 phi 的舊目錄也照這個
KPERS_W_ID_TTA = 6.0    # 同 kpers3_r01、推論 8 向對稱平均（v2026-11-23b；manifest 的 tta > 1；w 只用原本 4 池挑）
KPERS_TTA = 8           # notebook 傳給 tests 的 --tta（指令預設仍是 1 = 只看原方向）
HEAD_HID = 256
K_ALT = 16
D_PCA = 24
PCA_EVERY = 25
LAMS = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
N_VAL = 2
SPLITS = ("public2", "private2")
KINDS = ("cand", "query")


def _torch():
    import torch
    import torch.nn.functional as F
    return torch, F


def zrows(S: np.ndarray) -> np.ndarray:
    S = np.asarray(S, dtype=np.float64)
    sd = S.std(1, keepdims=True)
    return (S - S.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1.0)


class Head:
    """學出來的選項特徵（kpers2）：[主幹 C 維, 10 等級 log 機率差] → LayerNorm → Linear(C+10, 256) → GELU → Linear(256, d)。"""

    @staticmethod
    def build(c_in: int, d: int, hid: int = HEAD_HID):
        import torch.nn as nn
        m = nn.Module()
        m.net = nn.Sequential(nn.LayerNorm(c_in), nn.Linear(c_in, hid), nn.GELU(), nn.Linear(hid, d))
        return m

    @staticmethod
    def load(path: Path, dev):
        torch, _ = _torch()
        st = torch.load(Path(path), map_location=dev, weights_only=False)
        m = Head.build(int(st["c_in"]), int(st["d"])).to(dev)
        m.load_state_dict(st["head"])
        m.eval()
        return m, int(st.get("step", -1))


class Featurizer:
    """r09 → 每一手 17 個選項的 (b, φ)。id_ckpt（cnnid 的 last.pt）有給時，選項那一格的特徵 = [r09 主幹, 認人主幹]。"""

    def __init__(self, r09: Path, device=None, workers: int = 4, chunk: int = 2048, id_ckpt: Path | None = None):
        torch, _ = _torch()
        from src.task1_cnnid import _backbone
        self.dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net, tr = _backbone(Path(r09), self.dev)
        self.net.eval()
        self.min_ply = int(tr.get("min_ply", 10))
        self.workers, self.chunk = workers, chunk
        self.idn = None
        if id_ckpt is not None:     # cnnid 的主幹（從 r09 微調）：只取 backbone.*，放進同形狀的網路
            self.idn, _ = _backbone(Path(r09), self.dev)
            st = torch.load(id_ckpt, map_location="cpu", weights_only=False)
            sd = {k[len("backbone."):]: v for k, v in st["model"].items() if k.startswith("backbone.")}
            self.idn.load_state_dict(sd, strict=True)
            self.idn.eval()
            for q in self.idn.parameters():
                q.requires_grad_(False)

    @property
    def c_in(self) -> int:
        """選項那一格特徵的維度（不含 10 個等級）。"""
        c = int(self.net.stem[0].out_channels)
        return 2 * c if self.idn is not None else c

    def core(self, x):
        torch, F = _torch()
        from src.rank_model import EMPTY_PLANE, MOVE_PLANE
        with torch.no_grad():
            idx = x[:, MOVE_PLANE].flatten(1).argmax(1)
            x_in = x.clone()
            x_in[:, MOVE_PLANE] = 0
            amp = self.dev.type == "cuda"
            with torch.autocast(device_type=self.dev.type, dtype=torch.bfloat16, enabled=amp):
                h = self.net.trunk(self.net.stem(x_in))
                pol = self.net.policy(h)
                h2 = self.idn.trunk(self.idn.stem(x_in)) if self.idn is not None else None
            h = (h.float() if h2 is None else torch.cat([h.float(), h2.float()], 1)).flatten(2)
            empty = x[:, EMPTY_PLANE].flatten(1) > 0.5
            lp = F.log_softmax(pol.float().flatten(2).masked_fill(~empty[:, None, :], -1e9), -1)
            lb = (torch.logsumexp(lp, 1) - math.log(lp.shape[1])).masked_fill(~empty, -1e9)
            k = min(K_ALT, lb.shape[1] - 1)
            top = lb.scatter(1, idx[:, None], -1e9).topk(k, 1).indices
            A = torch.cat([idx[:, None], top], 1)
            hA = h.gather(2, A[:, None, :].expand(-1, h.shape[1], -1)).transpose(1, 2)
            lpA = lp.gather(2, A[:, None, :].expand(-1, lp.shape[1], -1)).transpose(1, 2)
            lbA = lb.gather(1, A)
        return hA, lpA, lbA

    def _maps(self, xs):
        """（已拿掉「這一手」的）盤面 → 選項那一格的特徵圖 h (N, C, 361)、10 等級 log 機率 lp (N, 10, 361)、一般人 lb (N, 361)；
        和 core 裡的算法相同。"""
        torch, F = _torch()
        from src.rank_model import EMPTY_PLANE
        amp = self.dev.type == "cuda"
        with torch.autocast(device_type=self.dev.type, dtype=torch.bfloat16, enabled=amp):
            h = self.net.trunk(self.net.stem(xs))
            pol = self.net.policy(h)
            h2 = self.idn.trunk(self.idn.stem(xs)) if self.idn is not None else None
        h = (h.float() if h2 is None else torch.cat([h.float(), h2.float()], 1)).flatten(2)
        empty = xs[:, EMPTY_PLANE].flatten(1) > 0.5
        lp = F.log_softmax(pol.float().flatten(2).masked_fill(~empty[:, None, :], -1e9), -1)
        lb = (torch.logsumexp(lp, 1) - math.log(lp.shape[1])).masked_fill(~empty, -1e9)
        return h, lp, lb

    def _perm(self, s: int, n: int):
        """perm[原本的格] = 轉 s 之後的格（s 和 task1_cnnid._sym_t／packed_dataset.apply_symmetry 相同）。"""
        torch, _ = _torch()
        from src.task1_cnnid import _sym_t
        cache = self.__dict__.setdefault("_perms", {})
        if (s, n) not in cache:
            side = int(round(math.sqrt(n)))
            g = _sym_t(torch.arange(n, device=self.dev).view(1, 1, side, side), s).flatten()   # g[轉之後] = 原本
            p = torch.empty_like(g)
            p[g] = torch.arange(n, device=self.dev)
            cache[(s, n)] = p
        return cache[(s, n)]

    def core_syms(self, x, syms: int):
        """v2026-11-23b：17 個選項和 core 相同（原方向決定），盤面再轉 syms 個方向各算一次；
        依序產生每個方向的 (hA, lpA, lbA)，選項那一格跟著轉（同一個交叉點）。syms = 1 就只有原方向，結果和 core 相同。"""
        torch, _ = _torch()
        from src.rank_model import MOVE_PLANE
        from src.task1_cnnid import _sym_t
        with torch.no_grad():
            idx = x[:, MOVE_PLANE].flatten(1).argmax(1)
            x_in = x.clone()
            x_in[:, MOVE_PLANE] = 0
            A = None
            for s in range(syms):
                xs = x_in if s == 0 else _sym_t(x_in, s).contiguous(memory_format=torch.channels_last)
                h, lp, lb = self._maps(xs)
                if A is None:
                    k = min(K_ALT, lb.shape[1] - 1)
                    top = lb.scatter(1, idx[:, None], -1e9).topk(k, 1).indices
                    A = torch.cat([idx[:, None], top], 1)
                As = A if s == 0 else self._perm(s, lb.shape[1])[A]
                hA = h.gather(2, As[:, None, :].expand(-1, h.shape[1], -1)).transpose(1, 2)
                lpA = lp.gather(2, As[:, None, :].expand(-1, lp.shape[1], -1)).transpose(1, 2)
                lbA = lb.gather(1, As)
                del h, lp, lb
                yield hA, lpA, lbA

    def batches(self, data: Path, games: np.ndarray):
        torch, _ = _torch()
        from torch.utils.data import DataLoader
        from src.packed_dataset import collate_varlen
        from src.task1_cnnid import _dataset
        ds = _dataset(Path(data), np.asarray(games, dtype=np.int64), 0, False, self.min_ply, "none")
        ds.k = 0
        ld = DataLoader(ds, batch_size=64, shuffle=False, num_workers=self.workers, collate_fn=collate_varlen,
                        pin_memory=self.dev.type == "cuda")
        for planes, lens, _, g in ld:
            gid = np.repeat(g.numpy(), lens.numpy())
            for a0 in range(0, planes.shape[0], self.chunk):
                x = planes[a0:a0 + self.chunk].to(self.dev, non_blocking=True).float().contiguous(
                    memory_format=torch.channels_last)
                yield x, gid[a0:a0 + self.chunk]

    def fit_pca(self, data: Path, games: np.ndarray):
        torch, _ = _torch()
        n, s1, s2 = 0, None, None
        for x, _ in self.batches(data, np.asarray(games)[::PCA_EVERY].copy()):
            hA, _, lbA = self.core(x)
            v = hA[lbA > -1e8].double()
            s1 = v.sum(0) if s1 is None else s1 + v.sum(0)
            s2 = v.T @ v if s2 is None else s2 + v.T @ v
            n += v.shape[0]
        mu = s1 / n
        cov = s2 / n - mu[:, None] * mu[None, :]
        ev_all = torch.linalg.eigvalsh(cov)
        ev, V = torch.linalg.eigh(cov)
        ev, V = ev.flip(0)[:D_PCA], V.flip(1)[:, :D_PCA]
        P = V / ev.clamp(min=1e-8).sqrt()[None, :]
        return {"mu": mu.float().cpu().numpy(), "P": P.float().cpu().numpy(), "n": n,
                "explained": float(ev.sum() / ev_all.sum())}

    def feats(self, data: Path, games: np.ndarray, pca: dict | None = None, head=None, syms: int = 1):
        """回傳 phi (手數, 17, D) fp16、b (手數, 17) fp16、row (手數,) = games 裡的第幾盤。
        head（Head.load 的模型）有給就用學出來的特徵，否則用 pca（v2026-11-19 的 PCA 24 維＋10 等級）。
        syms > 1（v2026-11-23b）：選項照原方向，盤面轉 syms 個方向各算 φ、b，再平均（8 = D4 全部）；syms = 1 和以前完全相同。"""
        torch, _ = _torch()
        if not 1 <= int(syms) <= 8:
            raise ValueError(f"syms 要在 1～8，收到 {syms}")
        games = np.asarray(games, dtype=np.int64)
        rowmap = np.full(int(games.max()) + 1, -1, np.int64)
        rowmap[games] = np.arange(games.size)
        if head is None:
            mu = torch.from_numpy(pca["mu"]).to(self.dev)
            P = torch.from_numpy(pca["P"]).to(self.dev)
        else:
            want = int(head.net[0].normalized_shape[0])
            if want != self.c_in + 10:
                raise ValueError(f"選項特徵模型要 {want} 維輸入，這個 Featurizer 給 {self.c_in + 10} 維"
                                 "（kpers3 要給 id_ckpt＝cnnid 的 last.pt；kpers2 不給）")
        def phi_b(hA, lpA, lbA):
            ok = lbA > -1e8
            lv = (lpA - lbA[:, :, None]).clamp(-10, 10)
            if head is None:
                phi = torch.cat([(hA - mu) @ P, lv], 2) * ok[:, :, None]
            else:
                with torch.no_grad():
                    phi = head.net(torch.cat([hA, lv], 2)) * ok[:, :, None]
            return phi, lbA.clamp(min=-60.0).masked_fill(~ok, -60.0)

        PH, BB, RW = [], [], []
        for x, gid in self.batches(data, games):
            if syms == 1:
                phi, b = phi_b(*self.core(x))
            else:
                phi = b = None
                for hA, lpA, lbA in self.core_syms(x, int(syms)):
                    p_, b_ = phi_b(hA, lpA, lbA)
                    phi, b = (p_, b_) if phi is None else (phi + p_, b + b_)
                phi, b = phi / syms, b / syms
            PH.append(phi.half().cpu().numpy())
            BB.append(b.half().cpu().numpy())
            RW.append(rowmap[gid].astype(np.int32))
        PH, BB, RW = np.concatenate(PH), np.concatenate(BB), np.concatenate(RW)
        if (RW < 0).any() or (np.diff(RW) < 0).any():
            raise RuntimeError("盤序不對")
        return PH, BB, RW


def fit_Z(phi, b, cid, n_c: int, lam: float, Z0=None, iters: int = 60):
    """目標 = Σ_c（候選 c 每手平均 NLL）+ lam·||Z||²；phi (P,17,D) b (P,17) cid (P,) 都是 torch。"""
    torch, F = _torch()
    dev = phi.device
    cnt = torch.zeros(n_c, device=dev).index_add_(0, cid, torch.ones_like(cid, dtype=torch.float32)).clamp(min=1)
    wts = 1.0 / cnt[cid]
    Z = (Z0.clone() if Z0 is not None else torch.zeros(n_c, phi.shape[2], device=dev)).requires_grad_(True)
    opt = torch.optim.LBFGS([Z], lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        lg = b + torch.einsum("pkd,pd->pk", phi, Z[cid])
        loss = (-(F.log_softmax(lg, 1)[:, 0]) * wts).sum() + lam * (Z ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return Z.detach()


def _nll(phi, b, cid, n_c: int, Z):
    torch, F = _torch()
    with torch.no_grad():
        nll = -(F.log_softmax(b + torch.einsum("pkd,pd->pk", phi, Z[cid]), 1)[:, 0])
        s = torch.zeros(n_c, device=phi.device).index_add_(0, cid, nll)
        c = torch.zeros(n_c, device=phi.device).index_add_(0, cid, torch.ones_like(nll))
    return float(s.sum() / c.sum().clamp(min=1))


def _gather(PH, BB, off, docs, dev):
    torch, _ = _torch()
    pos, ids = [], []
    for k, d in enumerate(docs):
        p = np.concatenate([np.arange(off[r], off[r + 1]) for r in d]) if len(d) else np.zeros(0, np.int64)
        pos.append(p)
        ids.append(np.full(p.size, k))
    pos, ids = np.concatenate(pos), np.concatenate(ids)
    o = np.argsort(pos, kind="stable")
    pos, ids = pos[o], ids[o]
    return (torch.from_numpy(np.asarray(PH[pos], np.float32)).to(dev),
            torch.from_numpy(np.asarray(BB[pos], np.float32)).to(dev), torch.from_numpy(ids).to(dev))


def pm_scores(c_feats, q_feats, c_docs, q_docs, device=None, lams=LAMS, verbose=True):
    """c_feats / q_feats = (phi, b, row)（row = 那一包的第幾盤，遞增）；c_docs / q_docs = 每位候選／每題的盤號。
    回傳 (PM 題目×候選、已每題 z 分數, 挑到的 λ, 各 λ 的驗證增益)。"""
    torch, F = _torch()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    PHc, BBc, RWc = c_feats
    PHq, BBq, RWq = q_feats
    offc = np.searchsorted(RWc, np.arange(int(max(max(int(d.max()) for d in c_docs if len(d)), RWc.max())) + 2))
    offq = np.searchsorted(RWq, np.arange(int(max(max(int(d.max()) for d in q_docs if len(d)), RWq.max())) + 2))
    n_c, D = len(c_docs), PHc.shape[2]
    tr_docs = [d[:-N_VAL] if len(d) > 2 * N_VAL else d for d in c_docs]
    va_docs = [d[-N_VAL:] if len(d) > 2 * N_VAL else d[:0] for d in c_docs]
    ph, b, cid = _gather(PHc, BBc, offc, tr_docs, dev)
    phv, bv, cidv = _gather(PHc, BBc, offc, va_docs, dev)
    base = _nll(phv, bv, cidv, n_c, torch.zeros(n_c, D, device=dev))
    best, Zw, gains = None, None, {}
    for lam in sorted(lams, reverse=True):
        Zw = fit_Z(ph, b, cid, n_c, lam, Zw)
        v = _nll(phv, bv, cidv, n_c, Zw)
        gains[lam] = base - v
        if best is None or v < best[1]:
            best = (lam, v)
    del ph, b, cid, phv, bv, cidv
    lam = best[0]
    ph, b, cid = _gather(PHc, BBc, offc, c_docs, dev)
    Z = fit_Z(ph, b, cid, n_c, lam, iters=100)
    del ph, b, cid
    S = torch.zeros(len(q_docs), n_c, device=dev)
    ph, b, iq = _gather(PHq, BBq, offq, q_docs, dev)
    for a0 in range(0, iq.numel(), 4096):
        p_, b_, i_ = ph[a0:a0 + 4096], b[a0:a0 + 4096], iq[a0:a0 + 4096]
        lg = b_[:, :, None] + torch.einsum("pkd,cd->pkc", p_, Z)
        S.index_add_(0, i_, F.log_softmax(lg, 1)[:, 0, :] - F.log_softmax(b_, 1)[:, 0][:, None])
    if verbose:
        print(f"    λ={lam}（候選留最後 {N_VAL} 盤驗證：每手 log 似然比一般人好 "
              + "、".join(f"{l_}:{gains[l_]:+.4f}" for l_ in lams) + "）", flush=True)
    return zrows(S.cpu().numpy()), lam, gains


# ------------------------------------------------------------------------------------------------ 檔案
def pm_path(kdir: Path, split: str) -> Path:
    return Path(kdir) / f"pm_{split}.npy"


def has_pm(kdir: Path | None, split: str) -> bool:
    return kdir is not None and pm_path(kdir, split).exists() and (Path(kdir) / "manifest.json").exists()


def load_pm(kdir: Path, split: str, cand_pack: Path, query_pack: Path, n_q: int, n_c: int):
    """回傳 (PM, 說明, 權重)；權重依目錄的選項特徵（manifest 的 phi：pca → KPERS_W_PCA；
    有 "id"（選項特徵加盤面認人主幹）→ KPERS_W_ID；其他 → KPERS_W）。
    棋譜 md5 或形狀和算的時候不同就回傳 (None, 原因, 0)。"""
    from src.task1_embed import moves_md5
    full = json.loads((Path(kdir) / "manifest.json").read_text(encoding="utf-8"))
    man = full.get(split, {})
    if man.get("cand") != moves_md5(Path(cand_pack)) or man.get("query") != moves_md5(Path(query_pack)):
        return None, "棋譜 md5 和算的時候不同", 0.0
    S = np.load(pm_path(kdir, split))
    if S.shape != (n_q, n_c):
        return None, f"形狀 {S.shape} ≠ {(n_q, n_c)}", 0.0
    phi = full.get("phi", "pca")
    tta = int(full.get("tta", 1))
    w = KPERS_W_PCA if phi == "pca" else (KPERS_W_ID_TTA if tta > 1 else KPERS_W_ID) if full.get("id") else KPERS_W
    idn = f"＋認人主幹 {full['id']}" if full.get("id") else ""
    tn = f"，{tta} 向對稱平均" if tta > 1 else ""
    return S.astype(np.float64), f"（選項特徵 {phi}{idn}{tn}，λ={man.get('lam')}，棋譜 md5 和算的時候一致）", w


def cmd_tests(a) -> None:
    from src.task1_embed import moves_md5
    from src.task1_fingerprint import Games
    from src.task1_submit import _docs_by_set
    proj, out = Path(a.proj), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mf = out / "manifest.json"
    man = json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else {}
    if a.head is None and a.id_ckpt is not None:
        raise SystemExit("--id-ckpt 只能和 --head（kpers3）一起用")
    if not 1 <= a.tta <= 8:
        raise SystemExit(f"--tta 要在 1～8，收到 {a.tta}")
    if man.get("phi") and a.head is not None and (man.get("phi") != Path(a.head).parent.name
                                                  or man.get("id") != (Path(a.id_ckpt).parent.name if a.id_ckpt else None)
                                                  or int(man.get("tta", 1)) != a.tta):
        man = {}                    # 目錄裡是別的選項特徵（或別的方向數）算的：全部重算
    fz = Featurizer(a.r09, workers=a.workers, id_ckpt=a.id_ckpt)
    pf = out / "pca.npz"
    head = pca = None
    if a.head is not None:
        head, hstep = Head.load(a.head, fz.dev)
        idn = f"＋認人主幹 {Path(a.id_ckpt).parent.name}" if a.id_ckpt else ""
        print(f"選項特徵：學出來的（{Path(a.head).parent.name}，step {hstep}）{idn}", flush=True)
    elif pf.exists():
        z = np.load(pf)
        pca = {k: z[k] for k in z.files}
    else:
        t0 = time.time()
        pca = fz.fit_pca(a.data, np.load(a.games))
        np.savez(pf, **pca)
        print(f"PCA：{pca['n']} 個選項格、前 {D_PCA} 維解釋 {pca['explained']:.3f}（{time.time() - t0:.0f}s）-> {pf}", flush=True)
    for split in SPLITS:
        packs = {k: proj / "packed" / f"task1_{k}_{split}" for k in KINDS}
        if not all((p / "offsets.npy").exists() for p in packs.values()):
            print(f"{split}：沒有打包目錄，跳過", flush=True)
            continue
        h = {k: moves_md5(p) for k, p in packs.items()}
        if pm_path(out, split).exists() and man.get(split, {}).get("cand") == h["cand"] and man[split].get("query") == h["query"]:
            print(f"{split}：已算過，跳過", flush=True)
            continue
        t0 = time.time()
        g = {k: Games(p) for k, p in packs.items()}
        c_keys, c_docs = _docs_by_set(g["cand"])
        q_keys, q_docs = _docs_by_set(g["query"])
        fe = {k: fz.feats(packs[k], np.arange(g[k].n), pca, head, syms=a.tta) for k in KINDS}
        print(f"{split}：{len(q_docs)} 題、{len(c_docs)} 位候選；候選 {fe['cand'][0].shape[0]} 手、題目 {fe['query'][0].shape[0]} 手"
              f"（{time.time() - t0:.0f}s）", flush=True)
        S, lam, gains = pm_scores(fe["cand"], fe["query"], c_docs, q_docs)
        np.save(pm_path(out, split), S.astype(np.float32))
        man[split] = {"cand": h["cand"], "query": h["query"], "lam": lam,
                      "gain": {str(k): float(v) for k, v in gains.items()}, "n_q": len(q_docs), "n_c": len(c_docs)}
        man["r09"] = Path(a.r09).parent.name
        man["phi"] = Path(a.head).parent.name if a.head is not None else "pca"
        if a.id_ckpt is not None:
            man["id"] = Path(a.id_ckpt).parent.name
        else:
            man.pop("id", None)
        man["tta"] = a.tta
        mf.write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"{split}：PM {S.shape} -> {pm_path(out, split).name}（{time.time() - t0:.0f}s）", flush=True)
    print("全部完成 ->", out, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="競賽一：個人化落子模型（r09 + 每位候選一個偏好向量）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tests", help="新增測試集（public2／private2）的 PM 分數")
    t.add_argument("--proj", required=True, type=Path)
    t.add_argument("--r09", required=True, type=Path)
    t.add_argument("--data", required=True, type=Path, help="訓練集打包目錄（估 PCA 用）")
    t.add_argument("--games", required=True, type=Path, help="r09 保留玩家的盤號（估 PCA 用）")
    t.add_argument("--out-dir", required=True, type=Path)
    t.add_argument("--head", type=Path, default=None, help="kpers2／kpers3 的 last.pt（學出來的選項特徵）；不給就用 PCA")
    t.add_argument("--id-ckpt", type=Path, default=None,
                   help="kpers3：選項特徵也看盤面認人主幹（cnnid_r05 的 last.pt）；kpers2 不給")
    t.add_argument("--workers", type=int, default=4)
    t.add_argument("--tta", type=int, default=1,
                   help="選項特徵在幾個對稱方向平均（1 = 只看原方向，和 v2026-11-23 以前相同；v2026-11-23b 的 notebook 傳 KPERS_TTA = 8）")
    a = ap.parse_args(argv)
    if a.cmd == "tests":
        cmd_tests(a)


if __name__ == "__main__":
    main()
