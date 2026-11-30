"""競賽一「同一人判定」模型（v2026-11-06 試驗；v2026-11-12d 起用在新增測試集）：棋譜 → 玩家向量。

fp_v3 用的是手工設計的統計（開局 token、棋形），在 5 盤題剩下的錯誤多半是「兩位候選人開局很像」。
這裡讓模型自己從棋譜學「這盤是誰下的」。11/11 新增測試集（候選 10 盤、題目 1～5 盤）裡手工統計弱很多，
這個模型單獨就比指紋好（保留玩家上 0.53 對 0.43），和指紋、風格訊號相加後 0.47 → 0.71（見下方「正式流程」）：

  輸入：一盤棋的前 128 手（目標玩家的手 0~361、對手的手 362~723，加位置編號），前面放一個 [CLS]
  模型：Transformer（6 層、d=256、8 頭），[CLS] 的輸出投影成 256 維、L2 正規化 = 這盤的向量
  訓練：把訓練集玩家當類別做 CosFace 分類（餘弦 × s、正解類別減 margin），學到的向量同一人會靠近
  使用：一組棋譜的向量 = 各盤向量平均；題目和候選的分數 = 兩者的餘弦相似度

預設用「沒有讓子（HD ≤ 1）、黑白都有」的棋譜訓練（v2026-11-12：11/11 新增測試集黑白混合）；
--colors black 只用目標玩家執黑的棋譜（原測試集只有黑棋）。
--exclude-players 指定的玩家（驗證用）完全不進訓練。

    # 正式用的 emb_t2_r02（A100 約 55 分鐘、L4 約 3.6 小時；每 2,000 步存檔，中斷後再跑同一行會續訓）
    python -m src.task1_embed train --data /content/data/train --out .../checkpoints_task1/emb_t2_r02 \\
        --exclude-players .../task1_embed/r09_holdout_players.npy --colors both --steps 24000 --max-hours 8
    python -m src.task1_embed embed-tests --proj .../AICUP2026_Go          # 新增測試集 4 個打包目錄的向量
    python -m src.task1_embed embed --ckpt .../last.pt --data <打包目錄> --out emb.npy [--games idx.npy]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.go_board import STRIDE  # noqa: E402

L_MOVES = 128
CLS, PAD = 2 * STRIDE, 2 * STRIDE + 1
VOCAB = 2 * STRIDE + 2


def load_pack(root: Path):
    root = Path(root)
    mv = np.load(root / "moves.npy", mmap_mode="r")
    off = np.load(root / "offsets.npy")
    tc = np.load(root / "target_color.npy")
    return mv, off, tc


def tokens_for(mv, off, tc, games: np.ndarray, L: int = L_MOVES) -> np.ndarray:
    """(n, L+1) int16：第 0 個是 [CLS]，接著前 L 手；目標玩家的手 = 座標，對手的手 = 座標 + 362，不足補 PAD。"""
    games = np.asarray(games, dtype=np.int64)
    out = np.full((games.size, L + 1), PAD, np.int16)
    out[:, 0] = CLS
    for i, g in enumerate(games):
        m = np.asarray(mv[off[g]:min(off[g + 1], off[g] + L)]).astype(np.int64)
        col = m // STRIDE + 1
        xy = m % STRIDE
        t = int(tc[g]) if int(tc[g]) > 0 else 1
        out[i, 1:1 + m.size] = xy + STRIDE * (col != t)
    return out


def _torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    return torch, nn, F


def build_model(d: int = 256, layers: int = 6, heads: int = 8, ff: int = 1024, dim: int = 256,
                dropout: float = 0.1, L: int = L_MOVES):
    torch, nn, F = _torch()

    class Embedder(nn.Module):
        def __init__(self):
            super().__init__()
            self.tok = nn.Embedding(VOCAB, d)
            self.pos = nn.Embedding(L + 1, d)
            layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True,
                                               activation="gelu")
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)
            self.proj = nn.Linear(d, dim)

        def forward(self, x):
            pad = x == PAD
            h = self.tok(x) + self.pos(torch.arange(x.shape[1], device=x.device))[None]
            h = self.enc(h, src_key_padding_mask=pad)
            return F.normalize(self.proj(self.norm(h[:, 0])).float(), dim=-1)

    return Embedder()


def cosface_logits(emb, W, labels, s: float = 30.0, m: float = 0.2):
    torch, nn, F = _torch()
    cos = emb @ F.normalize(W, dim=-1).T
    return s * (cos - m * F.one_hot(labels, W.shape[0]).to(cos.dtype))


def training_set(data: Path, exclude: np.ndarray | None, min_games: int = 10, colors: str = "both"):
    """回傳 (棋譜索引, 類別)：HD ≤ 1、不在 exclude、該玩家至少 min_games 盤；colors="black" 時只取目標玩家執黑。"""
    data = Path(data)
    sid = np.load(data / "set_id.npy")
    tc = np.load(data / "target_color.npy")
    ok = (sid >= 0) & ((tc == 1) if colors == "black" else (tc > 0))
    if (data / "hd.npy").exists():
        ok &= np.load(data / "hd.npy") <= 1
    if exclude is not None and len(exclude):
        ok &= ~np.isin(sid, exclude)
    cnt = np.bincount(sid[ok], minlength=int(sid.max()) + 1)
    ok &= cnt[np.clip(sid, 0, None)] >= min_games
    games = np.nonzero(ok)[0]
    uniq, lab = np.unique(sid[games], return_inverse=True)
    return games, lab.astype(np.int64), uniq


def cmd_train(a) -> None:
    torch, nn, F = _torch()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    exclude = np.load(a.exclude_players) if a.exclude_players else None
    games, labels, players = training_set(a.data, exclude, a.min_games, a.colors)
    mv, off, tc = load_pack(a.data)
    t0 = time.time()
    tok = torch.from_numpy(tokens_for(mv, off, tc, games, a.L).astype(np.int64))
    lab = torch.from_numpy(labels)
    print(f"訓練：{games.size} 盤、{players.size} 位玩家（排除 {0 if exclude is None else len(exclude)} 位）"
          f"，token 化 {time.time() - t0:.0f}s", flush=True)
    tok, lab = tok.to(dev), lab.to(dev)
    torch.manual_seed(a.seed)
    model = build_model(a.d, a.layers, a.heads, a.ff, a.dim, a.dropout, a.L).to(dev)
    W = nn.Parameter(torch.randn(players.size, a.dim, device=dev) * 0.01)
    opt = torch.optim.AdamW([{"params": model.parameters()}, {"params": [W], "weight_decay": 0.0}],
                            lr=a.lr, weight_decay=a.wd)
    step = 0
    ck = out / "last.pt"
    if ck.exists():
        st = torch.load(ck, map_location=dev)
        model.load_state_dict(st["model"]); W.data.copy_(st["W"]); opt.load_state_dict(st["opt"]); step = st["step"]
        print(f"從 step {step} 續訓", flush=True)
    cfg = {k: v for k, v in vars(a).items() if k != "func"}
    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in cfg.items()}
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    np.save(out / "players.npy", players)
    use_amp = dev.type == "cuda"
    g = torch.Generator(device=dev); g.manual_seed(a.seed + step)
    t_start = time.time()
    while step < a.steps:
        lr = a.lr * min(1.0, (step + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / a.steps)))
        for pg in opt.param_groups:
            pg["lr"] = lr
        idx = torch.randint(0, tok.shape[0], (a.batch,), device=dev, generator=g)
        x = tok[idx].clone()
        if a.trunc > 0:          # 隨機截短：有一半的樣本只看前 32~L 手，避免只背某一手
            keep = torch.randint(32, a.L + 1, (a.batch,), device=dev, generator=g)
            cut = torch.rand(a.batch, device=dev, generator=g) < a.trunc
            pos = torch.arange(a.L + 1, device=dev)[None]
            x[(pos > keep[:, None]) & cut[:, None]] = PAD
        if a.mask > 0:           # 隨機遮掉少數手
            mk = (torch.rand(x.shape, device=dev, generator=g) < a.mask)
            mk[:, 0] = False
            x[mk & (x != PAD)] = PAD
        y = lab[idx]
        model.train()
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
            e = model(x)
        logits = cosface_logits(e, W, y, a.s, a.m)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + [W], 2.0)
        opt.step()
        step += 1
        if step % a.log_every == 0:          # 只在記錄時同步 GPU，其餘步驟不拖慢
            acc = (logits.argmax(1) == y).float().mean().item()
            print(f"step {step} | loss {loss.item():.3f} | 本批 acc {acc:.3f} | lr {lr:.2e} | "
                  f"{(time.time() - t_start) / 60:.1f} 分", flush=True)
        done = step >= a.steps or (time.time() - t_start) / 3600 > a.max_hours
        if step % a.save_every == 0 or done:
            tmp = out / "last.pt.tmp"
            torch.save({"model": model.state_dict(), "W": W.data, "opt": opt.state_dict(), "step": step,
                        "cfg": cfg}, tmp)
            os.replace(tmp, ck)
        if done:
            break
    print(f"訓練結束：step {step}", flush=True)


def load_embedder(ckpt: Path, dev=None):
    torch, nn, F = _torch()
    dev = dev or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st = torch.load(ckpt, map_location=dev)
    c = st["cfg"]
    model = build_model(c["d"], c["layers"], c["heads"], c["ff"], c["dim"], c["dropout"], c["L"]).to(dev)
    model.load_state_dict(st["model"])
    model.eval()
    return model, c, dev


def embed_games(model, c, dev, mv, off, tc, games, batch: int = 2048) -> np.ndarray:
    torch, nn, F = _torch()
    out = []
    with torch.no_grad():
        for i in range(0, len(games), batch):
            x = torch.from_numpy(tokens_for(mv, off, tc, games[i:i + batch], c["L"]).astype(np.int64)).to(dev)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                e = model(x)
            out.append(e.float().cpu().numpy().astype(np.float16))
    return np.concatenate(out) if out else np.zeros((0, c["dim"]), np.float16)


def cmd_embed(a) -> None:
    model, c, dev = load_embedder(a.ckpt)
    mv, off, tc = load_pack(a.data)
    games = np.load(a.games) if a.games else np.arange(off.size - 1)
    t0 = time.time()
    E = embed_games(model, c, dev, mv, off, tc, games)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.save(a.out, E)
    print(f"{a.data} -> {a.out}：{E.shape}，{time.time() - t0:.0f}s", flush=True)


def doc_vectors(E: np.ndarray, docs) -> np.ndarray:
    V = np.stack([E[np.asarray(d, dtype=np.int64)].astype(np.float64).mean(0) for d in docs])
    return V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)


def embed_scores(E_c: np.ndarray, E_q: np.ndarray, c_docs, q_docs) -> np.ndarray:
    """題目 x 候選 的餘弦相似度（各自先把每盤向量平均）。試過「逐盤餘弦再平均」「候選取最像的 3 盤」，都比較差。"""
    return doc_vectors(E_q, q_docs) @ doc_vectors(E_c, c_docs).T


# ---------------------------------------------------------------------------
# 正式流程（v2026-11-12d）：新增測試集的向量訊號
#
# 正式用的模型 = emb_t2_r02：黑白都用、24,000 步，訓練時排除競賽二 r09 的 794 位保留玩家，
# 所以在那 794 位身上 fp、風格（r09）、向量三種訊號都沒偏差，可以一起挑權重（4 池、三池挑第四池計分）：
#   fp_t2 0.467 -> ＋風格 0.608 -> ＋風格＋向量 0.707（四折都挑到 風格 10、向量 3；附近很平）
#   只有向量、沒有風格時：向量 3 -> 0.597
EMB_RUN = "emb_t2_r02"
EMB_W = 3.0                 # 向量訊號的權重（相對於 z(fp)）
STYLE_W_WITH_EMB = 10.0     # 向量和風格一起用時風格的權重（只有風格時是 task1_style.STYLE_W = 5）
EMB_SPLITS = ("public2", "private2", "public", "private")   # 原測試集（v2026-11-12e）也算：每盤向量很便宜，候選 100 盤全算
V1_EMB_W = 0.5              # 原測試集 5 盤題的向量權重（和 task1_style.V1_STYLE_W 一起用）
EMB_KINDS = ("query", "cand")


def vec_path(emb_dir: Path, kind: str, split: str) -> Path:
    return Path(emb_dir) / f"emb_{kind}_{split}.npy"


def has_vectors(emb_dir: Path, split: str) -> bool:
    return all(vec_path(emb_dir, k, split).exists() for k in EMB_KINDS)


def moves_md5(pack: Path) -> str:
    import hashlib
    return hashlib.md5(np.load(Path(pack) / "moves.npy", mmap_mode="r").tobytes()).hexdigest()


def check_manifest(emb_dir: Path, kind: str, split: str, pack: Path) -> str:
    mf = Path(emb_dir) / "manifest.json"
    if not mf.exists():
        return "（沒有 manifest.json，只核對盤數）"
    want = json.loads(mf.read_text(encoding="utf-8")).get(f"{kind}_{split}")
    got = moves_md5(pack)
    if want and want != got:
        raise SystemExit(f"向量算的是另一份 {kind}_{split} 打包資料（md5 {want[:8]}… ≠ 現在的 {got[:8]}…）："
                         "請重算（python -m src.task1_embed embed-tests）")
    return "（棋譜 md5 和算向量時一致）" if want else "（manifest 沒有這一包，只核對盤數）"


def load_scores(emb_dir: Path, split: str, n_c: int, n_q: int, c_docs, q_docs) -> np.ndarray:
    Ec, Eq = np.load(vec_path(emb_dir, "cand", split)), np.load(vec_path(emb_dir, "query", split))
    if Ec.shape[0] != n_c or Eq.shape[0] != n_q:
        raise SystemExit(f"{Path(emb_dir).name} 的向量有 {Ec.shape[0]} / {Eq.shape[0]} 盤，打包目錄有 {n_c} / {n_q} 盤："
                         "向量和棋譜對不上，請重算（python -m src.task1_embed embed-tests）")
    return embed_scores(Ec, Eq, c_docs, q_docs)


def cmd_embed_tests(a) -> None:
    """對新增測試集的 4 個打包目錄算每盤向量，存到 <out-dir>/emb_<kind>_<split>.npy 與 manifest.json。已算過就跳過。"""
    proj = Path(a.proj)
    out = Path(a.out_dir) if a.out_dir else proj / "task1_embed" / "t2r02"
    ckpt = Path(a.ckpt) if a.ckpt else proj / "checkpoints_task1" / EMB_RUN / "last.pt"
    if not ckpt.exists():
        raise SystemExit(f"找不到 {ckpt}（同一人判定模型；訓練指令見 README 的 v2026-11-12d 一節）")
    out.mkdir(parents=True, exist_ok=True)
    mf = out / "manifest.json"
    manifest = json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else {}
    model = None
    for split in EMB_SPLITS:
        for kind in EMB_KINDS:
            pack = proj / "packed" / f"task1_{kind}_{split}"
            if not (pack / "offsets.npy").exists():
                print(f"沒有 {pack.name}（還沒打包這份測試資料），跳過")
                continue
            n = int(np.load(pack / "offsets.npy").size - 1)
            h, tag, dst = moves_md5(pack), f"{kind}_{split}", vec_path(out, kind, split)
            if dst.exists() and np.load(dst, mmap_mode="r").shape[0] == n and manifest.get(tag) == h:
                print(f"{dst.name} 已存在，跳過", flush=True)
                continue
            if model is None:
                model, c, dev = load_embedder(ckpt)
            mv, off, tc = load_pack(pack)
            E = embed_games(model, c, dev, mv, off, tc, np.arange(n))
            np.save(dst, E)
            manifest[tag] = h
            manifest["ckpt"] = ckpt.parent.name
            mf.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
            print(f"{dst.name}：{E.shape}", flush=True)
    print("向量全部完成 ->", out)


def main(argv=None):
    ap = argparse.ArgumentParser(description="競賽一：同一人判定模型（棋譜 -> 玩家向量）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True, type=Path)
    t.add_argument("--out", required=True, type=Path)
    t.add_argument("--exclude-players", type=Path, default=None)
    t.add_argument("--min-games", type=int, default=10)
    t.add_argument("--colors", choices=("both", "black"), default="both",
                   help="both：黑白都用（新增測試集）；black：只用目標玩家執黑")
    t.add_argument("--steps", type=int, default=24000)
    t.add_argument("--batch", type=int, default=1024)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--wd", type=float, default=0.05)
    t.add_argument("--warmup", type=int, default=1000)
    t.add_argument("--d", type=int, default=256)
    t.add_argument("--layers", type=int, default=6)
    t.add_argument("--heads", type=int, default=8)
    t.add_argument("--ff", type=int, default=1024)
    t.add_argument("--dim", type=int, default=256)
    t.add_argument("--dropout", type=float, default=0.1)
    t.add_argument("--L", type=int, default=L_MOVES)
    t.add_argument("--s", type=float, default=30.0)
    t.add_argument("--m", type=float, default=0.2)
    t.add_argument("--trunc", type=float, default=0.5)
    t.add_argument("--mask", type=float, default=0.05)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--log-every", type=int, default=200)
    t.add_argument("--save-every", type=int, default=2000)
    t.add_argument("--max-hours", type=float, default=2.0)
    e = sub.add_parser("embed")
    e.add_argument("--ckpt", required=True, type=Path)
    e.add_argument("--data", required=True, type=Path)
    e.add_argument("--out", required=True, type=Path)
    e.add_argument("--games", type=Path, default=None, help="只算這些盤（.npy 索引）")
    et = sub.add_parser("embed-tests", help="對新增測試集的打包目錄算每盤向量（GPU 幾秒；CPU 也跑得動）")
    et.add_argument("--proj", required=True, type=Path, help="Drive 上的 AICUP2026_Go")
    et.add_argument("--ckpt", type=Path, default=None, help=f"預設 <proj>/checkpoints_task1/{EMB_RUN}/last.pt")
    et.add_argument("--out-dir", type=Path, default=None, help="預設 <proj>/task1_embed/t2r02")
    a = ap.parse_args(argv)
    {"train": cmd_train, "embed": cmd_embed, "embed-tests": cmd_embed_tests}[a.cmd](a)


if __name__ == "__main__":
    main()
