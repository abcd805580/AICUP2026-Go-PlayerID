"""競賽一「看得到盤面」的同一人判定模型（v2026-11-13，試驗）。

為什麼：新增測試集（候選 10 盤、題目 1～5 盤）現在的三個訊號（開局指紋、r09 風格、emb_t2_r02 向量）用線性方式合併已經到頂
（模擬 0.707；r09 主幹特徵直接平均、風格＋向量一起估都沒有再進步，見 README）。emb_t2_r02 只看「落子座標的順序」，
看不到盤面；r09 的主幹看得到盤面，但它是為了判斷棋力練的，直接平均幾乎不帶個人資訊。
這裡把兩件事接起來：拿 r09 的網路（10 塊、192 通道）當起點，改成「認人」接著練——
棋力預測和認人都要「看懂這個人在什麼局面下了哪裡」，從 r09 開始比從零開始省很多。

模型（每一手 -> 每盤 -> 向量）
  * 每一手：r09 的主幹看「下這手之前」的盤面（和 r09 一樣把「這一手」那一層拿掉），取
    「實際落點那一格的 192 維」＋「整盤平均 192 維」＋「r09 各等級 policy 對這手的 log 機率 10 維」，過兩層 MLP（512 維）
  * 每盤：訓練時每盤隨機取 k 手（目標玩家的手、第 10 手起，8 種旋轉翻轉隨機），推論時取全部；平均後線性投影 + L2 正規化 = 256 維
  * 損失：CosFace（s=30、m=0.2），類別 = 訓練玩家
  * 訓練玩家：完整訓練集排除 r09 的 794 位保留玩家（r09 也沒看過他們），所以在那 794 位身上
    指紋、風格（r09）、向量（emb_t2_r02）、這個模型四種訊號都沒有偏差，可以一起挑權重
  * 黑白都用、HD ≤ 1、每人至少 10 盤（和 emb_t2_r02 相同）

    python -m src.task1_cnnid train --data /content/data/train --init <r09 last.pt> --out <ckpt 資料夾> \\
        --exclude-players <r09_holdout_players.npy> --steps 30000 --max-hours 6
    python -m src.task1_cnnid embed --ckpt <ckpt 資料夾>/last.pt --data /content/data/train --games <盤號.npy> --out <向量.npy>
    python -m src.task1_cnnid embed-tests --proj <AICUP2026_Go> --ckpt <…/last.pt> --out-dir <資料夾>

結果（4 個 r09 模擬池，新增測試集結構）：
  cnnid_r01（每批 128 盤 × 8 手、30,000 步，A100 63 分）：單獨 0.372，加成第四個訊號三池挑權重 +0.003±0.004（不夠穩）
  cnnid_r02（r01 接著練到 90,000 步，每批 256 盤 × 4 手，A100 再 127 分）：單獨 0.438（r02 向量 0.548），
    和 r02 向量分數平均 0.627；指紋＋8 風格＋3 向量＋2 盤面 0.7218（現行 0.7073），三池挑、第四池計分 +0.0086±0.0042 -> 採用（v2026-11-13b）
  cnnid_r03（r02 接著練到 150,000 步，設定同 r02）：單獨 0.462，融合沒進步（不採用）
  cnnid_r04（r03 接著練、優化器重開；訓練時每盤看 32 手，每批 64 盤、30,000 步，A100 約 2 小時）：
    r01～r03 每盤只看 4～8 手、推論卻看整盤 → 改成 32 手後單獨 0.44 → 0.58（12 個模擬池，比 emb_t2_r02 的 0.55 還高）；
    v2026-11-16b 權重不動、盤面／整組／判別都換成 r04：全新 8 池 +0.0198 ± 0.0026、12 池 +0.0187 ± 0.0021 -> 採用（v2026-11-19）
  cnnid_r05（r04 接著練、優化器重開；訓練時每盤看 64 手，每批 32 盤、30,000 步，A100 121 分）：
    單獨 12 池每一池都進步（例 orig0 0.563 → 0.618）；v2026-11-19b 權重不動、盤面／整組／判別都換成 r05：
    全新 8 池 +0.0086 ± 0.0018、12 池 +0.0086 ± 0.0015（12 池每一池都進步）-> 採用（v2026-11-19c）
  v2026-11-23：cnnid_r05 不重練，推論時 8 向對稱平均（--tta 8；訓練時每一手隨機轉向、推論卻只看原方向）。
    盤面單獨 12 池中 11 池進步（例 orig2 0.578 → 0.620）、判別 11 池進步；v2026-11-20 權重不動、盤面／整組／判別換成 TTA 版：
    全新 8 池 +0.0052 ± 0.0019（再加整組 10 個種子 = AB：+0.0057 ± 0.0019、12 池 +0.0046 ± 0.0015）-> 採用 AB

需要競賽二的共用程式（src.packed_dataset、src.rank_model、src.infer_utils、src.train_rank）。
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HEAD_HID = 512
EMB_DIM = 256
EMB_SPLITS = ("public2", "private2")
CNNID_RUN = "cnnid_r05"
CNNID_TTA = 8          # v2026-11-23：推論時 8 向對稱平均（notebook 傳給 embed / embed-tests 的 --tta；指令預設仍是 1）
CNNID_DIR = "cnnid_r05_tta"   # Drive task1_embed/ 底下放向量的資料夾
# predict 的權重（相對於 z(fp_t2)；四個訊號都有時用），v2026-11-13b 用 cnnid_r02 在 4 個 r09 模擬池上挑：
#   現行（指紋＋10 風格＋3 向量）0.7073 -> 指紋＋8 風格＋3 向量＋2 盤面 0.7218（4 池 0.712／0.745／0.687／0.744）；
#   附近（風格 6～10、向量 2～3、盤面 2～3）都在 0.715～0.722。三池挑、第四池計分 0.7159（+0.0086±0.0042）。
CNNID_W = 2.0
STYLE_W_WITH_CNNID = 8.0
EMB_W_WITH_CNNID = 3.0
EMB_KINDS = ("query", "cand")


def _torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    return torch, nn, F


def build_idnet(backbone, hid: int = HEAD_HID, dim: int = EMB_DIM, num_levels: int = 10):
    """backbone = 競賽二的 GoRankPolicyNet（有 stem、trunk、policy）。回傳 IdNet。"""
    torch, nn, F = _torch()
    from src.rank_model import EMPTY_PLANE, MOVE_PLANE

    class IdNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            ch = backbone.stem[0].out_channels
            self.ch = ch
            self.mlp = nn.Sequential(nn.Linear(2 * ch + num_levels, hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU())
            self.proj = nn.Linear(hid, dim)

        def per_move(self, x):
            """x：(N, C, 19, 19) 盤面（含「這一手」那一層）-> (N, hid)。"""
            move = x[:, MOVE_PLANE].flatten(1)
            idx = move.argmax(1)
            x_in = x.clone()
            x_in[:, MOVE_PLANE] = 0
            b = self.backbone
            h = b.trunk(b.stem(x_in))
            n, c = h.shape[0], h.shape[1]
            at = h.flatten(2).gather(2, idx.view(n, 1, 1).expand(n, c, 1)).squeeze(2)
            pooled = h.mean((2, 3))
            pol = b.policy(h).float().flatten(2)
            empty = x[:, EMPTY_PLANE].flatten(1) > 0.5
            pol = pol.masked_fill(~empty[:, None, :], -1e9)
            lik = F.log_softmax(pol, -1).gather(2, idx.view(n, 1, 1).expand(n, pol.shape[1], 1)).squeeze(2)
            lik = (lik.clamp(min=-30.0) + 6.0) / 3.0           # 大約標準化到 0 附近
            return self.mlp(torch.cat([at.float(), pooled.float(), lik], 1))

        def pool(self, m, lengths):
            """m：(總手數, hid)，lengths：每盤幾手 -> (盤數, dim) 已正規化。"""
            seg = torch.repeat_interleave(torch.arange(len(lengths), device=m.device), lengths)
            s = torch.zeros(len(lengths), m.shape[1], device=m.device, dtype=m.dtype).index_add_(0, seg, m)
            g = s / lengths.to(m.dtype)[:, None]
            return F.normalize(self.proj(g).float(), dim=-1)

        def forward(self, x, lengths):
            return self.pool(self.per_move(x), lengths)

    return IdNet()


def cosface_logits(emb, W, labels, s: float = 30.0, m: float = 0.2):
    torch, nn, F = _torch()
    cos = emb @ F.normalize(W, dim=-1).T
    return s * (cos - m * F.one_hot(labels, W.shape[0]).to(cos.dtype))


def training_set(data: Path, exclude, min_games: int = 10):
    from src.task1_embed import training_set as ts
    return ts(data, exclude, min_games, "both")


def _backbone(init: Path, dev):
    """r09（或任何 GoRankPolicyNet）的 checkpoint -> 模型（訓練模式）＋它的訓練參數。"""
    from src.infer_utils import load_model
    model, ck = load_model(Path(init), dev)
    if not all(hasattr(model, k) for k in ("stem", "trunk", "policy")):
        raise SystemExit(f"{init} 不是 GoRankPolicyNet（要有 stem / trunk / policy）")
    return model, ck.get("args", {})


def _dataset(data: Path, games: np.ndarray, k: int, train: bool, min_ply: int, augment: str, seed: int = 0):
    from src.packed_dataset import PackedGoGames
    base = PackedGoGames(data, k=k, min_ply=min_ply, train=train, seed=seed).with_side("target")
    return base.subset(np.asarray(games, dtype=np.int64), train=train, seed=seed, augment=augment if train else "none")


def cmd_train(a) -> None:
    torch, nn, F = _torch()
    from torch.utils.data import DataLoader, RandomSampler
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    exclude = np.load(a.exclude_players) if a.exclude_players else None
    games, labels, players = training_set(a.data, exclude, a.min_games)
    if a.max_games:
        games, labels = games[:a.max_games], labels[:a.max_games]
        players = players[:int(labels.max()) + 1]
    cls_of = np.full(int(games.max()) + 1, -1, np.int64)
    cls_of[games] = labels
    cls_of_t = torch.from_numpy(cls_of)
    backbone, tr = _backbone(a.init, dev)
    model = build_idnet(backbone, a.hid, a.dim, int(tr.get("num_classes", 10))).to(dev)
    W = nn.Parameter(torch.randn(int(labels.max()) + 1, a.dim, device=dev) * 0.01)
    bb = list(model.backbone.parameters())
    head = [p for n_, p in model.named_parameters() if not n_.startswith("backbone.")]
    opt = torch.optim.AdamW([{"params": bb, "lr": a.lr_backbone, "weight_decay": a.wd},
                             {"params": head, "lr": a.lr, "weight_decay": a.wd},
                             {"params": [W], "lr": a.lr, "weight_decay": 0.0}])
    base_lr = [g["lr"] for g in opt.param_groups]
    step = 0
    ck = out / "last.pt"
    if ck.exists():
        st = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"]); W.data.copy_(st["W"]); opt.load_state_dict(st["opt"]); step = st["step"]
        print(f"從 step {step} 續訓", flush=True)
    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items() if k != "func"}
    cfg["backbone_args"] = {k: tr.get(k) for k in ("in_ch", "ch", "blocks", "num_classes", "model", "min_ply")}
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    np.save(out / "players.npy", players)
    min_ply = int(tr.get("min_ply", 10))
    ds = _dataset(a.data, games, a.k, True, min_ply, a.augment)
    print(f"訓練：{games.size} 盤、{int(labels.max()) + 1} 位玩家（排除 {0 if exclude is None else len(exclude)} 位）；"
          f"每盤 {a.k} 手、每批 {a.batch} 盤；起點 {Path(a.init).parent.name}", flush=True)
    use_amp = dev.type == "cuda"
    from src.infer_utils import amp_dtype
    adt = amp_dtype(dev) if use_amp else torch.float32
    t_start = time.time()
    done = False
    epoch = 0
    while not done:
        sampler = RandomSampler(ds, replacement=False, generator=torch.Generator().manual_seed(a.seed + epoch))
        ld = DataLoader(ds, batch_size=a.batch, sampler=sampler, num_workers=a.workers, drop_last=True,
                        pin_memory=use_amp, persistent_workers=False)
        for planes, _, g in ld:
            lr_f = min(1.0, (step + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / a.steps)))
            for pg, b in zip(opt.param_groups, base_lr):
                pg["lr"] = b * lr_f
            B, K = planes.shape[0], planes.shape[1]
            x = planes.view(B * K, *planes.shape[2:]).to(dev, non_blocking=True).float()
            x = x.contiguous(memory_format=torch.channels_last)
            y = cls_of_t[g].to(dev)
            lengths = torch.full((B,), K, dtype=torch.long, device=dev)
            model.train()
            with torch.autocast(device_type=dev.type, dtype=adt, enabled=use_amp):
                e = model(x, lengths)
            logits = cosface_logits(e, W, y, a.s, a.m)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + [W], 2.0)
            opt.step()
            step += 1
            if step % a.log_every == 0:
                acc = (logits.argmax(1) == y).float().mean().item()
                print(f"step {step} | loss {loss.item():.3f} | 本批 acc {acc:.3f} | lr×{lr_f:.3f} | "
                      f"{(time.time() - t_start) / 60:.1f} 分", flush=True)
            done = step >= a.steps or (time.time() - t_start) / 3600 > a.max_hours
            if step % a.save_every == 0 or done:
                tmp = out / "last.pt.tmp"
                torch.save({"model": model.state_dict(), "W": W.data, "opt": opt.state_dict(), "step": step,
                            "cfg": cfg}, tmp)
                os.replace(tmp, ck)
            if done:
                break
        epoch += 1
    print(f"訓練結束：step {step}", flush=True)


def load_idnet(ckpt: Path, dev=None):
    torch, nn, F = _torch()
    dev = dev or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st = torch.load(ckpt, map_location=dev, weights_only=False)
    c = st["cfg"]
    backbone, tr = _backbone(c["init"], dev) if Path(c["init"]).exists() else (None, None)
    if backbone is None:
        raise SystemExit(f"找不到起點模型 {c['init']}（只用來建網路的形狀，權重會被覆蓋）")
    model = build_idnet(backbone, c["hid"], c["dim"], int(tr.get("num_classes", 10))).to(dev)
    model.load_state_dict(st["model"])
    model.eval()
    return model, c, dev, int(tr.get("min_ply", 10))


def _sym_t(x, s: int):
    """和 packed_dataset.apply_symmetry 相同的 8 種對稱（s 0～3 轉 0/90/180/270 度；4～7 先左右翻轉再轉），作用在 torch 張量的最後兩維。"""
    torch, nn, F = _torch()
    if s >= 4:
        x = x.flip(-1)
    return torch.rot90(x, s % 4, dims=(-2, -1))


def embed_games(model, dev, data: Path, games: np.ndarray, min_ply: int, batch_games: int = 64,
                workers: int = 8, chunk: int = 4096, syms: int = 1) -> np.ndarray:
    """每盤取目標玩家的全部手（第 min_ply 手起）-> (盤數, dim) float16，順序 = games。

    syms > 1（v2026-11-23）：每盤再轉 syms 種方向（8 = D4 全部）各算一次，正規化向量相加後再正規化。
    訓練時每一手隨機轉一種方向，推論時把 8 個方向平均可以降低「方向」帶來的雜訊；syms = 1 和以前完全相同。
    """
    torch, nn, F = _torch()
    from torch.utils.data import DataLoader
    from src.infer_utils import amp_dtype
    from src.packed_dataset import collate_varlen
    if not 1 <= int(syms) <= 8:
        raise ValueError(f"syms 要在 1～8，收到 {syms}")
    ds = _dataset(data, games, 0, False, min_ply, "none")
    ds.k = 0
    ld = DataLoader(ds, batch_size=batch_games, shuffle=False, num_workers=workers,
                    pin_memory=dev.type == "cuda", collate_fn=collate_varlen)
    use_amp = dev.type == "cuda"
    adt = amp_dtype(dev) if use_amp else torch.float32
    out, order = [], []
    with torch.no_grad():
        for planes, lens, _, g in ld:
            acc = None
            for s in range(int(syms)):
                hs = []
                for a0 in range(0, planes.shape[0], chunk):
                    x = planes[a0:a0 + chunk].to(dev, non_blocking=True).float()
                    if s:
                        x = _sym_t(x, s)
                    x = x.contiguous(memory_format=torch.channels_last)
                    with torch.autocast(device_type=dev.type, dtype=adt, enabled=use_amp):
                        hs.append(model.per_move(x).float())
                e = model.pool(torch.cat(hs, 0), lens.to(dev))
                acc = e if acc is None else acc + e
            e = acc if int(syms) == 1 else F.normalize(acc, dim=-1)
            out.append(e.cpu().numpy().astype(np.float16))
            order.append(g.numpy())
    order = np.concatenate(order) if order else np.zeros(0, np.int64)
    if not np.array_equal(order, np.asarray(games)):
        raise RuntimeError("推論結果的盤順序和要求的不一樣")
    return np.concatenate(out) if out else np.zeros((0, EMB_DIM), np.float16)


def cmd_embed(a) -> None:
    model, c, dev, min_ply = load_idnet(a.ckpt)
    n = int(np.load(Path(a.data) / "offsets.npy").size - 1)
    games = np.load(a.games).astype(np.int64) if a.games else np.arange(n)
    t0 = time.time()
    E = embed_games(model, dev, a.data, games, min_ply, workers=a.workers, syms=a.tta)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.save(a.out, E)
    print(f"{a.data} -> {a.out}：{E.shape}，TTA {a.tta} 個方向，{time.time() - t0:.0f}s", flush=True)


def cmd_embed_tests(a) -> None:
    from src.task1_embed import moves_md5
    proj = Path(a.proj)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mf = out / "manifest.json"
    manifest = json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else {}
    model = None
    for split in EMB_SPLITS:
        for kind in EMB_KINDS:
            pack = proj / "packed" / f"task1_{kind}_{split}"
            if not (pack / "offsets.npy").exists():
                print(f"沒有 {pack.name}，跳過")
                continue
            n = int(np.load(pack / "offsets.npy").size - 1)
            h, tag, dst = moves_md5(pack), f"{kind}_{split}", out / f"emb_{kind}_{split}.npy"
            if (dst.exists() and np.load(dst, mmap_mode="r").shape[0] == n and manifest.get(tag) == h
                    and int(manifest.get("tta", 1)) == int(a.tta)):
                print(f"{dst.name} 已存在，跳過", flush=True)
                continue
            if model is None:
                model, c, dev, min_ply = load_idnet(a.ckpt)
            E = embed_games(model, dev, pack, np.arange(n), min_ply, workers=a.workers, syms=a.tta)
            np.save(dst, E)
            manifest[tag] = h
            manifest["ckpt"] = Path(a.ckpt).parent.name
            manifest["tta"] = int(a.tta)
            mf.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
            print(f"{dst.name}：{E.shape}", flush=True)
    print("向量全部完成 ->", out)


def main(argv=None):
    ap = argparse.ArgumentParser(description="競賽一：看得到盤面的同一人判定模型（從 r09 接著練）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True, type=Path)
    t.add_argument("--init", required=True, type=Path, help="r09 的 last.pt（GoRankPolicyNet）")
    t.add_argument("--out", required=True, type=Path)
    t.add_argument("--exclude-players", type=Path, default=None)
    t.add_argument("--min-games", type=int, default=10)
    t.add_argument("--max-games", type=int, default=0, help="只用前 N 盤（測試用）")
    t.add_argument("--k", type=int, default=8, help="每盤取幾手")
    t.add_argument("--batch", type=int, default=128, help="每批幾盤")
    t.add_argument("--steps", type=int, default=30000)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--lr-backbone", type=float, default=2e-4)
    t.add_argument("--wd", type=float, default=0.01)
    t.add_argument("--warmup", type=int, default=1000)
    t.add_argument("--hid", type=int, default=HEAD_HID)
    t.add_argument("--dim", type=int, default=EMB_DIM)
    t.add_argument("--s", type=float, default=30.0)
    t.add_argument("--m", type=float, default=0.2)
    t.add_argument("--augment", choices=("none", "d4"), default="d4")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--log-every", type=int, default=200)
    t.add_argument("--save-every", type=int, default=1000)
    t.add_argument("--max-hours", type=float, default=6.0)
    e = sub.add_parser("embed")
    e.add_argument("--ckpt", required=True, type=Path)
    e.add_argument("--data", required=True, type=Path)
    e.add_argument("--out", required=True, type=Path)
    e.add_argument("--games", type=Path, default=None)
    e.add_argument("--workers", type=int, default=8)
    e.add_argument("--tta", type=int, default=1, help="推論時平均幾個對稱方向（1 = 不轉，和 v2026-11-22 以前相同；v2026-11-23 的 notebook 傳 CNNID_TTA = 8）")
    et = sub.add_parser("embed-tests")
    et.add_argument("--proj", required=True, type=Path)
    et.add_argument("--ckpt", required=True, type=Path)
    et.add_argument("--out-dir", required=True, type=Path)
    et.add_argument("--workers", type=int, default=8)
    et.add_argument("--tta", type=int, default=1, help="推論時平均幾個對稱方向（1 = 不轉，和 v2026-11-22 以前相同；v2026-11-23 的 notebook 傳 CNNID_TTA = 8）")
    a = ap.parse_args(argv)
    {"train": cmd_train, "embed": cmd_embed, "embed-tests": cmd_embed_tests}[a.cmd](a)


if __name__ == "__main__":
    main()
