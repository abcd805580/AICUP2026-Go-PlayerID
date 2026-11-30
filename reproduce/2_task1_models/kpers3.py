"""研究（11/20 清晨，A100）：個人化落子模型的選項特徵再加上「盤面認人主幹」（kpers3）。

kpers2（v2026-11-19b，PM2）：選項特徵 φ = MLP([r09 主幹那一格 192 維, 10 等級 log 機率差])，在 6,655 位訓練玩家上和各自的偏好 z 一起學。
r09 是為「棋力」練的；cnnid_r05 的主幹（從 r09 微調）是為「認人」練的，那一格的特徵可能更能分出個人習慣。
  * 這裡 φ 的輸入 = [r09 那一格 192 維, cnnid_r05 主幹那一格 192 維, 10 等級 log 機率差]（394 維），其他和 kpers2 完全相同：
    r09（一般人的落子分布、17 個選項）與 cnnid_r05 主幹都凍結；MLP 394 → 256 → 64；每批 128 盤 × 32 手、20,000 步；z 的 L2 1e-4。
  * 推論和 v2026-11-19b 相同（src.task1_kpers.pm_scores）。
事先定好（看結果之前，比較在 comb_r06.py）：
  * 基準 = v2026-11-19c（盤面／整組／判別 r05、4·PM2）。
  * 主要：PM2 換成 PM3，權重 w 只用原本 4 池挑（三池挑、第四池計分 = 誠實估計；四池挑出固定 w），全新 8 池逐題配對 > 2 個標準誤才採用。
  * 參考：4·PM2＋w·PM3；PM3 單獨分數；訓練時每手比一般人好多少（和 kpers2 的 +0.122 比）。
用法（Colab A100，程式碼資料夾，/content/data/train 已準備好；程式碼 v2026-11-19b 以後）：
  python kpers3.py <PROJ> train | feats | pools
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.getcwd())
from src import task1_kpers as kp  # noqa: E402

PROJ, MODE = sys.argv[1], sys.argv[2]
DATA = os.environ.get("KP_DATA", "/content/data/train")
R09 = os.environ.get("KP_R09", f"{PROJ}/checkpoints/r09_policy_ch192_b10_k8_sym8_180k_ho80/last.pt")
HOLD_P = os.environ.get("KP_HOLD_PLAYERS", f"{PROJ}/task1_embed/r09_holdout_players.npy")
HOLD_G = os.environ.get("KP_GAMES", f"{PROJ}/task1_embed/r09_holdout_games.npy")
CK = os.environ.get("KP_CK", f"{PROJ}/checkpoints_task1/kpers3_r01")
CNN = os.environ.get("KP_CNN", f"{PROJ}/checkpoints_task1/cnnid_r05/last.pt")
LOC = os.environ.get("KP_LOCAL", "/content/kpers3")
OUT = os.environ.get("KP_OUT", f"{PROJ}/task1_kpers/pm3")
D = int(os.environ.get("KP_D", "64"))
HID = 256
STEPS = int(os.environ.get("KP_STEPS", "20000"))
BATCH = int(os.environ.get("KP_BATCH", "128"))
KMOVES = int(os.environ.get("KP_K", "32"))
LR = 1e-3
WD_Z = float(os.environ.get("KP_WDZ", "1e-4"))
WORKERS = int(os.environ.get("KP_WORKERS", str(min(12, os.cpu_count() or 4))))
K = f"{PROJ}/task1_kprof"
KE = f"{PROJ}/task1_embset"
POOLS = {"orig": f"{K}/probe_pools.json", "n91": f"{KE}/newpools_pools.json", "n92": f"{K}/newpools2_pools.json"}
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Head(nn.Module):
    def __init__(self, c_in, d=D, hid=HID):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(c_in), nn.Linear(c_in, hid), nn.GELU(), nn.Linear(hid, d))

    def forward(self, hA, lpA, lbA):
        ok = lbA > -1e8
        x = torch.cat([hA, (lpA - lbA[:, :, None]).clamp(-10, 10)], 2)
        return self.net(x) * ok[:, :, None], lbA.clamp(min=-60.0).masked_fill(~ok, -60.0)


def load_head(path):
    st = torch.load(path, map_location=dev, weights_only=False)
    h = Head(st["c_in"], st["d"]).to(dev)
    h.load_state_dict(st["head"])
    h.eval()
    return h, st


def load_id_backbone(path):
    """cnnid 的 checkpoint（IdNet 的 state_dict）→ 只取 backbone.* 放進一個新的 r09 形狀的網路。"""
    from pathlib import Path as _P
    from src.task1_cnnid import _backbone
    net, _ = _backbone(_P(R09), dev)
    st = torch.load(path, map_location="cpu", weights_only=False)
    sd = {k[len("backbone."):]: v for k, v in st["model"].items() if k.startswith("backbone.")}
    net.load_state_dict(sd, strict=True)
    net.eval()
    for p_ in net.parameters():
        p_.requires_grad_(False)
    print(f"盤面認人主幹：{path}（step {st['step']}，{len(sd)} 個參數張量）", flush=True)
    return net


def make_core(fz, idb):
    """和 kp.Featurizer.core 相同（17 個選項、b、lp），只是 hA = [r09 那一格, 認人主幹那一格]。"""
    from src.rank_model import EMPTY_PLANE, MOVE_PLANE

    def core(x):
        with torch.no_grad():
            idx = x[:, MOVE_PLANE].flatten(1).argmax(1)
            x_in = x.clone()
            x_in[:, MOVE_PLANE] = 0
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                h = fz.net.trunk(fz.net.stem(x_in))
                pol = fz.net.policy(h)
                h2 = idb.trunk(idb.stem(x_in))
            h = torch.cat([h.float(), h2.float()], 1).flatten(2)
            empty = x[:, EMPTY_PLANE].flatten(1) > 0.5
            lp = F.log_softmax(pol.float().flatten(2).masked_fill(~empty[:, None, :], -1e9), -1)
            lb = (torch.logsumexp(lp, 1) - math.log(lp.shape[1])).masked_fill(~empty, -1e9)
            k = min(kp.K_ALT, lb.shape[1] - 1)
            top = lb.scatter(1, idx[:, None], -1e9).topk(k, 1).indices
            A = torch.cat([idx[:, None], top], 1)
            hA = h.gather(2, A[:, None, :].expand(-1, h.shape[1], -1)).transpose(1, 2)
            lpA = lp.gather(2, A[:, None, :].expand(-1, lp.shape[1], -1)).transpose(1, 2)
            lbA = lb.gather(1, A)
        return hA, lpA, lbA
    return core


def score(S, t):
    r = (S > S[np.arange(len(t)), t][:, None]).sum(1) + 1
    return np.where(r <= 5, np.exp(-(r - 1.0)), 0.0)


# ------------------------------------------------------------------------------------------------ train
if MODE == "train":
    from torch.utils.data import DataLoader, RandomSampler
    from src.task1_cnnid import _dataset
    from src.task1_embed import training_set
    os.makedirs(CK, exist_ok=True)
    fz = kp.Featurizer(R09, device=dev, workers=WORKERS)
    core = make_core(fz, load_id_backbone(CNN))
    games, labels, players = training_set(DATA, np.load(HOLD_P), 10, "both")
    cls_of = np.full(int(games.max()) + 1, -1, np.int64)
    cls_of[games] = labels
    cls_of_t = torch.from_numpy(cls_of)
    c_in = 2 * int(fz.net.stem[0].out_channels) + 10
    head = Head(c_in).to(dev)
    Z = nn.Parameter(torch.zeros(players.size, D, device=dev))
    opt = torch.optim.AdamW([{"params": head.parameters(), "weight_decay": 1e-4}, {"params": [Z], "weight_decay": 0.0}], lr=LR)
    step = 0
    ck = f"{CK}/last.pt"
    if os.path.exists(ck):
        st = torch.load(ck, map_location=dev, weights_only=False)
        head.load_state_dict(st["head"]); Z.data.copy_(st["Z"]); opt.load_state_dict(st["opt"]); step = st["step"]
        print(f"從 step {step} 續訓", flush=True)
    ds = _dataset(DATA, games, KMOVES, True, fz.min_ply, "none")
    print(f"訓練：{games.size} 盤、{players.size} 位玩家；每盤 {KMOVES} 手、每批 {BATCH} 盤、{STEPS} 步；φ {c_in} → {D} 維", flush=True)
    t0, epoch, done = time.time(), 0, step >= STEPS
    run_l = run_b = 0.0
    run_n = 0
    while not done:
        ld = DataLoader(ds, batch_size=BATCH, sampler=RandomSampler(ds, generator=torch.Generator().manual_seed(7 + epoch)),
                        num_workers=WORKERS, drop_last=True, pin_memory=True, persistent_workers=False)
        for planes, _, g in ld:
            lr_f = min(1.0, (step + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / STEPS)))
            for pg in opt.param_groups:
                pg["lr"] = LR * lr_f
            B, Kk = planes.shape[0], planes.shape[1]
            x = planes.view(B * Kk, *planes.shape[2:]).to(dev, non_blocking=True).float().contiguous(memory_format=torch.channels_last)
            hA, lpA, lbA = core(x)
            y = cls_of_t[g].to(dev).repeat_interleave(Kk)
            phi, b = head(hA, lpA, lbA)
            lg = b + torch.einsum("pkd,pd->pk", phi, Z[y])
            loss = F.cross_entropy(lg, torch.zeros(lg.shape[0], dtype=torch.long, device=dev))
            zb = Z[torch.unique(y)]
            tot = loss + WD_Z * (zb ** 2).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            tot.backward()
            opt.step()
            step += 1
            with torch.no_grad():
                run_l += loss.item(); run_b += F.cross_entropy(b, torch.zeros(b.shape[0], dtype=torch.long, device=dev)).item(); run_n += 1
            if step % 200 == 0:
                print(f"step {step} | 每手 NLL {run_l / run_n:.4f}（一般人 {run_b / run_n:.4f}，好 {(run_b - run_l) / run_n:+.4f}）| "
                      f"|z| {Z.data.norm(dim=1).mean():.2f} | lr×{lr_f:.3f} | {(time.time() - t0) / 60:.1f} 分", flush=True)
                run_l = run_b = 0.0
                run_n = 0
            done = step >= STEPS
            if step % 1000 == 0 or done:
                torch.save({"head": head.state_dict(), "Z": Z.data, "opt": opt.state_dict(), "step": step, "c_in": c_in, "d": D},
                           f"{ck}.tmp")
                os.replace(f"{ck}.tmp", ck)
            if done:
                break
        epoch += 1
    print(f"訓練結束：step {step}（{(time.time() - t0) / 60:.0f} 分）", flush=True)
    sys.exit(0)


# ------------------------------------------------------------------------------------------------ feats
if MODE == "feats":
    os.makedirs(LOC, exist_ok=True)
    fz = kp.Featurizer(R09, device=dev, workers=WORKERS)
    core = make_core(fz, load_id_backbone(CNN))
    head, st = load_head(f"{CK}/last.pt")
    print(f"φ 用 {CK}/last.pt（step {st['step']}）", flush=True)
    games = np.load(HOLD_G).astype(np.int64)
    rowmap = np.full(int(games.max()) + 1, -1, np.int64)
    rowmap[games] = np.arange(games.size)
    PH, BB, RW = [], [], []
    t0 = time.time()
    with torch.no_grad():
        for x, gid in fz.batches(DATA, games):
            hA, lpA, lbA = core(x)
            phi, b = head(hA, lpA, lbA)
            PH.append(phi.half().cpu().numpy()); BB.append(b.half().cpu().numpy()); RW.append(rowmap[gid].astype(np.int32))
    PH, BB, RW = np.concatenate(PH), np.concatenate(BB), np.concatenate(RW)
    assert (RW >= 0).all() and (np.diff(RW) >= 0).all(), "盤序不對"
    np.save(f"{LOC}/phi.npy", PH); np.save(f"{LOC}/b.npy", BB); np.save(f"{LOC}/row.npy", RW)
    print(f"完成：{PH.shape}；{time.time() - t0:.0f}s -> {LOC}", flush=True)
    sys.exit(0)


# ------------------------------------------------------------------------------------------------ pools
if MODE == "pools":
    os.makedirs(OUT, exist_ok=True)
    feats = (np.load(f"{LOC}/phi.npy"), np.load(f"{LOC}/b.npy"), np.load(f"{LOC}/row.npy"))
    for tag, pj in POOLS.items():
        for i, p in enumerate(json.load(open(pj))):
            t0 = time.time()
            cs = [np.array(c) for c in p["cand_rows"]]; qs = [np.array(q) for q in p["q_rows"]]; t = np.array(p["q_true"])
            print(f"{tag}{i}：", end="", flush=True)
            S, lam, gains = kp.pm_scores(feats, feats, cs, qs, device=dev)
            np.savez(f"{OUT}/{tag}{i}.npz", PM3=S.astype(np.float32), lam=lam, gain=np.array([gains[l_] for l_ in kp.LAMS]))
            print(f"    單獨 PM3 {score(S, t).mean():.4f}（{time.time() - t0:.0f}s）", flush=True)
    sys.exit(0)

raise SystemExit(f"不認得的模式 {MODE}（train／feats／pools）")
