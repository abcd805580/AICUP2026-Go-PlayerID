"""研究（11/23）：盤面認人模型 cnnid_r05 推論時做 8 向對稱平均（TTA），不重新訓練。

為什麼：cnnid 訓練時每一手隨機轉一種方向（D4），推論時卻只看原方向（task1_cnnid.embed_games，augment none）。
把每盤的 8 種旋轉翻轉各算一次向量再平均，可以降低「方向」帶來的雜訊；盤面／整組／判別三個訊號都吃這個向量。
用法（程式碼資料夾，GPU）：
  python tta_r05.py <PROJ> holdout   # r09 保留玩家 17,282 盤 → task1_embed/cnnid_r05_tta/emb_r09ho.npy（模擬池用）
  python tta_r05.py <PROJ> tests     # 新增測試集 4 包 → 同資料夾 emb_<kind>_<split>.npy＋manifest.json（和 embed-tests 相同格式）
先用 1 個方向算 256 盤，和原本的 cnnid_r05/emb_r09ho.npy 比（應幾乎相同），確認轉向的寫法沒有弄錯對應。
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.getcwd())
from src import task1_cnnid as tc  # noqa: E402

PROJ, MODE = sys.argv[1], sys.argv[2]
CK = Path(f"{PROJ}/checkpoints_task1/cnnid_r05/last.pt")
OUT = Path(os.environ.get("TTA_OUT", f"{PROJ}/task1_embed/cnnid_r05_tta"))
SYMS = int(os.environ.get("TTA_SYMS", "8"))
WORKERS = int(os.environ.get("TTA_WORKERS", str(min(12, os.cpu_count() or 8))))


def embed_tta(model, dev, data, games, min_ply, batch_games=64, workers=8, chunk=4096, syms=SYMS):
    """和 task1_cnnid.embed_games 相同，只是每批盤面再轉 syms 種方向各算一次，正規化向量相加後再正規化。"""
    torch, nn, F = tc._torch()
    from torch.utils.data import DataLoader
    from src.infer_utils import amp_dtype
    from src.packed_dataset import collate_varlen
    ds = tc._dataset(data, games, 0, False, min_ply, "none")
    ds.k = 0
    ld = DataLoader(ds, batch_size=batch_games, shuffle=False, num_workers=workers,
                    pin_memory=dev.type == "cuda", collate_fn=collate_varlen)
    use_amp = dev.type == "cuda"
    adt = amp_dtype(dev) if use_amp else torch.float32
    out, order = [], []
    with torch.no_grad():
        for planes, lens, _, g in ld:
            acc = None
            for s in range(syms):
                hs = []
                for a0 in range(0, planes.shape[0], chunk):
                    x = planes[a0:a0 + chunk].to(dev, non_blocking=True).float()
                    if s >= 4:                       # 和 packed_dataset.apply_symmetry 相同：先左右翻轉再轉
                        x = x.flip(-1)
                    x = torch.rot90(x, s % 4, dims=(-2, -1)).contiguous(memory_format=torch.channels_last)
                    with torch.autocast(device_type=dev.type, dtype=adt, enabled=use_amp):
                        hs.append(model.per_move(x).float())
                e = model.pool(torch.cat(hs, 0), lens.to(dev))
                acc = e if acc is None else acc + e
            out.append(F.normalize(acc, dim=-1).cpu().numpy().astype(np.float16))
            order.append(g.numpy())
    order = np.concatenate(order) if order else np.zeros(0, np.int64)
    if not np.array_equal(order, np.asarray(games)):
        raise RuntimeError("推論結果的盤順序和要求的不一樣")
    return np.concatenate(out) if out else np.zeros((0, tc.EMB_DIM), np.float16)


OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()
model, c, dev, min_ply = tc.load_idnet(CK)
print(f"cnnid_r05 已載入（{dev}），TTA {SYMS} 個方向，workers {WORKERS}", flush=True)

if MODE == "holdout":
    games = np.load(f"{PROJ}/task1_embed/r09_holdout_games.npy").astype(np.int64)
    ref = np.load(f"{PROJ}/task1_embed/cnnid_r05/emb_r09ho.npy").astype(np.float32)
    one = embed_tta(model, dev, "/content/data/train", games[:256], min_ply, workers=WORKERS, syms=1).astype(np.float32)
    cos = (one * ref[:256]).sum(1) / (np.linalg.norm(one, axis=1) * np.linalg.norm(ref[:256], axis=1) + 1e-12)
    print(f"檢查：1 個方向 vs 原本的向量，餘弦最小 {cos.min():.5f}、平均 {cos.mean():.5f}", flush=True)
    if cos.min() < 0.99:
        raise SystemExit("1 個方向的結果和原本的不一樣：先查清楚再算")
    dst = OUT / "emb_r09ho.npy"
    if dst.exists() and np.load(dst, mmap_mode="r").shape[0] == games.size:
        print(f"{dst} 已存在，跳過", flush=True)
    else:
        E = embed_tta(model, dev, "/content/data/train", games, min_ply, workers=WORKERS)
        np.save(dst, E)
        A = E.astype(np.float32)
        cos = (A * ref).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(ref, axis=1) + 1e-12)
        print(f"{dst.name}：{E.shape}；和原本的餘弦 平均 {cos.mean():.4f}、最小 {cos.min():.4f}（{time.time() - t0:.0f}s）", flush=True)
elif MODE == "tests":
    tc.embed_games = lambda model, dev, data, games, min_ply, workers=8, **kw: embed_tta(model, dev, data, games, min_ply,
                                                                                         workers=workers)
    tc.cmd_embed_tests(argparse.Namespace(proj=Path(PROJ), ckpt=CK, out_dir=OUT, workers=WORKERS))
    import json
    mf = OUT / "manifest.json"
    m = json.loads(mf.read_text(encoding="utf-8"))
    m["tta"] = SYMS
    mf.write_text(json.dumps(m, indent=1), encoding="utf-8")
    print(f"測試集 TTA 向量完成（{time.time() - t0:.0f}s）", flush=True)
else:
    raise SystemExit("MODE 要是 holdout 或 tests")
