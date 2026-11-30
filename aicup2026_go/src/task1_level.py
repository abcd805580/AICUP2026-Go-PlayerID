"""競賽一「等級一致性」訊號（v2026-11-06）：借用競賽二的棋力模型 r06，估每盤棋是哪個等級。

為什麼：fp_v3 在 5 盤題答錯時，有一半以上是把正解和「差 2 級以上」的人搞混。
同一個人的棋力是固定的，所以題目 5 盤的等級分布應該和正解候選 100 盤的等級分布一致。

做法（參數在 r06 沒看過的 200 位驗證玩家做的模擬池上選，見 README 的 v2026-11-06 一節）：
  * 每盤 log 機率 = (1 − a) · 目標玩家的手 + a · 對手的手（a = 0.8，和競賽二 opponent_eval 的結論一致）
  * 文件（候選 100 盤 / 題目 5 盤）的等級分布 = softmax(τ · 各盤 log 機率的平均)，候選 τ=20、題目 τ=2.5
  * 等級訊號 L[q, c] = log Σ_級 P_題(級) · P_候選(級)
  * 只用在盤數 ≤ 7 的題目：分數 = z(fp_v3) + 0.5 · z(L)；10～20 盤的題目 fp_v3 已接近滿分，維持原樣

每盤機率由競賽二的 predict_rank 算（需要 GPU，A100 約 7 分鐘），存在 <level_dir>/probs_<cand|query>_<split>_<tgt|opp>.npy，
列 = 打包目錄裡的盤號。manifest.json 記下算機率時各打包目錄的 moves.npy md5，predict 時核對，避免資料對錯列。

    python -m src.task1_level infer --proj /content/drive/MyDrive/比賽/AICUP2026_Go \\
        --ckpt .../checkpoints/r06_policy_ch192_b10_k8_sym8_180k/last.pt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

LEVEL_A = 0.8          # 對手的手的權重
TAU_C = 20.0           # 候選（100 盤）的聚合溫度
TAU_Q = 2.5            # 題目（5 盤）的聚合溫度
LEVEL_W = 0.5          # 等級訊號的權重（相對於 z(fp_v3)）
LEVEL_MAX_GAMES = 7    # 只用在盤數 ≤ 7 的題目

# 11/11 新增測試集（public2 / private2：候選 10 盤、題目 1/2/3/5 盤、黑白混合）用的參數（v2026-11-12b）。
# 照新結構做 3 個池（正解是 r06 沒看過的 200 位驗證玩家，再補 400 位干擾候選湊滿 600 人），
# 「兩池挑參數、第三池計分」輪流：fp_t2 0.433 / 0.491 / 0.483 -> 0.491 / 0.558 / 0.527（誠實估計 +0.056）；
# 只留 200 位驗證玩家當候選（等級機率沒有偏差）也是 +0.04～0.07。新結構裡 fp 弱很多，等級訊號的權重要大很多。
LEVEL_V2 = {"a": 0.8, "tau_c": 10.0, "tau_q": 1.0, "w": 2.0, "max_games": 20}


def level_params(split: str) -> dict:
    """每一份測試資料用的等級訊號參數：原測試集（public / private）照 v2026-11-05b，新增測試集用 LEVEL_V2。"""
    if split.endswith("2"):
        return dict(LEVEL_V2)
    return {"a": LEVEL_A, "tau_c": TAU_C, "tau_q": TAU_Q, "w": LEVEL_W, "max_games": LEVEL_MAX_GAMES}
SPLITS = ("public", "private", "public2", "private2")   # 11/11 起官方有 4 份測試資料
KINDS = ("cand", "query")


def probs_path(level_dir: Path, kind: str, split: str, side: str) -> Path:
    return Path(level_dir) / f"probs_{kind}_{split}_{side}.npy"


def has_probs(level_dir: Path, split: str) -> bool:
    """這一份（public / private / public2 / private2）的候選與題目機率都算好了嗎。"""
    return all(probs_path(level_dir, k, split, side).exists() for k in KINDS for side in ("tgt", "opp"))


def moves_md5(pack: Path) -> str:
    return hashlib.md5(np.load(Path(pack) / "moves.npy", mmap_mode="r").tobytes()).hexdigest()


def game_logp(level_dir: Path, kind: str, split: str, n_games: int, a: float = LEVEL_A) -> np.ndarray:
    """每盤 10 級的 log 機率 (n_games, 10) = (1 − a)·目標 + a·對手。"""
    out = None
    for side, w in (("tgt", 1.0 - a), ("opp", a)):
        if w == 0:
            continue
        p = np.load(probs_path(level_dir, kind, split, side)).astype(np.float64)
        if p.shape[0] != n_games:
            raise SystemExit(f"{probs_path(level_dir, kind, split, side).name} 有 {p.shape[0]} 列，打包目錄有 {n_games} 盤："
                             "機率和棋譜對不上，請重算等級機率（python -m src.task1_level infer）")
        lp = w * np.log(np.clip(p, 1e-9, 1.0))
        out = lp if out is None else out + lp
    return out


def doc_posterior(lp: np.ndarray, docs: list[np.ndarray], tau: float) -> np.ndarray:
    """每份文件（一組棋譜）的等級分布 = softmax(τ · 各盤 log 機率的平均)。"""
    m = np.stack([lp[np.asarray(d, dtype=np.int64)].mean(0) for d in docs])
    s = tau * m
    s -= s.max(1, keepdims=True)
    p = np.exp(s)
    return p / p.sum(1, keepdims=True)


def level_scores(lp_c: np.ndarray, lp_q: np.ndarray, c_docs, q_docs,
                 tau_c: float = TAU_C, tau_q: float = TAU_Q) -> np.ndarray:
    """L[q, c] = log Σ_級 P_題(級) · P_候選(級)。"""
    pc = doc_posterior(lp_c, c_docs, tau_c)
    pq = doc_posterior(lp_q, q_docs, tau_q)
    return np.log(pq @ pc.T + 1e-12)


def _z(S: np.ndarray) -> np.ndarray:
    S = np.asarray(S, dtype=np.float64)
    sd = S.std(1, keepdims=True)
    return (S - S.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1.0)


def apply_level(S: np.ndarray, L: np.ndarray, q_sizes, w: float = LEVEL_W,
                max_games: int = LEVEL_MAX_GAMES) -> np.ndarray:
    """盤數 ≤ max_games 的題目：z(S) + w·z(L)；其他題目維持 S 的排序（回傳 z(S)）。"""
    out = _z(S)
    small = np.asarray(q_sizes) <= max_games
    if small.any():
        out[small] = out[small] + w * _z(L[small])
    return out


def check_manifest(level_dir: Path, kind: str, split: str, pack: Path) -> str:
    """有 manifest 就核對打包目錄的 md5；回傳一行說明。"""
    mf = Path(level_dir) / "manifest.json"
    if not mf.exists():
        return "（沒有 manifest.json，只核對盤數）"
    want = json.loads(mf.read_text(encoding="utf-8")).get(f"{kind}_{split}")
    got = moves_md5(pack)
    if want and want != got:
        raise SystemExit(f"等級機率算的是另一份 {kind}_{split} 打包資料（md5 {want[:8]}… ≠ 現在的 {got[:8]}…）："
                         "請重算等級機率（python -m src.task1_level infer）")
    return "（棋譜 md5 和算機率時一致）" if want else "（manifest 沒有這一包，只核對盤數）"


def cmd_infer(a) -> None:
    """對官方測試打包目錄（11/11 起 8 個）跑競賽二的 predict_rank，存每盤機率與 manifest。已算過就跳過。"""
    proj = Path(a.proj)
    level_dir = Path(a.level_dir) if a.level_dir else proj / "task1_level"
    level_dir.mkdir(parents=True, exist_ok=True)
    mf = level_dir / "manifest.json"
    manifest = json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else {}
    code = Path(__file__).resolve().parents[1]
    t0 = time.time()
    for split in SPLITS:
        for kind in KINDS:
            pack = proj / "packed" / f"task1_{kind}_{split}"
            if not (pack / "offsets.npy").exists():
                print(f"沒有 {pack.name}（還沒打包這份測試資料），跳過")
                continue
            n = int(np.load(pack / "offsets.npy").size - 1)
            h = moves_md5(pack)
            for side, w in (("tgt", "0"), ("opp", "1")):
                out = probs_path(level_dir, kind, split, side)
                if out.exists() and np.load(out).shape[0] == n and manifest.get(f"{kind}_{split}") == h:
                    print(f"{out.name} 已存在，跳過")
                    continue
                r = subprocess.run([sys.executable, "-m", "src.predict_rank", "--data", str(pack), "--ckpt", str(a.ckpt),
                                    "--out", f"/tmp/task1_level_{kind}_{split}_{side}.csv", "--k", "24", "--tta", "none",
                                    "--opponent-weight", w, "--save-probs", str(out),
                                    "--cache-dir", "/tmp/task1_level_cache"],
                                   cwd=code, capture_output=True, text=True)
                if r.returncode != 0:
                    print(r.stdout[-2000:], r.stderr[-3000:])
                    raise SystemExit(f"{kind}_{split} {side} 推論失敗")
                print(f"{out.name}：{np.load(out).shape[0]} 盤（應為 {n}），累計 {time.time() - t0:.0f}s", flush=True)
            manifest[f"{kind}_{split}"] = h
            mf.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print("等級機率全部完成 ->", level_dir)


def main(argv=None):
    ap = argparse.ArgumentParser(description="競賽一：等級一致性訊號（借用競賽二的 r06）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("infer", help="對官方測試打包目錄算每盤等級機率（需要 GPU）")
    i.add_argument("--proj", required=True, type=Path, help="Drive 上的 AICUP2026_Go")
    i.add_argument("--ckpt", required=True, type=Path, help="競賽二 r06 的 last.pt")
    i.add_argument("--level-dir", type=Path, default=None, help="預設 <proj>/task1_level")
    a = ap.parse_args(argv)
    {"infer": cmd_infer}[a.cmd](a)


if __name__ == "__main__":
    main()
