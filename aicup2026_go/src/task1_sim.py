"""競賽一（玩家辨識）的本地模擬驗證框架。

11/04 之前沒有測試題也沒有候選庫，所有開發都要在訓練集上「完整重建」
官方題型才算數：400 人候選池、每人 100 盤候選棋譜、每題 5~20 盤查詢、
Top-5 指數衰減計分。只有這樣算出來的分數才能和排行榜對照。

模擬池怎麼建（計畫書「驗證方法」）
----------------------------------
1. 從 >=120 盤的玩家中按等級分層抽 400 位（每級 40 位，不夠就全取）。
   開放集（預設）：他們的**所有**棋譜都不進訓練。
2. 每位保留玩家隨機取 100 盤當候選庫，再從剩下的棋譜抽 5~20 盤
   （題目盤數均勻抽）當查詢，每人一題，共 400 題。固定 seed。
3. 用官方公式計分（rank_metric.top5_decay_score）。
4. 每次都報三個對照：只用前 30 手 / 去掉前 30 手 / 全部（見 WINDOWS）。
5. --closed-set：11/04 稽核若顯示候選人就是訓練玩家，改用「見過的玩家」驗證，
   保留玩家只排除被抽到候選/查詢的那些盤，其餘棋譜留在訓練集。

候選人在池中的順序與題目順序**獨立打亂**，避免任何方法因為「索引對齊」
而偷偷拿到答案。

方法介面
--------
任何方法只要產出相似度矩陣 S（題數 x 候選人數，越大越像），就能用
`evaluate(S, pool)` 計分。`exclude_mask(pool, n_games)` 回傳訓練時要排除的棋譜。

用法
----
  python -m src.task1_sim build --data packed/train --out packed/task1_sim_s0 --seed 0
  python -m src.task1_sim build --data packed/train --out packed/task1_sim_s1 --seed 1 \\
      --avoid packed/task1_sim_s0          # 第二個池，玩家和 s0 不重疊
  python -m src.task1_sim info --pool packed/task1_sim_s0
  python -m src.task1_sim selftest --pool packed/task1_sim_s0   # 用作弊/亂猜確認計分正確
  python -m src.task1_sim habits --data packed/train              # 看開局習慣有多固定
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.rank_metric import LEVEL_ORDER, TOP5_DECAY, top5_decay_score  # noqa: E402
from src.step_cache import atomic_write_json, fingerprint, is_fresh, read_stamp, write_stamp  # noqa: E402

SIM_VERSION = 1
POOL_FILES = ["pool.npz", "pool.json"]

# 三個對照視窗（手數，含頭不含尾；None = 到終局）
WINDOWS = {
    "first30": (0, 30),
    "skip30": (30, None),
    "all": (0, None),
}
# 壓力測試：把每盤前 k 手真的砍掉、從空棋盤重播（模擬官方棋譜不是從第 1 手開始）。
# 和 skip30 不同：盤面上少了那些子，而且第 k+1 手會被當成第 1 手。
TRUNC = {"trunc30": 30}

OFFICIAL_BASELINE = 0.2845


# ---------------------------------------------------------------------------
# 建池

def _player_index(set_id: np.ndarray):
    """回傳 (order, starts, ends)：玩家 p 的棋譜 = order[starts[p]:ends[p]]。"""
    order = np.argsort(set_id, kind="stable")
    s = set_id[order]
    n_players = int(set_id.max()) + 1
    starts = np.searchsorted(s, np.arange(n_players), side="left")
    ends = np.searchsorted(s, np.arange(n_players), side="right")
    return order, starts, ends


def build_pool(set_id: np.ndarray, labels: np.ndarray, seed: int = 0,
               players_per_rank: int = 40, min_games: int = 120,
               cand_games: int = 100, q_min: int = 5, q_max: int = 20,
               avoid_players=None, closed_set: bool = False,
               tcolor: np.ndarray | None = None, color_split: bool = False) -> dict:
    """建一個模擬候選池。回傳的 dict 可以直接存成 pool.npz / pool.json。

    color_split=True（壓力測試）：每位玩家的候選棋譜全是同一種執色，題目全是另一種執色。
    用來模擬「官方題目與候選庫的執色剛好相反」的最壞情況，需要給 tcolor。
    預設 False 時，抽樣順序和以前完全一樣（既有的 s0/s1 池不會變）。
    """
    set_id = np.asarray(set_id)
    labels = np.asarray(labels)
    if q_min > q_max or min_games < cand_games + q_min:
        raise ValueError("min_games 至少要是 cand_games + q_min")
    rng = np.random.default_rng(seed)
    order, starts, ends = _player_index(set_id)
    n_games = ends - starts
    n_players = n_games.size
    plabel = np.full(n_players, -1, np.int64)
    plabel[set_id] = labels
    avoid = np.zeros(n_players, bool)
    if avoid_players is not None and len(avoid_players):
        avoid[np.asarray(avoid_players, dtype=np.int64)] = True

    ok_size = n_games >= min_games
    if color_split:
        if tcolor is None:
            raise ValueError("color_split 需要 tcolor")
        tcolor = np.asarray(tcolor)
        nb = np.bincount(set_id, weights=(tcolor == 1), minlength=n_players).astype(np.int64)
        nw = n_games - nb
        can_b = (nb >= cand_games) & (nw >= q_min)
        can_w = (nw >= cand_games) & (nb >= q_min)
        ok_size = can_b | can_w
    players = []
    for lv in range(len(LEVEL_ORDER)):
        elig = np.nonzero((plabel == lv) & ok_size & ~avoid)[0]
        rng.shuffle(elig)
        players.extend(elig[:players_per_rank].tolist())
    players = np.array(sorted(players), dtype=np.int64)

    cand = np.empty((players.size, cand_games), np.int64)
    q_games, q_off = [], [0]
    for i, p in enumerate(players):
        g = order[starts[p]:ends[p]].copy()
        rng.shuffle(g)
        if color_split:
            opts = [c for c, ok in ((1, can_b[p]), (2, can_w[p])) if ok]
            cc = opts[int(rng.integers(len(opts)))]
            mine = g[tcolor[g] == cc]
            cand[i] = np.sort(mine[:cand_games])
            rest = g[tcolor[g] != cc]
        else:
            cand[i] = np.sort(g[:cand_games])
            rest = g[cand_games:]
        n_q = int(rng.integers(q_min, min(q_max, rest.size) + 1))
        q = np.sort(rest[:n_q])
        q_games.append(q)
        q_off.append(q_off[-1] + q.size)

    # 題目順序 = 隨機；候選人順序 = 另一個獨立的隨機排列
    q_perm = rng.permutation(players.size)
    c_perm = rng.permutation(players.size)
    q_games = [q_games[i] for i in q_perm]
    q_off = np.cumsum([0] + [q.size for q in q_games])
    q_player = players[q_perm]
    c_player = players[c_perm]
    cand = cand[c_perm]
    c_index = {int(p): j for j, p in enumerate(c_player)}
    q_true = np.array([c_index[int(p)] for p in q_player], dtype=np.int64)

    if closed_set:
        excl = np.concatenate([cand.ravel(), np.concatenate(q_games)])
    else:
        excl = np.concatenate([order[starts[p]:ends[p]] for p in players])

    return {
        "players": players,               # 保留玩家（set_id）
        "cand_player": c_player,          # 候選人 j 的 set_id
        "cand_games": cand,               # (n_cand, cand_games) 候選棋譜索引
        "q_player": q_player,             # 題目 i 的真實玩家 set_id
        "q_games": np.concatenate(q_games).astype(np.int64),
        "q_offsets": q_off.astype(np.int64),
        "q_true": q_true,                 # 題目 i 的正解在候選人中的位置
        "exclude_games": np.sort(excl).astype(np.int64),
        "player_label": plabel[players],
        "seed": seed, "closed_set": closed_set, "color_split": color_split,
    }


def save_pool(pool: dict, out: Path, meta: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    arrays = {k: v for k, v in pool.items() if isinstance(v, np.ndarray)}
    tmp = out / "pool.tmp.npz"
    np.savez_compressed(tmp, **arrays)
    tmp.replace(out / "pool.npz")
    atomic_write_json(out / "pool.json", meta)


class Pool:
    """讀回模擬池。q(i) = 第 i 題的棋譜索引。"""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        z = np.load(self.root / "pool.npz")
        for k in z.files:
            setattr(self, k, z[k])
        self.meta = json.loads((self.root / "pool.json").read_text(encoding="utf-8"))
        self.n_q = self.q_true.size
        self.n_c = self.cand_player.size

    def q(self, i: int) -> np.ndarray:
        return self.q_games[self.q_offsets[i]:self.q_offsets[i + 1]]

    def q_sizes(self) -> np.ndarray:
        return np.diff(self.q_offsets)

    def exclude_mask(self, n_games: int) -> np.ndarray:
        m = np.zeros(n_games, bool)
        m[self.exclude_games] = True
        return m


def exclude_mask(pools, n_games: int) -> np.ndarray:
    """多個池合併後要排除在訓練之外的棋譜。"""
    m = np.zeros(n_games, bool)
    for p in pools:
        p = p if isinstance(p, Pool) else Pool(p)
        m[p.exclude_games] = True
    return m


# ---------------------------------------------------------------------------
# 計分

def rank_candidates(S: np.ndarray, k: int = 5) -> np.ndarray:
    """每列取相似度最高的 k 個候選人（由高到低）。"""
    S = np.asarray(S, dtype=np.float64)
    k = min(k, S.shape[1])
    part = np.argpartition(-S, k - 1, axis=1)[:, :k]
    rows = np.arange(S.shape[0])[:, None]
    o = np.argsort(-S[rows, part], axis=1, kind="stable")
    return part[rows, o]


def true_rank(S: np.ndarray, q_true: np.ndarray) -> np.ndarray:
    """正解的名次（1 起算）；同分時算悲觀名次，避免同分灌水。"""
    S = np.asarray(S, dtype=np.float64)
    t = S[np.arange(S.shape[0]), q_true]
    return (S >= t[:, None]).sum(axis=1)


def evaluate(S: np.ndarray, pool: Pool) -> dict:
    S = np.asarray(S, dtype=np.float64)
    if S.shape != (pool.n_q, pool.n_c):
        raise ValueError(f"S 形狀 {S.shape} 應為 {(pool.n_q, pool.n_c)}")
    if not np.all(np.isfinite(S)):
        raise ValueError("S 裡有 NaN/inf")
    r = true_rank(S, pool.q_true)
    score = float(np.where(r <= 5, np.exp(-(r - 1.0)), 0.0).mean())
    top = rank_candidates(S, 5)
    # 交叉檢查：用官方函式再算一次（同分處理不同時才可能有微小差異）
    official = top5_decay_score(top, pool.q_true)
    return {
        "score": round(score, 4),
        "score_official_fn": round(official, 4),
        "p1": round(float((r == 1).mean()), 4),
        "p5": round(float((r <= 5).mean()), 4),
        "mrr": round(float((1.0 / r).mean()), 4),
        "median_rank": float(np.median(r)),
        "n_questions": int(pool.n_q),
    }


def score_by_qsize(S: np.ndarray, pool: Pool, bins=((5, 8), (9, 14), (15, 20))) -> dict:
    """按題目盤數分組的分數：看 5 盤題和 20 盤題差多少。"""
    r = true_rank(S, pool.q_true)
    per = np.where(r <= 5, np.exp(-(r - 1.0)), 0.0)
    n = pool.q_sizes()
    return {f"{lo}-{hi}": round(float(per[(n >= lo) & (n <= hi)].mean()), 4)
            for lo, hi in bins if ((n >= lo) & (n <= hi)).any()}


def zrows(S: np.ndarray) -> np.ndarray:
    """每題在候選人間做 z-normalize，融合不同尺度的分數用。"""
    S = np.asarray(S, dtype=np.float64)
    mu = S.mean(axis=1, keepdims=True)
    sd = S.std(axis=1, keepdims=True)
    return (S - mu) / np.where(sd > 0, sd, 1.0)


def assignment_rerank(S: np.ndarray, iters: int = 50, tau: float = 1.0) -> np.ndarray:
    """**預設不使用**。假設「400 題各對應一位不同的候選人」時的全域重排（Sinkhorn）。

    這是利用測試集整體結構的轉導式推論，是否合規要先問主辦單位；
    這裡只用來在模擬上估算它值多少分，不能直接拿去上傳。
    """
    L = zrows(S) / tau
    L = L - L.max(axis=1, keepdims=True)
    P = np.exp(L)
    for _ in range(iters):
        P /= P.sum(axis=0, keepdims=True)
        P /= P.sum(axis=1, keepdims=True)
    return np.log(P + 1e-300)


# ---------------------------------------------------------------------------
# 實驗紀錄（checkpoints_task1/experiments.json，格式與 run_registry 相容）

def record_run(ckpt_root: str | Path, name: str, cfg: dict, results: dict,
               best_key: str = "all") -> dict:
    """寫一筆實驗。`python -m src.run_registry --dir <ckpt_root>` 可以直接列出。

    不用 run_registry.upsert：它的 config_hash 只看競賽二的參數，
    競賽一的實驗會全部撞同一個 hash。這裡用同樣的檔案格式、自己的 hash。
    """
    ckpt_root = Path(ckpt_root)
    run_dir = ckpt_root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(run_dir / "report.json", {"config": cfg, "results": results})
    reg_path = ckpt_root / "experiments.json"
    reg = json.loads(reg_path.read_text(encoding="utf-8")) if reg_path.exists() else {}
    h = fingerprint(**cfg)
    dup = [n for n, e in reg.items() if e.get("config_hash") == h and n != name]
    if dup:
        print(f"  注意：同一組設定已經跑過（{', '.join(dup)}）")
    prev = reg.get(name, {})
    best = results.get(best_key, {}).get("score")
    reg[name] = {
        "name": name, "ckpt": str(run_dir), "config_hash": h,
        "created": prev.get("created", time.strftime("%Y-%m-%d %H:%M:%S")),
        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "best": best, "step": 0, "seconds": results.get("seconds", 0.0), "status": "done",
        "params": {k: cfg.get(k) for k in sorted(cfg) if not isinstance(cfg.get(k), (dict, list))},
        "task": "task1",
        "scores": {k: v.get("score") for k, v in results.items() if isinstance(v, dict) and "score" in v},
    }
    atomic_write_json(reg_path, reg)
    return reg[name]


# ---------------------------------------------------------------------------
# CLI

def _load_packed_meta(data: Path):
    set_id = np.load(data / "set_id.npy")
    labels = np.load(data / "labels.npy").astype(np.int64)
    return set_id, labels


def cmd_build(a) -> None:
    set_id, labels = _load_packed_meta(a.data)
    avoid = []
    for p in a.avoid:
        avoid.extend(Pool(p).players.tolist())
    stamp = read_stamp(a.data) or {}
    params = dict(seed=a.seed, players_per_rank=a.players_per_rank, min_games=a.min_games,
                  cand_games=a.cand_games, q_min=a.q_min, q_max=a.q_max,
                  closed_set=a.closed_set, avoid=sorted(set(avoid)))
    if a.color_split:      # 只有開了才進指紋，既有池的指紋不變
        params["color_split"] = True
    fp = fingerprint(version=SIM_VERSION, data=stamp.get("fingerprint"),
                     n_games=int(set_id.size), **params)
    if not a.force and is_fresh(a.out, fp, POOL_FILES):
        print(f"模擬池已存在且設定沒變，跳過。({a.out})  要重建請加 --force")
        return
    tcolor = np.load(a.data / "target_color.npy") if a.color_split else None
    pool = build_pool(set_id, labels, avoid_players=avoid, tcolor=tcolor,
                      **{k: v for k, v in params.items() if k != "avoid"})
    lab = pool["player_label"]
    meta = {
        "version": SIM_VERSION, "data": str(a.data), "n_games_total": int(set_id.size),
        **{k: v for k, v in params.items() if k != "avoid"}, "n_avoid": len(set(avoid)),
        "n_players": int(pool["players"].size), "n_questions": int(pool["q_true"].size),
        "n_query_games": int(pool["q_games"].size),
        "n_excluded_from_train": int(pool["exclude_games"].size),
        "players_per_level": {LEVEL_ORDER[i]: int((lab == i).sum()) for i in range(len(LEVEL_ORDER))},
    }
    save_pool(pool, a.out, meta)
    write_stamp(a.out, fp, {"n_players": meta["n_players"]})
    print(json.dumps(meta, ensure_ascii=False, indent=2))


def cmd_info(a) -> None:
    pool = Pool(a.pool)
    print(json.dumps(pool.meta, ensure_ascii=False, indent=2))
    n = pool.q_sizes()
    print(f"題目盤數：min {n.min()} / 平均 {n.mean():.1f} / max {n.max()}")


def cmd_selftest(a) -> None:
    """作弊、亂猜、反作弊三種 S，確認計分與排名函式正確。"""
    pool = Pool(a.pool)
    rng = np.random.default_rng(0)
    oracle = np.zeros((pool.n_q, pool.n_c))
    oracle[np.arange(pool.n_q), pool.q_true] = 1.0
    r_oracle = evaluate(oracle, pool)
    rnd = [evaluate(rng.standard_normal((pool.n_q, pool.n_c)), pool)["score"] for _ in range(20)]
    expect_rand = float(TOP5_DECAY.sum() / pool.n_c)
    # 正解固定在第 3 名
    third = rng.standard_normal((pool.n_q, pool.n_c))
    t = third[np.arange(pool.n_q), pool.q_true] = 100.0
    for i in range(pool.n_q):
        others = [j for j in range(pool.n_c) if j != pool.q_true[i]][:2]
        third[i, others] = 200.0
    r3 = evaluate(third, pool)
    ok = (r_oracle["score"] == 1.0 and abs(r3["score"] - math.exp(-2)) < 1e-4
          and abs(np.mean(rnd) - expect_rand) < 0.003
          and r_oracle["score"] == r_oracle["score_official_fn"]
          and abs(r3["score"] - r3["score_official_fn"]) < 1e-4)
    # 洩漏檢查：題目與候選棋譜不重疊；同一位玩家的題目不會出現在別人的候選裡
    overlap = np.intersect1d(pool.q_games, pool.cand_games.ravel()).size
    ok = ok and overlap == 0
    print(f"作弊 {r_oracle['score']}｜固定第 3 名 {r3['score']}（應為 {math.exp(-2):.4f}）"
          f"｜亂猜 {np.mean(rnd):.4f}（應約 {expect_rand:.4f}）｜題目/候選重疊盤數 {overlap}")
    print("PASS" if ok else "FAIL")
    if not ok:
        raise SystemExit(1)


def cmd_habits(a) -> None:
    """看一眼「開局習慣」有多固定：這是競賽一能做到很高分的原因。

    1. 全體玩家執黑的第一手集中在哪幾點（常見 = 證據少）
    2. 每位玩家「自己最常下的第一手」佔他棋局的比例（越接近 1 = 習慣越固定）
    """
    data = a.data
    mv = np.load(data / "moves.npy", mmap_mode="r")
    off = np.load(data / "offsets.npy")
    sid = np.load(data / "set_id.npy")
    tc = np.load(data / "target_color.npy")
    stride = 362
    first = np.asarray(mv[off[:-1]]) % stride
    second = np.asarray(mv[off[:-1] + 1]) % stride
    own1 = np.where(tc == 1, first, second)        # 目標玩家自己的第一手
    vals, cnt = np.unique(first, return_counts=True)
    o = np.argsort(-cnt)[:5]
    print("全體：黑棋第一手最常見的 5 點（列, 行, 佔比）")
    for v, c in zip(vals[o], cnt[o]):
        print(f"  ({v // 19:>2},{v % 19:>2})  {c / first.size:.3f}")
    order, starts, ends = _player_index(sid)
    n = ends - starts
    for col, name in ((1, "執黑"), (2, "執白")):
        share = []
        for p in np.nonzero(n >= a.min_games)[0]:
            g = order[starts[p]:ends[p]]
            g = g[tc[g] == col]
            if g.size >= 20:
                share.append(np.unique(own1[g], return_counts=True)[1].max() / g.size)
        q = np.quantile(share, [0.1, 0.25, 0.5, 0.75, 0.9])
        print(f"每位玩家{name}時「最常下的第一手」佔比（{len(share)} 位玩家）："
              f"10% {q[0]:.2f} / 25% {q[1]:.2f} / 中位數 {q[2]:.2f} / 75% {q[3]:.2f} / 90% {q[4]:.2f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="競賽一本地模擬：400 人候選池")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--data", required=True, type=Path)
    b.add_argument("--out", required=True, type=Path)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--players-per-rank", type=int, default=40)
    b.add_argument("--min-games", type=int, default=120)
    b.add_argument("--cand-games", type=int, default=100)
    b.add_argument("--q-min", type=int, default=5)
    b.add_argument("--q-max", type=int, default=20)
    b.add_argument("--closed-set", action="store_true")
    b.add_argument("--color-split", action="store_true",
                   help="壓力測試：候選全是一種執色、題目全是另一種執色")
    b.add_argument("--avoid", nargs="*", type=Path, default=[], help="不要和這些池的玩家重疊")
    b.add_argument("--force", action="store_true")
    i = sub.add_parser("info")
    i.add_argument("--pool", required=True, type=Path)
    s = sub.add_parser("selftest")
    s.add_argument("--pool", required=True, type=Path)
    h = sub.add_parser("habits", help="看開局習慣有多固定")
    h.add_argument("--data", required=True, type=Path)
    h.add_argument("--min-games", type=int, default=120)
    a = ap.parse_args(argv)
    {"build": cmd_build, "info": cmd_info, "selftest": cmd_selftest, "habits": cmd_habits}[a.cmd](a)


if __name__ == "__main__":
    main()
