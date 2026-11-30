"""競賽一（task1_*）的正確性檢查。不需要真資料、不需要 GPU，CPU 約 30 秒。

    python -m tests.test_task1

檢查項目
  * 模擬池：題目/候選不重疊、正解對得上、排除清單涵蓋保留玩家所有棋譜、按等級分層
  * 計分：作弊 = 1、正解固定第 3 名 = e^-2、同分取悲觀名次
  * 風格特徵：整盤視窗時與競賽二 feature_baseline_rank.game_features 完全相同
  * 對稱：8 種變換互不相同、正規化對任意變換不變
  * 語言模型分數：稀疏矩陣公式與逐 token 暴力計算只差一個「每題常數」
  * 端到端：埋了「每位玩家固定第一手」的假資料，指紋方法要接近滿分
"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.feature_baseline_rank import game_features  # noqa: E402
from src.go_board import STRIDE, encode  # noqa: E402
from src.make_fake_games import main as make_fake  # noqa: E402
from src import task1_sim as sim  # noqa: E402
from src import task1_fingerprint as fpm  # noqa: E402

ok = 0
fail = []


def check(name, cond, extra=""):
    global ok
    if cond:
        ok += 1
    else:
        fail.append(f"{name} {extra}")
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"   {extra}" if extra and not cond else ""))


tmp = Path(tempfile.mkdtemp(prefix="task1_test_"))
data = tmp / "fake"
make_fake(["--out", str(data), "--games", "6000", "--players", "200", "--moves", "60", "--seed", "3"])

# 埋一個身分訊號：每位玩家的第一手（目標玩家自己的第一手）固定在他專屬的點
sid = np.load(data / "set_id.npy")
tc = np.load(data / "target_color.npy")
off = np.load(data / "offsets.npy")
mv = np.load(data / "moves.npy")
rng = np.random.default_rng(0)
habit = rng.choice(np.arange(361), size=sid.max() + 1, replace=True)
for g in range(sid.size):
    t = 0 if tc[g] == 1 else 1
    if rng.random() < 0.9:
        mv[off[g] + t] = encode(int(habit[sid[g]]), int(tc[g]))
np.save(data / "moves.npy", mv)

labels = np.load(data / "labels.npy").astype(np.int64)

# ---------------------------------------------------------------- 模擬池
print("== 模擬池 ==")
pool_d = build = sim.build_pool(sid, labels, seed=1, players_per_rank=4, min_games=25,
                                cand_games=20, q_min=2, q_max=5)
sim.save_pool(pool_d, tmp / "pool", {"test": True})
P = sim.Pool(tmp / "pool")
check("題目與候選棋譜不重疊", np.intersect1d(P.q_games, P.cand_games.ravel()).size == 0)
check("正解對得上玩家", np.all(P.cand_player[P.q_true] == P.q_player))
own = all(np.all(sid[P.cand_games[j]] == P.cand_player[j]) for j in range(P.n_c))
check("候選棋譜都屬於該候選人", own)
own_q = all(np.all(sid[P.q(i)] == P.q_player[i]) for i in range(P.n_q))
check("題目棋譜都屬於該玩家", own_q)
all_games = np.nonzero(np.isin(sid, P.players))[0]
check("開放集：保留玩家的所有棋譜都被排除", np.array_equal(np.sort(P.exclude_games), all_games))
n = P.q_sizes()
check("題目盤數在 2~5", n.min() >= 2 and n.max() <= 5)
lab_count = np.bincount(P.player_label, minlength=10)
check("每個等級最多 4 人", lab_count.max() <= 4)
check("候選順序與題目順序不同", not np.array_equal(P.q_true, np.arange(P.n_q)))
closed = sim.build_pool(sid, labels, seed=1, players_per_rank=4, min_games=25,
                        cand_games=20, q_min=2, q_max=5, closed_set=True)
check("封閉集：只排除被抽到的棋譜",
      closed["exclude_games"].size == closed["cand_games"].size + closed["q_games"].size)
p2 = sim.build_pool(sid, labels, seed=2, players_per_rank=4, min_games=25,
                    cand_games=20, q_min=2, q_max=5, avoid_players=P.players)
check("--avoid：第二個池和第一個不重疊", np.intersect1d(p2["players"], P.players).size == 0)

# ---------------------------------------------------------------- 計分
print("== 計分 ==")
oracle = np.zeros((P.n_q, P.n_c))
oracle[np.arange(P.n_q), P.q_true] = 1
check("作弊 = 1", sim.evaluate(oracle, P)["score"] == 1.0)
third = np.zeros((P.n_q, P.n_c))
third[np.arange(P.n_q), P.q_true] = 5
for i in range(P.n_q):
    others = [j for j in range(P.n_c) if j != P.q_true[i]][:2]
    third[i, others] = 9
check("固定第 3 名 = e^-2", abs(sim.evaluate(third, P)["score"] - math.exp(-2)) < 1e-4)
check("全部同分 = 0（悲觀名次）", sim.evaluate(np.zeros((P.n_q, P.n_c)), P)["score"] == 0.0)
top = sim.rank_candidates(third, 5)
check("rank_candidates 由高到低", np.all(third[np.arange(P.n_q)[:, None], top][:, :-1]
                                       >= third[np.arange(P.n_q)[:, None], top][:, 1:]))

# ---------------------------------------------------------------- 特徵
print("== 特徵 ==")
G = fpm.Games(data)
same = all(np.allclose(game_features(G.mv(g), int(G.tcolor[g])), fpm.style_features(G.mv(g), int(G.tcolor[g])))
           for g in range(0, G.n, 37))
check("style_features 整盤 = game_features", same)
f30 = fpm.style_features(G.mv(0), int(G.tcolor[0]), 0, 30)
check("前 30 手視窗的手數特徵 = 30", f30[0] == 30.0)
tok = fpm.game_tokens(G.mv(0), int(G.tcolor[0]), 30, None, 10)
check("去掉前 30 手時沒有開局 token", all(tok[f][1].size == 0 for f in ("o1", "o2", "o3")))
tok = fpm.game_tokens(G.mv(0), int(G.tcolor[0]), 0, None, 10)
colors = (G.mv(0)[tok["o1"][0]] // STRIDE + 1)
check("開局 token 只來自目標玩家", np.all(colors == G.tcolor[0]))

# ---------------------------------------------------------------- 對稱
print("== 對稱 ==")
check("8 種對稱互不相同", len({tuple(m) for m in fpm.SYM}) == 8)
inv = True
for g in range(0, G.n, 101):
    m0 = G.mv(g)
    c0 = fpm.apply_sym(m0, fpm.canonical_sym(m0))
    for k in range(8):
        m1 = fpm.apply_sym(m0, k)
        inv &= np.array_equal(fpm.apply_sym(m1, fpm.canonical_sym(m1)), c0)
check("對稱正規化對任意變換不變", inv)

# ---------------------------------------------------------------- 語言模型公式
print("== 語言模型分數 ==")
r = np.random.default_rng(5)
n_tok, n_ctx = 12, 3
tok_ctx = r.integers(0, n_ctx, n_tok)
C = sp.csr_matrix(r.poisson(1.0, (4, n_tok)).astype(float))
Q = sp.csr_matrix(r.poisson(0.7, (3, n_tok)).astype(float))
bg = r.poisson(5.0, n_tok).astype(float)


class _V:
    pass


v = _V()
v.tok_ctx = tok_ctx
v.ctx_matrix = lambda: sp.csr_matrix((np.ones(n_tok), (np.arange(n_tok), tok_ctx)), shape=(n_tok, n_ctx))
alpha, vs = 2.0, 7
S = fpm.lm_scores(Q, C, bg, v, alpha, vs)
bg_ctx = np.array([bg[tok_ctx == k].sum() for k in range(n_ctx)])
p_bg = (bg + 1.0 / vs) / (bg_ctx[tok_ctx] + 1.0)
Cd = C.toarray()
nctx = np.array([[Cd[c, tok_ctx == k].sum() for k in range(n_ctx)] for c in range(4)])
brute = np.array([[(Q.toarray()[q] * np.log((Cd[c] + alpha * p_bg) / (nctx[c, tok_ctx] + alpha))).sum()
                   for c in range(4)] for q in range(3)])
d = S - brute
check("稀疏公式 = 暴力計算 + 每題常數", np.allclose(d - d[:, :1], 0, atol=1e-9))

# ---------------------------------------------------------------- 端到端
print("== 端到端（埋了第一手習慣的假資料）==")
# 假資料的其餘棋步是均勻亂下的（真實棋譜不會），前 10 手會產生大量巧合配對；
# 這裡只看埋了習慣的那一手（n_open=2），檢查管線本身有沒有把訊號接起來。
cfg = fpm.FPConfig(bg_games=3000, n_open=2)
cand, query = fpm.pool_docs(P)
excl = P.exclude_mask(G.n)
bgd = fpm.background_docs(G, excl, cfg.bg_games, 0)
bg_games = np.concatenate(bgd)
check("背景棋譜不含保留玩家", not np.isin(sid[bg_games], P.players).any())
sig = fpm.signal_matrices(G, cand, query, bgd, sim.WINDOWS["all"], cfg, verbose=False)
res = sim.evaluate(fpm.fuse(sig, {"lm_o1": 1.0}), P)
check("指紋方法抓到第一手習慣（score > 0.9）", res["score"] > 0.9, str(res))
res_t = sim.evaluate(fpm.fuse(sig, {"tfidf_o1": 1.0}), P)
check("TF-IDF 版也抓得到（score > 0.8）", res_t["score"] > 0.8, str(res_t))
rnd = sim.evaluate(fpm.fuse(sig, {"lm_rel": 1.0}), P)
check("沒有埋訊號的 rel 接近亂猜（< 0.3）", rnd["score"] < 0.3, str(rnd))
cfg_c = fpm.FPConfig(bg_games=3000, n_open=10, canon=True)
s_plain = fpm.signal_matrices(G, cand, query, bgd, sim.WINDOWS["all"], cfg_c, verbose=False)
s_strs = fpm.signal_matrices(G, cand, query, bgd, sim.WINDOWS["all"], cfg_c, verbose=False, stress_seed=3)
check("正規化版：測試端被隨機旋轉/翻轉，相似度矩陣完全不變",
      s_plain.keys() == s_strs.keys() and all(np.allclose(s_plain[k], s_strs[k]) for k in s_plain))
cfg_a = fpm.FPConfig(bg_games=3000, n_open=10)
s_abs = fpm.signal_matrices(G, cand, query, bgd, sim.WINDOWS["all"], cfg_a, verbose=False, stress_seed=3)
check("原版：測試端被變換時開局訊號會變（壓力測試有作用）",
      not np.allclose(s_abs["lm_o1"], fpm.signal_matrices(G, cand, query, bgd, sim.WINDOWS["all"], cfg_a,
                                                           verbose=False)["lm_o1"]))
check("風格統計本身對稱不變", np.allclose(s_abs["style"], fpm.signal_matrices(
    G, cand, query, bgd, sim.WINDOWS["all"], cfg_a, verbose=False)["style"]))

# ---------------------------------------------------------------- 提交檢查
print("== 提交檢查 ==")
import csv  # noqa: E402

from src import task1_submit as subm  # noqa: E402

tdir = tmp / "tests"
tdir.mkdir()
for split, pre in subm.SPLITS.items():
    with subm.std_csv(tdir, "test", split).open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["question_id", "num_games"] + [f"sgf_{i}" for i in range(1, 21)] + [f"color_{i}" for i in range(1, 21)])
        for q in range(3):
            w.writerow([f"{pre}_q_{q + 1:04d}", 1, "(;SZ[19];B[pd])"] + [""] * 19 + ["B"] + [""] * 19)
    with subm.std_csv(tdir, "cand", split).open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["game_id", "player_id", "sgf_content", "color"])
        for p in range(6):
            w.writerow([f"{pre}_g_{p}", f"{pre}_p_{p}", "(;SZ[19];B[pd])", "B"])


def _write_sub(rows, name):
    path = tmp / name
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"])
        w.writerows(rows)
    return path


good = [[f"{pre}_q_{q + 1:04d}"] + [f"{pre}_p_{p}" for p in range(5)]
        for pre in ("pub", "priv", "pub2", "priv2") for q in range(3)]
check("官方檔名：public2 -> test2_public / candidates2_public",
      subm.std_name("test", "public2") == "player_identification_test2_public.csv"
      and subm.std_name("cand", "private2") == "player_identification_candidates2_private.csv"
      and subm.std_name("test", "private") == "player_identification_test_private.csv")
check("ID 前綴：pub2_ / priv2_ / pub_ / priv_ 分得開",
      [subm.split_of(x) for x in ("pub2_q_0001", "priv2_p_x", "pub_q_0001", "priv_g_1", "q_1")]
      == ["public2", "private2", "public", "private", None])
check("4 份測試檔都找得到、順序 pub→priv→pub2→priv2", subm.active_splits(tdir) == list(subm.SPLITS)
      and subm.required_splits(tdir) == list(subm.SPLITS))
check("正確的 submission 通過", subm.validate(_write_sub(good, "ok.csv"), tdir) == [])
bad = [r[:] for r in good]
bad[0][2] = bad[0][1]
check("五人重複會被擋", len(subm.validate(_write_sub(bad, "dup.csv"), tdir)) > 0)
bad = [r[:] for r in good]
bad[6][1] = "pub_p_0"
check("pub2 題填 pub_ 玩家（舊候選庫）會被擋", any("前綴" in x for x in subm.validate(_write_sub(bad, "p2.csv"), tdir)))
check("只交舊版 800 列（pub/priv）會被擋",
      any("列數" in x for x in subm.validate(_write_sub(good[:6], "old800.csv"), tdir)))
bad = good[:3] + good[6:9] + good[3:6] + good[9:]
check("pub2 排在 priv 前面會被擋（順序）", any("順序" in x for x in subm.validate(_write_sub(bad, "ord2.csv"), tdir)))
bad = [r[:] for r in good]
bad[0][1] = "priv_p_0"
check("pub 題填 priv 玩家會被擋", len(subm.validate(_write_sub(bad, "pool.csv"), tdir)) > 0)
check("缺題會被擋", len(subm.validate(_write_sub(good[:-1], "miss.csv"), tdir)) > 0)
bad = [r[:] for r in good]
bad[0][0] = "pub_q_9999"
check("未知 question_id 會被擋", any("未知" in x for x in subm.validate(_write_sub(bad, "unk.csv"), tdir)))
bad = [r[:] for r in good]
bad[0][5] = ""
check("Top-5 有空欄會被擋", any("未滿" in x for x in subm.validate(_write_sub(bad, "empty.csv"), tdir)))
bad = [r[:] for r in good]
bad[3][1] = "pub_p_0"
check("priv 題填 pub_ 前綴的玩家會被擋（前綴檢查）",
      any("前綴" in x for x in subm.validate(_write_sub(bad, "pre.csv"), tdir)))
p_bom = tmp / "bom_sub.csv"
p_bom.write_bytes(subm.BOM + _write_sub(good, "tmp_ok.csv").read_bytes())
check("submission 帶 BOM 會被擋", any("BOM" in x for x in subm.validate(p_bom, tdir)))
hdr = tmp / "hdr.csv"
hdr.write_text("qid,top_1,top_2,top_3,top_4,top_5\n" + "\n".join(",".join(r) for r in good) + "\n", encoding="utf-8")
check("表頭不對會被擋", any("表頭" in x for x in subm.validate(hdr, tdir)))

# 官方 CSV 若帶 BOM：題目 ID 照讀、打包也正常
bdir = tmp / "tests_bom"
bdir.mkdir()
for split in subm.SPLITS:
    for f in (subm.test_csv(tdir, split), subm.cand_csv(tdir, split)):
        (bdir / f.name).write_bytes(subm.BOM + f.read_bytes())
check("帶 BOM 的題目檔：question_id 讀得到", subm.read_question_ids(bdir, "public") == subm.read_question_ids(tdir, "public"))
check("帶 BOM 的候選檔：player_id 讀得到", subm.read_candidates(bdir, "public") == subm.read_candidates(tdir, "public"))
out_q = subm._pack(subm.test_csv(bdir, "public"), tmp / "bomwork" / "task1_query_public")
import json as _json  # noqa: E402
check("帶 BOM 的題目檔可以打包，題號正確",
      _json.loads((out_q / "set_keys.json").read_text(encoding="utf-8")) == subm.read_question_ids(tdir, "public"))
check("帶 BOM 的副本只建一次（第二次不重寫）",
      subm._clean_csv(subm.test_csv(bdir, "public"), tmp / "bomwork").stat().st_mtime_ns
      == subm.test_csv(bdir, "public").stat().st_mtime_ns)
check("原本的通過檔仍然通過", subm.validate(_write_sub(good, "ok2.csv"), tdir) == [])

bad = [r[:] for r in good]
bad[0], bad[1] = bad[1], bad[0]
check("題目順序和測試檔不一致會被擋（官方提交前檢查第 2 點）",
      any("順序" in x for x in subm.validate(_write_sub(bad, "order.csv"), tdir)))

# 官方簡報與 README 的測試檔名不一致：用簡報式檔名、混入棋力題目檔與訓練檔，也要找得到
import shutil  # noqa: E402
ldir = tmp / "tests_renamed"
ldir.mkdir()
shutil.copy(subm.test_csv(tdir, "public"), ldir / "player_test_public.csv")
shutil.copy(subm.test_csv(tdir, "private"), ldir / "player_test_private.csv")
shutil.copy(subm.cand_csv(tdir, "public"), ldir / "candidates_public.csv")
shutil.copy(subm.cand_csv(tdir, "private"), ldir / "candidates_private.csv")
shutil.copy(subm.test_csv(tdir, "public"), ldir / "rank_test_public.csv")        # 表頭一樣的棋力題目檔
(ldir / "train_A.csv").write_text("player_id,game_id,rank,color,sgf_content\nx,g,A,B,(;B[pd])\n", encoding="utf-8")
loc = subm.locate_tests(ldir)
check("簡報式檔名也找得到 4 個檔，而且不會誤抓棋力題目檔",
      loc.get(("test", "public")) == ldir / "player_test_public.csv"
      and loc.get(("cand", "private")) == ldir / "candidates_private.csv" and len(loc) == 4)
check("簡報式檔名：題目 ID 照讀", subm.read_question_ids(ldir, "private") == subm.read_question_ids(tdir, "private"))
ndir = tmp / "tests_noname"
ndir.mkdir()
shutil.copy(subm.test_csv(tdir, "public"), ndir / "player_q1.csv")
shutil.copy(subm.test_csv(tdir, "private"), ndir / "player_q2.csv")
shutil.copy(subm.cand_csv(tdir, "public"), ndir / "c1.csv")
shutil.copy(subm.cand_csv(tdir, "private"), ndir / "c2.csv")
loc2 = subm.locate_tests(ndir)
check("檔名看不出 public/private 時，用 ID 前綴判斷",
      loc2.get(("test", "private")) == ndir / "player_q2.csv" and loc2.get(("cand", "public")) == ndir / "c1.csv")
check("正式目錄只有第一版 4 個檔：要求 4 份、少的兩份列為問題",
      subm.required_splits(ndir) == list(subm.SPLITS)
      and any("public2" in x for x in subm.validate(_write_sub(good[:6], "old_only.csv"), ndir)))
(ndir / "answers_public.csv").write_text("question_id,player_id\n", encoding="utf-8")
check("模擬目錄（有答案檔）只有第一版兩份也算完整",
      subm.required_splits(ndir) == ["public", "private"] and subm.validate(_write_sub(good[:6], "sim_ok.csv"), ndir) == [])
vdir = tmp / "tests_v2_renamed"
vdir.mkdir()
for split, nm in (("public", "player_test_public.csv"), ("private", "player_test_private.csv"),
                  ("public2", "player_test2_public.csv"), ("private2", "player_test2_private.csv")):
    shutil.copy(subm.test_csv(tdir, split), vdir / nm)
for split, nm in (("public", "candidates_public.csv"), ("private", "candidates_private.csv"),
                  ("public2", "candidates2_public.csv"), ("private2", "cands_b.csv")):
    shutil.copy(subm.cand_csv(tdir, split), vdir / nm)
loc3 = subm.locate_tests(vdir)
check("第二版改名也找得到：檔名帶 2 或 ID 前綴 priv2_",
      len(loc3) == 8 and loc3.get(("test", "public2")) == vdir / "player_test2_public.csv"
      and loc3.get(("cand", "private2")) == vdir / "cands_b.csv" and loc3.get(("cand", "public")) == vdir / "candidates_public.csv")

# 官方簡報的 SGF 範例帶表頭（FF/GM/SZ/KM/PB/PW）：只取落子，PB/PW 不會被當成落子
full = "(;FF[4]GM[1]SZ[19]KM[7.5]PB[B]PW[W];B[pd];W[dp];B[];W[tt];B[pp])"
mv_full = subm.sgf_to_packed.moves_from_text(full, subm.sgf_to_packed.SGF_MOVE_RE)
check("帶表頭的 SGF 解析正確（含 pass）",
      mv_full.tolist() == [encode(3 * 19 + 15, 1), encode(15 * 19 + 3, 2), encode(361, 1), encode(361, 2),
                           encode(15 * 19 + 15, 1)])

mv0 = G.mv(0)
check("棋譜轉回 SGF 再解析一致",
      np.array_equal(subm.sgf_to_packed.moves_from_text(subm.moves_to_sgf(mv0), subm.sgf_to_packed.SGF_MOVE_RE), mv0))

# ---------------------------------------------------------------- 備案（截斷 / 執色相反）
print("== 備案 ==")
from src import task1_patterns as pat  # noqa: E402

inv_sym = inv_col = True
for g in range(0, G.n, 397):
    m0, tc0 = G.mv(g), int(G.tcolor[g])
    a0 = pat.robust_tokens(m0, tc0, 0, None)
    for k in range(8):
        b0 = pat.robust_tokens(fpm.apply_sym(m0, k), tc0, 0, None)
        inv_sym &= all(np.array_equal(a0[f][1], b0[f][1]) for f in ("p3", "p5"))
    sw = ((m0.astype(np.int64) % STRIDE) + STRIDE * (1 - m0.astype(np.int64) // STRIDE)).astype(np.int16)
    b1 = pat.robust_tokens(sw, 3 - tc0, 0, None)
    inv_col &= all(np.array_equal(a0[f][1], b1[f][1]) for f in ("p3", "p5"))
check("棋形 token 對 8 種旋轉翻轉不變", inv_sym)
check("棋形 token 黑白互換不變（記的是我方/對方）", inv_col)
oc = pat.robust_tokens(G.mv(0), int(G.tcolor[0]), 0, None)["oc"]
check("oc 只取自己的前 5 手", oc[1].size <= pat.OC_OPEN and np.array_equal(oc[0], np.arange(oc[1].size)))

inv_sym9 = inv_col9 = True
n_p9 = 0
for g in range(0, G.n, 397):
    m0, tc0 = G.mv(g), int(G.tcolor[g])
    a9 = pat.shape_tokens(m0, tc0, 0, None)["p9"]
    n_p9 += a9[1].size
    for k in range(8):
        inv_sym9 &= np.array_equal(a9[1], pat.shape_tokens(fpm.apply_sym(m0, k), tc0, 0, None)["p9"][1])
    sw = ((m0.astype(np.int64) % STRIDE) + STRIDE * (1 - m0.astype(np.int64) // STRIDE)).astype(np.int16)
    inv_col9 &= np.array_equal(a9[1], pat.shape_tokens(sw, 3 - tc0, 0, None)["p9"][1])
    own = (m0.astype(np.int64) // STRIDE + 1 == tc0) & (m0.astype(np.int64) % STRIDE < 361)
    inv_col9 &= a9[1].size == int(own.sum())
check("大棋形 p9 對 8 種旋轉翻轉不變、黑白互換不變、每手一個 token", inv_sym9 and inv_col9 and n_p9 > 0)
r9 = pat.shape_tokens(G.mv(0), int(G.tcolor[0]), 0, None)["p9"]
check("大棋形 p9：階段寫在 token 高位", np.array_equal(r9[1] >> 61, r9[0]))

rtc = np.random.default_rng(9).integers(1, 3, sid.size).astype(np.int8)   # 假資料每人只有一種執色，這裡隨機給
cs = sim.build_pool(sid, labels, seed=4, players_per_rank=3, cand_games=8, q_min=2, q_max=4,
                    tcolor=rtc, color_split=True)
c_col = [set(rtc[cs["cand_games"][j]].tolist()) for j in range(cs["cand_games"].shape[0])]
qo = cs["q_offsets"]
q_col = [set(rtc[cs["q_games"][qo[i]:qo[i + 1]]].tolist()) for i in range(qo.size - 1)]
check("執色相反考場：每位候選人只有一種執色", all(len(c) == 1 for c in c_col))
check("執色相反考場：題目和正解候選人執色相反",
      all(len(q_col[i]) == 1 and q_col[i] != c_col[cs["q_true"][i]] for i in range(len(q_col))))
check("執色相反考場：題目與候選棋譜不重疊", np.intersect1d(cs["q_games"], cs["cand_games"].ravel()).size == 0)

mv_long = G.mv(0)
tk_full = fpm.game_tokens(mv_long[30:], int(G.tcolor[0]), 0, None, 10)
tok_t, sty_t = fpm.extract_docs(G, [np.array([0])], (0, None), 10, trunc=30)
check("trunc：等於先砍掉前 30 手再抽", np.array_equal(np.sort(tok_t["o1"][2]), np.sort(np.unique(tk_full["o1"][1]))))
check("trunc：手數特徵是砍掉後的長度", sty_t[1][0][0] == float(mv_long.size - 30))

fb = fpm.fallback_config()
check("備案設定：開啟棋形特徵、權重含 tfidf_p5", fb.robust and "tfidf_p5" in fb.weights and "lm_o2" not in fb.weights)
v3 = fpm.v3_config()
check("fp_v3 設定：開啟棋形與大棋形，權重含開局、棋形、大棋形，全部非負",
      v3.robust and v3.shape and all(v3.weights.get(k, 0) > 0 for k in ("lm_o1", "lm_o3", "lm_p5", "tfidf_p9"))
      and min(v3.weights.values()) >= 0 and fpm.FPConfig().weights != v3.weights)
tok9, _ = fpm.extract_docs(G, [np.array([0, 1])], (0, None), 10, robust=True, shape=True)
check("extract_docs(shape=True) 產生 p9", "p9" in tok9 and tok9["p9"][2].size > 0)

base_row = {"corner": 0.98, "length": 222.0, "ratio": 0.84, "mono": 0.02}
def rows(**kw):
    out = []
    for name in ("task1_cand_public", "task1_query_public"):
        r = dict(base_row, name=name)
        r.update(kw.get(name.split("_")[1], {}))
        out.append(r)
    return out
check("建議：正常 -> 預設", subm.recommend_mode(rows(), 222.0)[0] == "")
check("建議：截斷 -> --fallback", subm.recommend_mode(rows(query={"corner": 0.3}), 222.0)[0] == "--fallback")
check("建議：旋轉翻轉 -> --canon", subm.recommend_mode(rows(cand={"ratio": 0.13}, query={"ratio": 0.12}), 222.0)[0] == "--canon")
check("建議：候選與題目都單色 -> --fallback",
      subm.recommend_mode(rows(cand={"mono": 0.95}, query={"mono": 0.9}), 222.0)[0] == "--fallback")
check("建議：只有題目單色 -> 預設", subm.recommend_mode(rows(query={"mono": 0.9}), 222.0)[0] == "")
check("建議：兩邊都只有黑棋（官方測試集）-> 預設",
      subm.recommend_mode(rows(cand={"mono": 1.0, "black": 1.0}, query={"mono": 1.0, "black": 1.0}), 222.0)[0] == "")
two = rows(cand={"mono": 1.0, "black": 1.0}, query={"mono": 1.0, "black": 1.0})
two += [dict(base_row, name="task1_cand_public2", mono=0.01, black=0.5),
        dict(base_row, name="task1_query_public2", mono=0.45, black=0.5)]
check("建議：舊版兩邊全黑＋第二版混色（11/11 官方）-> 預設", subm.recommend_mode(two, 222.0)[0] == "")
check("建議：候選全黑、題目全白 -> --fallback",
      subm.recommend_mode(rows(cand={"mono": 1.0, "black": 1.0}, query={"mono": 1.0, "black": 0.0}), 222.0)[0]
      == "--fallback")

# ---------------------------------------------------------------- 端到端：4 份測試 CSV -> 1,600 列格式（v2026-11-12）
print("== 端到端 predict（4 份）==")
import contextlib, io  # noqa: E402
from src import task1_level as _lv  # noqa: E402
lvl_w2 = _lv.LEVEL_V2["w"]
check("fp_t2 設定：訊號家族和 fp_v3 相同、權重不同且非負",
      fpm.t2_config().robust and fpm.t2_config().shape and fpm.t2_config().weights != v3.weights
      and min(fpm.t2_config().weights.values()) >= 0)
e2e = tmp / "e2e_tests"
e2e.mkdir()
Ge = fpm.Games(data)
rng_e = np.random.default_rng(11)
players_e = rng_e.permutation(np.unique(Ge.set_id))
answers = {}
for k, (split, pre) in enumerate(subm.SPLITS.items()):
    n_c = 10 if split.endswith("2") else 20
    ps = players_e[k * 12:(k + 1) * 12]
    crow, qrow = [], []
    for j, p_ in enumerate(ps):
        gs = rng_e.permutation(np.nonzero(Ge.set_id == p_)[0])
        for g in gs[:n_c]:
            crow.append([f"{pre}_g_{len(crow):07d}", f"{pre}_p_{j:04d}", subm.moves_to_sgf(Ge.mv(int(g))),
                         "B" if Ge.tcolor[g] == 1 else "W"])
        qg = gs[n_c:n_c + 2]
        qid = f"{pre}_q_{j:04d}"
        answers[qid] = f"{pre}_p_{j:04d}"
        qrow.append([qid, len(qg)] + [subm.moves_to_sgf(Ge.mv(int(g))) for g in qg] + [""] * (20 - len(qg))
                    + ["B" if Ge.tcolor[g] == 1 else "W" for g in qg] + [""] * (20 - len(qg)))
    with subm.std_csv(e2e, "cand", split).open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["game_id", "player_id", "sgf_content", "color"]); w.writerows(crow)
    with subm.std_csv(e2e, "test", split).open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["question_id", "num_games"] + [f"sgf_{i}" for i in range(1, 21)] + [f"color_{i}" for i in range(1, 21)])
        w.writerows(qrow)
out_e = tmp / "e2e_sub.csv"
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    subm.main(["predict", "--train", str(data), "--tests", str(e2e), "--work", str(tmp / "e2e_work"), "--out", str(out_e)])
log = buf.getvalue()
rows_e = list(csv.reader(out_e.open(encoding="utf-8")))[1:]
check("端到端：4 份共 48 題、順序 pub→priv→pub2→priv2、檢查通過",
      len(rows_e) == 48 and [r[0].split("_")[0] for r in rows_e[::12]] == ["pub", "priv", "pub2", "priv2"]
      and "提交前檢查：全部通過" in log, log[-300:])
check("端到端：新增測試集用 fp_t2 權重（模式行有寫）", "新增測試集用 fp_t2 權重" in log)
p1 = np.mean([r[1] == answers[r[0]] for r in rows_e])
check("端到端：埋了第一手習慣的假資料，Top-1 遠高於亂猜（1/12）", p1 > 0.5, f"P@1 {p1:.2f}")
buf2 = io.StringIO()
lvdir = tmp / "e2e_level"
lvdir.mkdir()
for split in subm.SPLITS:          # 假的等級機率：每盤都一樣 -> 等級訊號全為常數，排序必須和不加時完全相同
    for kind in ("cand", "query"):
        n_g = int(np.load(tmp / "e2e_work" / f"task1_{kind}_{split}" / "offsets.npy").size - 1)
        for side in ("tgt", "opp"):
            np.save(lvdir / f"probs_{kind}_{split}_{side}.npy", np.full((n_g, 10), 0.1))
with contextlib.redirect_stdout(buf2):
    subm.main(["predict", "--train", str(data), "--tests", str(e2e), "--work", str(tmp / "e2e_work"),
               "--out", str(tmp / "e2e_lv.csv"), "--level-dir", str(lvdir)])
log2 = buf2.getvalue()
check("等級訊號預設兩組都加：新增測試集用 LEVEL_V2 的權重",
      "兩組測試集都加" in log2 and f"public2: 等級訊號用在 12 題（盤數 ≤ 20，權重 {lvl_w2}）" in log2, log2[-400:])
check("等級機率全是常數時，結果和不加完全相同",
      list(csv.reader((tmp / "e2e_lv.csv").open(encoding="utf-8"))) == list(csv.reader(out_e.open(encoding="utf-8"))))
buf3 = io.StringIO()
with contextlib.redirect_stdout(buf3):
    subm.main(["predict", "--train", str(data), "--tests", str(e2e), "--work", str(tmp / "e2e_work"),
               "--out", str(tmp / "e2e_lv1.csv"), "--level-dir", str(lvdir), "--no-level-v2"])
check("--no-level-v2：只加在原測試集", "只加在原測試集" in buf3.getvalue() and "public2: 等級訊號" not in buf3.getvalue())
# 風格訊號：假的每盤特徵（每位玩家一個固定的平均）只給 public2 / private2 -> 這兩份改用風格、原測試集照舊用等級
from src import task1_style as sty_e  # noqa: E402
rng_f = np.random.default_rng(31)
NM = [f"f{k}" for k in range(20)] + ["hd1", "black"]
def _fx(mean, n_):
    return np.column_stack([mean + rng_f.normal(0, 0.3, (n_, 20)), np.zeros((n_, 2))]).astype(np.float32)
ref_p = np.repeat(np.arange(120), 8)
ref_X = np.concatenate([_fx(rng_f.normal(0, 1, 20), 8) for _ in range(120)])
ref_path = tmp / "ref_feats.npz"
np.savez(ref_path, X=ref_X, player=ref_p, names=np.array(NM))
stdir = tmp / "e2e_style"
stdir.mkdir()
who = {}
for split in ("public2", "private2"):
    for kind in ("cand", "query"):
        gpk = fpm.Games(tmp / "e2e_work" / f"task1_{kind}_{split}")
        keys_e = _json.loads((gpk.root / "set_keys.json").read_text(encoding="utf-8"))
        Xs = np.zeros((gpk.n, 22), np.float32)
        for g_ in range(gpk.n):
            key = keys_e[int(gpk.set_id[g_])]
            pid_ = answers.get(key, key)                    # 題目 -> 正解玩家；候選 -> 自己
            who.setdefault(pid_, rng_f.normal(0, 1, 20))
            Xs[g_] = _fx(who[pid_], 1)[0]
        np.savez(sty_e.feats_path(stdir, kind, split), X=Xs, names=np.array(NM), games=np.arange(gpk.n))
buf4 = io.StringIO()
with contextlib.redirect_stdout(buf4):
    subm.main(["predict", "--train", str(data), "--tests", str(e2e), "--work", str(tmp / "e2e_work"),
               "--out", str(tmp / "e2e_sty.csv"), "--level-dir", str(lvdir), "--style-dir", str(stdir),
               "--style-ref", str(ref_path)])
log4 = buf4.getvalue()
rows_s = list(csv.reader((tmp / "e2e_sty.csv").open(encoding="utf-8")))[1:]
check("風格訊號：只用在有特徵的 public2 / private2，那兩份不再加等級；原測試集照舊",
      "public2: 風格訊號" in log4 and "private2: 風格訊號" in log4 and "public2: 等級訊號" not in log4
      and "public: 等級訊號" in log4 and "public: 風格訊號" not in log4 and "提交前檢查：全部通過" in log4, log4[-500:])
check("風格訊號：原測試集的列完全不變；新增測試集（假特徵很準）第 1 名全對",
      rows_s[:24] == rows_e[:24] and all(r[1] == answers[r[0]] for r in rows_s[24:]))
try:
    with contextlib.redirect_stdout(io.StringIO()):
        subm.main(["predict", "--train", str(data), "--tests", str(e2e), "--work", str(tmp / "e2e_work"),
                   "--out", str(tmp / "x.csv"), "--style-dir", str(stdir)])
    bad = False
except SystemExit:
    bad = True
check("--style-dir 沒給 --style-ref 會停下來", bad)
# 向量訊號（v2026-11-12d）：假的每盤向量（每位玩家一個方向）只給 public2 / private2
from src import task1_embed as emb_e  # noqa: E402
edir = tmp / "e2e_emb"
edir.mkdir()
dirs = {}
for split in ("public2", "private2"):
    for kind in ("cand", "query"):
        gpk = fpm.Games(tmp / "e2e_work" / f"task1_{kind}_{split}")
        keys_e = _json.loads((gpk.root / "set_keys.json").read_text(encoding="utf-8"))
        V = np.zeros((gpk.n, 16), np.float16)
        for g_ in range(gpk.n):
            key = keys_e[int(gpk.set_id[g_])]
            pid_ = answers.get(key, key)
            dirs.setdefault(pid_, rng_f.normal(0, 1, 16))
            v = dirs[pid_] + rng_f.normal(0, 0.2, 16)
            V[g_] = v / np.linalg.norm(v)
        np.save(emb_e.vec_path(edir, kind, split), V)
check("has_vectors：public2 有、public 沒有", emb_e.has_vectors(edir, "public2") and not emb_e.has_vectors(edir, "public"))
buf5 = io.StringIO()
with contextlib.redirect_stdout(buf5):
    subm.main(["predict", "--train", str(data), "--tests", str(e2e), "--work", str(tmp / "e2e_work"),
               "--out", str(tmp / "e2e_emb.csv"), "--level-dir", str(lvdir), "--style-dir", str(stdir),
               "--style-ref", str(ref_path), "--emb-dir", str(edir)])
log5 = buf5.getvalue()
rows_m = list(csv.reader((tmp / "e2e_emb.csv").open(encoding="utf-8")))[1:]
check("向量＋風格：新增測試集風格權重 10、向量權重 3，不再加等級；原測試集照舊",
      f"public2: 風格訊號" in log5 and f"權重 {emb_e.STYLE_W_WITH_EMB}，不再加等級訊號" in log5
      and f"public2: 向量訊號" in log5 and f"權重 {emb_e.EMB_W}）" in log5 and "public2: 等級訊號" not in log5
      and "public: 等級訊號" in log5 and "public: 向量訊號" not in log5 and "提交前檢查：全部通過" in log5, log5[-600:])
check("向量＋風格：原測試集的列不變；新增測試集第 1 名全對",
      rows_m[:24] == rows_e[:24] and all(r[1] == answers[r[0]] for r in rows_m[24:]))
buf6 = io.StringIO()
with contextlib.redirect_stdout(buf6):
    subm.main(["predict", "--train", str(data), "--tests", str(e2e), "--work", str(tmp / "e2e_work"),
               "--out", str(tmp / "e2e_emb_only.csv"), "--level-dir", str(lvdir), "--emb-dir", str(edir)])
check("只有向量、沒有風格：向量權重 3，新增測試集不加等級", "public2: 向量訊號" in buf6.getvalue()
      and "風格訊號" not in buf6.getvalue() and "public2: 等級訊號" not in buf6.getvalue())
Sx = emb_e.embed_scores(np.eye(4, dtype=np.float16), np.eye(4, dtype=np.float16)[[2, 2, 0]], [[0], [1], [2, 3]], [[0, 1], [2]])
check("embed_scores：各自先平均再算餘弦", Sx.shape == (2, 3) and np.allclose(Sx, [[0, 0, 2 ** -0.5], [1, 0, 0]]))
np.save(emb_e.vec_path(edir, "query", "private2"), V[:2])
try:
    with contextlib.redirect_stdout(io.StringIO()):
        subm.main(["predict", "--train", str(data), "--tests", str(e2e), "--work", str(tmp / "e2e_work"),
                   "--out", str(tmp / "x.csv"), "--emb-dir", str(edir)])
    bad = False
except SystemExit:
    bad = True
check("向量盤數和打包目錄對不上會停下來", bad)
np.savez(sty_e.feats_path(stdir, "query", "public2"), X=Xs[:3], names=np.array(NM), games=np.arange(3))
try:
    with contextlib.redirect_stdout(io.StringIO()):
        subm.main(["predict", "--train", str(data), "--tests", str(e2e), "--work", str(tmp / "e2e_work"),
                   "--out", str(tmp / "x.csv"), "--style-dir", str(stdir), "--style-ref", str(ref_path)])
    bad = False
except SystemExit:
    bad = True
check("風格特徵盤數和打包目錄對不上會停下來", bad)

# 原測試集的 5 盤題（v2026-11-12e）：候選只抽部分盤算風格特徵（sel_*.npy）、向量全算；兩種都有才用，不再加等級
print("== 原測試集：風格＋向量（v2026-11-12e）==")
stdir1, edir1 = tmp / "e2e_style_v1", tmp / "e2e_emb_v1"
stdir1.mkdir(); edir1.mkdir()
for split in ("public", "private"):
    pc, pq = (tmp / "e2e_work" / f"task1_{k}_{split}" for k in ("cand", "query"))
    sel_c, sel_q = sty_e.select_v1(pc, pq, per_cand=5)
    for kind, pk, sel in (("cand", pc, sel_c), ("query", pq, sel_q)):
        gpk = fpm.Games(pk)
        keys_e = _json.loads((gpk.root / "set_keys.json").read_text(encoding="utf-8"))
        Xs1 = np.zeros((sel.size, 22), np.float32)
        for r_, g_ in enumerate(sel):
            key = keys_e[int(gpk.set_id[g_])]
            pid_ = answers.get(key, key)
            who.setdefault(pid_, rng_f.normal(0, 1, 20))
            Xs1[r_] = _fx(who[pid_], 1)[0]
        np.savez(sty_e.feats_path(stdir1, kind, split), X=Xs1, names=np.array(NM), games=np.arange(sel.size))
        np.save(sty_e.sel_path(stdir1, kind, split), sel)
        V1 = np.zeros((gpk.n, 16), np.float16)
        for g_ in range(gpk.n):
            key = keys_e[int(gpk.set_id[g_])]
            pid_ = answers.get(key, key)
            dirs.setdefault(pid_, rng_f.normal(0, 1, 16))
            v = dirs[pid_] + rng_f.normal(0, 0.2, 16)
            V1[g_] = v / np.linalg.norm(v)
        np.save(emb_e.vec_path(edir1, kind, split), V1)
    if split == "public":
        sid_c = np.load(pc / "set_id.npy")
        check("select_v1：候選每人抽 5 盤（20 盤裡）、題目 2 盤全取、可重現",
              sel_c.size == 12 * 5 and all((sid_c[sel_c] == j).sum() == 5 for j in range(12))
              and sel_q.size == np.load(pq / "offsets.npy").size - 1
              and np.array_equal(sel_c, sty_e.select_v1(pc, pq, per_cand=5)[0]))
        sub = sty_e.subpack(pc, sel_c[::-1], tmp / "sub_v1")
        Gs_ = fpm.Games(sub)
        Gp_ = fpm.Games(pc)
        check("subpack：盤的順序照給的、棋譜與執色相同", Gs_.n == sel_c.size and all(
            np.array_equal(Gs_.mv(i), Gp_.mv(int(g))) and Gs_.tcolor[i] == Gp_.tcolor[g] for i, g in enumerate(sel_c[::-1])))
buf7 = io.StringIO()
with contextlib.redirect_stdout(buf7):
    subm.main(["predict", "--train", str(data), "--tests", str(e2e), "--work", str(tmp / "e2e_work"),
               "--out", str(tmp / "e2e_v1.csv"), "--level-dir", str(lvdir), "--style-dir", str(stdir1),
               "--style-ref", str(ref_path), "--emb-dir", str(edir1)])
log7 = buf7.getvalue()
rows_v1 = list(csv.reader((tmp / "e2e_v1.csv").open(encoding="utf-8")))[1:]
check("原測試集：有風格與向量就用在 ≤7 盤的題、不加等級；新增測試集照舊用等級",
      "public: 風格＋向量用在 12 題" in log7 and "private: 風格＋向量用在 12 題" in log7
      and f"風格權重 {sty_e.V1_STYLE_W}、向量權重 {emb_e.V1_EMB_W}" in log7 and "public: 等級訊號" not in log7
      and "public2: 等級訊號" in log7 and "提交前檢查：全部通過" in log7, log7[-600:])
check("原測試集：假特徵很準時第 1 名全對；新增測試集的列不變",
      all(r[1] == answers[r[0]] for r in rows_v1[:24]) and rows_v1[24:] == list(csv.reader((tmp / "e2e_lv.csv").open(encoding="utf-8")))[1:][24:])
_mx = sty_e.V1_MAX_GAMES
sty_e.V1_MAX_GAMES = 1          # 沒有 ≤1 盤的題 -> 整份照舊（等級訊號）
buf8 = io.StringIO()
with contextlib.redirect_stdout(buf8):
    subm.main(["predict", "--train", str(data), "--tests", str(e2e), "--work", str(tmp / "e2e_work"),
               "--out", str(tmp / "e2e_v1b.csv"), "--level-dir", str(lvdir), "--style-dir", str(stdir1),
               "--style-ref", str(ref_path), "--emb-dir", str(edir1)])
sty_e.V1_MAX_GAMES = _mx
check("原測試集：盤數超過上限的題完全照舊（和只加等級的結果相同）",
      "風格＋向量" not in buf8.getvalue() and list(csv.reader((tmp / "e2e_v1b.csv").open(encoding="utf-8")))
      == list(csv.reader((tmp / "e2e_lv.csv").open(encoding="utf-8"))))
buf9 = io.StringIO()
with contextlib.redirect_stdout(buf9):
    subm.main(["predict", "--train", str(data), "--tests", str(e2e), "--work", str(tmp / "e2e_work"),
               "--out", str(tmp / "e2e_v1c.csv"), "--level-dir", str(lvdir), "--emb-dir", str(edir1)])
check("原測試集：只有向量、沒有風格 -> 照舊用等級", "public: 等級訊號" in buf9.getvalue() and "風格＋向量" not in buf9.getvalue())
np.save(sty_e.sel_path(stdir1, "cand", "public"), np.arange(3))
try:
    with contextlib.redirect_stdout(io.StringIO()):
        subm.main(["predict", "--train", str(data), "--tests", str(e2e), "--work", str(tmp / "e2e_work"),
                   "--out", str(tmp / "x.csv"), "--style-dir", str(stdir1), "--style-ref", str(ref_path), "--emb-dir", str(edir1)])
    bad = False
except SystemExit:
    bad = True
check("原測試集：抽樣檔和特徵盤數對不上會停下來", bad)
check("向量要算 4 份（含原測試集）", set(emb_e.EMB_SPLITS) == {"public", "private", "public2", "private2"})
# 盤面認人訊號（v2026-11-13）：--cnnid-dir 只用在新增測試集；四個訊號都有時用 task1_cnnid 的權重
from src import task1_cnnid as cid_e  # noqa: E402
cdir = tmp / "e2e_cnnid"
cdir.mkdir()
for split in ("public2", "private2"):
    for kind in ("cand", "query"):
        gpk = fpm.Games(tmp / "e2e_work" / f"task1_{kind}_{split}")
        keys_e = _json.loads((gpk.root / "set_keys.json").read_text(encoding="utf-8"))
        Vc = np.zeros((gpk.n, 16), np.float16)
        for g_ in range(gpk.n):
            pid_ = answers.get(keys_e[int(gpk.set_id[g_])], keys_e[int(gpk.set_id[g_])])
            dirs.setdefault(pid_, rng_f.normal(0, 1, 16))
            v = dirs[pid_] + rng_f.normal(0, 0.2, 16)
            Vc[g_] = v / np.linalg.norm(v)
        np.save(emb_e.vec_path(cdir, kind, split), Vc)
        np.save(emb_e.vec_path(edir1, kind, split), Vc)      # 讓 edir1 也有新增測試集的向量（四個訊號都有）
for split in ("public2", "private2"):            # 新增測試集的假風格特徵（stdir 那份在前面的測試被改壞了，這裡重做）
    for kind in ("cand", "query"):
        gpk = fpm.Games(tmp / "e2e_work" / f"task1_{kind}_{split}")
        keys_e = _json.loads((gpk.root / "set_keys.json").read_text(encoding="utf-8"))
        Xv = np.zeros((gpk.n, 22), np.float32)
        for g_ in range(gpk.n):
            pid_ = answers.get(keys_e[int(gpk.set_id[g_])], keys_e[int(gpk.set_id[g_])])
            who.setdefault(pid_, rng_f.normal(0, 1, 20))
            Xv[g_] = _fx(who[pid_], 1)[0]
        np.savez(sty_e.feats_path(stdir1, kind, split), X=Xv, names=np.array(NM), games=np.arange(gpk.n))
np.save(sty_e.sel_path(stdir1, "cand", "public"), sty_e.select_v1(tmp / "e2e_work" / "task1_cand_public", tmp / "e2e_work" / "task1_query_public", per_cand=5)[0])
buf10 = io.StringIO()
with contextlib.redirect_stdout(buf10):
    subm.main(["predict", "--train", str(data), "--tests", str(e2e), "--work", str(tmp / "e2e_work"),
               "--out", str(tmp / "e2e_cnnid.csv"), "--level-dir", str(lvdir), "--style-dir", str(stdir1),
               "--style-ref", str(ref_path), "--emb-dir", str(edir1), "--cnnid-dir", str(cdir)])
log10 = buf10.getvalue()
rows_c = list(csv.reader((tmp / "e2e_cnnid.csv").open(encoding="utf-8")))[1:]
check("盤面認人：只加在新增測試集，四個訊號都有時用 task1_cnnid 的權重；原測試集照 v2026-11-12e",
      "public2: 盤面認人訊號" in log10 and f"權重 {cid_e.CNNID_W}）" in log10 and f"權重 {cid_e.STYLE_W_WITH_CNNID}，" in log10
      and f"向量訊號（同一人判定模型 e2e_emb_v1）用在 12 題（權重 {cid_e.EMB_W_WITH_CNNID}）" in log10
      and "public: 盤面認人" not in log10 and "public: 風格＋向量用在 12 題" in log10 and "提交前檢查：全部通過" in log10, log10[-800:])
check("盤面認人：原測試集的列和 v2026-11-12e 相同；新增測試集第 1 名全對",
      rows_c[:24] == rows_v1[:24] and all(r[1] == answers[r[0]] for r in rows_c[24:]))

# KataGo 特徵（v2026-11-15）：風格目錄裡有 k02 的新增測試集特徵＋參考檔時，新增測試集的風格改用 r09＋k02，權重 14/3/3
print("== KataGo 特徵接在 r09 後面（v2026-11-15）==")
_rz = np.load(ref_path)
np.savez(sty_e.kata_ref_path(stdir1), X=_rz["X"] + rng_f.normal(0, 0.3, _rz["X"].shape).astype(np.float32),
         player=_rz["player"], names=_rz["names"])
mk = sty_e.load_ref_combo(ref_path, sty_e.kata_ref_path(stdir1))
check("load_ref_combo：欄位 = r09 ＋ k_ 前綴（k_hd1、k_black 留著）",
      mk["kata"] and mk["names"] == sty_e.combo_names(NM) and "k_hd1" in mk["names"] and mk["use"].size == 2 * len(NM))
for split in ("public2", "private2"):
    for kind in ("cand", "query"):
        gpk = fpm.Games(tmp / "e2e_work" / f"task1_{kind}_{split}")
        X9 = np.load(sty_e.feats_path(stdir1, kind, split))["X"]
        np.savez(sty_e.feats_path(stdir1, kind, split, sty_e.KATA), X=X9 + rng_f.normal(0, 0.3, X9.shape).astype(np.float32),
                 names=np.array(NM), games=np.arange(gpk.n))
check("has_kata：新增測試集有、原測試集沒有", sty_e.has_kata(stdir1, "public2") and not sty_e.has_kata(stdir1, "public"))
buf11 = io.StringIO()
with contextlib.redirect_stdout(buf11):
    subm.main(["predict", "--train", str(data), "--tests", str(e2e), "--work", str(tmp / "e2e_work"),
               "--out", str(tmp / "e2e_kata.csv"), "--level-dir", str(lvdir), "--style-dir", str(stdir1),
               "--style-ref", str(ref_path), "--emb-dir", str(edir1), "--cnnid-dir", str(cdir)])
log11 = buf11.getvalue()
rows_k = list(csv.reader((tmp / "e2e_kata.csv").open(encoding="utf-8")))[1:]
check("KataGo：新增測試集風格用 r09＋k02、權重 14/3/3；原測試集照舊（只用 r09）",
      f"public2: 風格訊號（r09＋KataGo {sty_e.KATA}" in log11 and f"權重 {sty_e.STYLE_W_KATA}，" in log11
      and f"（權重 {sty_e.EMB_W_KATA}）" in log11 and f"（權重 {sty_e.CNNID_W_KATA}）" in log11
      and "public: 風格＋向量用在 12 題" in log11 and "提交前檢查：全部通過" in log11, log11[-900:])
check("KataGo：原測試集的列和 v2026-11-13b 相同；新增測試集第 1 名全對",
      rows_k[:24] == rows_c[:24] and all(r[1] == answers[r[0]] for r in rows_k[24:]))
buf12 = io.StringIO()
with contextlib.redirect_stdout(buf12):
    subm.main(["predict", "--train", str(data), "--tests", str(e2e), "--work", str(tmp / "e2e_work"),
               "--out", str(tmp / "e2e_nokata.csv"), "--level-dir", str(lvdir), "--style-dir", str(stdir1),
               "--style-ref", str(ref_path), "--emb-dir", str(edir1), "--cnnid-dir", str(cdir), "--no-kata"])
check("--no-kata：和 v2026-11-13b 完全相同", "KataGo" not in buf12.getvalue() and list(csv.reader((tmp / "e2e_nokata.csv").open(encoding="utf-8")))
      == list(csv.reader((tmp / "e2e_cnnid.csv").open(encoding="utf-8"))))
Xk = np.load(sty_e.feats_path(stdir1, "query", "private2", sty_e.KATA))
np.savez(sty_e.feats_path(stdir1, "query", "private2", sty_e.KATA), X=Xk["X"][:3], names=Xk["names"], games=np.arange(3))
try:
    with contextlib.redirect_stdout(io.StringIO()):
        subm.main(["predict", "--train", str(data), "--tests", str(e2e), "--work", str(tmp / "e2e_work"),
                   "--out", str(tmp / "x.csv"), "--style-dir", str(stdir1), "--style-ref", str(ref_path),
                   "--emb-dir", str(edir1), "--cnnid-dir", str(cdir)])
    bad = False
except SystemExit:
    bad = True
check("KataGo 特徵盤數和打包目錄對不上會停下來", bad)
_gp = fpm.Games(tmp / "e2e_work" / "task1_query_private2")         # 改壞的那份重做回來
_X9 = np.load(sty_e.feats_path(stdir1, "query", "private2"))["X"]
np.savez(sty_e.feats_path(stdir1, "query", "private2", sty_e.KATA), X=_X9 + rng_f.normal(0, 0.3, _X9.shape).astype(np.float32),
         names=np.array(NM), games=np.arange(_gp.n))

# 整組比對（v2026-11-16）：task1_set 的小網路；五個訊號都有時加在新增測試集，權重 1/10/2/2/2
print("== 整組比對模型（v2026-11-16）==")
import shutil  # noqa: E402
from src import task1_set as tset  # noqa: E402
check("整組模型：v2026-11-23 起 10 個種子（0～9）", tuple(tset.SET_SEEDS) == tuple(range(10)))
_seeds, _steps = tset.SET_SEEDS, tset.SET_STEPS
tset.SET_SEEDS, tset.SET_STEPS = (0, 1), 150
rs_ = np.random.default_rng(5)
n_pl, n_g = 60, 14
pl_u = np.repeat(np.arange(n_pl), n_g)
cen_s, cen_e, cen_c = rs_.normal(0, 1, (n_pl, 12)), rs_.normal(0, 1, (n_pl, 16)), rs_.normal(0, 1, (n_pl, 16))
f_u = [(cen_s[pl_u] + rs_.normal(0, 0.8, (pl_u.size, 12))).astype(np.float32),
       tset._unit(cen_e[pl_u] + rs_.normal(0, 0.8, (pl_u.size, 16))), tset._unit(cen_c[pl_u] + rs_.normal(0, 0.8, (pl_u.size, 16))),
       np.zeros((pl_u.size, 3), np.float32)]
net_a, va_a, _ = tset.train_one(f_u, pl_u, 0, steps=150)
net_b, va_b, _ = tset.train_one(f_u, pl_u, 0, steps=150)
cd_ = [np.arange(p * n_g, p * n_g + 10) for p in range(n_pl)]
qd_ = [np.arange(p * n_g + 10, p * n_g + 10 + 1 + p % 3) for p in range(n_pl)]
Sa, Sb_ = tset.set_scores([net_a], f_u, f_u, cd_, qd_), tset.set_scores([net_b], f_u, f_u, cd_, qd_)
check("整組模型：同一個種子練兩次結果一樣；分數每題 z 分數", np.allclose(Sa, Sb_) and np.allclose(Sa.mean(1), 0, atol=1e-9)
      and np.allclose(Sa.std(1), 1, atol=1e-6))
check("整組模型：假資料學得到（第 1 名正確率 > 0.8）", (Sa.argmax(1) == np.arange(n_pl)).mean() > 0.8,
      f"{(Sa.argmax(1) == np.arange(n_pl)).mean():.2f}")
qd2 = [d[::-1].copy() for d in qd_]
check("整組模型：組內盤的順序不影響分數（只差浮點誤差）", np.abs(Sa - tset.set_scores([net_a], f_u, f_u, cd_, qd2)).max() < 1e-4)
# 端到端：另做一份有 games 欄、每人 12 盤的參考檔（r09＋k02），保留玩家向量放在 <emb-dir>/emb_r09ho.npy
sc_root = tmp / "setcase"
stdir2, edir2, cdir2 = sc_root / "style", sc_root / "e2e_emb", sc_root / "e2e_cnnid"
shutil.copytree(stdir1, stdir2)
shutil.copytree(edir1, edir2)
shutil.copytree(cdir, cdir2)
n_ref = 70
ref_pl = np.repeat(np.arange(n_ref), 12)
ref_g = rng_f.integers(0, fpm.Games(data).n, ref_pl.size)
who_r = rng_f.normal(0, 1, (n_ref, 20))
Xr = np.concatenate([_fx(who_r[p], 1) for p in ref_pl])
ref_set = sc_root / "ref_set.npz"
np.savez(ref_set, X=Xr, player=ref_pl, names=np.array(NM), games=ref_g)
np.savez(sty_e.kata_ref_path(stdir2), X=Xr + rng_f.normal(0, 0.3, Xr.shape).astype(np.float32), player=ref_pl,
         names=np.array(NM), games=ref_g)
np.save(sc_root / tset.REF_GAMES, ref_g)
dir_r = rng_f.normal(0, 1, (n_ref, 16))
for d_ in (edir2, cdir2):
    Vr = dir_r[ref_pl] + rng_f.normal(0, 0.3, (ref_pl.size, 16))
    np.save(d_ / tset.REF_EMB, (Vr / np.linalg.norm(Vr, axis=1, keepdims=True)).astype(np.float16))
args_set = ["predict", "--train", str(data), "--tests", str(e2e), "--work", str(tmp / "e2e_work"), "--level-dir", str(lvdir),
            "--style-dir", str(stdir2), "--style-ref", str(ref_set), "--emb-dir", str(edir2), "--cnnid-dir", str(cdir2)]
buf13 = io.StringIO()
with contextlib.redirect_stdout(buf13):
    subm.main(args_set + ["--out", str(tmp / "e2e_set.csv"), "--cache", str(sc_root / "cache")])
log13 = buf13.getvalue()
rows_s = list(csv.reader((tmp / "e2e_set.csv").open(encoding="utf-8")))[1:]
from src import task1_disc as tdisc  # noqa: E402
check("整組＋判別（預設）：新增測試集權重 10/1/1/2/2；原測試集不加",
      "public2: 整組比對訊號（task1_set，2 個種子平均）用在 12 題（權重 2.0）" in log13
      and "public2: 候選之間的判別訊號（task1_disc" in log13 and f"（權重 {tdisc.DISC_W}）" in log13
      and f"權重 {tdisc.STYLE_W_DISC}，" in log13 and f"（權重 {tdisc.EMB_W_DISC}）" in log13 and f"（權重 {tdisc.CNNID_W_DISC}）" in log13
      and "public: 整組" not in log13 and "public: 候選之間" not in log13 and "提交前檢查：全部通過" in log13, log13[-900:])
check("整組＋判別：新增測試集第 1 名全對", all(r[1] == answers[r[0]] for r in rows_s[24:]))
buf13b = io.StringIO()
with contextlib.redirect_stdout(buf13b):
    subm.main(args_set + ["--out", str(tmp / "e2e_nodisc.csv"), "--cache", str(sc_root / "cache"), "--no-disc"])
log13b = buf13b.getvalue()
check("--no-disc：回到 v2026-11-16（整組權重 10/2/2/2，沒有判別）；原測試集的列相同",
      "候選之間" not in log13b and f"權重 {tset.STYLE_W_SET}，" in log13b and f"（權重 {tset.EMB_W_SET}）" in log13b
      and f"（權重 {tset.CNNID_W_SET}）" in log13b
      and list(csv.reader((tmp / "e2e_nodisc.csv").open(encoding="utf-8")))[1:][:24] == rows_s[:24], log13b[-600:])
# 判別：假資料（每位候選一個固定的中心）上，題目的第 1 名要對；z 分數；候選順序換了分數跟著換
rd_ = np.random.default_rng(9)
n_c_, dim_g = 30, 12
cg_, ce_, cc_ = rd_.normal(0, 1, (n_c_, dim_g)), rd_.normal(0, 1, (n_c_, 16)), rd_.normal(0, 1, (n_c_, 16))
def _mk(owner, noise):
    return tdisc.game_inputs(cg_[owner] + rd_.normal(0, noise, (owner.size, dim_g)),
                             ce_[owner] + rd_.normal(0, noise, (owner.size, 16)), cc_[owner] + rd_.normal(0, noise, (owner.size, 16)))
own_c = np.repeat(np.arange(n_c_), 10)
own_q = np.repeat(np.arange(n_c_), 2)
Fc_, Fq_ = _mk(own_c, 1.0), _mk(own_q, 1.0)
cdoc_ = [np.arange(j * 10, j * 10 + 10) for j in range(n_c_)]
qdoc_ = [np.arange(j * 2, j * 2 + 2) for j in range(n_c_)]
Sd_ = tdisc.disc_scores(Fc_, Fq_, cdoc_, qdoc_)
check("判別：假資料第 1 名正確率 > 0.8；每題 z 分數", (Sd_.argmax(1) == np.arange(n_c_)).mean() > 0.8
      and np.allclose(Sd_.mean(1), 0, atol=1e-9) and np.allclose(Sd_.std(1), 1, atol=1e-6),
      f"{(Sd_.argmax(1) == np.arange(n_c_)).mean():.2f}")
perm_ = rd_.permutation(n_c_)
Sd2_ = tdisc.disc_scores(Fc_, Fq_, [cdoc_[j] for j in perm_], qdoc_)
check("判別：候選順序換了，分數欄位跟著換（數值只差浮點）", np.abs(Sd2_ - Sd_[:, perm_]).max() < 1e-3,
      f"{np.abs(Sd2_ - Sd_[:, perm_]).max():.2e}")
buf14 = io.StringIO()
with contextlib.redirect_stdout(buf14):
    subm.main(args_set + ["--out", str(tmp / "e2e_noset.csv"), "--no-set"])
log14 = buf14.getvalue()
rows_ns = list(csv.reader((tmp / "e2e_noset.csv").open(encoding="utf-8")))[1:]
check("--no-set：不練整組模型、也不加判別，權重回到 14/3/3；原測試集的列和加整組時相同",
      "整組" not in log14 and "候選之間" not in log14 and f"權重 {sty_e.STYLE_W_KATA}，" in log14 and rows_ns[:24] == rows_s[:24], log14[-600:])
buf15 = io.StringIO()
with contextlib.redirect_stdout(buf15):
    subm.main(args_set + ["--out", str(tmp / "e2e_set2.csv"), "--cache", str(sc_root / "cache")])
check("整組比對：第二次讀快取，結果完全相同", "整組模型：讀快取" in buf15.getvalue()
      and list(csv.reader((tmp / "e2e_set2.csv").open(encoding="utf-8")))[1:] == rows_s)
(cdir2 / tset.REF_EMB).rename(sc_root / "moved_emb_r09ho.npy")
buf16 = io.StringIO()
with contextlib.redirect_stdout(buf16):
    subm.main(args_set + ["--out", str(tmp / "e2e_set3.csv")])
check("整組比對：少了保留玩家向量就不加、照 v2026-11-15，並說明原因",
      "整組比對訊號不加（找不到 e2e_cnnid/emb_r09ho.npy）" in buf16.getvalue()
      and list(csv.reader((tmp / "e2e_set3.csv").open(encoding="utf-8")))[1:] == rows_ns, buf16.getvalue()[-500:])
(sc_root / "moved_emb_r09ho.npy").rename(cdir2 / tset.REF_EMB)
np.save(sc_root / tset.REF_GAMES, ref_g[::-1].copy())
buf17 = io.StringIO()
with contextlib.redirect_stdout(buf17):
    subm.main(args_set + ["--out", str(tmp / "e2e_set4.csv")])
check("整組比對：保留玩家向量和參考檔的盤順序不一樣就不加", "盤順序不一樣" in buf17.getvalue())
np.save(sc_root / tset.REF_GAMES, ref_g)
tset.SET_SEEDS, tset.SET_STEPS = _seeds, _steps

# ---------------------------------------------------------------- 風格向量（v2026-11-12c，借用競賽二 r09 的每盤特徵）
print("== 風格訊號 ==")
from src import task1_style as sty  # noqa: E402
rng_s = np.random.default_rng(21)
NAMES_S = [f"f{k}" for k in range(30)] + ["hd1", "black"]
def fake_feats(players, n_per, means, noise=1.0):
    X, pl = [], []
    for p_ in players:
        x = means[p_] + rng_s.normal(0, noise, (n_per, 30))
        X.append(np.column_stack([x, rng_s.integers(0, 2, (n_per, 2))])); pl += [p_] * n_per
    return np.concatenate(X).astype(np.float32), np.array(pl)
A_mix = rng_s.normal(0, 1, (4, 30))                       # 身分只藏在 4 個方向裡，其餘 26 維是雜訊
means_ref = {p_: rng_s.normal(0, 1.5, 4) @ A_mix for p_ in range(300)}
Xr, plr = fake_feats(range(300), 12, means_ref)
Xr[5, 3] = np.nan
model_s = sty.fit(Xr, plr, NAMES_S, dim=6)
check("風格：參考玩家 300 位、投影 6 維、讓先/執色兩欄不放進去",
      model_s["n_ref"] == 300 and model_s["W"].shape == (30, 6) and model_s["use"].sum() == 30 and not model_s["use"][-2:].any())
means_t = {p_: rng_s.normal(0, 1.5, 4) @ A_mix for p_ in range(60)}      # 測試玩家和參考玩家不同人
Xc_s, plc = fake_feats(range(60), 10, means_t)
qi_s = rng_s.integers(0, 60, 80)
q_n = np.where(np.arange(80) < 40, 1, 5)
Xq_s = np.concatenate([fake_feats([p_], n_, means_t)[0] for p_, n_ in zip(qi_s, q_n)])
q_docs_s = np.split(np.arange(Xq_s.shape[0]), np.cumsum(q_n)[:-1])
c_docs_s = [np.nonzero(plc == p_)[0] for p_ in range(60)]
Xq_s[0, 7] = np.inf
S_s = sty.two_level_scores(model_s, sty.transform(model_s, Xc_s), sty.transform(model_s, Xq_s), c_docs_s, q_docs_s)
acc1, acc5 = (S_s[:40].argmax(1) == qi_s[:40]).mean(), (S_s[40:].argmax(1) == qi_s[40:]).mean()
check("風格：兩層模型認得出人，5 盤題比 1 盤題準，NaN/inf 不會壞", np.isfinite(S_s).all() and acc5 > 0.8 and acc5 > acc1 > 0.2,
      f"1 盤 {acc1:.2f}、5 盤 {acc5:.2f}")
raw = np.stack([Xq_s[d][:, :30].mean(0) for d in q_docs_s]) @ np.stack([Xc_s[d][:, :30].mean(0) for d in c_docs_s]).T
check("風格：LDA 投影比直接拿 30 維內積好", acc5 > (raw[40:].argmax(1) == qi_s[40:]).mean())
S_one = sty.two_level_scores(model_s, sty.transform(model_s, Xc_s), sty.transform(model_s, Xq_s), c_docs_s[:7], q_docs_s[:3])
check("風格：分數只和那一對（題目, 候選）有關", np.allclose(S_one, S_s[:3, :7]))
check("apply_style：z(fp) + w·z(風格)", np.allclose(sty.apply_style(S_s, S_s, 2.0), 3.0 * sty._z(S_s)))
check("has_feats：沒有檔案 -> False", not sty.has_feats(tmp, "public2"))

# ---------------------------------------------------------------- 同一人判定模型的訓練資料（不需要 torch）
from src import task1_embed as emb  # noqa: E402
g_all, lab_all, pl_all = emb.training_set(data, None, 10, "both")
g_blk, _, _ = emb.training_set(data, None, 10, "black")
ex = pl_all[:5]
g_ex, _, pl_ex = emb.training_set(data, ex, 10, "both")
check("同一人模型：預設黑白都用、black 只取執黑、排除的玩家完全不進訓練",
      set(np.unique(Ge.tcolor[g_all])) == {1, 2} and set(np.unique(Ge.tcolor[g_blk])) == {1}
      and not np.isin(Ge.set_id[g_ex], ex).any() and not np.isin(pl_ex, ex).any())
tk = emb.tokens_for(np.load(data / "moves.npy"), np.load(data / "offsets.npy"), Ge.tcolor, g_all[:50])
check("同一人模型 token：[CLS] 開頭；執白時第 1 手是對手的手（+362）",
      (tk[:, 0] == emb.CLS).all() and all((tk[i, 1] >= STRIDE) == (Ge.tcolor[g] == 2) for i, g in enumerate(g_all[:50])))

# ---------------------------------------------------------------- 等級一致性（v2026-11-06）
print("== 等級訊號 ==")
from src import task1_level as lvl  # noqa: E402

rng_l = np.random.default_rng(5)
true_lv = rng_l.integers(0, 10, 30)                       # 30 位候選的真實等級
def fake_lp(levels, n_per, sharp):
    rows, docs, k = [], [], 0
    for lv in levels:
        z = rng_l.normal(0, 1, (n_per, 10)); z[:, lv] += sharp
        rows.append(z - np.log(np.exp(z).sum(1, keepdims=True))); docs.append(np.arange(k, k + n_per)); k += n_per
    return np.concatenate(rows), docs
lp_c, c_docs = fake_lp(true_lv, 100, 1.0)
qi = rng_l.integers(0, 30, 40)
lp_q, q_docs = fake_lp(true_lv[qi], 5, 1.0)
Pc = lvl.doc_posterior(lp_c, c_docs, lvl.TAU_C)
check("等級分布：每列加總為 1", np.allclose(Pc.sum(1), 1.0))
check("等級分布：候選 100 盤的最可能等級幾乎都對", (Pc.argmax(1) == true_lv).mean() > 0.9)
Lm = lvl.level_scores(lp_c, lp_q, c_docs, q_docs)
same = true_lv[None, :] == true_lv[qi][:, None]
check("等級訊號：同等級的候選平均分數較高", Lm[same].mean() > Lm[~same].mean() + 1.0)
S0 = rng_l.normal(0, 1, (40, 30)); sizes = np.where(np.arange(40) < 20, 5, 15)
S1 = lvl.apply_level(S0, Lm, sizes)
check("等級訊號只改盤數 ≤ 7 的題目（其他題排序不變）",
      np.array_equal(np.argsort(-S1[20:], 1), np.argsort(-S0[20:], 1))
      and not np.array_equal(np.argsort(-S1[:20], 1), np.argsort(-S0[:20], 1)))
with tempfile.TemporaryDirectory() as td:
    np.save(Path(td) / "probs_cand_public_tgt.npy", np.exp(lp_c).astype(np.float32))
    np.save(Path(td) / "probs_cand_public_opp.npy", np.exp(lp_c))
    g = lvl.game_logp(Path(td), "cand", "public", lp_c.shape[0])
    check("game_logp：(1−a)·目標 + a·對手（兩邊相同時等於原值）", np.allclose(g, lp_c, atol=1e-5))
    try:
        lvl.game_logp(Path(td), "cand", "public", lp_c.shape[0] + 1)
        bad = False
    except SystemExit:
        bad = True
    check("game_logp：盤數對不上就停下來", bad)
    check("has_probs：public 只有候選機率 -> 還不算齊；public2 沒有 -> False",
          not lvl.has_probs(Path(td), "public") and not lvl.has_probs(Path(td), "public2"))
    for side in ("tgt", "opp"):
        np.save(Path(td) / f"probs_query_public_{side}.npy", np.exp(lp_q))
    check("has_probs：四個檔都在 -> True", lvl.has_probs(Path(td), "public"))
check("等級機率要算 4 份（含 11/11 的 public2 / private2）", lvl.SPLITS == ("public", "private", "public2", "private2"))
check("等級參數：原測試集照舊、新增測試集用 LEVEL_V2",
      lvl.level_params("private")["tau_c"] == lvl.TAU_C and lvl.level_params("private")["max_games"] == 7
      and lvl.level_params("public2") == lvl.LEVEL_V2)


# ---------------------------------------------------------------- 看得到盤面的同一人判定模型（v2026-11-13，試驗）
print("== 盤面認人模型（task1_cnnid）==")
import torch  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from src import task1_cnnid as cid  # noqa: E402
from src.rank_model import GoRankPolicyNet  # noqa: E402
torch.manual_seed(0)
bb = GoRankPolicyNet(in_ch=18, ch=8, blocks=1, num_classes=10)
net = cid.build_idnet(bb, hid=16, dim=8).eval()
xx = torch.zeros(5, 18, 19, 19)
xx[:, 2] = 1.0                                   # 全部空點
for i_ in range(5):
    xx[i_, 11, i_, i_] = 1.0                     # 這一手的位置
    xx[i_, 2, i_, i_] = 1.0
with torch.no_grad():
    hm = net.per_move(xx)
    ln = torch.tensor([2, 3])
    ev = net(xx, ln)
    man = torch.nn.functional.normalize(net.proj(torch.stack([hm[:2].mean(0), hm[2:].mean(0)])), dim=-1)
check("cnnid：每盤 = 各手平均 -> 投影 -> 正規化（分段正確）", ev.shape == (2, 8) and torch.allclose(ev, man, atol=1e-5))
check("cnnid：看不到「這一手」那一層（只從落點取特徵）", torch.allclose(
    net.backbone.trunk(net.backbone.stem(xx * (torch.arange(18) != 11).float()[None, :, None, None])),
    net.backbone.trunk(net.backbone.stem(torch.where(torch.arange(18)[None, :, None, None] == 11, 0.0, xx))), atol=1e-6))
lg = cid.cosface_logits(torch.nn.functional.normalize(torch.randn(4, 8), dim=-1), torch.randn(6, 8), torch.tensor([0, 1, 2, 3]))
check("cnnid：CosFace logits 形狀", lg.shape == (4, 6))
from src.packed_dataset import PackedGoGames  # noqa: E402
if hasattr(PackedGoGames, "with_side"):          # 需要競賽二較新的共用程式（11/05 以後）
    ck0 = tmp / "cnnid_init.pt"
    torch.save({"model": bb.state_dict(), "args": {"in_ch": 18, "ch": 8, "blocks": 1, "num_classes": 10,
                                                    "model": "policy", "min_ply": 10}}, ck0)
    with contextlib.redirect_stdout(io.StringIO()):
        cid.main(["train", "--data", str(data), "--init", str(ck0), "--out", str(tmp / "cnnid"), "--steps", "3",
                  "--k", "2", "--batch", "4", "--workers", "0", "--log-every", "1", "--warmup", "1", "--hid", "16", "--dim", "8"])
    gs_ = np.arange(6)
    mdl, cfg_, dev_, mp_ = cid.load_idnet(tmp / "cnnid" / "last.pt")
    e1 = cid.embed_games(mdl, dev_, data, gs_, mp_, workers=0)
    e2 = cid.embed_games(mdl, dev_, data, gs_[::-1].copy(), mp_, workers=0)
    check("cnnid：訓練 3 步、存檔、讀回、推論；換盤序結果跟著換", e1.shape == (6, 8) and np.allclose(e1, e2[::-1], atol=1e-3)
          and np.allclose(np.linalg.norm(e1.astype(np.float32), axis=1), 1, atol=1e-2))
    # v2026-11-23：推論時 8 向對稱平均（TTA）
    from src.packed_dataset import apply_symmetry  # noqa: E402
    arr = np.random.default_rng(3).standard_normal((2, 3, 19, 19)).astype(np.float32)
    check("cnnid TTA：張量版的 8 種對稱和 packed_dataset.apply_symmetry 一樣",
          all(np.allclose(cid._sym_t(torch.from_numpy(arr), s_).numpy(), apply_symmetry(arr, s_)) for s_ in range(8)))
    e1b = cid.embed_games(mdl, dev_, data, gs_, mp_, workers=0, syms=1)
    e8 = cid.embed_games(mdl, dev_, data, gs_, mp_, workers=0, syms=8)
    e8r = cid.embed_games(mdl, dev_, data, gs_[::-1].copy(), mp_, workers=0, syms=8)
    check("cnnid TTA：syms=1 和以前完全相同；syms=8 是單位向量、換盤序跟著換",
          np.array_equal(e1, e1b) and e8.shape == (6, 8) and np.allclose(e8, e8r[::-1], atol=1e-3)
          and np.allclose(np.linalg.norm(e8.astype(np.float32), axis=1), 1, atol=1e-2))
    # 手算：8 個方向各自的每盤向量（只取一盤，直接用 per_move／pool）相加再正規化
    ds_ = cid._dataset(data, gs_[:1], 0, False, mp_, "none")
    ds_.k = 0
    pl_ = ds_[0][0].float()
    with torch.no_grad():
        acc_ = sum(mdl.pool(mdl.per_move(cid._sym_t(pl_, s_).contiguous()), torch.tensor([pl_.shape[0]])) for s_ in range(8))
        man8 = torch.nn.functional.normalize(acc_, dim=-1).numpy()
    check("cnnid TTA：和手算的 8 向平均一致", np.allclose(e8[:1].astype(np.float32), man8, atol=2e-3))
    try:
        cid.embed_games(mdl, dev_, data, gs_, mp_, workers=0, syms=9)
        check("cnnid TTA：syms 超出 1～8 會擋下", False)
    except ValueError:
        check("cnnid TTA：syms 超出 1～8 會擋下", True)
else:
    print("  （共用程式太舊，跳過 cnnid 的訓練測試）")


# ---------------------------------------------------------------- 個人化落子模型（v2026-11-19）
print("== 個人化落子模型（task1_kpers）==")
from src import task1_kpers as kp  # noqa: E402
rng_k = np.random.default_rng(5)
Dk, Kk, NPOS = 6, 17, 40
Ztrue = rng_k.normal(0, 1.2, (5, Dk))


def _fake_games(owner_list):
    PH, BB, RW = [], [], []
    for r, c in enumerate(owner_list):
        ph = rng_k.normal(0, 1, (NPOS, Kk, Dk))
        b = rng_k.normal(0, 1, (NPOS, Kk))
        lg = b + ph @ Ztrue[c]
        p = np.exp(lg - lg.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        ch = np.array([rng_k.choice(Kk, p=pp) for pp in p])
        for i_, j_ in enumerate(ch):              # 實際那手放第 0 個
            ph[i_, [0, j_]] = ph[i_, [j_, 0]]; b[i_, [0, j_]] = b[i_, [j_, 0]]
        PH.append(ph); BB.append(b); RW.append(np.full(NPOS, r))
    return np.concatenate(PH).astype(np.float16), np.concatenate(BB).astype(np.float16), np.concatenate(RW).astype(np.int32)


c_own = [c for c in range(5) for _ in range(6)]           # 每位候選 6 盤
q_true = [0, 1, 2, 3, 4, 2]
q_own = [c for c in q_true for _ in range(2)]             # 每題 2 盤
cf, qf = _fake_games(c_own), _fake_games(q_own)
c_docs_k = [np.arange(6 * c, 6 * c + 6) for c in range(5)]
q_docs_k = [np.arange(2 * q, 2 * q + 2) for q in range(len(q_true))]
dev_cpu = torch.device("cpu")
PM, lam_k, gains_k = kp.pm_scores(cf, qf, c_docs_k, q_docs_k, device=dev_cpu, verbose=False)
check("kpers：形狀（題目 × 候選）、每題 z 分數", PM.shape == (6, 5) and np.allclose(PM.mean(1), 0, atol=1e-6)
      and np.allclose(PM.std(1), 1, atol=1e-6))
check("kpers：埋了偏好的假資料，正解排第 1 名（至少 5/6 題）", (PM.argmax(1) == np.array(q_true)).sum() >= 5,
      f"{PM.argmax(1)} vs {q_true}")
check("kpers：驗證增益有正的（候選真的有偏好）", max(gains_k.values()) > 0 and lam_k in kp.LAMS)
perm = np.array([3, 0, 4, 1, 2])
PM2, _, _ = kp.pm_scores(cf, qf, [c_docs_k[k] for k in perm], q_docs_k, device=dev_cpu, verbose=False)
check("kpers：換候選順序，欄位跟著換", np.allclose(PM2, PM[:, perm], atol=2e-3))
with tempfile.TemporaryDirectory() as td:
    from src.task1_embed import moves_md5
    np.save(kp.pm_path(Path(td), "public2"), PM.astype(np.float32))
    (Path(td) / "manifest.json").write_text(_json.dumps({"public2": {"cand": moves_md5(data), "query": moves_md5(data),
                                                                    "lam": lam_k}}), encoding="utf-8")
    S_ok, _, w_ok = kp.load_pm(Path(td), "public2", data, data, 6, 5)
    S_bad, why, _ = kp.load_pm(Path(td), "public2", data, data, 6, 4)
    check("kpers：has_pm／load_pm 讀得回來、形狀不對就不用", kp.has_pm(Path(td), "public2") and not kp.has_pm(Path(td), "private2")
          and S_ok is not None and np.allclose(S_ok, PM, atol=1e-6) and S_bad is None)
    check("kpers：manifest 沒寫 phi（PCA 版）權重 3、學出來的權重 4", w_ok == kp.KPERS_W_PCA == 3.0 and kp.KPERS_W == 4.0)
    for phi_, id_, w_want in (("kpers2_r01", None, 4.0), ("kpers3_r01", "cnnid_r05", 8.0)):
        m_ = {"public2": {"cand": moves_md5(data), "query": moves_md5(data), "lam": lam_k}, "phi": phi_}
        if id_:
            m_["id"] = id_
        (Path(td) / "manifest.json").write_text(_json.dumps(m_), encoding="utf-8")
        _, note_, w_ = kp.load_pm(Path(td), "public2", data, data, 6, 5)
        check(f"kpers：{phi_} 的權重 {w_want}（manifest 有 id 才是 8）", w_ == w_want and (("認人主幹" in note_) == bool(id_)))
if hasattr(PackedGoGames, "with_side"):
    fz = kp.Featurizer(ck0, device=dev_cpu, workers=0)
    pca_k = fz.fit_pca(data, np.arange(50))
    ph_k, b_k, rw_k = fz.feats(data, np.arange(4), pca_k)
    check("kpers：r09 特徵（17 個選項、PCA（假網路只有 8 維）＋10 等級）、盤序遞增、實際那手的 b 有限",
          ph_k.shape[1:] == (kp.K_ALT + 1, min(kp.D_PCA, 8) + 10) and b_k.shape == ph_k.shape[:2]
          and (np.diff(rw_k) >= 0).all() and set(np.unique(rw_k)) <= set(range(4)) and (b_k[:, 0] > -60).all())
    hd = kp.Head.build(8 + 10, 4)
    torch.save({"head": hd.state_dict(), "c_in": 18, "d": 4, "step": 3}, tmp / "kpers2.pt")
    hm, hs = kp.Head.load(tmp / "kpers2.pt", dev_cpu)
    ph2, b2, rw2 = fz.feats(data, np.arange(4), head=hm)
    check("kpers：學出來的選項特徵（head）形狀、b 與盤序和 PCA 版相同",
          ph2.shape[1:] == (kp.K_ALT + 1, 4) and np.array_equal(rw2, rw_k) and hs == 3
          and np.allclose(b2.astype(np.float32), b_k.astype(np.float32)))
    if (tmp / "cnnid" / "last.pt").exists():     # v2026-11-20：選項特徵也看盤面認人主幹（kpers3）
        fz3 = kp.Featurizer(ck0, device=dev_cpu, workers=0, id_ckpt=tmp / "cnnid" / "last.pt")
        x3, _ = next(fz.batches(data, np.arange(2)))
        hA1, lpA1, lbA1 = fz.core(x3)
        hA3, lpA3, lbA3 = fz3.core(x3)
        check("kpers3：選項那一格 = [r09 主幹, 認人主幹]，前半和 r09 相同、b 不變",
              fz3.c_in == 2 * fz.c_in and hA3.shape[-1] == 2 * hA1.shape[-1]
              and torch.allclose(hA3[..., :fz.c_in], hA1, atol=1e-4) and torch.allclose(lbA3, lbA1))
        hd3 = kp.Head.build(fz3.c_in + 10, 4)
        torch.save({"head": hd3.state_dict(), "c_in": fz3.c_in + 10, "d": 4, "step": 5}, tmp / "kpers3.pt")
        hm3, _ = kp.Head.load(tmp / "kpers3.pt", dev_cpu)
        ph3, b3, rw3 = fz3.feats(data, np.arange(4), head=hm3)
        check("kpers3：特徵形狀、盤序、b 和 r09 版相同", ph3.shape[1:] == (kp.K_ALT + 1, 4) and np.array_equal(rw3, rw_k)
              and np.allclose(b3.astype(np.float32), b_k.astype(np.float32)))
        try:
            fz.feats(data, np.arange(2), head=hm3)
            bad_ok = False
        except ValueError:
            bad_ok = True
        check("kpers3：選項特徵模型和 Featurizer 維度對不上（忘了給 id_ckpt）就擋下", bad_ok)
        # v2026-11-23b：選項特徵 8 向對稱平均（選項照原方向，選項那一格跟著轉）
        ph3a, b3a, rw3a = fz3.feats(data, np.arange(4), head=hm3, syms=1)
        check("kpers3 TTA：syms=1 和以前完全相同", np.array_equal(ph3a, ph3) and np.array_equal(b3a, b3) and np.array_equal(rw3a, rw3))
        c1 = list(fz3.core_syms(x3, 1))
        check("kpers3 TTA：core_syms(x, 1) 只有原方向、和 core 相同",
              len(c1) == 1 and all(torch.equal(u, v) for u, v in zip(c1[0], fz3.core(x3))))
        from src.task1_cnnid import _sym_t
        cs8 = list(fz3.core_syms(x3, 8))
        same0 = True
        man_phi = 0
        for s_, (hA_, lpA_, lbA_) in enumerate(cs8):
            hR, lpR, lbR = fz3.core(_sym_t(x3, s_).contiguous())      # 整個盤面（含這一手）轉過再算：選項 0 = 同一手
            same0 &= bool(torch.allclose(hA_[:, 0], hR[:, 0], atol=1e-4) and torch.allclose(lpA_[:, 0], lpR[:, 0], atol=1e-4)
                          and torch.allclose(lbA_[:, 0], lbR[:, 0], atol=1e-4))
            with torch.no_grad():
                okR = lbR > -1e8
                man_phi = man_phi + hm3.net(torch.cat([hR, (lpR - lbR[:, :, None]).clamp(-10, 10)], 2))[:, 0] * okR[:, :1]
        check("kpers3 TTA：8 個方向的實際那一手 = 整個盤面轉過再算的實際那一手（選項那一格跟著轉）", len(cs8) == 8 and same0)
        x3b, _ = next(fz3.batches(data, np.arange(2)))
        ph8, b8, rw8 = fz3.feats(data, np.arange(2), head=hm3, syms=8)
        check("kpers3 TTA：syms=8 的實際那一手 φ = 8 個方向各自算再平均；形狀、盤序不變、b 有限",
              torch.equal(x3b, x3) and ph8.shape == (x3.shape[0], kp.K_ALT + 1, 4)
              and np.allclose(ph8[:, 0].astype(np.float32), (man_phi / 8).numpy(), atol=2e-3)
              and (b8[:, 0] > -60).all() and np.array_equal(rw8, rw3[:rw8.size]))
        try:
            fz3.feats(data, np.arange(2), head=hm3, syms=9)
            bad9 = False
        except ValueError:
            bad9 = True
        check("kpers3 TTA：syms=9 擋下", bad9)
        with tempfile.TemporaryDirectory() as td:
            from src.task1_embed import moves_md5
            np.save(kp.pm_path(Path(td), "public2"), PM.astype(np.float32))
            for tta_, w_want in ((1, kp.KPERS_W_ID), (8, kp.KPERS_W_ID_TTA)):
                (Path(td) / "manifest.json").write_text(_json.dumps({"public2": {"cand": moves_md5(data), "query": moves_md5(data),
                                                                                 "lam": lam_k}, "phi": "kpers3_r01", "id": "cnnid_r05",
                                                                     "tta": tta_}), encoding="utf-8")
                _, note_, w_ = kp.load_pm(Path(td), "public2", data, data, 6, 5)
                check(f"kpers3 TTA：manifest tta={tta_} → 權重 {w_want:g}、說明{'有' if tta_ > 1 else '沒有'}「向對稱平均」",
                      w_ == w_want and (("向對稱平均" in note_) == (tta_ > 1)))
        check("kpers3 TTA：notebook 用的方向數 KPERS_TTA = 8、8 向的權重 6（v2026-11-23b）", kp.KPERS_TTA == 8 and kp.KPERS_W_ID_TTA == 6.0)
else:
    print("  （共用程式太舊，跳過 kpers 的特徵測試）")

print(f"\n{ok} passed, {len(fail)} failed")
if fail:
    print("失敗：", *fail, sep="\n  ")
    raise SystemExit(1)
