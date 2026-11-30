"""競賽一的提交工具：官方題目 + 候選庫 CSV -> submission_player.csv（1,600 列）。

11/11 官方更新測試集（README_player_identification_v2）：原本的 public / private（各 400 題、只有黑棋、
候選 400 人 × 100 盤）照舊，另外加了 test2 / candidates2 的 public2 / private2（各 400 題，題目 1/2/3/5 盤、
黑白都有；候選 600 人 × 10 盤；一位候選可能是好幾題的答案，也可能不是任何一題的答案）。
提交檔 1,600 列，順序 pub → priv → pub2 → priv2（和 sample_submission_player_v2.csv 一樣），
ID 前綴 pub_ / priv_ / pub2_ / priv2_。只交 800 列（舊版）的檔案會被判無效。

11/04 當天要做的事只有三行（路徑換成 Drive 上的）：

  python -m src.task1_submit predict --train packed/train --tests raw_official/tests \\
      --work packed --out predictions/submission_player__fp_v3.csv
  python -m src.task1_submit check --tests raw_official/tests \\
      --submission predictions/submission_player__fp_v3.csv
  python -m src.task1_submit firstmove --train packed/train --work packed    # 測試題有沒有被旋轉/翻轉

在那之前先用模擬池「照官方欄位格式」完整跑一次（計畫書執行步驟 4）：

  python -m src.task1_submit export-sim --data packed/train \\
      --pub packed/task1_sim_s0 --priv packed/task1_sim_s1 --out sim_tests
  python -m src.task1_submit predict --train packed/train --tests sim_tests --work packed/sim_work \\
      --out sim_tests/submission_player.csv --exclude-pool packed/task1_sim_s0 packed/task1_sim_s1
  python -m src.task1_submit score --tests sim_tests --submission sim_tests/submission_player.csv

`--exclude-pool` 只在模擬時用：模擬池的玩家本來就在訓練集裡，背景統計要排除他們，
否則等於偷看答案。正式推論不要加。

官方檔名（AICup-2026-Tutorial README）：
  tests/player_identification_test_{public,private}.csv        question_id, num_games, sgf_1..20, color_1..20
  tests/player_identification_candidates_{public,private}.csv  game_id, player_id, sgf_content, color
提交格式（官方「上傳格式說明」）：單一 CSV（UTF-8、含表頭、逗號分隔），每題一列，
欄位 question_id, top_1..top_5；public + private 共 800 題，不可缺題、重複題或未知 question_id；
top_1..top_5 依信心由高到低、5 人相異、必須在該題所屬測試集的候選檔裡，
而且 player_id 的 pub_/priv_ 前綴要和 question_id 一致。任何一項不符，該次提交不計分。
`validate()` 逐條檢查這些規則。

官方 CSV 若是 Windows 存的、開頭帶 UTF-8 BOM，共用的 sgf_to_packed 會認不出題目檔的表頭
（實測：「表頭認不出來: ['\\ufeffquestion_id', ...]」）。`_clean_csv()` 遇到 BOM 會改用去掉 BOM 的副本打包。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import sgf_to_packed  # noqa: E402
from src.go_board import PASS, STRIDE  # noqa: E402
from src.rank_metric import TOP5_DECAY  # noqa: E402
from src.step_cache import fingerprint, read_stamp  # noqa: E402
from src.task1_fingerprint import (FP_VERSION, FPConfig, Games, background_docs,  # noqa: E402
                                   fallback_config, fuse, signal_matrices, t2_config,
                                   v3_config)
from src.task1_sim import WINDOWS, Pool, exclude_mask, rank_candidates  # noqa: E402

SPLITS = {"public": "pub", "private": "priv", "public2": "pub2", "private2": "priv2"}   # 順序 = 提交檔的順序
V1_SPLITS = ("public", "private")
V2_SPLITS = ("public2", "private2")
LETTERS = "abcdefghijklmnopqrs"


STD_NAMES = {"test": "player_identification_test_{split}.csv",          # AICup-2026-Tutorial README 的檔名
             "cand": "player_identification_candidates_{split}.csv"}


def std_name(kind: str, split: str) -> str:
    """官方檔名：public2 -> player_identification_test2_public.csv / player_identification_candidates2_public.csv。"""
    base, v = (split[:-1], "2") if split.endswith("2") else (split, "")
    return {"test": f"player_identification_test{v}_{base}.csv",
            "cand": f"player_identification_candidates{v}_{base}.csv"}[kind]


def split_of(id_: str) -> str | None:
    """由 ID 前綴判斷屬於哪一份（pub2_ 要先於 pub_ 判斷，雖然 'pub2_x' 本來就不以 'pub_' 開頭）。"""
    for split, pre in sorted(SPLITS.items(), key=lambda kv: -len(kv[1])):
        if str(id_).startswith(pre + "_"):
            return split
    return None


def _header(p: Path) -> list[str]:
    with p.open(encoding="utf-8-sig", errors="ignore", newline="") as fh:
        return next(csv.reader(fh), [])


def _first_cell(p: Path) -> str:
    csv.field_size_limit(10 ** 8)
    with p.open(encoding="utf-8-sig", errors="ignore", newline="") as fh:
        rdr = csv.reader(fh)
        next(rdr, None)
        row = next(rdr, [""])
        return row[0] if row else ""


def locate_tests(tests: Path) -> dict:
    """找出玩家辨識測試檔（第一版 4 個 + 11/11 第二版 4 個），回傳 {("test"|"cand", split): Path}。

    官方 README 的檔名是 player_identification_{test,candidates}_{public,private}.csv，
    但官方簡報寫成 player_test、candidates、rank_test_public.csv 這類簡稱，11/04 實際檔名未必一樣。
    所以：先找 README 的標準檔名；缺的再依「表頭 + 檔名關鍵字」找：
      題目檔   表頭有 question_id，檔名不含 rank（棋力題目檔的表頭一模一樣，只能靠檔名分）
      候選檔   表頭有 player_id 與 sgf_content、沒有 rank 與 question_id
      public / private  看檔名（public / private / pub / priv），看不出來再看第一筆 ID 的前綴
    """
    tests = Path(tests)
    found = {}
    for kind in ("test", "cand"):
        for split in SPLITS:
            p = tests / std_name(kind, split)
            if p.exists():
                found[(kind, split)] = p
    if len(found) == 8 or not tests.is_dir():
        return found
    std = {p for p in found.values()}
    for p in sorted(tests.glob("*.csv")):
        name = p.name.lower()
        if p in std or any(w in name for w in ("rank", "train", "answer", "submission")):
            continue
        head = [h.strip().lower() for h in _header(p)]
        if "question_id" in head:
            kind = "test"
        elif "player_id" in head and "sgf_content" in head and "rank" not in head:
            kind = "cand"
        else:
            continue
        first = _first_cell(p)     # 題目檔第一欄是 question_id、候選檔是 game_id，都帶 pub_/priv_/pub2_/priv2_
        by_id = split_of(first)
        if "private" in name or re.search(r"(^|[^a-z])priv2?([^a-z]|$)", name):
            split = "private"
        elif "public" in name or re.search(r"(^|[^a-z])pub2?([^a-z]|$)", name):
            split = "public"
        else:
            split = by_id[:-1] if by_id and by_id.endswith("2") else by_id
        if split is not None and (re.search(r"(test|candidates|cand)2", name) or (by_id or "").endswith("2")):
            split += "2"
        if split is not None:
            found.setdefault((kind, split), p)
    return found


def active_splits(tests: Path, found: dict | None = None) -> list[str]:
    """這個測試目錄有哪幾份（題目檔與候選檔都齊）。順序 = 提交檔的順序。"""
    found = locate_tests(tests) if found is None else found
    return [s for s in SPLITS if ("test", s) in found and ("cand", s) in found]


def is_sim_dir(tests: Path) -> bool:
    """export-sim 產生的模擬目錄（有答案檔）：只有第一版兩份也算完整。"""
    return (Path(tests) / "answers_public.csv").exists()


def required_splits(tests: Path, found: dict | None = None) -> list[str]:
    """應該要有哪幾份：正式測試目錄一律 4 份（11/11 起）；模擬目錄照它有的。"""
    found = locate_tests(tests) if found is None else found
    have = active_splits(tests, found)
    if is_sim_dir(tests) and not any(k[1] in V2_SPLITS for k in found):
        return [s for s in V1_SPLITS if s in have] or list(V1_SPLITS)
    return list(SPLITS)


def _need(tests: Path, kind: str, split: str) -> Path:
    found = locate_tests(tests)
    if (kind, split) not in found:
        names = sorted(p.name for p in Path(tests).glob("*.csv"))
        what = {"test": "題目檔", "cand": "候選檔"}[kind]
        hint = ("（11/11 更新版測試集才有這份：請把官方更新版 zip 裡的 tests/ 整個放進來）"
                if split in V2_SPLITS else "")
        raise SystemExit(f"在 {tests} 找不到 {split} 的玩家辨識{what}（{std_name(kind, split)}）{hint}。"
                         f"目前有的 CSV：{names}")
    return found[(kind, split)]


def test_csv(tests: Path, split: str) -> Path:
    return _need(tests, "test", split)


def cand_csv(tests: Path, split: str) -> Path:
    return _need(tests, "cand", split)


def std_csv(out: Path, kind: str, split: str) -> Path:
    """export-sim 寫檔用：固定用官方的標準檔名。"""
    return Path(out) / std_name(kind, split)


# ---------------------------------------------------------------------------
# 模擬池 -> 官方格式 CSV

def moves_to_sgf(mv: np.ndarray) -> str:
    parts = ["(;SZ[19]"]
    for v in np.asarray(mv, dtype=np.int64):
        idx, col = int(v % STRIDE), int(v // STRIDE)
        ch = "B" if col == 0 else "W"
        coord = "" if idx >= PASS else LETTERS[idx % 19] + LETTERS[idx // 19]
        parts.append(f";{ch}[{coord}]")
    return "".join(parts) + ")"


def _anon(prefix: str, x: int, salt: str) -> str:
    return prefix + hashlib.sha1(f"{salt}:{x}".encode()).hexdigest()[:16]


def cmd_export_sim(a) -> None:
    games = Games(a.data)
    a.out.mkdir(parents=True, exist_ok=True)
    for split, pdir in (("public", a.pub), ("private", a.priv)):
        pre = SPLITS[split]
        pool = Pool(pdir)
        rng = np.random.default_rng(a.seed)
        pid = {j: _anon(f"{pre}_p_", int(pool.cand_player[j]), f"{pre}{a.seed}") for j in range(pool.n_c)}
        rows = []
        for j in range(pool.n_c):
            for g in pool.cand_games[j]:
                rows.append((int(g), pid[j]))
        cut = a.trunc        # 壓力測試：寫出從第 cut+1 手才開始的棋譜
        rows = [rows[i] for i in rng.permutation(len(rows))]   # 候選庫打亂，不按玩家排
        with std_csv(a.out, "cand", split).open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["game_id", "player_id", "sgf_content", "color"])
            for k, (g, p) in enumerate(rows):
                w.writerow([f"{pre}_g_{k + 1:06d}", p, moves_to_sgf(games.mv(g)[cut:]),
                            "B" if games.tcolor[g] == 1 else "W"])
        with std_csv(a.out, "test", split).open("w", newline="", encoding="utf-8") as fh, \
                (a.out / f"answers_{split}.csv").open("w", newline="", encoding="utf-8") as fa:
            w = csv.writer(fh)
            wa = csv.writer(fa)
            w.writerow(["question_id", "num_games"] + [f"sgf_{i}" for i in range(1, 21)]
                       + [f"color_{i}" for i in range(1, 21)])
            wa.writerow(["question_id", "player_id"])
            for i in range(pool.n_q):
                qid = f"{pre}_q_{i + 1:04d}"
                gs = pool.q(i)
                sgfs = [moves_to_sgf(games.mv(g)[cut:]) for g in gs] + [""] * (20 - gs.size)
                cols = ["B" if games.tcolor[g] == 1 else "W" for g in gs] + [""] * (20 - gs.size)
                w.writerow([qid, gs.size] + sgfs + cols)
                wa.writerow([qid, pid[int(pool.q_true[i])]])
        print(f"{split}: {pool.n_q} 題 / {pool.n_c} 位候選 / {len(rows)} 盤 -> {a.out}")


# ---------------------------------------------------------------------------
# 推論

BOM = b"\xef\xbb\xbf"


def _clean_csv(src: Path, work: Path) -> Path:
    """開頭有 UTF-8 BOM 就寫一份去掉 BOM 的副本（mtime 跟原檔相同，打包指紋才穩定）。"""
    with src.open("rb") as fh:
        if fh.read(3) != BOM:
            return src
    dst = work / "_nobom" / src.name
    st = src.stat()
    if not (dst.exists() and dst.stat().st_size == st.st_size - 3
            and dst.stat().st_mtime_ns == st.st_mtime_ns):
        dst.parent.mkdir(parents=True, exist_ok=True)
        with src.open("rb") as fi, dst.open("wb") as fo:
            fi.read(3)
            while chunk := fi.read(1 << 20):
                fo.write(chunk)
        os.utime(dst, ns=(st.st_atime_ns, st.st_mtime_ns))
    print(f"  {src.name} 開頭有 BOM，改用去掉 BOM 的副本打包")
    return dst


def _pack(csv_path: Path, out: Path) -> Path:
    if not csv_path.exists():
        raise SystemExit(f"找不到 {csv_path}")
    sgf_to_packed.main(["--input", str(_clean_csv(csv_path, out.parent)), "--out", str(out)])
    return out


def _docs_by_set(games: Games):
    keys = json.loads((games.root / "set_keys.json").read_text(encoding="utf-8"))
    order = np.argsort(games.set_id, kind="stable")
    s = games.set_id[order]
    docs = [order[lo:hi] for lo, hi in zip(np.searchsorted(s, np.arange(len(keys))),
                                           np.searchsorted(s, np.arange(len(keys)), side="right"))]
    return keys, docs


def _v1_style_emb(S, gc, gq, c_docs, q_docs, split, style, emb_dir):
    """原測試集（v2026-11-12e）：盤數 ≤ V1_MAX_GAMES 的題目改成 z(fp) + 4·z(風格) + 0.5·z(向量)，其他題目維持 z(fp)。
    兩種訊號都要有才用（只有其中一種時照舊用等級訊號）。回傳 (分數, 有沒有用)。"""
    from src import task1_embed as emb
    from src import task1_style as sty
    if style is None or emb_dir is None:
        return S, False
    sdir, model = style[0], style[1]
    if not (sty.has_feats(sdir, split) and emb.has_vectors(emb_dir, split)):
        return S, False
    sizes = np.array([len(d) for d in q_docs])
    small = np.nonzero(sizes <= sty.V1_MAX_GAMES)[0]
    if small.size == 0:
        return S, False
    notes = [sty.check_manifest(sdir, k, split, g.root) for k, g in (("cand", gc), ("query", gq))]
    notes += [emb.check_manifest(emb_dir, k, split, g.root) for k, g in (("cand", gc), ("query", gq))]
    qd = [q_docs[i] for i in small]
    St = sty.style_scores(sdir, model, split, gc.n, gq.n, c_docs, qd)
    Se = emb.load_scores(emb_dir, split, gc.n, gq.n, c_docs, qd)
    out = sty._z(S)
    out[small] = out[small] + sty.V1_STYLE_W * sty._z(St) + emb.V1_EMB_W * sty._z(Se)
    print(f"  {split}: 風格＋向量用在 {small.size} 題（盤數 ≤ {sty.V1_MAX_GAMES}；風格權重 {sty.V1_STYLE_W}、"
          f"向量權重 {emb.V1_EMB_W}，不再加等級訊號）{' '.join(sorted(set(notes)))}", flush=True)
    return out, True


def predict_split(train: Games, tests: Path, work: Path, split: str, cfg: FPConfig,
                  excl: np.ndarray, cache: Path | None, level_dir: Path | None = None, style=None,
                  emb_dir: Path | None = None, cnnid_dir: Path | None = None, set_nets=None, use_disc: bool = True,
                  kpers_dir: Path | None = None):
    """style = (風格特徵目錄, task1_style.fit 的結果)；emb_dir = 同一人判定模型的每盤向量目錄；
    cnnid_dir = 盤面認人模型（task1_cnnid）的每盤向量目錄（只用在新增測試集，v2026-11-13 起）；
    set_nets = task1_set 練好的整組模型（v2026-11-16 起；五個訊號都有時才用）；
    use_disc = 有整組模型時再加「候選之間的判別」訊號（task1_disc，v2026-11-16b 起）；
    kpers_dir = 個人化落子模型的分數目錄（task1_kpers tests，v2026-11-19 起；有判別訊號時再加 w·PM，w 依目錄的選項特徵）。
    這一份有風格特徵或向量就加上去，而且不再加等級訊號（等級資訊已在風格特徵裡）。"""
    pre = SPLITS[split]
    gc = Games(_pack(cand_csv(tests, split), work / f"task1_cand_{split}"))
    gq = Games(_pack(test_csv(tests, split), work / f"task1_query_{split}"))
    c_keys, c_docs = _docs_by_set(gc)
    q_keys, q_docs = _docs_by_set(gq)
    bad_c = [k for k in c_keys if not str(k).startswith(f"{pre}_p_")]
    if bad_c:
        print(f"  注意：{split} 候選庫有 {len(bad_c)} 位玩家沒有 {pre}_p_ 前綴，例如 {bad_c[:3]}")
    fp = fingerprint(v=FP_VERSION, cfg=cfg.__dict__, c=read_stamp(gc.root), q=read_stamp(gq.root),
                     t=read_stamp(train.root), excl=int(excl.sum()))
    cpath = None if cache is None else cache / f"sub_sig_{split}_{fp}.npz"
    if cpath is not None and cpath.exists():
        z = np.load(cpath)
        sig = {k: z[k] for k in z.files}
        print(f"  {split}: 讀快取 {cpath.name}")
    else:
        bg = background_docs(train, excl, cfg.bg_games, cfg.seed)
        print(f"  {split}: {len(q_docs)} 題、{len(c_docs)} 位候選、背景 {len(bg)} 位玩家", flush=True)
        sig = signal_matrices(gc, c_docs, q_docs, bg, WINDOWS["all"], cfg, games_q=gq, games_b=train)
        if cpath is not None:
            cpath.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cpath, **sig)
    S = fuse(sig, cfg.weights)
    if split in V1_SPLITS:
        S, used = _v1_style_emb(S, gc, gq, c_docs, q_docs, split, style, emb_dir)
        if used:
            level_dir = None
        style = emb_dir = cnnid_dir = None
    St = Se = Sc = None
    kata = False
    if style is not None:
        from src import task1_style as sty
        sdir, model = style[0], style[1]
        model_k = style[2] if len(style) > 2 else None
        if sty.has_feats(sdir, split):
            kata = model_k is not None and sty.has_kata(sdir, split)
            if kata:
                model = model_k
            elif model_k is not None:
                print(f"  注意：{split} 沒有 KataGo 特徵（feats_*_{split}__{sty.KATA}.npz），這一份風格只用 r09")
            notes = [sty.check_manifest(sdir, k, split, g.root, kata) for k, g in (("cand", gc), ("query", gq))]
            St = sty.style_scores(sdir, model, split, gc.n, gq.n, c_docs, q_docs)
            note_s = notes[0] if notes[0] == notes[1] else " ".join(notes)
    if emb_dir is not None:
        from src import task1_embed as emb
        if emb.has_vectors(emb_dir, split):
            notes = [emb.check_manifest(emb_dir, k, split, g.root) for k, g in (("cand", gc), ("query", gq))]
            Se = emb.load_scores(emb_dir, split, gc.n, gq.n, c_docs, q_docs)
            note_e = notes[0] if notes[0] == notes[1] else " ".join(notes)
    if cnnid_dir is not None:
        from src import task1_embed as emb
        if emb.has_vectors(cnnid_dir, split):
            notes = [emb.check_manifest(cnnid_dir, k, split, g.root) for k, g in (("cand", gc), ("query", gq))]
            Sc = emb.load_scores(cnnid_dir, split, gc.n, gq.n, c_docs, q_docs)
            note_c = notes[0] if notes[0] == notes[1] else " ".join(notes)
    full = St is not None and Se is not None and Sc is not None     # 四個訊號都有：用 task1_cnnid 的權重
    Sset = None
    if full and kata and set_nets:
        from src import task1_set as tset
        fc = tset.test_inputs(style[0], emb_dir, cnnid_dir, "cand", split, gc, model)
        fq = tset.test_inputs(style[0], emb_dir, cnnid_dir, "query", split, gq, model)
        Sset = tset.set_scores(set_nets, fc, fq, c_docs, q_docs)
    Sdisc = None
    if Sset is not None and use_disc:
        from src import task1_disc as tdisc
        from src import task1_style as sty
        from src import task1_embed as emb
        Gc, rc_ = sty.load_feats(style[0], "cand", split, gc.n, model)
        Gq, rq_ = sty.load_feats(style[0], "query", split, gq.n, model)
        if not (np.array_equal(rc_, np.arange(gc.n)) and np.array_equal(rq_, np.arange(gq.n))):
            raise SystemExit(f"判別訊號需要 {split} 每盤都有風格特徵")
        Fc = tdisc.game_inputs(Gc, np.load(emb.vec_path(emb_dir, "cand", split)), np.load(emb.vec_path(cnnid_dir, "cand", split)))
        Fq = tdisc.game_inputs(Gq, np.load(emb.vec_path(emb_dir, "query", split)), np.load(emb.vec_path(cnnid_dir, "query", split)))
        Sdisc = tdisc.disc_scores(Fc, Fq, c_docs, q_docs)
    if St is not None or Se is not None or Sc is not None:
        from src import task1_style as sty
        S = sty._z(S)
        if St is not None:
            from src import task1_embed as emb
            from src import task1_cnnid as cid
            w_s = cid.STYLE_W_WITH_CNNID if full else (emb.STYLE_W_WITH_EMB if Se is not None else sty.STYLE_W)
            if kata and full:
                w_s = sty.STYLE_W_KATA
            if Sset is not None:
                from src import task1_set as tset
                w_s = tset.STYLE_W_SET
            if Sdisc is not None:
                w_s = tdisc.STYLE_W_DISC
            S = S + w_s * sty._z(St)
            src_s = f"r09＋KataGo {sty.KATA}" if kata else "r09"
            print(f"  {split}: 風格訊號（{src_s}，{model['W'].shape[1]} 維，參考玩家 {model['n_ref']} 位）用在 {len(q_docs)} 題"
                  f"（權重 {w_s}，不再加等級訊號{'' if (full or not kata) else '，注意：向量或盤面認人沒有，權重沒在這個組合上驗證過'}）{note_s}",
                  flush=True)
        if Se is not None:
            from src import task1_cnnid as cid
            w_e = cid.EMB_W_WITH_CNNID if full else emb.EMB_W
            if kata and full:
                w_e = sty.EMB_W_KATA
            if Sset is not None:
                w_e = tset.EMB_W_SET
            if Sdisc is not None:
                w_e = tdisc.EMB_W_DISC
            S = S + w_e * sty._z(Se)
            print(f"  {split}: 向量訊號（同一人判定模型 {Path(emb_dir).name}）用在 {len(q_docs)} 題（權重 {w_e}）{note_e}", flush=True)
        if Sc is not None:
            from src import task1_cnnid as cid
            w_c = sty.CNNID_W_KATA if (kata and full) else cid.CNNID_W
            if Sset is not None:
                w_c = tset.CNNID_W_SET
            if Sdisc is not None:
                w_c = tdisc.CNNID_W_DISC
            S = S + w_c * sty._z(Sc)
            print(f"  {split}: 盤面認人訊號（{Path(cnnid_dir).name}）用在 {len(q_docs)} 題（權重 {w_c}"
                  f"{'' if full else '，注意：風格或向量沒有，權重沒在這個組合上驗證過'}）{note_c}", flush=True)
        if Sset is not None:
            w_set = tdisc.SET_W_DISC if Sdisc is not None else tset.SET_W
            S = S + w_set * Sset
            print(f"  {split}: 整組比對訊號（task1_set，{len(set_nets)} 個種子平均）用在 {len(q_docs)} 題（權重 {w_set}）",
                  flush=True)
        if Sdisc is not None:
            S = S + tdisc.DISC_W * Sdisc
            print(f"  {split}: 候選之間的判別訊號（task1_disc，{len(c_docs)} 位候選、C={tdisc.DISC_C:g}）用在 {len(q_docs)} 題"
                  f"（權重 {tdisc.DISC_W}）", flush=True)
            if kpers_dir is not None:
                from src import task1_kpers as kp
                if not kp.has_pm(kpers_dir, split):
                    print(f"  注意：{split} 沒有個人化落子分數（{Path(kpers_dir).name}/pm_{split}.npy），這一份不加", flush=True)
                else:
                    Spm, note_k, w_k = kp.load_pm(kpers_dir, split, gc.root, gq.root, len(q_docs), len(c_docs))
                    if Spm is None:
                        print(f"  注意：{split} 的個人化落子分數不能用（{note_k}），這一份不加", flush=True)
                    else:
                        S = S + w_k * Spm
                        print(f"  {split}: 個人化落子訊號（task1_kpers，{Path(kpers_dir).name}）用在 {len(q_docs)} 題"
                              f"（權重 {w_k:g}）{note_k}", flush=True)
        level_dir = None
    if level_dir is not None:
        from src import task1_level as lvl
        if not lvl.has_probs(level_dir, split):
            print(f"  注意：{split} 沒有等級機率（{Path(level_dir).name}/probs_*_{split}_*.npy），這一份不加等級訊號")
            level_dir = None
    if level_dir is not None:
        notes = [lvl.check_manifest(level_dir, k, split, g.root) for k, g in (("cand", gc), ("query", gq))]
        lp = lvl.level_params(split)
        L = lvl.level_scores(lvl.game_logp(level_dir, "cand", split, gc.n, lp["a"]),
                             lvl.game_logp(level_dir, "query", split, gq.n, lp["a"]), c_docs, q_docs,
                             lp["tau_c"], lp["tau_q"])
        sizes = np.array([len(d) for d in q_docs])
        S = lvl.apply_level(S, L, sizes, lp["w"], lp["max_games"])
        print(f"  {split}: 等級訊號用在 {int((sizes <= lp['max_games']).sum())} 題（盤數 ≤ {lp['max_games']}，權重 {lp['w']}）"
              f"{notes[0] if notes[0] == notes[1] else ' '.join(notes)}", flush=True)
    top = rank_candidates(S, 5)
    rows = {q_keys[i]: [c_keys[j] for j in top[i]] for i in range(len(q_keys))}
    return rows, c_keys


def read_question_ids(tests: Path, split: str) -> list[str]:
    with test_csv(tests, split).open(encoding="utf-8-sig", newline="") as fh:
        csv.field_size_limit(10 ** 8)
        return [r["question_id"] for r in csv.DictReader(fh)]


def read_candidates(tests: Path, split: str) -> list[str]:
    csv.field_size_limit(10 ** 8)
    with cand_csv(tests, split).open(encoding="utf-8-sig", newline="") as fh:
        return sorted({r["player_id"] for r in csv.DictReader(fh)})


def cmd_predict(a) -> None:
    t0 = time.time()
    if a.fallback and a.v2:
        raise SystemExit("--fallback 和 --v2 只能選一個")
    if a.fallback:
        cfg, name = fallback_config(canon=a.canon), "備案（--fallback）"
    elif a.v2:
        cfg, name = FPConfig(canon=a.canon), "舊版預設（--v2，fp_v2）"
    else:
        cfg, name = v3_config(canon=a.canon), "預設（fp_v3：fp_v2＋棋形）"
    if a.level_dir is not None and a.fallback:
        raise SystemExit("--level-dir 只配合預設模式（fp_v3）使用")
    if a.level_dir is not None:
        name += "＋等級（競賽二 r06，--level-dir" + ("，只加在原測試集" if a.no_level_v2 else "，兩組測試集都加") + "）"
    style = None
    if a.style_dir is not None:
        if a.fallback or a.v2:
            raise SystemExit("--style-dir 只配合預設模式使用")
        if a.style_ref is None:
            raise SystemExit("--style-dir 要和 --style-ref（參考玩家的特徵檔）一起用")
        from src import task1_style as sty
        style = (a.style_dir, sty.load_ref(a.style_ref))
        name += "＋風格（競賽二 r09，--style-dir；有特徵的那幾份）"
        kref = sty.kata_ref_path(a.style_dir)
        if not a.no_kata and kref.exists() and any(sty.has_kata(a.style_dir, sp) for sp in sty.KATA_SPLITS):
            style = (a.style_dir, style[1], sty.load_ref_combo(a.style_ref, kref))
            name += f"；新增測試集風格再接 KataGo {sty.KATA}（--no-kata 可關掉）"
    if a.emb_dir is not None:
        if a.fallback or a.v2:
            raise SystemExit("--emb-dir 只配合預設模式使用")
        name += "＋向量（同一人判定模型，--emb-dir；有向量的那幾份）"
    if a.cnnid_dir is not None:
        if a.fallback or a.v2:
            raise SystemExit("--cnnid-dir 只配合預設模式使用")
        name += "＋盤面認人（--cnnid-dir；新增測試集）"
    set_nets = None
    if (style is not None and len(style) > 2 and a.emb_dir is not None and a.cnnid_dir is not None
            and not a.no_set):
        from src import task1_set as tset
        from src import task1_style as sty
        got, why = tset.ref_inputs(a.style_ref, sty.kata_ref_path(a.style_dir), a.emb_dir, a.cnnid_dir,
                                   np.load(Path(a.train) / "offsets.npy"), style[2])
        if got is None:
            print(f"注意：整組比對訊號不加（{why}），新增測試集照 v2026-11-15")
        else:
            print(f"整組比對模型：參考玩家 {len(np.unique(got[1]))} 位、{len(got[1])} 盤，練 {len(tset.SET_SEEDS)} 個種子（CPU）", flush=True)
            set_nets = tset.train_models(got[0], got[1], a.cache)
            name += f"；新增測試集再加整組比對（task1_set，--no-set 可關掉）"
            if not a.no_disc:
                from src import task1_disc as tdisc
                name += (f"與候選之間的判別（task1_disc，權重 指紋 1／風格 {tdisc.STYLE_W_DISC:g}／向量 {tdisc.EMB_W_DISC:g}／"
                         f"盤面 {tdisc.CNNID_W_DISC:g}／整組 {tdisc.SET_W_DISC:g}／判別 {tdisc.DISC_W:g}，--no-disc 可關掉）")
                if a.kpers_dir is not None:
                    from src import task1_kpers as kp
                    name += f"；再加個人化落子（task1_kpers，學出來的特徵權重 {kp.KPERS_W:g}／PCA 版 {kp.KPERS_W_PCA:g}，--kpers-dir）"
            else:
                name += f"（權重 {tset.STYLE_W_SET:g}/{tset.EMB_W_SET:g}/{tset.CNNID_W_SET:g}/{tset.SET_W:g}）"
    # 新增測試集（public2 / private2）預設用 fp_t2 權重（訊號相同，只換融合權重）；指定 --v2 / --fallback / --weights 時照指定
    cfg_v2 = t2_config(canon=a.canon) if not (a.fallback or a.v2 or a.weights) else None
    if cfg_v2 is not None:
        name += "；新增測試集用 fp_t2 權重"
    print(f"模式：{name}{'＋對稱正規化（--canon）' if a.canon else ''}")
    if a.weights:
        cfg.weights = json.loads(a.weights)
    train = Games(a.train)
    excl = exclude_mask([Pool(p) for p in a.exclude_pool], train.n) if a.exclude_pool \
        else np.zeros(train.n, bool)
    out_rows = []
    for split in required_splits(a.tests):
        v2 = split in V2_SPLITS
        lv = a.level_dir if (not v2 or not a.no_level_v2) else None
        rows, c_keys = predict_split(train, a.tests, a.work, split, cfg_v2 if (v2 and cfg_v2) else cfg,
                                     excl, a.cache, lv, style, a.emb_dir, a.cnnid_dir, set_nets, not a.no_disc,
                                     a.kpers_dir)
        qids = read_question_ids(a.tests, split)
        missing = [q for q in qids if q not in rows]
        if missing:
            print(f"  注意：{split} 有 {len(missing)} 題沒有可解析的棋譜，先填候選庫前 5 位以免整份無效")
        for q in qids:
            out_rows.append([q] + rows.get(q, c_keys[:5]))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_name(a.out.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:      # UTF-8、不帶 BOM
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"])
        w.writerows(out_rows)
    tmp.replace(a.out)
    print(f"submission -> {a.out}（{len(out_rows)} 列，{time.time() - t0:.0f}s）")
    problems = validate(a.out, a.tests)
    if problems:
        print("提交前檢查沒過：", *problems[:20], sep="\n  ")
        raise SystemExit(1)
    print("提交前檢查：全部通過")


# ---------------------------------------------------------------------------
# 檢查與計分

def validate(sub: Path, tests: Path) -> list[str]:
    """官方「上傳格式說明」裡會判不計分的情況，逐條檢查。回傳問題清單（空 = 可以上傳）。"""
    problems = []
    try:
        with sub.open(encoding="utf-8", newline="") as fh:
            raw = fh.read()
    except UnicodeDecodeError:
        return ["檔案不是 UTF-8 編碼"]
    if raw.startswith("\ufeff"):
        problems.append("檔案開頭有 BOM：官方解析時表頭可能變成 '\\ufeffquestion_id' 而判無效。"
                        "請用 predict 重新產生，不要用 Excel 另存")
        raw = raw[1:]          # 去掉後繼續檢查其他項目
    rdr = csv.reader(raw.splitlines())
    header = next(rdr, [])
    rows = [r for r in rdr if r]
    want = ["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"]
    if header != want:
        problems.append(f"表頭應為 {want}，實際 {header}")
    found = locate_tests(tests)
    need = required_splits(tests, found)
    splits = [s for s in need if s in active_splits(tests, found)]
    for s in need:
        if s not in splits:
            problems.append(f"找不到 {s} 的題目檔或候選檔（{std_name('test', s)} / {std_name('cand', s)}）："
                            f"11/11 起正式提交要 {len(need)} 份（pub/priv/pub2/priv2）都有")
    expect = {s: read_question_ids(tests, s) for s in splits}
    known = {s: set(v) for s, v in expect.items()}
    cands = {s: set(read_candidates(tests, s)) for s in splits}
    total = sum(len(v) for v in expect.values())
    if len(rows) != total or len(splits) < len(need):
        problems.append(f"列數 {len(rows)}，應為 {total}" + ("" if len(splits) == len(need) else "（還不含缺的那幾份）"))
    seen = {}
    for r in rows:
        if len(r) != 6:
            problems.append(f"{r[:1]} 欄位數 {len(r)}，應為 6（question_id + top_1..top_5）")
            continue
        q, picks = r[0], r[1:]
        seen[q] = seen.get(q, 0) + 1
        split = split_of(q)
        if split is None or split not in expect:
            problems.append(f"{q} 的前綴不是 {'/'.join(SPLITS[s] + '_' for s in need)} 之一")
            continue
        if q not in known[split]:
            problems.append(f"{q} 不在 {test_csv(tests, split).name} 裡（未知 question_id）")
        if any(not p for p in picks):
            problems.append(f"{q} 的 Top-5 未滿 5 人（有空欄）")
        if len(set(picks)) != 5:
            problems.append(f"{q} 的五個人選有重複")
        wrong = [p for p in picks if p and split_of(p) != split]
        if wrong:
            problems.append(f"{q} 的 player_id 前綴和題目不一致：{wrong[:2]}")
        bad = [p for p in picks if p and p not in cands[split]]
        if bad:
            problems.append(f"{q} 填了不在 {cand_csv(tests, split).name} 的玩家 {bad[:2]}")
    dup = [q for q, n in seen.items() if n > 1]
    if dup:
        problems.append(f"{len(dup)} 題重複出現，例如 {dup[:3]}")
    # 官方簡報「提交前 10 點檢查」第 2 點：question_id 順序與測試集一致
    # （pub → priv → pub2 → priv2，各自照檔案順序；和 sample_submission_player_v2.csv 一樣）
    order = [r[0] for r in rows if len(r) == 6]
    want_order = [q for s in splits for q in expect[s]]
    if not dup and sorted(order) == sorted(want_order) and order != want_order:
        k = next(i for i, (x, y) in enumerate(zip(order, want_order)) if x != y)
        problems.append(f"question_id 順序和測試檔不一致：第 {k + 1} 題應為 {want_order[k]}，實際是 {order[k]}")
    for s, qs in expect.items():
        miss = [q for q in qs if q not in seen]
        if miss:
            problems.append(f"{s} 缺 {len(miss)} 題，例如 {miss[:3]}（缺題整份不計分）")
    return problems


def cmd_check(a) -> None:
    problems = validate(a.submission, a.tests)
    print("全部通過，可以上傳" if not problems else "\n".join(problems))
    if problems:
        raise SystemExit(1)


def cmd_score(a) -> None:
    with a.submission.open(encoding="utf-8-sig", newline="") as fh:
        sub = {r["question_id"]: [r[f"top_{k}"] for k in range(1, 6)] for r in csv.DictReader(fh)}
    for split in SPLITS:
        ans_path = a.tests / f"answers_{split}.csv"
        if not ans_path.exists():
            continue
        with ans_path.open(encoding="utf-8", newline="") as fh:
            ans = {r["question_id"]: r["player_id"] for r in csv.DictReader(fh)}
        per = [float(TOP5_DECAY[sub[q].index(p)]) if p in sub.get(q, []) else 0.0 for q, p in ans.items()]
        print(f"{split}: {np.mean(per):.4f}（{len(per)} 題，P@1 "
              f"{np.mean([sub.get(q, [''])[0] == p for q, p in ans.items()]):.3f}）")


def recommend_mode(rows: list[dict], ref_len: float) -> tuple[str, list[str]]:
    """依 firstmove 的檢查結果決定 predict 用哪個模式。回傳 (MODE 字串, 理由)。

    rows：每個打包目錄一筆 {name, corner, length, ratio, mono, black}（black＝執黑盤數比例，可省略）。
      * 截斷（第一手不在角上 3~4 線，或平均手數短很多）    -> --fallback
      * 候選人與題目「都」大多只有單一執色，而且兩邊顏色相反 -> --fallback
      * 被旋轉/翻轉（最常見第一手佔對稱位置的比例很低）    -> --canon
    只有題目是單色、候選庫是混色時，同色的棋還是對得上，不用切換。
    兩邊都只有同一種執色（官方測試集就是兩邊都只有黑棋，11/04）也對得上，不用切換。
    """
    why = []
    trunc = [r["name"] for r in rows if r["corner"] < 0.8 or r["length"] < 0.7 * ref_len]
    rot = [r["name"] for r in rows if r["ratio"] < 0.5 and r["name"] not in trunc]

    def split_name(r):       # task1_cand_public2 -> public2
        return r["name"].split("_", 2)[-1]

    def side(rs, tag):       # 這一邊的執黑比例（沒有資料時 nan）
        v = [r.get("black", float("nan")) for r in rs if tag in r["name"]]
        v = [x for x in v if x == x]
        return float(np.mean(v)) if v else float("nan")

    color_bad, color_same = [], []
    for sp in sorted({split_name(r) for r in rows}):      # 執色要同一份的候選庫和題目比（11/11 起有 4 份）
        rs = [r for r in rows if split_name(r) == sp]
        mono_c = max([r["mono"] for r in rs if "_cand_" in r["name"] and r["mono"] == r["mono"]], default=0.0)
        mono_q = max([r["mono"] for r in rs if "_query_" in r["name"] and r["mono"] == r["mono"]], default=0.0)
        bc, bq = side(rs, "_cand_"), side(rs, "_query_")
        same = bc == bc and bq == bq and ((bc > 0.9 and bq > 0.9) or (bc < 0.1 and bq < 0.1))
        if mono_c > 0.5 and mono_q > 0.5:
            (color_same if same else color_bad).append((sp, mono_c, mono_q, bc))
    mode = []
    if trunc:
        mode.append("--fallback")
        why.append(f"疑似截斷：{'、'.join(trunc)}")
    elif color_bad:
        mode.append("--fallback")
        why += [f"{sp}：候選人（{mc:.0%}）和題目（{mq:.0%}）大多只有單一執色，而且顏色不一致"
                for sp, mc, mq, _ in color_bad]
    elif color_same:
        why += [f"{sp}：候選人與題目都只有{'黑' if bc > 0.5 else '白'}棋（執色一致，不用備案）"
                for sp, _, _, bc in color_same]
    if rot:
        mode.append("--canon")
        why.append(f"疑似被旋轉/翻轉：{'、'.join(rot)}")
    return " ".join(mode), why


def cmd_firstmove(a) -> None:
    """11/04 必跑：測試棋譜和訓練集是不是「同一種東西」？最後一行直接建議 predict 用哪個模式。

    1. 截斷：預設模式的分數幾乎全來自前 10 手。棋譜若不是從第 1 手開始，第一手就不會落在
       角上的 3~4 線（訓練集約 97%），平均手數也會變短（訓練集約 222）。-> --fallback
    2. 旋轉/翻轉：訓練集黑棋第一手最常見那一點佔它 8 個對稱位置合計的約 86%。
       測試題若被隨機做對稱變換，會掉到約 1/8。-> --canon
    3. 執色：題目與候選庫若都只有單一執色、而且兩邊相反，預設模式會崩。-> --fallback
       兩邊都是同一種執色（官方測試集兩邊都只有黑棋）則不用切換。
    本地模擬：截斷時預設 0.016 / 備案 0.415；執色相反時預設 0.231 / 備案 0.764（s1 / cs1）。
    """
    from src.task1_fingerprint import SYM

    r, c = np.divmod(np.arange(361), 19)
    line = np.minimum(np.minimum(r, 18 - r), np.minimum(c, 18 - c)) + 1
    corner34 = (line >= 3) & (line <= 4) & (np.minimum(r, 18 - r) <= 4) & (np.minimum(c, 18 - c) <= 4)

    def stats(g: Games, n=200_000):
        idx = np.arange(min(g.n, n))
        first = np.array([int(g.moves[g.offsets[i]]) % STRIDE for i in idx])
        first = first[first < PASS]
        d = np.bincount(first, minlength=361) / max(first.size, 1)
        length = float(np.diff(g.offsets).mean())
        sid, tc = g.set_id, g.tcolor
        mono = np.nan
        black = float((tc == 1).mean()) if tc.size else np.nan
        if (sid >= 0).any():
            nb = np.bincount(sid[sid >= 0], weights=(tc[sid >= 0] == 1))
            nt = np.bincount(sid[sid >= 0])
            mono = float(((nb == 0) | (nb == nt)).mean())
        return d, length, mono, black

    ref, ref_len, _, _ = stats(Games(a.train))
    top = int(ref.argmax())
    orbit = sorted({int(SYM[k][top]) for k in range(8)})
    ref_ratio = ref[top] / ref[orbit].sum()
    print(f"訓練集：第一手在角上 3~4 線 {ref[corner34].sum():.3f}｜平均 {ref_len:.0f} 手｜"
          f"最常見第一手 ({top // 19},{top % 19}) 佔對稱位置合計 {ref_ratio:.2f}")
    rows = []
    for name in sorted(p.name for p in a.work.glob("task1_*_*") if (p / "moves.npy").exists()):
        d, length, mono, black = stats(Games(a.work / name))
        ratio = d[top] / max(d[orbit].sum(), 1e-9)
        rows.append({"name": name, "corner": float(d[corner34].sum()), "length": length,
                     "ratio": float(ratio), "mono": mono, "black": black})
        warn = []
        if d[corner34].sum() < 0.8 or length < 0.7 * ref_len:
            warn.append("疑似截斷（不是從第 1 手開始）")
        elif ratio < 0.5:
            warn.append("疑似被旋轉/翻轉")
        if mono == mono and mono > 0.5:
            warn.append("大多只有單一執色")
        print(f"  {name:<24} 角上 3~4 線 {d[corner34].sum():.3f}｜平均 {length:.0f} 手｜對稱比 {ratio:.2f}｜"
              f"單色比例 {mono:.2f}｜執黑 {black:.2f}  {'；'.join(warn) or '和訓練集一致'}")
    if not rows:
        print(f"\n{a.work} 底下沒有打包好的測試資料（task1_cand_* / task1_query_*），沒有東西可以檢查。"
              "請先打包官方測試 CSV（notebook 第 9 節第一格會做）")
        return
    mode, why = recommend_mode(rows, ref_len)
    print(f"\n建議：MODE = '{mode}'" + ("（預設模式 fp_v3" + ("；" + "；".join(why) if why else "") + "）"
                                       if not mode else "（" + "；".join(why) + "）"))


def cmd_locate(a) -> None:
    """列出找到的測試檔（11/11 起 8 個）；全找到結束碼 0，否則 1（notebook 用它判斷能不能跑第 9 節）。"""
    found = locate_tests(a.tests)
    need = required_splits(a.tests, found)
    label = {"test": "題目檔", "cand": "候選檔"}
    for split in need:
        for kind in ("test", "cand"):
            p = found.get((kind, split))
            print(f"  {split:<9}{label[kind]}：{p.name if p else '（找不到）'}")
    if any((k, s) not in found for s in need for k in ("test", "cand")):
        names = sorted(x.name for x in Path(a.tests).glob("*.csv")) if Path(a.tests).is_dir() else []
        print(f"還不完整（{a.tests} 目前的 CSV：{names or '無'}）")
        if not any(s in V2_SPLITS for s in active_splits(a.tests, found)):
            print("缺的是 11/11 更新版測試集的 test2 / candidates2：請把官方更新版 zip 的 tests/ 放進這個資料夾")
        raise SystemExit(1)


def cmd_prepare(a) -> None:
    """把測試檔打包到 work/task1_{cand,query}_{split}（firstmove 和 predict 都用這些）。"""
    for split in required_splits(a.tests):
        for kind, tag in (("cand", "cand"), ("test", "query")):
            src = _need(a.tests, kind, split)
            _pack(src, a.work / f"task1_{tag}_{split}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="競賽一提交工具")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export-sim", help="模擬池 -> 官方格式 CSV + 答案檔")
    e.add_argument("--data", required=True, type=Path)
    e.add_argument("--pub", required=True, type=Path)
    e.add_argument("--priv", required=True, type=Path)
    e.add_argument("--out", required=True, type=Path)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--trunc", type=int, default=0, help="壓力測試：每盤砍掉前幾手再寫出")
    p = sub.add_parser("predict")
    p.add_argument("--train", required=True, type=Path, help="packed 訓練集")
    p.add_argument("--tests", required=True, type=Path, help="官方 tests/ 目錄")
    p.add_argument("--work", required=True, type=Path, help="打包測試資料的輸出根目錄")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--canon", action="store_true", help="對稱正規化（測試題被旋轉/翻轉時用）")
    p.add_argument("--fallback", action="store_true",
                   help="備案模式（測試題被截斷、或題目與候選庫執色相反時用；firstmove 會建議）")
    p.add_argument("--v2", action="store_true",
                   help="舊版預設 fp_v2（11/05 第一次上傳用的設定，重現用）")
    p.add_argument("--level-dir", type=Path, default=None,
                   help="競賽二 r06 算的每盤等級機率目錄（python -m src.task1_level infer）；給了就在原測試集的 5 盤題加上等級訊號")
    p.add_argument("--style-dir", type=Path, default=None,
                   help="競賽二 r09 算的每盤風格特徵目錄（python -m src.task1_style infer）；有特徵的那幾份加風格訊號、不加等級訊號")
    p.add_argument("--style-ref", type=Path, default=None,
                   help="參考玩家的特徵檔（競賽二的 feats_holdout__r09….npz：r09 沒看過的 794 位玩家）")
    p.add_argument("--emb-dir", type=Path, default=None,
                   help="同一人判定模型的每盤向量目錄（python -m src.task1_embed embed-tests）；有向量的那幾份加向量訊號")
    p.add_argument("--no-kata", action="store_true",
                   help="不用 KataGo 特徵（風格目錄裡有 feats_*__k02… 時，預設會把它接在 r09 後面，只用在新增測試集）")
    p.add_argument("--cnnid-dir", type=Path, default=None,
                   help="盤面認人模型（task1_cnnid embed-tests）的每盤向量目錄；只用在新增測試集")
    p.add_argument("--kpers-dir", type=Path, default=None,
                   help="個人化落子模型的分數目錄（python -m src.task1_kpers tests）；新增測試集有判別訊號時再加")
    p.add_argument("--no-disc", action="store_true",
                   help="不加候選之間的判別訊號（task1_disc；預設在有整組比對訊號時加在新增測試集）")
    p.add_argument("--no-set", action="store_true",
                   help="不加整組比對訊號（task1_set；預設在風格＋KataGo＋向量＋盤面認人都有時加在新增測試集）")
    p.add_argument("--no-level-v2", action="store_true",
                   help="新增測試集（public2 / private2）不加等級訊號（v2026-11-12 的行為；預設有機率就加）")
    p.add_argument("--weights", default=None)
    p.add_argument("--cache", type=Path, default=None)
    p.add_argument("--exclude-pool", nargs="*", type=Path, default=[], help="只在模擬時用")
    c = sub.add_parser("check")
    c.add_argument("--tests", required=True, type=Path)
    c.add_argument("--submission", required=True, type=Path)
    s = sub.add_parser("score", help="用 export-sim 產生的答案檔計分")
    s.add_argument("--tests", required=True, type=Path)
    s.add_argument("--submission", required=True, type=Path)
    f = sub.add_parser("firstmove", help="檢查測試棋譜有沒有被旋轉/翻轉")
    f.add_argument("--train", required=True, type=Path)
    f.add_argument("--work", required=True, type=Path)
    lo = sub.add_parser("locate", help="找出測試檔（11/11 起 8 個；檔名不必和 README 一樣）")
    lo.add_argument("--tests", required=True, type=Path)
    pr = sub.add_parser("prepare", help="打包測試檔")
    pr.add_argument("--tests", required=True, type=Path)
    pr.add_argument("--work", required=True, type=Path)
    a = ap.parse_args(argv)
    {"export-sim": cmd_export_sim, "predict": cmd_predict, "check": cmd_check,
     "score": cmd_score, "firstmove": cmd_firstmove, "locate": cmd_locate,
     "prepare": cmd_prepare}[a.cmd](a)


if __name__ == "__main__":
    main()
