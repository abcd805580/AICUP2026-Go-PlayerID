"""競賽一「風格向量」訊號（v2026-11-12c）：借用競賽二的棋力模型 r09 的每盤 186 維特徵，認「這幾盤是不是同一個人下的」。

為什麼：11/11 新增測試集（候選 10 盤、題目 1/2/3/5 盤、黑白混合）裡開局指紋弱很多（模擬約 0.47），
v2026-11-12b 的等級訊號只用到「這盤像幾級」。競賽二的對話（給競賽一的建議 2026-11-11）指出：
同一級的玩家，在棋力模型眼中還是各有固定的偏差（哪個等級的 policy 最像他、開局/中盤/收官各像幾級、
命中率、猶豫程度…），這些每盤特徵是比 10 級標籤細很多的身分特徵。

做法
  * 每盤特徵 = 競賽二 `src.move_features`（r09，雙方每一手、8 向對稱平均）的 186 維，去掉最後兩欄（讓先、執色）
  * 參考玩家 = r09 訓練時完全沒看過的 794 位保留玩家（競賽二已算好的 feats_holdout__r09….npz）：
    用他們做標準化、估「玩家間 / 玩家內」共變異，取 Sw⁻¹Sb 的前 12 個方向（LDA）
  * 兩層模型：每位玩家的平均 μ ~ N(μ₀, Σb)，每盤 = μ + N(0, Σw)。候選只有 10 盤，他的 μ 也不確定：
    分數[q, c] = 題目各盤平均在「候選 c 的後驗 N(μc, Σc) ＋ 題目自己的雜訊 Σw / n題」下的 log 機率
    沒有溫度要調，題目盤數、候選盤數不同時自動調整信心
  * 最後分數 = z(fp_t2) + 5 · z(風格)；有風格訊號時不再加等級訊號（等級資訊已經在 186 維裡，模擬上再加沒有幫助）

模擬（r09 保留玩家，4 池各 400 位候選 × 10 盤、400 題 1/2/3/5 盤，黑白混合；三池挑權重、第四池計分）：
  fp_t2 0.451 / 0.486 / 0.415 / 0.518  ->  ＋等級（現行公式）+0.052  ->  ＋風格 0.605 / 0.612 / 0.577 / 0.637（+0.140）
  分盤數（1 / 2 / 3 / 5）：fp_t2 0.289 / 0.385 / 0.550 / 0.645 -> 0.391 / 0.543 / 0.706 / 0.791

原測試集（v2026-11-12e）：只有 5 盤題還有空間（候選 100 盤黑棋時指紋已經很準）。z(fp_v3) + 4·z(風格) + 0.5·z(向量)，只用在
盤數 ≤ 7 的題；模擬（r09 保留玩家、候選 388 位各最多 100 盤黑棋、5 盤題 1,088 題，一半玩家挑權重、另一半計分）
指紋＋等級 0.950 -> 0.964（+0.014 ± 0.004，4 池都進步）。候選的風格文件越多盤越好，正式版每人抽 20 盤（模擬只有約 8 盤）。

特徵要 GPU 算（新增測試集 14,200 盤、原測試集 17,000 盤，A100 約每分鐘 1,000 盤），存在 <style_dir>/feats_<cand|query>_<split>__<r09>.npz，
列 = 打包目錄裡的盤號；manifest.json 記下算特徵時各打包目錄的 moves.npy md5，predict 時核對。

    python -m src.task1_style infer --proj /content/drive/MyDrive/比賽/AICUP2026_Go
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

R09 = "r09_policy_ch192_b10_k8_sym8_180k_ho80"     # 競賽二的模型：每個等級保留 80 位玩家沒訓練
STYLE_DIM = 12          # LDA 取幾個方向（8～24 差不多）
STYLE_SHRINK = 0.1      # 玩家內共變異往對角線收縮的比例
STYLE_W = 5.0           # 風格訊號的權重（相對於 z(fp)）；1 盤題最好約 3～4、5 盤題約 6～8，取中間
REF_MIN_GAMES = 5       # 參考玩家至少幾盤才拿來估共變異
DROP_COLS = ("hd1", "black")    # 不放進風格向量的欄位
SPLITS = ("public2", "private2")
KINDS = ("query", "cand")

# 原測試集（v2026-11-12e）：候選 100 盤黑棋，指紋已經很準；只有 5 盤題還有空間。
# 為了省 GPU，候選每人只抽 V1_PER_CAND 盤、題目只算盤數 ≤ V1_MAX_GAMES 的題，各存一份「抽了哪幾盤」sel_<kind>_<split>.npy。
V1_SPLITS = ("public", "private")
V1_PER_CAND = 20
V1_MAX_GAMES = 7        # 和等級訊號一樣：只用在 5 盤題（10/15/20 盤題維持原樣）
V1_SEED = 2026
V1_STYLE_W = 4.0        # 原測試集 5 盤題的風格權重（相對於 z(fp_v3)）；向量權重在 task1_embed.V1_EMB_W

# v2026-11-15：新增測試集的風格特徵再接上競賽二的 KataGo 棋力模型 k02（kata_b18 微調、每級保留 80 位玩家沒訓練）的每盤 186 維。
# 模擬（r09 保留玩家 4 池，三池挑權重、第四池計分）：比 v2026-11-13b +0.018 ± 0.005；風格單獨 0.174 -> 0.244。
# 特徵設定要和競賽二算參考檔時一樣：src.move_features --split all --syms 4。原測試集不用（照舊只用 r09）。
KATA = "k02_kata_b18_ft_ho80"
KATA_SYMS = 4
KATA_PREFIX = "k_"      # 接在 r09 後面的 k02 欄位名稱加這個前綴（所以 k_hd1、k_black 會留下，和模擬時一樣）
KATA_SPLITS = SPLITS
STYLE_W_KATA = 14.0     # 四個訊號都有時：z(fp_t2) + 14·z(r09＋k02 風格) + 3·z(向量) + 3·z(盤面認人)
EMB_W_KATA = 3.0
CNNID_W_KATA = 3.0


def feats_path(style_dir: Path, kind: str, split: str, model: str = R09) -> Path:
    return Path(style_dir) / f"feats_{kind}_{split}__{model}.npz"


def kata_ref_path(style_dir: Path) -> Path:
    """競賽二算好的 k02 保留玩家特徵（task1_style infer-kata 會複製一份到風格特徵目錄）。"""
    return Path(style_dir) / f"feats_holdout__{KATA}.npz"


def has_kata(style_dir: Path, split: str) -> bool:
    return split in KATA_SPLITS and all(feats_path(style_dir, k, split, KATA).exists() for k in KINDS)


def combo_names(names: list[str]) -> list[str]:
    return list(names) + [KATA_PREFIX + n for n in names]


def sel_path(style_dir: Path, kind: str, split: str) -> Path:
    return Path(style_dir) / f"sel_{kind}_{split}.npy"


def has_feats(style_dir: Path, split: str) -> bool:
    return all(feats_path(style_dir, k, split).exists() for k in KINDS)


def docs_by_set(set_id: np.ndarray, n_sets: int) -> list[np.ndarray]:
    """依 set_id 分組的盤號（和 task1_submit._docs_by_set 相同的順序）。"""
    order = np.argsort(set_id, kind="stable")
    s = np.asarray(set_id)[order]
    return [order[lo:hi] for lo, hi in zip(np.searchsorted(s, np.arange(n_sets)),
                                           np.searchsorted(s, np.arange(n_sets), side="right"))]


def select_v1(cand_pack: Path, query_pack: Path, per_cand: int = V1_PER_CAND, max_games: int = V1_MAX_GAMES,
              seed: int = V1_SEED) -> tuple[np.ndarray, np.ndarray]:
    """原測試集要算風格特徵的盤：候選每人隨機 per_cand 盤（每位候選各自的亂數，固定種子）、盤數 ≤ max_games 的題目全部。"""
    out = []
    for pack, kind in ((cand_pack, "cand"), (query_pack, "query")):
        sid = np.load(Path(pack) / "set_id.npy")
        n_sets = len(json.loads((Path(pack) / "set_keys.json").read_text(encoding="utf-8")))
        sel = []
        for j, d in enumerate(docs_by_set(sid, n_sets)):
            if kind == "cand":
                r = np.random.default_rng([seed, j])
                sel.append(np.sort(r.choice(d, min(per_cand, len(d)), replace=False)))
            elif 0 < len(d) <= max_games:
                sel.append(np.sort(d))
        out.append(np.sort(np.concatenate(sel)).astype(np.int64) if sel else np.zeros(0, np.int64))
    return out[0], out[1]


def subpack(src: Path, games: np.ndarray, dst: Path) -> Path:
    """把打包目錄的其中幾盤抄成一個新的打包目錄（盤的順序 = games），給 move_features 用。"""
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    games = np.asarray(games, dtype=np.int64)
    mv = np.load(src / "moves.npy", mmap_mode="r")
    off = np.load(src / "offsets.npy")
    parts = [np.asarray(mv[off[g]:off[g + 1]]) for g in games]
    np.save(dst / "moves.npy", np.concatenate(parts) if parts else np.zeros(0, mv.dtype))
    lens = np.array([len(x) for x in parts], dtype=off.dtype)
    np.save(dst / "offsets.npy", np.concatenate([[0], np.cumsum(lens)]).astype(off.dtype))
    for name in ("labels.npy", "target_color.npy", "set_id.npy", "hd.npy"):
        if (src / name).exists():
            np.save(dst / name, np.load(src / name)[games])
    gid = json.loads((src / "game_ids.json").read_text(encoding="utf-8"))
    (dst / "game_ids.json").write_text(json.dumps([gid[g] for g in games]), encoding="utf-8")
    if (src / "set_keys.json").exists():
        shutil.copy(src / "set_keys.json", dst / "set_keys.json")
    if (src / "meta.json").exists():
        meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
        meta["num_games"] = int(games.size)
        meta["num_moves"] = int(lens.sum())
        meta["subset_of"] = src.name
        (dst / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return dst


def moves_md5(pack: Path) -> str:
    return hashlib.md5(np.load(Path(pack) / "moves.npy", mmap_mode="r").tobytes()).hexdigest()


# ---------------------------------------------------------------------------
# 參考玩家 -> 標準化、LDA、兩層模型參數

def _groups(player: np.ndarray, min_games: int) -> list[np.ndarray]:
    order = np.argsort(player, kind="stable")
    _, starts, counts = np.unique(player[order], return_index=True, return_counts=True)
    return [order[s:s + c] for s, c in zip(starts, counts) if c >= min_games]


def fit(X: np.ndarray, player: np.ndarray, names: list[str] | None = None, dim: int = STYLE_DIM,
        shrink: float = STYLE_SHRINK, min_games: int = REF_MIN_GAMES) -> dict:
    """用參考玩家（模型沒看過的人）的每盤特徵，估標準化、LDA 投影與兩層模型的參數。"""
    X = np.asarray(X, dtype=np.float64)
    use = np.ones(X.shape[1], bool)
    if names is not None:
        use &= ~np.isin(np.asarray(names), DROP_COLS)
    fill = np.nanmean(np.where(np.isfinite(X), X, np.nan), 0)
    fill = np.where(np.isfinite(fill), fill, 0.0)
    Xc = np.where(np.isfinite(X), X, fill)
    sd = Xc.std(0)
    use &= sd > 1e-6
    mu, sd = Xc[:, use].mean(0), sd[use]
    Z = (Xc[:, use] - mu) / sd
    groups = _groups(np.asarray(player), min_games)
    if len(groups) < 20:
        raise SystemExit(f"參考玩家只有 {len(groups)} 位（每人至少 {min_games} 盤），不夠估風格訊號的共變異")

    def within_between(G):
        m = np.stack([G[g].mean(0) for g in groups])
        n = np.array([len(g) for g in groups])
        Sw = sum((G[g] - G[g].mean(0)).T @ (G[g] - G[g].mean(0)) for g in groups) / (n.sum() - len(groups))
        return m, n, Sw

    m, n, Sw = within_between(Z)
    d0 = Z.shape[1]
    Sw_s = (1 - shrink) * Sw + shrink * np.diag(np.diag(Sw)) + 1e-6 * np.eye(d0)
    w, V = np.linalg.eigh(Sw_s)
    Wh = V / np.sqrt(np.clip(w, 1e-12, None))           # 白化
    e, U = np.linalg.eigh(Wh.T @ np.cov(m.T) @ Wh)
    dim = min(dim, d0)
    W = Wh @ U[:, ::-1][:, :dim]
    P = Z @ W
    m, n, Sw = within_between(P)
    Sb = np.cov(m.T).reshape(dim, dim) - Sw * np.mean(1 / n)
    w, V = np.linalg.eigh((Sb + Sb.T) / 2)
    Sb = (V * np.clip(w, 1e-4, None)) @ V.T
    return {"use": use, "fill": fill, "mu": mu, "sd": sd, "W": W, "mu0": m.mean(0),
            "Sb": Sb + 1e-6 * np.eye(dim), "Sw": Sw + 1e-3 * np.eye(dim), "n_ref": len(groups),
            "names": None if names is None else list(names)}


def transform(model: dict, X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    Xc = np.where(np.isfinite(X), X, model["fill"])
    return ((Xc[:, model["use"]] - model["mu"]) / model["sd"]) @ model["W"]


def two_level_scores(model: dict, G_c: np.ndarray, G_q: np.ndarray, c_docs, q_docs) -> np.ndarray:
    """S[q, c] = log p(題目各盤的平均 | 和候選 c 是同一個人)。候選、題目的盤數可以每份不同。"""
    mu0, Sb, Sw = model["mu0"], model["Sb"], model["Sw"]
    iSb, iSw = np.linalg.inv(Sb), np.linalg.inv(Sw)
    nc = np.array([len(d) for d in c_docs])
    nq = np.array([len(d) for d in q_docs])
    mc = np.stack([G_c[np.asarray(d, dtype=np.int64)].mean(0) for d in c_docs])
    mq = np.stack([G_q[np.asarray(d, dtype=np.int64)].mean(0) for d in q_docs])
    out = np.zeros((len(q_docs), len(c_docs)))
    for n_c in np.unique(nc):
        cm = nc == n_c
        Sc = np.linalg.inv(iSb + n_c * iSw)                 # 候選平均的後驗共變異
        muc = (mc[cm] @ (n_c * iSw) + mu0 @ iSb) @ Sc
        for n_q in np.unique(nq):
            qm = nq == n_q
            C = Sc + Sw / n_q
            iC = np.linalg.inv(C)
            d = mq[qm][:, None, :] - muc[None, :, :]
            out[np.ix_(qm, cm)] = -0.5 * np.einsum("qcd,de,qce->qc", d, iC, d) - 0.5 * np.linalg.slogdet(C)[1]
    return out


def _z(S: np.ndarray) -> np.ndarray:
    S = np.asarray(S, dtype=np.float64)
    sd = S.std(1, keepdims=True)
    return (S - S.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1.0)


def apply_style(S: np.ndarray, St: np.ndarray, w: float = STYLE_W) -> np.ndarray:
    return _z(S) + w * _z(St)


# ---------------------------------------------------------------------------
# 讀檔

def load_ref(ref: Path) -> dict:
    """參考玩家的特徵檔（競賽二 move_features --split holdout 的輸出）-> fit() 的結果。"""
    ref = Path(ref)
    if not ref.exists():
        raise SystemExit(f"找不到參考玩家的特徵檔 {ref}（競賽二的 feats_holdout__{R09}.npz）")
    z = np.load(ref)
    return fit(z["X"], z["player"], [str(n) for n in z["names"]])


def load_ref_combo(ref: Path, ref_kata: Path) -> dict:
    """r09 與 k02 的保留玩家特徵接在一起（同一批盤、同一順序）-> fit() 的結果（model["kata"] = True）。"""
    ref, ref_kata = Path(ref), Path(ref_kata)
    if not ref_kata.exists():
        raise SystemExit(f"找不到 KataGo 參考檔 {ref_kata}（python -m src.task1_style infer-kata 會從競賽二的 meta/ 複製過來）")
    a, b = np.load(ref), np.load(ref_kata)
    same_games = "games" not in a.files or "games" not in b.files or np.array_equal(a["games"], b["games"])
    if not (same_games and np.array_equal(a["player"], b["player"])):
        raise SystemExit(f"{ref.name} 和 {ref_kata.name} 的盤或玩家順序不一樣，不能接在一起")
    na, nb = [str(n) for n in a["names"]], [str(n) for n in b["names"]]
    if na != nb:
        raise SystemExit(f"{ref.name} 和 {ref_kata.name} 的欄位不一樣")
    model = fit(np.hstack([a["X"], b["X"]]), a["player"], combo_names(na))
    model["kata"] = True
    return model


def _read_feats(style_dir: Path, kind: str, split: str, n_games: int, model_name: str) -> tuple[np.ndarray, list, np.ndarray]:
    p = feats_path(style_dir, kind, split, model_name)
    z = np.load(p)
    X = z["X"]
    sp = sel_path(style_dir, kind, split)
    sel = np.load(sp).astype(np.int64) if (sp.exists() and model_name == R09) else np.arange(n_games)
    if X.shape[0] != sel.size or not np.array_equal(z["games"], np.arange(sel.size)) \
            or (sel.size and (sel.min() < 0 or sel.max() >= n_games)):
        raise SystemExit(f"{p.name} 有 {X.shape[0]} 盤，應為 {sel.size} 盤（打包目錄 {n_games} 盤"
                         f"{'，抽樣見 ' + sp.name if sp.exists() and model_name == R09 else ''}）："
                         "特徵和棋譜對不上，請重算（python -m src.task1_style infer / infer-kata）")
    row_of = np.full(n_games, -1, np.int64)
    row_of[sel] = np.arange(sel.size)
    return X, [str(n) for n in z["names"]], row_of


def load_feats(style_dir: Path, kind: str, split: str, n_games: int, model: dict) -> tuple[np.ndarray, np.ndarray]:
    """回傳 (風格向量, row_of)：row_of[盤號] = 這盤在風格向量裡的列，沒算的盤是 -1。
    有 sel_<kind>_<split>.npy（原測試集只抽了部分盤）時，特徵的列 = sel 裡的盤；否則 = 打包目錄的全部盤。"""
    X, names, row_of = _read_feats(style_dir, kind, split, n_games, R09)
    if model.get("kata"):
        XK, names_k, row_k = _read_feats(style_dir, kind, split, n_games, KATA)
        if not np.array_equal(row_of, row_k) or names_k != names:
            raise SystemExit(f"{kind}_{split} 的 r09 和 KataGo 特徵盤數或欄位對不上：請重算")
        X, names = np.hstack([X, XK]), combo_names(names)
    if model.get("names") is not None and names != model["names"]:
        raise SystemExit(f"{feats_path(style_dir, kind, split).name} 的欄位和參考玩家的特徵檔不一樣："
                         "兩邊要用同一版 move_features、同一個模型")
    return transform(model, X), row_of


def check_manifest(style_dir: Path, kind: str, split: str, pack: Path, kata: bool = False) -> str:
    if kata:
        r = check_manifest(style_dir, kind, split, pack, False)
        mk = Path(style_dir) / "manifest_kata.json"
        want = json.loads(mk.read_text(encoding="utf-8")).get(f"{kind}_{split}") if mk.exists() else None
        if want and want != moves_md5(pack):
            raise SystemExit(f"KataGo 特徵算的是另一份 {kind}_{split} 打包資料：請重算（python -m src.task1_style infer-kata）")
        return r if want else r + "（KataGo 特徵沒有 manifest，只核對盤數）"
    mf = Path(style_dir) / "manifest.json"
    if not mf.exists():
        return "（沒有 manifest.json，只核對盤數）"
    want = json.loads(mf.read_text(encoding="utf-8")).get(f"{kind}_{split}")
    got = moves_md5(pack)
    if want and want != got:
        raise SystemExit(f"風格特徵算的是另一份 {kind}_{split} 打包資料（md5 {want[:8]}… ≠ 現在的 {got[:8]}…）："
                         "請重算（python -m src.task1_style infer）")
    return "（棋譜 md5 和算特徵時一致）" if want else "（manifest 沒有這一包，只核對盤數）"


def _map_docs(docs, row_of: np.ndarray, what: str) -> list[np.ndarray]:
    out = []
    for i, d in enumerate(docs):
        r = row_of[np.asarray(d, dtype=np.int64)]
        r = r[r >= 0]
        if r.size == 0:
            raise SystemExit(f"風格特徵沒有涵蓋第 {i} 份{what}（一盤都沒算）：請重算（python -m src.task1_style infer）")
        out.append(r)
    return out


def style_scores(style_dir: Path, model: dict, split: str, n_c: int, n_q: int, c_docs, q_docs) -> np.ndarray:
    """q_docs 可以只給部分題目（原測試集只給 5 盤題）；每份文件只用有算特徵的盤。"""
    Gc, rc = load_feats(style_dir, "cand", split, n_c, model)
    Gq, rq = load_feats(style_dir, "query", split, n_q, model)
    return two_level_scores(model, Gc, Gq, _map_docs(c_docs, rc, "候選"), _map_docs(q_docs, rq, "題目"))


# ---------------------------------------------------------------------------
# GPU：對新增測試集的打包目錄算每盤特徵

def cmd_infer(a) -> None:
    proj = Path(a.proj)
    style_dir = Path(a.style_dir) if a.style_dir else proj / "task1_style"
    ckpt = Path(a.ckpt) if a.ckpt else proj / "checkpoints" / R09 / "last.pt"
    if not ckpt.exists():
        raise SystemExit(f"找不到 {ckpt}（競賽二的 r09）")
    tmp = Path(a.tmp)
    style_dir.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)
    mf = style_dir / "manifest.json"
    manifest = json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else {}
    code = Path(__file__).resolve().parents[1]
    t0 = time.time()
    for split in SPLITS + V1_SPLITS:
        packs = {kind: proj / "packed" / f"task1_{kind}_{split}" for kind in KINDS}
        if not all((pk / "offsets.npy").exists() for pk in packs.values()):
            print(f"沒有 {split} 的打包目錄（還沒打包這份測試資料），跳過")
            continue
        sels = dict(zip(("cand", "query"), select_v1(packs["cand"], packs["query"]))) if split in V1_SPLITS else {}
        for kind in KINDS:
            pack = packs[kind]
            n = int(np.load(pack / "offsets.npy").size - 1)
            h = moves_md5(pack)
            tag = f"{kind}_{split}"
            dst = feats_path(style_dir, kind, split)
            sel = sels.get(kind)
            want = n if sel is None else sel.size
            sp = sel_path(style_dir, kind, split)
            same_sel = sel is None or (sp.exists() and np.array_equal(np.load(sp), sel))
            if dst.exists() and np.load(dst)["X"].shape[0] == want and manifest.get(tag) == h and same_sel:
                print(f"{dst.name} 已存在，跳過", flush=True)
                continue
            data = pack if sel is None else subpack(pack, sel, tmp / f"sub_{tag}")
            r = subprocess.run([sys.executable, "-m", "src.move_features", "--data", str(data), "--ckpt", str(ckpt),
                                "--out", str(tmp), "--split", "all", "--tag", tag],
                               cwd=code, capture_output=True, text=True)
            if r.returncode != 0:
                print(r.stdout[-2000:], r.stderr[-3000:])
                raise SystemExit(f"{tag} 推論失敗")
            src = tmp / dst.name
            X = np.load(src)["X"]
            if X.shape[0] != want:
                raise SystemExit(f"{tag}：特徵 {X.shape[0]} 盤，應為 {want} 盤，對不上")
            shutil.copy(src, dst)
            if sel is not None:
                np.save(sp, sel)
            manifest[tag] = h
            mf.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
            extra = "" if sel is None else f"（從 {n} 盤抽）"
            print(f"{dst.name}：{X.shape[0]} 盤 × {X.shape[1]} 維{extra}，累計 {time.time() - t0:.0f}s", flush=True)
    print("風格特徵全部完成 ->", style_dir)


def cmd_infer_kata(a) -> None:
    """新增測試集 4 包用競賽二的 k02 算每盤特徵（--syms 4）。先抽幾盤保留玩家重算、和競賽二的參考檔比對，設定不同就停。"""
    import glob
    import os
    proj = Path(a.proj)
    style_dir = Path(a.style_dir) if a.style_dir else proj / "task1_style"
    ckpt = proj / "checkpoints" / KATA / "last.pt"
    if not ckpt.exists():
        raise SystemExit(f"找不到 {ckpt}（競賽二的 {KATA}）")
    refs = sorted(glob.glob(str(proj / "meta" / "*" / f"feats_holdout__{KATA}.npz")))
    if not refs:
        raise SystemExit(f"找不到競賽二的參考檔 meta/*/feats_holdout__{KATA}.npz")
    tmp = Path(a.tmp)
    style_dir.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)
    shutil.copy(refs[0], kata_ref_path(style_dir))
    code = Path(__file__).resolve().parents[1]
    env = dict(os.environ, KATAGO_PY=os.environ.get("KATAGO_PY", "/content/KataGo/python"))

    def run(args):
        r = subprocess.run([sys.executable, "-m"] + args, cwd=code, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-2000:], r.stderr[-3000:])
            raise SystemExit(f"{args[0]} 失敗")
        return r.stdout

    print(run(["src.kata_setup", "--cache", str(proj / "katago")])[-400:], flush=True)
    t0 = time.time()
    if a.check_games > 0:
        ref = np.load(refs[0])
        rows = np.random.default_rng(0).choice(ref["X"].shape[0], a.check_games, replace=False)
        sub = subpack(Path(a.train), ref["games"][rows].astype(np.int64), tmp / "kata_check")
        run(["src.move_features", "--data", str(sub), "--ckpt", str(ckpt), "--out", str(tmp), "--split", "all",
             "--tag", "kata_check", "--syms", str(KATA_SYMS)])
        X = np.load(tmp / f"feats_kata_check__{KATA}.npz")["X"].astype(np.float64)
        R = ref["X"][rows].astype(np.float64)
        rel = np.median(np.abs(X - R).max(1) / (np.abs(R).max(1) + 1e-9))
        print(f"保留玩家 {a.check_games} 盤重算 vs 競賽二的參考檔：相對差中位數 {rel:.1e}，{time.time() - t0:.0f}s", flush=True)
        if rel > 1e-2:
            raise SystemExit("重算的 KataGo 特徵和競賽二的參考檔對不上（模型或 --syms 不一樣？）")
    mf = style_dir / "manifest_kata.json"
    manifest = json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else {}
    for split in KATA_SPLITS:
        for kind in KINDS:
            pack = proj / "packed" / f"task1_{kind}_{split}"
            if not (pack / "offsets.npy").exists():
                print(f"沒有 {pack.name}，跳過")
                continue
            n = int(np.load(pack / "offsets.npy").size - 1)
            h = moves_md5(pack)
            tag = f"{kind}_{split}"
            dst = feats_path(style_dir, kind, split, KATA)
            if dst.exists() and np.load(dst)["X"].shape[0] == n and manifest.get(tag) == h:
                print(f"{dst.name} 已存在，跳過", flush=True)
                continue
            loc = tmp / f"pack_{tag}"
            shutil.copytree(pack, loc, dirs_exist_ok=True)
            run(["src.move_features", "--data", str(loc), "--ckpt", str(ckpt), "--out", str(tmp), "--split", "all",
                 "--tag", tag, "--syms", str(KATA_SYMS)])
            X = np.load(tmp / dst.name)["X"]
            if X.shape[0] != n:
                raise SystemExit(f"{tag}：KataGo 特徵 {X.shape[0]} 盤，應為 {n} 盤")
            shutil.copy(tmp / dst.name, dst)
            manifest[tag] = h
            mf.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
            print(f"{dst.name}：{X.shape[0]} 盤 × {X.shape[1]} 維，累計 {time.time() - t0:.0f}s", flush=True)
    print("KataGo 特徵全部完成 ->", style_dir)


def main(argv=None):
    ap = argparse.ArgumentParser(description="競賽一：風格向量訊號（借用競賽二的 r09 每盤特徵）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("infer", help="對測試集的打包目錄算每盤特徵（需要 GPU；原測試集只抽部分盤）")
    i.add_argument("--proj", required=True, type=Path, help="Drive 上的 AICUP2026_Go")
    i.add_argument("--ckpt", type=Path, default=None, help=f"預設 <proj>/checkpoints/{R09}/last.pt")
    i.add_argument("--style-dir", type=Path, default=None, help="預設 <proj>/task1_style")
    i.add_argument("--tmp", type=Path, default=Path("/content/task1_style_tmp"), help="每一手的原始檔放這裡（很大，不放 Drive）")
    k = sub.add_parser("infer-kata", help="新增測試集用競賽二的 KataGo 棋力模型 k02 算每盤特徵（需要 GPU）")
    k.add_argument("--proj", required=True, type=Path, help="Drive 上的 AICUP2026_Go")
    k.add_argument("--style-dir", type=Path, default=None, help="預設 <proj>/task1_style")
    k.add_argument("--train", type=Path, default=Path("/content/data/train"), help="訓練集打包目錄（抽保留玩家重算比對用）")
    k.add_argument("--check-games", type=int, default=200, help="先抽幾盤保留玩家和參考檔比對（0 = 不比）")
    k.add_argument("--tmp", type=Path, default=Path("/content/task1_kata_tmp"))
    a = ap.parse_args(argv)
    {"infer": cmd_infer, "infer-kata": cmd_infer_kata}[a.cmd](a)


if __name__ == "__main__":
    main()
