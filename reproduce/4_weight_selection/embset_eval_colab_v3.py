"""評估 v3（11/18 深夜，在 Colab 上跑）：換掉同一人判定向量（E）和／或盤面認人向量（C）。
  EMB_NEW（可不設）：新的 E'，EMB_ENS=1 時和 r02 每盤平均；不設 = 照用 emb_t2_r02。
  CNN_NEW（可不設）：新的 C'，CNN_ENS=1 時和 cnnid_r02 每盤平均；不設 = 照用 cnnid_r02。
  cnnid_r04（每盤 32 手）用 CNN_NEW=<PROJ>/task1_embed/cnnid_r04/emb_r09ho.npy、EVAL_OUT=<KE>/eval_cnn4。

事先定好（看結果之前）：
  * 主要：v16b 公式不重挑權重，E、C2、整組模型（SET，用 E、C 當輸入，同一套程式重練 5 個種子）、判別（DISC，用 E、C 當輸入）
    全部換成用 E'、C' → 12 個模擬池（原本 4、全新 9100 的 4、全新 9200 的 4；E' 的訓練沒用到任何池的玩家）逐題配對，> 2 個標準誤才採用。
  * 參考：只換 E 這一項、只換 C2 這一項；各訊號單獨的分數。
用法（在程式碼資料夾）：
  python embset_eval_colab.py <PROJ> prep
  python embset_eval_colab.py <PROJ> pool orig 0      # 每個池一個行程
  python embset_eval_colab.py <PROJ> report
"""
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.getcwd())
from src import task1_style as st  # noqa: E402

PROJ, MODE = sys.argv[1], sys.argv[2]
K = f"{PROJ}/task1_kprof"
KE = f"{PROJ}/task1_embset"
OUT = os.environ.get("EVAL_OUT", f"{KE}/eval")
EMB_NEW = os.environ.get("EMB_NEW", "")
EMB_ENS = os.environ.get("EMB_ENS", "0") == "1"   # 1 = 新向量和 r02 每盤平均後再用（第二個模型的用法）
CNN_NEW = os.environ.get("CNN_NEW", "")
CNN_ENS = os.environ.get("CNN_ENS", "0") == "1"
LOCAL = os.environ.get("SETK_LOCAL", "/content/embset_in.npz")
SIZES = (1, 2, 3, 5)
SEEDS = range(int(os.environ.get("SETK_SEEDS", "5")))
STEPS = int(os.environ.get("SETK_STEPS", "1200"))
POOLS = {"orig": f"{K}/probe_pools.json", "n91": f"{KE}/newpools_pools.json", "n92": f"{K}/newpools2_pools.json"}


def zrows(S): return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-9)


def score(S, t):
    r = (S > S[np.arange(len(t)), t][:, None]).sum(1) + 1
    return np.where(r <= 5, np.exp(-(r - 1.0)), 0.0)


def unit(A):
    return A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-12)


if MODE == "prep":
    WANT = {"r09": (f"feats_holdout__{st.R09}.npz", "17bfa1933641c8a24f083a9927bcfa60"),
            "k02": (f"feats_holdout__{st.KATA}.npz", "8e004045b75f9bd9d0031af36a58e68a"),
            "E": ("emb_r09ho.npy", "e2d5a913f12a41299221c49ca9fca501"),
            "C": ("emb_r09ho.npy", "728c0dcc399f94b8e71082ca58c63deb")}
    PATH = {}
    for key, (name, h) in WANT.items():
        for f in sorted(glob.glob(f"{PROJ}/*/{name}") + glob.glob(f"{PROJ}/*/*/{name}")):
            if hashlib.md5(open(f, "rb").read()).hexdigest() == h:
                PATH[key] = f
                break
        else:
            raise SystemExit(f"Drive 上找不到 md5 是 {h} 的 {name}")
    a = np.load(PATH["r09"]); b = np.load(PATH["k02"])
    X = np.hstack([a["X"], b["X"]]).astype(np.float64)
    nm = np.array(st.combo_names([str(n) for n in a["names"]]))
    PL = a["player"].astype(np.int64)
    games = a["games"].astype(np.int64)
    off = np.load(f"{PROJ}/packed/train/offsets.npy")
    L = (off[games + 1] - off[games]).astype(np.float32)
    col = list(nm)
    meta = np.stack([np.log(L) - 5.3, X[:, col.index("black")] - 0.5, X[:, col.index("hd1")]], 1).astype(np.float32)
    E0 = unit(np.load(PATH["E"]).astype(np.float32))
    C0 = unit(np.load(PATH["C"]).astype(np.float32))

    def newvec(path, ens, base, name):
        if not path:
            print(f"{name}' = 原本的（沒換）", flush=True)
            return base
        V = np.load(path).astype(np.float32)
        if V.shape[0] != X.shape[0]:
            raise SystemExit(f"{name}' 有 {V.shape[0]} 盤，保留玩家有 {X.shape[0]} 盤")
        if not np.isfinite(V).all():
            raise SystemExit(f"{name}' 有 NaN／inf")
        V = unit(V)
        if ens:
            V = unit(V + base)
        print(f"{name}' = {path}{'（和原本每盤平均）' if ens else ''}；和原本每盤餘弦平均 {(V * base).sum(1).mean():.3f}", flush=True)
        return V

    Ep = newvec(EMB_NEW, EMB_ENS, E0, "E")
    Cp = newvec(CNN_NEW, CNN_ENS, C0, "C")
    np.savez(LOCAL, X=X, nm=nm, PL=PL, meta=meta, Ep=Ep, Cp=Cp, E=E0, C=C0)
    os.makedirs(OUT, exist_ok=True)
    print(f"輸入：{X.shape[0]} 盤、E' {Ep.shape}、C' {Cp.shape} -> {LOCAL}", flush=True)
    sys.exit(0)


class SetNet(nn.Module):
    """和 exp_set.SetNet（v2026-11-16 的 task1_set）相同，可選多一個 KH 輸入。mean 池化。"""

    def __init__(self, d_s, use_kh, h=128, drop=0.2):
        super().__init__()
        self.ws = nn.Linear(d_s, h)
        self.we = nn.Linear(256, h)
        self.wc = nn.Linear(256, h)
        self.wm = nn.Linear(3, h)
        self.wk = nn.Linear(384, h) if use_kh else None
        self.norm = nn.LayerNorm(h)
        self.mlp = nn.Sequential(nn.GELU(), nn.Dropout(drop), nn.Linear(h, h))
        self.a = nn.Linear(h, 1)
        self.drop = nn.Dropout(drop)
        self.logit_scale = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32))

    def game(self, s, e, c, m, k=None):
        x = self.we(self.drop(e)) + self.wc(self.drop(c)) + self.wm(m) + self.ws(self.drop(s))
        if self.wk is not None:
            x = x + self.wk(self.drop(k))
        x = self.norm(x)
        return x + self.mlp(x)

    def sets(self, *args):
        *feat, seg, n_sets = args
        g = self.game(*feat)
        num = torch.zeros(n_sets, g.shape[1]).index_add_(0, seg, g)
        den = torch.zeros(n_sets).index_add_(0, seg, torch.ones(g.shape[0]))
        return F.normalize(num / den[:, None], dim=-1)


def sample_batch(rows_of, players, rng, B):
    ps = rng.choice(players, size=min(B, len(players)), replace=False)
    q_idx, q_seg, c_idx, c_seg = [], [], [], []
    for k, p in enumerate(ps):
        g = rng.permutation(rows_of[p])
        n = int(rng.choice(SIZES))
        n = min(n, len(g) - 10)
        c_idx.append(g[:10]); c_seg.append(np.full(10, k))
        q_idx.append(g[10:10 + n]); q_seg.append(np.full(n, k))
    return (np.concatenate(q_idx), np.concatenate(q_seg), np.concatenate(c_idx), np.concatenate(c_seg), len(ps))


def tensors(feat, idx):
    return [torch.from_numpy(np.ascontiguousarray(f[idx])) for f in feat]


def train_pool(feat, PL, train_players, rng, use_kh, steps=STEPS, B=128):
    rows_of = {p: np.nonzero(PL == p)[0] for p in train_players}
    ok = np.array([p for p in train_players if len(rows_of[p]) >= 11])
    rng.shuffle(ok)
    n_val = max(20, int(0.15 * len(ok)))
    val, tr = ok[:n_val], ok[n_val:]
    model = SetNet(feat[0].shape[1], use_kh)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    vrng = np.random.default_rng(123)
    vbatches = [sample_batch(rows_of, val, vrng, len(val)) for _ in range(8)]
    best, best_state = -1, None
    for step in range(1, steps + 1):
        qi, qs, ci, cs, n = sample_batch(rows_of, tr, rng, B)
        model.train()
        zq = model.sets(*tensors(feat, qi), torch.from_numpy(qs), n)
        zc = model.sets(*tensors(feat, ci), torch.from_numpy(cs), n)
        loss = F.cross_entropy(model.logit_scale.exp() * zq @ zc.T, torch.arange(n))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 0:
            model.eval()
            with torch.no_grad():
                accs = []
                for qi, qs, ci, cs, n in vbatches:
                    zq = model.sets(*tensors(feat, qi), torch.from_numpy(qs), n)
                    zc = model.sets(*tensors(feat, ci), torch.from_numpy(cs), n)
                    accs.append(score((zq @ zc.T).numpy(), np.arange(n)).mean())
                va = float(np.mean(accs))
            if va > best:
                best, best_state = va, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model, best


def base_mats(tag, i):
    if tag == "orig":
        z = np.load(f"{K}/disc3_mats_p{i}.npz")
        return {k[:-1]: z[k].astype(np.float64) for k in z.files}
    pre = f"{KE}/n91_mats_p{i}" if tag == "n91" else f"{K}/base_mats_p{i}"
    d = {}
    for part in ("a", "b"):
        z = np.load(f"{pre}_{part}.npz")
        d.update({k[:-1]: z[k].astype(np.float64) for k in z.files})
    return d


def unit_np(A):
    return A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-12)


def docvec(V, docs):
    U = unit_np(V.astype(np.float64))
    return unit_np(np.stack([U[d].sum(0) for d in docs]))


if MODE == "pool":
    from sklearn.linear_model import LogisticRegression
    torch.set_num_threads(int(os.environ.get("SETK_THREADS", "1")))
    tag, i = sys.argv[3], int(sys.argv[4])
    z = np.load(LOCAL)
    X, nm, PL, meta, Ep, Cp = (z[k] for k in ("X", "nm", "PL", "meta", "Ep", "Cp"))
    nm = [str(n) for n in nm]
    p = json.load(open(POOLS[tag]))[i]
    cs = [np.array(c) for c in p["cand_rows"]]; qs = [np.array(q) for q in p["q_rows"]]; t = np.array(p["q_true"])
    bgp = np.setdiff1d(np.unique(PL), p["cand_players"]); bg = np.isin(PL, bgp)
    m0 = st.fit(X[bg], PL[bg], nm); G = st.transform(m0, X)
    Xc = np.where(np.isfinite(X), X, m0["fill"])[:, m0["use"]]
    S_in = ((Xc - m0["mu"]) / m0["sd"]).clip(-6, 6).astype(np.float32)
    qi = np.concatenate(qs); qseg = np.concatenate([np.full(len(q), k) for k, q in enumerate(qs)])
    ci = np.concatenate(cs); cseg = np.concatenate([np.full(len(c), k) for k, c in enumerate(cs)])
    crow = np.concatenate(cs); clab = np.concatenate([np.full(len(c), j) for j, c in enumerate(cs)])
    out, t0 = {}, time.time()
    out["Ep"] = zrows(docvec(Ep, qs) @ docvec(Ep, cs).T).astype(np.float32)
    out["Cp"] = zrows(docvec(Cp, qs) @ docvec(Cp, cs).T).astype(np.float32)
    F_ = np.hstack([G / np.sqrt(G.shape[1]), Ep, Cp])
    mu, sd = F_[crow].mean(0), F_[crow].std(0) + 1e-6
    Zs = (F_ - mu) / sd
    lp = LogisticRegression(C=1.0, max_iter=300).fit(Zs[crow], clab).predict_log_proba(Zs)
    out["DISCp"] = zrows(np.stack([lp[q].sum(0) for q in qs])).astype(np.float32)
    feat = [S_in, Ep, Cp, meta]
    tot, vals = np.zeros((len(qs), len(cs))), []
    for sd_ in SEEDS:
        torch.manual_seed(i + 1000 * sd_)
        model, va = train_pool(feat, PL, bgp, np.random.default_rng(100 + i + 1000 * sd_), False)
        vals.append(va)
        with torch.no_grad():
            zq = model.sets(*tensors(feat, qi), torch.from_numpy(qseg), len(qs))
            zc = model.sets(*tensors(feat, ci), torch.from_numpy(cseg), len(cs))
        tot += zrows((zq @ zc.T).numpy().astype(np.float64))
    out["SETp"] = zrows(tot).astype(np.float32)
    print(f"{tag}{i}：E' 單獨 {score(out['Ep'], t).mean():.4f}、C' 單獨 {score(out['Cp'], t).mean():.4f}、整組 {score(out['SETp'], t).mean():.4f}（驗證 {np.mean(vals):.4f}）、"
          f"判別 {score(out['DISCp'], t).mean():.4f}；{time.time() - t0:.0f}s", flush=True)
    np.savez(f"{OUT}/{tag}{i}.npz", **out)
    sys.exit(0)

if MODE == "report":
    res = {k: [] for k in ("A", "B", "E1", "C1")}
    for tag in ("orig", "n91", "n92"):
        pools = json.load(open(POOLS[tag]))
        for i in range(4):
            t = np.array(pools[i]["q_true"])
            d = base_mats(tag, i)
            z = np.load(f"{OUT}/{tag}{i}.npz")
            res["A"].append(score(d["F"] + 10 * d["SK"] + d["E"] + d["C2"] + 2 * d["SET"] + 2 * d["DISC"], t))
            res["B"].append(score(d["F"] + 10 * d["SK"] + z["Ep"] + z["Cp"] + 2 * z["SETp"] + 2 * z["DISCp"], t))
            res["E1"].append(score(d["F"] + 10 * d["SK"] + z["Ep"] + d["C2"] + 2 * d["SET"] + 2 * d["DISC"], t))
            res["C1"].append(score(d["F"] + 10 * d["SK"] + d["E"] + z["Cp"] + 2 * d["SET"] + 2 * d["DISC"], t))
            print(f"{tag}{i}：單獨 E {score(d['E'], t).mean():.4f}→{score(z['Ep'], t).mean():.4f}、C2 {score(d['C2'], t).mean():.4f}→{score(z['Cp'], t).mean():.4f}、整組 {score(d['SET'], t).mean():.4f}→{score(z['SETp'], t).mean():.4f}、"
                  f"判別 {score(d['DISC'], t).mean():.4f}→{score(z['DISCp'], t).mean():.4f}；融合 v16b {res['A'][-1].mean():.4f} → 全換 {res['B'][-1].mean():.4f}（只換 E {res['E1'][-1].mean():.4f}、只換 C2 {res['C1'][-1].mean():.4f}）", flush=True)

    def cmp(x, sel):
        dd = np.concatenate([res[x][j] - res["A"][j] for j in sel])
        return f"{dd.mean():+.4f} ± {dd.std() / np.sqrt(dd.size):.4f}"

    for name, sel in (("原本 4 池", range(4)), ("全新 8 池", range(4, 12)), ("12 池（主要）", range(12))):
        print(f"{name}：全換（主要）{cmp('B', sel)}；只換 E {cmp('E1', sel)}；只換 C2 {cmp('C1', sel)}", flush=True)
