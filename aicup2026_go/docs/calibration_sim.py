"""聚合溫度（τ、β）的挑法與採用規則：用合成資料比較哪一種在「新玩家」上的期望得分最高。

    python docs/calibration_sim.py          # 約 10 分鐘（CPU）

合成資料：每位玩家真實等級 r，玩家偏移 δ ~ N(0, sp)，每盤的證據 e = r + δ + N(0, sg)，
模型每盤給 log-softmax(−(c − e)² / 2s²)。調整 (sp, sg, s) 可以做出「校準有效」與「本來就校準好」的情況。
每個情況：3,000 位新玩家量「真正的」效果；重複 40 次「200 位驗證玩家 × 每人 80 題」挑參數、決定要不要採用。

v2026-10-23 的結果（期望真實增益 / 採用率）：

| 情況（sp, sg, s） | 可得的最大進步 | 舊：分數格點 + 2 個標準誤 | 新：對數損失 + 進步 > 0.001 |
|---|---|---|---|
| 0.6, 1.6, 1.6 | +0.0125 | +0.0034 / 28% | **+0.0121** / 98% |
| 0.9, 0.8, 1.6 | +0.0079 | +0.0005 / 8%  | **+0.0059** / 80% |
| 0.6, 1.6, 2.4 | +0.0443 | +0.0382 / 88% | **+0.0441** / 100% |
| 0.6, 1.6, 0.9（本來就校準好） | +0.0003 | 0 / 0% | 0 / 5% |
| 1.2, 0.6, 1.2（本來就校準好） | +0.0002 | 0 / 0% | 0 / 18%（最差 −0.0001） |

第一個情況的驗證集數字（交叉驗證進步 +0.013、標準誤 0.008）和 r06 實測（+0.011～+0.019、標準誤約 0.01）最像。
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.rank_metric import (BETA_GRID, CAL_MIN_GAIN, TAU_GRID, _scores, fit_aggregation,  # noqa: E402
                             make_questions, question_means)

C = 10
OLD_TAU, OLD_BETA = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0), (0.0, 0.5, 1.0)


def gen_players(n_players, rng, sp, sg, s_model, games=30):
    r = rng.integers(0, C, n_players)
    d = rng.normal(0, sp, n_players)
    pid = np.repeat(np.arange(n_players), games)
    e = (r + d)[pid] + rng.normal(0, sg, pid.size)
    z = -(np.arange(C)[None, :] - e[:, None]) ** 2 / (2 * s_model ** 2)
    z -= z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True)), np.repeat(r, games), pid


def run(sp, sg, s_model, trials=40):
    rng = np.random.default_rng(123)
    lpT, yT, pT = gen_players(3000, rng, sp, sg, s_model)
    qT, lT, _ = make_questions(pT, yT, 10, "test", seed=7)
    mT, nT = question_means(lpT, qT)
    true = {}

    def true_gain(t, b):
        if (t, b) not in true:
            true[(t, b)] = _scores(mT, nT, lT, t, b).mean()
        return true[(t, b)] - true.setdefault((1.0, 0.0), _scores(mT, nT, lT, 1.0, 0.0).mean())

    best = max(true_gain(t, b) for t in TAU_GRID for b in BETA_GRID)
    rules = {"舊：分數格點 + 2SE": ("score", OLD_TAU, OLD_BETA),
             "新：對數損失 + 進步>0.001": ("nll", TAU_GRID, BETA_GRID)}
    res = {k: [] for k in rules}
    for t in range(trials):
        lp, y, pid = gen_players(200, rng, sp, sg, s_model)
        q, lab, pl = make_questions(pid, y, 80, "test", seed=t)
        m, n = question_means(lp, q)
        for name, (obj, taus, betas) in rules.items():
            f = fit_aggregation(m, n, lab, pl, taus, betas, seed=t, objective=obj)
            gain = f["score_cv"] - f["score_default"]
            adopt = gain > (max(0.001, 2 * f["gain_se"]) if obj == "score" else CAL_MIN_GAIN)
            res[name].append(true_gain(f["tau"], f["beta"]) if adopt else 0.0)
    print(f"sp={sp} sg={sg} s={s_model}：可得的最大進步 {best:+.4f}")
    for name, v in res.items():
        v = np.array(v)
        print(f"  {name:<22} 期望真實增益 {v.mean():+.4f}  採用率 {np.mean(v != 0):.0%}  最差 {v.min():+.4f}")


if __name__ == "__main__":
    for scen in [(0.6, 1.6, 1.6), (0.9, 0.8, 1.6), (0.6, 1.6, 2.4), (0.6, 1.6, 0.9), (1.2, 0.6, 1.2)]:
        run(*scen)
