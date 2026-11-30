"""競賽一「候選之間的判別」訊號（v2026-11-16b）：直接學「這一份候選名單裡的人彼此怎麼區分」。

為什麼：其他訊號（風格兩層模型、兩種向量、整組模型）的度量都是用「別的玩家」學出來的通用距離。
語者辨識常用的 cohort／one-vs-rest 想法：每一份測試集都有一份候選名單（約 600 人、每人 10 盤，身分是題目給的），
可以直接在這份名單上訓練一個分類器，學「在這群人裡，什麼特徵能把 A 和其他人分開」。只用候選的身分，不用題目、不用答案；
public2 和 private2 各自訓練，不混用（規則允許用候選池做校正）。

做法
  * 每盤輸入 = [風格 LDA 12 維 / √12、emb_t2_r02 向量（單位長）、cnnid_r02 向量（單位長）]，用候選盤的平均、標準差標準化
  * 多類別邏輯迴歸（L2，C = 1），類別 = 候選；題目各盤的 log 機率相加 = 分數，再每題 z 分數
  * 最後分數 = z(fp_t2) + 10·z(風格) + 1·z(向量) + 1·z(盤面) + 2·z(整組) + 2·z(判別)

模擬（4 個 r09 保留玩家池，每池 400 位候選 x 10 盤）：判別單獨 0.668（整組 0.612、emb_t2_r02 0.548）；
  加進 v2026-11-16，三池挑權重、第四池計分的誠實估計 +0.0138 ± 0.0039（四池都挑 10/1/1/2/2；同時比了 6 個變體，這個最好）。
  另外在 4 個全新的模擬池（種子 9100+k，沒用來挑任何東西）上用固定配方確認：
    v2026-11-15 0.7455 -> v2026-11-16 0.7524 -> 這一版 0.7654（對 v2026-11-16 +0.0130 ± 0.0040，4 池都進步；
    分盤數 1/2/3/5：0.541/0.723/0.829/0.916 -> 0.560/0.742/0.829/0.931）。判別單獨 0.667～0.711。
"""

from __future__ import annotations

import numpy as np

DISC_C = 1.0
DISC_MAX_ITER = 300
STYLE_W_DISC = 10.0              # 六個訊號都有時：z(fp_t2) + 10·z(風格) + 1·z(向量) + 1·z(盤面) + 2·z(整組) + 2·z(判別)
EMB_W_DISC = 1.0
CNNID_W_DISC = 1.0
SET_W_DISC = 2.0
DISC_W = 2.0


def _unit(V: np.ndarray) -> np.ndarray:
    V = np.asarray(V, dtype=np.float64)
    return V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)


def zrows(S: np.ndarray) -> np.ndarray:
    S = np.asarray(S, dtype=np.float64)
    sd = S.std(1, keepdims=True)
    return (S - S.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1.0)


def game_inputs(G: np.ndarray, E: np.ndarray, C: np.ndarray) -> np.ndarray:
    """每盤 [LDA 風格 / √維數、向量（單位長）、盤面（單位長）]。"""
    G = np.asarray(G, dtype=np.float64)
    return np.hstack([G / np.sqrt(G.shape[1]), _unit(E), _unit(C)])


def disc_scores(Fc: np.ndarray, Fq: np.ndarray, c_docs, q_docs, C: float = DISC_C) -> np.ndarray:
    """Fc / Fq：候選包、題目包每盤的輸入（game_inputs）；c_docs / q_docs：每位候選、每題的盤號。
    回傳 S[題, 候選] = 題目各盤在「候選之間的邏輯迴歸」下的 log 機率相加，每題 z 分數。"""
    from sklearn.linear_model import LogisticRegression
    crow = np.concatenate([np.asarray(d, dtype=np.int64) for d in c_docs])
    clab = np.concatenate([np.full(len(d), j) for j, d in enumerate(c_docs)])
    mu, sd = Fc[crow].mean(0), Fc[crow].std(0) + 1e-6
    clf = LogisticRegression(C=C, max_iter=DISC_MAX_ITER)
    clf.fit((Fc[crow] - mu) / sd, clab)
    if not np.array_equal(clf.classes_, np.arange(len(c_docs))):
        raise SystemExit("判別模型的類別和候選對不上（有候選沒有任何一盤？）")
    qrow = np.concatenate([np.asarray(d, dtype=np.int64) for d in q_docs])
    lp = clf.predict_log_proba((Fq[qrow] - mu) / sd)
    S = np.zeros((len(q_docs), len(c_docs)))
    pos = 0
    for k, d in enumerate(q_docs):
        S[k] = lp[pos:pos + len(d)].sum(0)
        pos += len(d)
    return zrows(S)
