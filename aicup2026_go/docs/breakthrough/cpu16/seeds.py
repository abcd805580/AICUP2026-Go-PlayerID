import numpy as np, sys
import lab, lab3
from src.rank_metric import make_questions
lab.Gen = lab3.Rob2
for sf, sv in ((2, 2009), (3, 3009)):
    def q(d, sf=sf, sv=sv):
        zf, zv = d["fit"]["z"], d["val"]["z"]
        return (make_questions(zf["player"], zf["y"].astype(int), 40, "test", seed=sf),
                make_questions(zv["player"], zv["y"].astype(int), 80, "test", seed=int(zv["seed"]) + sv))
    lab3.questions = q
    print(f"== 抽題種子 {sf}/{sv}", flush=True)
    rows = []
    for names, o, nm in ((["k02"], {}, "現在交的（k02）"), (["k02", "k03", "k04"], {"rob": 1}, "k02+k03+k04 + 對手混沒資訊"),
                         (["k02", "k03", "k04", "k06"], {"rob": 1}, "四個主幹 + 對手混沒資訊")):
        Lx = lab3.LabM(names)
        if rows: Lx.base = rows[0]
        r = Lx.run(o, nm); rows.append(r)
