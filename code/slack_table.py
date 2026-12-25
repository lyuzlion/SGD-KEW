"""Terminal constraint slack over all saved main runs: spend / (rho T) and
realized conversion / (gamma * spend) - 1, per family and method."""
import collections
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "paper", "figures")
GAMMA = {"kink": 1.0, "kinkshift": 1.0, "kinkadv": 1.0, "lb": 1.0, "sparse": 1.5, "roi": 1.5, "dense": 1.3}
NAMES = {"kink": "Kink", "kinkshift": "Kink-shift", "kinkadv": "Kink-adv", "lb": "LB pair",
         "sparse": "Sparse", "roi": "ROI", "dense": "Dense"}
LAB = {"kewlin": "KEW", "ucb": "UCB", "ucbfine": r"UCB$'$", "fkm": "FKM"}

rows = []
total, viol = 0, 0
for fam, g in GAMMA.items():
    d = collections.defaultdict(list)
    for l in open(os.path.join(RES, f"main_{fam}.jsonl")):
        r = json.loads(l)
        if r["T"] < 3000:
            continue
        bud = r["spend"] / r["budget_total"]
        roi = r["conversion"] / (g * max(r["spend"], 1e-12)) - 1.0
        d[r["method"]].append((bud, roi))
        total += 1
        viol += int(bud > 1 + 1e-9 or roi < -1e-9)
    for m in ["kewlin", "ucb", "ucbfine", "fkm"]:
        if m in d:
            a = np.array(d[m])
            rows.append((fam, m, a[:, 0].min(), a[:, 0].max(), a[:, 1].min(), np.median(a[:, 1]), a[:, 1].max()))
out = [r"\begin{tabular}{llccccc}", r"\toprule",
       r"Family & Method & Spend / budget, min & max & ROI slack, min & median & max \\", r"\midrule"]
last = None
for fam, m, b0, b1, r0, rm, r1 in rows:
    if last is not None and fam != last:
        out.append(r"\midrule")
    out.append(f"{NAMES[fam]} & {LAB[m]} & {b0:.3f} & {b1:.4f} & {r0:.4f} & {rm:.4f} & {r1:.4f} \\\\")
    last = fam
out += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(FIG, "table_slack.tex"), "w").write("\n".join(out))
print("\n".join(out))
print("runs", total, "violations", viol)
