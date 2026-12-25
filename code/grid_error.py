"""Grid error of SGD-UCB: T * (OPT - OPT_grid), where OPT_grid is the optimum when each
channel's expected conversion is replaced by its linear interpolation on the UCB grid
(time-sharing between grid points is allowed). Lower bound on the regret of any method
that only plays grid budgets and meets the constraints in expectation."""
import sys, json
import os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from run_experiments import FAMILIES, test_seeds
from instances import Instance



def grid_opt(inst, delta):
    grid = np.minimum(np.arange(int(np.ceil(inst.R / delta)) + 1) * delta, inst.R)
    # Include the safe action that is available after learning stops.
    grid = np.unique(np.r_[grid,inst.safe_budget()[0]])
    L, S, J = [], [], []
    for j, ch in enumerate(inst.channels):
        v = ch.expected(grid)
        L.append(np.diff(grid)); S.append(np.diff(v) / np.diff(grid)); J.append(np.full(len(grid) - 1, j))
    L = np.concatenate(L); S = np.concatenate(S)
    order = np.argsort(-S, kind="stable"); L, S = L[order], S[order]
    cumB = np.concatenate([[0.0], np.cumsum(L)]); cumF = np.concatenate([[0.0], np.cumsum(L * S)])
    slack = cumF - inst.gamma * cumB
    Bbar = cumB[-1]
    neg = np.where(slack < -1e-12)[0]
    if len(neg):
        k = neg[0]; Bbar = cumB[k - 1] + slack[k - 1] / (inst.gamma - S[k - 1])
    B = min(inst.rho, Bbar)
    take = np.clip(B - cumB[:-1], 0, L)
    return float(take @ S)


for fam in ["kink", "sparse", "roi", "dense"]:
    T = 10 ** 6 if fam == "kink" else 200000
    dc = 1.0
    res = []
    for s in test_seeds(fam,10 if fam != "kink" else 1):
        inst = FAMILIES[fam](s, T)
        o = inst.optimum()["opt"]
        d = dc * inst.R * T ** (-1 / 3)
        res.append(T * (o - grid_opt(inst, d)) / o)
    print(fam, "T", T, "grid error / OPT:",np.round(res,1),"mean",round(float(np.mean(res)),2))
