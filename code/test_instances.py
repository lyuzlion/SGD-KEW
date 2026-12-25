"""Sanity tests for instances.py: exact expected V vs direct average, optimum vs LP."""
import os
import sys
import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from instances import deng_instance, kink_instance  # noqa: E402


def lp_opt(inst, grid=4001):
    """Concave-hull LP on a fine grid: max sum y_j, y_j <= chord constraints."""
    M = inst.M
    bs = np.linspace(0, inst.R, grid)
    A, ub = [], []
    for j, ch in enumerate(inst.channels):
        v = ch.expected(bs)
        s = np.diff(v) / np.diff(bs)
        for k in range(grid - 1):
            row = np.zeros(2 * M); row[M + j] = 1.0; row[j] = -s[k]
            A.append(row); ub.append(v[k] - s[k] * bs[k])
    row = np.zeros(2 * M); row[:M] = 1.0; A.append(row); ub.append(inst.rho)
    row = np.zeros(2 * M); row[:M] = inst.gamma; row[M:] = -1.0; A.append(row); ub.append(0.0)
    c = np.zeros(2 * M); c[M:] = -1.0
    res = linprog(c, A_ub=np.array(A), b_ub=np.array(ub),
                  bounds=[(0, inst.R)] * M + [(None, None)] * M, method="highs")
    return -res.fun


def main():
    inst = deng_instance(0, M=4, m=20, f=50)
    ch = inst.channels[0]
    bs = np.linspace(0, inst.R, 37)
    direct = np.zeros_like(bs)
    for z in range(ch.f):
        direct += ch.probs[z] * ch.realized(bs, np.full(bs.shape, z))
    print("max |expected - direct| =", np.abs(ch.expected(bs) - direct).max())
    print("assumptions:", inst.check_assumptions(), "safe:", inst.safe_budget())
    o = inst.optimum()
    print("water-filling opt =", o["opt"], o["binding"], "LP opt =", lp_opt(inst))
    k = kink_instance(eps=0.0)
    ok = k.optimum()
    print("kink instance:", ok, k.check_assumptions())


if __name__ == "__main__":
    main()
