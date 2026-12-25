"""Short run of SGD-KEW and SGD-UCB on the Kink instance."""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from algorithms import run, theory_dual  # noqa: E402
from instances import kink_instance  # noqa: E402

T = 3000
SEED = 0


def main():
    inst = kink_instance(eps=0.0, a=float(np.sqrt(2) - 1))
    opt = inst.optimum()["opt"]
    cap, _ = theory_dual(inst)
    methods = [
        ("SGD-KEW", "kew", {"variant": "lin"}),
        ("SGD-UCB", "ucb", {}),
    ]
    for label, method, kw in methods:
        res = run(inst, method, T, seed=SEED, opt=opt, dual_cap=cap, dual="theory", **kw)
        print("%s  regret/OPT = %.1f  spend = %.3f  ROI balance = %.4f"
              % (label, res["regret"] / opt, res["spend"], res["roi_balance"]))


if __name__ == "__main__":
    main()
