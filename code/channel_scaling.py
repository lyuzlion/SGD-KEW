"""Channel-scaling experiment of Figure 3 on Sparse and Dense markets.

Each channel follows the generator of the ten-channel family. The total budget is
rho = 0.3 M on Sparse and rho = M on Dense, so each channel receives the same average
budget as at M = 10. The cap and the target ROI stay fixed. Every method uses the
parameters tuned on the ten-channel family. We run M in {2, 4, 8, 16, 32}, T = 1e5,
instance seeds 0..9 and one run per instance with run seed 100 * seed.

Usage: python -I channel_scaling.py            run missing jobs, then draw the figure
       python -I channel_scaling.py --figure   only redraw the figure
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "paper", "figures")

from budget_scenarios import _partition  # noqa: E402
from instances import Instance, make_channel  # noqa: E402
from algorithms import run, theory_dual  # noqa: E402
from run_experiments import method_params  # noqa: E402

T = 100000
MS = (2, 4, 8, 16, 32)
SEEDS = range(10)
METHODS = ("kewlin", "ucb", "fkm")


def scaling_instance(family: str, seed: int, M: int) -> Instance:
    rng = np.random.default_rng(seed)
    if family == "sparse":
        m, f, k, cap, gamma = 5, 3, 1, 2.5, 1.5
        rho = 0.3 * M
        unit_yield, weak, variation = 6., 0.50, 0.12
        probs = np.array([.04, .48, .48])
        shock = np.array([weak, 1., 1.])
    elif family == "dense":
        m, f, k, cap, gamma = 100, 1000, 16, 10., 1.3
        rho = 1.0 * M
        unit_yield, weak, variation = 14., .25, .10
        probs = np.full(f, 1 / f)
        shock = np.where(np.arange(f) < 100, weak, 1.)
    else:
        raise ValueError(family)
    shares = rng.uniform(1 - variation, 1 + variation, M)
    capacities = rho * shares / shares.sum()
    channels = []
    for capacity in capacities:
        if family == "sparse":
            width = rng.uniform(.003, .007)
            premium = capacity * np.array([1., 1. - width, 1. + width])
        else:
            premium = capacity * rng.uniform(.98, 1.02, f)
        head = _partition(rng, premium, k)
        other = cap - premium + cap * rng.uniform(.01, .12, f)
        tail = _partition(rng, other, m - k, .20)
        value = unit_yield * (rho / M) * shock * rng.uniform(.99, 1.01, f)
        weights = head * rng.uniform(.9, 1.1, size=head.shape)
        head_values = value[:, None] * weights / weights.sum(axis=1, keepdims=True)
        tail_values = tail * rng.uniform(.001, .019, size=tail.shape)
        channels.append(make_channel(np.c_[head_values, tail_values], np.c_[head, tail], probs))
    return Instance(channels, rho, cap, gamma, name=f"{family}-M{M}-seed{seed}")


def out_path(family):
    return os.path.join(RESULTS, f"scaling_{family}.jsonl")


def job(args):
    family, M, seed, method, kw = args
    inst = scaling_instance(family, seed, M)
    opt = inst.optimum()["opt"]
    t0 = time.time()
    cap, _ = theory_dual(inst)
    res = run(inst, "kew" if method == "kewlin" else method, T, seed=100 * seed, opt=opt,
              dual_cap=cap, dual="theory", **kw)
    res.update({"family": family, "M": M, "inst_seed": seed, "run_seed": 100 * seed,
                "method": method, "params": kw, "opt": opt, "time": time.time() - t0})
    return res


def run_missing(workers):
    os.makedirs(RESULTS, exist_ok=True)
    for family in ("sparse", "dense"):
        path = out_path(family)
        done = set()
        if os.path.exists(path):
            for line in open(path):
                if line.strip():
                    r = json.loads(line)
                    done.add((r["M"], r["inst_seed"], r["method"]))
        jobs = [(family, M, s, mth, method_params(None, family, mth)) for M in MS for s in SEEDS
                for mth in METHODS if (M, s, mth) not in done]
        print(f"{family}: {len(done)} runs present, running {len(jobs)}", flush=True)
        if not jobs:
            continue
        with Pool(workers) as pool, open(path, "a") as fh:
            for i, res in enumerate(pool.imap_unordered(job, jobs)):
                fh.write(json.dumps(res) + "\n")
                fh.flush()
                if (i + 1) % 20 == 0:
                    print(f"{i + 1}/{len(jobs)} done", flush=True)


def figure():
    from make_figures import GRID, INK, STYLE, setup
    import matplotlib.pyplot as plt
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.1))
    for ax, family in zip(axes, ("sparse", "dense")):
        acc = collections.defaultdict(list)
        for line in open(out_path(family)):
            if line.strip():
                r = json.loads(line)
                acc[(r["M"], r["method"])].append(r["regret"])
        for m in METHODS:
            ys = np.array([np.mean(acc[(M, m)]) for M in MS])
            es = np.array([np.std(acc[(M, m)]) / np.sqrt(len(acc[(M, m)])) for M in MS])
            st = STYLE[m]
            ax.errorbar(MS, ys, yerr=2 * es, color=st["color"], ls=st["ls"], lw=1.4,
                        marker=st["marker"], ms=3.5, mec="white", mew=0.5, capsize=2, label=st["label"])
            print(family, m, "slope %.2f" % np.polyfit(np.log(MS), np.log(ys), 1)[0])
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(MS)
        ax.set_xticklabels([str(M) for M in MS])
        ax.minorticks_off()
        ax.set_title(family.capitalize(), color=INK)
        ax.set_xlabel(r"number of channels $M$")
        ax.grid(True, which="major", color=GRID, lw=0.4)
        ax.tick_params(length=2, width=0.5)
    axes[0].set_ylabel(r"regret at $T=10^5$")
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, "mscale.pdf"), bbox_inches="tight", pad_inches=0.02)
    print("wrote", os.path.join(FIG, "mscale.pdf"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true", help="only redraw the figure")
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    if not a.figure:
        run_missing(a.workers)
    figure()
