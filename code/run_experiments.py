"""Experiment runner. Results are JSON lines in results/<stage>_<family><tag>.jsonl.

The complete command sequence that produces every table and figure of the paper is in
reproduce.sh. SGD-KEW is the method `kewlin` (the nonnegative estimate (6)).

The recorded run time includes the environment simulation and the evaluation of the expected
regret, not only the learner.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from instances import kink_instance, lb_instance, kink_adv_instance
from budget_scenarios import build, FAMILIES as TEN_CHANNEL
from algorithms import run  # noqa: E402

RESULTS = os.path.join(os.path.dirname(HERE), "results")

FAMILIES = {
    # Fixed ten-channel distributions, independent of the horizon.
    "dense": lambda s, T: build("dense",s),
    "roi": lambda s, T: build("roi",s),
    "sparse": lambda s, T: build("sparse",s),
    # single channel, ROI binds exactly at a kink located off any uniform grid
    "kink": lambda s, T: kink_instance(eps=0.0, a=float(np.sqrt(2) - 1)),
    # kink position swept over [1/2, 1]
    "kinkshift": lambda s, T: kink_instance(eps=0.0, a=0.25 + 0.25 * float((s * 0.6180339887 + 0.05) % 1.0)),
    # Proposition 2.3: kink midway between two SGD-UCB grid points, for each horizon
    "kinkadv": lambda s, T: kink_adv_instance(T),
    # Theorem 4.2 pair with eps = 1/(4 sqrt T): seed 0 is theta = +1, seed 1 is theta = -1
    "lb": lambda s, T: lb_instance(T, 1 if s % 2 == 0 else -1),
}
# families whose instance depends on the horizon
T_DEPENDENT = {"kinkadv", "lb"}
# families whose tuned parameters are borrowed from another family
PARAMS_FROM = {"kinkadv": "kink", "lb": "kink", "kinkshift": "kink"}

PRIMAL = {"ucbfine": "ucb", "ucbth": "ucb", "kewbase": "kew", "kewlin": "kew", "kewch": "kew", "kewth": "kew", "kewiw": "kew", "kewlinlow": "kew", "kewbasex": "kew"}

_CACHE = {}


def get_instance(family, seed, T):
    key = (family, seed, T if family in T_DEPENDENT else None)
    if key not in _CACHE:
        inst = FAMILIES[family](seed, T)
        _CACHE[key] = (inst, inst.optimum()["opt"])
    return _CACHE[key]


def job(args):
    family, inst_seed, run_seed, method, kw, T = args
    inst, opt = get_instance(family, inst_seed, T)
    t0 = time.time()
    res = run(inst, PRIMAL.get(method, method), T, seed=run_seed, opt=opt, dual_cap=1.0, dual="theory", **kw)
    res.update({"family": family, "inst_seed": inst_seed, "run_seed": run_seed, "method": method,
                "params": kw, "opt": opt, "time": time.time() - t0})
    return res


def method_params(best, family, m):
    if m in ("ucb", "ucbth", "fkm"):
        return {}
    if m == "ucbfine":
        return {"rate": 0.5}
    if m in ("kew", "kewlin", "kewth", "kewch", "kewlinlow"):
        return {"variant": "lin"}
    if m in ("kewbase", "kewbasex"):
        return {"variant": "base"}
    if m == "kewiw":
        return {"variant": "iw"}
    raise ValueError(m)

def test_seeds(family, n):
    """The ten-channel tests and their ablations use the same independent markets."""
    first=9200 if family in TEN_CHANNEL else 0
    return range(first,first+n)


def tuning_jobs(family, methods, T=10000):
    raise RuntimeError("this repository does not include a parameter search")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tune", "main"], required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--methods", default="ucb,kewlin,fkm")
    ap.add_argument("--T", default="1000,3000,10000,30000,100000,200000")
    ap.add_argument("--inst_seeds", type=int, default=10)
    ap.add_argument("--run_seeds", type=int, default=2)
    ap.add_argument("--tuneT", type=int, default=10000)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--dual", choices=["practical", "theory"], default="practical")
    ap.add_argument("--tag", default="")
    ap.add_argument("--fresh", action="store_true", help="overwrite the output file instead of resuming")
    a = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    methods = a.methods.split(",")
    jobs = []
    if a.stage == "tune":
        raise SystemExit("this repository does not include a parameter search")
    Ts = [int(x) for x in a.T.split(",")]
    nseeds = 1 if a.family == "kink" else a.inst_seeds
    rseeds = a.run_seeds * (10 if a.family == "kink" else 1)
    for m in methods:
        kw = method_params(None, a.family, m)
        for T in Ts:
            for s in test_seeds(a.family, nseeds):
                for r in range(rseeds):
                    jobs.append((a.family, s, 100 * s + r, m, kw, T))
    out = os.path.join(RESULTS, f"{a.stage}_{a.family}{a.tag}.jsonl")
    # Resume by default: skip jobs whose (instance, run seed, method, params, T) is already
    # in the output file, so rerunning a command never duplicates runs. --fresh overwrites.
    if a.fresh and os.path.exists(out):
        os.remove(out)
    done = set()
    if os.path.exists(out):
        for l in open(out):
            if l.strip():
                r = json.loads(l)
                done.add((r["inst_seed"], r["run_seed"], r["method"], json.dumps(r["params"], sort_keys=True), r["T"]))
    n_all = len(jobs)
    jobs = [j for j in jobs if (j[1], j[2], j[3], json.dumps(j[4], sort_keys=True), j[5]) not in done]
    print(f"{n_all - len(jobs)} of {n_all} jobs already in {out}, running {len(jobs)}", flush=True)
    if not jobs:
        return
    t0 = time.time()
    jobs.sort(key=lambda j: -j[5])          # longest jobs first for load balance
    with Pool(a.workers) as pool, open(out, "a") as fh:
        for i, res in enumerate(pool.imap_unordered(job, jobs)):
            fh.write(json.dumps(res) + "\n"); fh.flush()
            if (i + 1) % 20 == 0:
                print(f"{i+1}/{len(jobs)} done, {time.time()-t0:.0f}s", flush=True)
    print("finished", len(jobs), "jobs in", round(time.time() - t0), "s ->", out)


if __name__ == "__main__":
    main()
