"""Summaries and figures from results/*.jsonl."""
from __future__ import annotations

import argparse
import collections
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(os.path.dirname(HERE), "results")


def load(path):
    with open(path) as fh:
        return [json.loads(l) for l in fh if l.strip()]


def key_params(p):
    return json.dumps(p, sort_keys=True)


ALIAS = {"kewbasex": "kewbase", "kewlinlow": "kewlin"}


def tune_summary(family):
    rows = load(os.path.join(RESULTS, f"tune_{family}.jsonl"))
    agg = collections.defaultdict(list)
    for r in rows:
        # tuning aliases: extra grids of the same method are merged before selection
        m = ALIAS.get(r["method"], r["method"])
        agg[(m, key_params(r["params"]))].append(r["regret"] / (r["T"] * r["opt"]))
    best = {}
    for (m, p), v in sorted(agg.items()):
        mv = float(np.mean(v))
        if m not in best or mv < best[m][1]:
            best[m] = (json.loads(p), mv)
    return agg, best


def fit_slope(Ts, regs):
    Ts = np.asarray(Ts, float); regs = np.asarray(regs, float)
    ok = regs > 0
    if ok.sum() < 2:
        return float("nan")
    return float(np.polyfit(np.log(Ts[ok]), np.log(regs[ok]), 1)[0])


def main_summary(family):
    rows = load(os.path.join(RESULTS, f"main_{family}.jsonl"))
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    viol = collections.defaultdict(int)
    for r in rows:
        by[r["method"]][r["T"]].append(r["regret"] / r["opt"])   # regret in units of one period's OPT
        if r["roi_balance"] < -1e-9 or r["spend"] > r["budget_total"] + 1e-9:
            viol[r["method"]] += 1
    out = {}
    for m, d in by.items():
        Ts = sorted(d)
        mean = [float(np.mean(d[T])) for T in Ts]
        se = [float(np.std(d[T]) / np.sqrt(len(d[T]))) for T in Ts]
        out[m] = {"T": Ts, "mean": mean, "se": se, "n": [len(d[T]) for T in Ts],
                  "slope_all": fit_slope(Ts, mean),
                  "slope_tail": fit_slope(Ts[-4:], mean[-4:]),
                  "violations": viol[m]}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tune", "main"], required=True)
    ap.add_argument("--families", default="dense,roi,sparse,kink")
    a = ap.parse_args()
    fams = a.families.split(",")
    if a.stage == "tune":
        raise SystemExit("this repository does not include a parameter search")
    else:
        allres = {}
        for f in fams:
            s = main_summary(f)
            allres[f] = s
            print(f"== {f}")
            for m, d in s.items():
                print(f"  {m:8s} slope(all)={d['slope_all']:.3f} slope(last4)={d['slope_tail']:.3f} viol={d['violations']}",
                      " ".join(f"T={T}:{v:.1f}" for T, v in zip(d["T"], d["mean"])))
        json.dump(allres, open(os.path.join(RESULTS, "summary_main.json"), "w"), indent=1)
