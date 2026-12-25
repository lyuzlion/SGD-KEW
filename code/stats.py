"""Instance-level statistics for the paper table.

For random-instance families, runs are first averaged over seeds within an instance and the
bootstrap resamples instances (the same instances are used at every horizon, so one resample
is applied to all horizons). For single-instance families the bootstrap resamples seeds.
For Kink-shift the statistic is the largest mean over kink positions, and the bootstrap
resamples seeds within each position.
"""
from __future__ import annotations

import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(os.path.dirname(HERE), "results")
FIG = os.path.join(os.path.dirname(HERE), "paper", "figures")
ORDER = ["kewlin", "ucb", "ucbfine", "fkm"]
B = 2000


def fit(Ts, ys):
    Ts, ys = np.log(np.asarray(Ts, float)), np.log(np.maximum(np.asarray(ys, float), 1e-9))
    return float(np.polyfit(Ts, ys, 1)[0])


def cube(fam, m, tmin, path=None):
    """Array R[unit, seed, T] of regret/OPT, the list of T, unit = instance or position.
    Observations are indexed by (instance, run seed, horizon), so each seed coordinate is the
    same run seed at every horizon. Incomplete trajectories raise an error."""
    path = path or os.path.join(RESULTS, f"main_{fam}.jsonl")
    rows = [json.loads(l) for l in open(path) if l.strip()]
    rows = [r for r in rows if r["method"] == m and r["T"] >= tmin]
    if not rows:
        return None, None, None
    Ts = sorted({r["T"] for r in rows})
    d = {}
    for r in rows:
        key = (r["inst_seed"], r["run_seed"], r["T"])
        if key in d:
            raise ValueError(f"duplicate run {key} for {fam}/{m}")
        d[key] = r["regret"] / r["opt"]
    units = sorted({k[0] for k in d})
    seeds = {u: sorted({k[1] for k in d if k[0] == u}) for u in units}
    ns = {len(v) for v in seeds.values()}
    if len(ns) != 1:
        raise ValueError(f"unequal seed counts across instances for {fam}/{m}: {ns}")
    for u in units:
        for s in seeds[u]:
            for T in Ts:
                if (u, s, T) not in d:
                    raise ValueError(f"missing run {(u, s, T)} for {fam}/{m}")
    R = np.array([[[d[(u, s, T)] for T in Ts] for s in seeds[u]] for u in units])  # (unit, seed, T)
    times = collections.defaultdict(list)
    for r in rows:
        times[r["T"]].append(r["time"] / r["T"])
    return R, Ts, times


def stat(R, mode):
    if mode == "max":
        return R.mean(axis=1).max(axis=0)
    return R.mean(axis=(0, 1))


def summarize(fam, m, tmin=3000, path=None):
    R, Ts, times = cube(fam, m, tmin, path)
    if R is None:
        return None
    rng = np.random.default_rng(0)
    mode = "max" if fam in ("kinkshift", "lb") else "mean"
    U, S, _ = R.shape
    point = stat(R, mode)
    boots_final, boots_slope = [], []
    for _ in range(B):
        if mode == "max" or U == 1:
            idx = rng.integers(0, S, size=(U, S))
            Rb = np.take_along_axis(R, idx[:, :, None].repeat(R.shape[2], 2), axis=1)
        else:
            Rb = R[rng.integers(0, U, size=U)]
        s = stat(Rb, mode)
        boots_final.append(s[-1]); boots_slope.append(fit(Ts, s))
    lo, hi = np.percentile(boots_final, [2.5, 97.5])
    slo, shi = np.percentile(boots_slope, [2.5, 97.5])
    late = fit(Ts[-3:], point[-3:]) if len(Ts) >= 3 else float("nan")
    tper = 1e6 * float(np.mean(times[Ts[-1]]))       # microseconds per period at the largest T
    return dict(fam=fam, m=m, T=Ts[-1], reg=float(point[-1]), lo=float(lo), hi=float(hi),
                slope=fit(Ts, point), slo=float(slo), shi=float(shi), late=late, us=tper,
                units=U, seeds=S)


def table_tex(rows):
    names = {"kink": "Kink", "kinkshift": "Kink-shift", "kinkadv": "Kink-adv", "lb": "LB pair",
             "sparse": "Sparse", "roi": "ROI", "dense": "Dense"}
    head = ["KEW", "UCB", r"UCB$'$", "FKM"]
    cell = {(r["fam"], r["m"]): r for r in rows}
    out = [r"\setlength{\tabcolsep}{2.5pt}", r"\begin{tabular}{lcccc}", r"\toprule",
           "Family & " + " & ".join(head) + r" \\", r"\midrule"]
    for fam in names:
        if not any(k[0] == fam for k in cell):
            continue
        present = [cell[(fam, c)]["reg"] for c in ORDER if (fam, c) in cell]
        best = min(present)
        vals = []
        for c in ORDER:
            if (fam, c) not in cell:
                vals.append("--"); continue
            r = cell[(fam, c)]
            v = f"{r['reg']:.0f}"
            if r["reg"] == best:
                v = r"\textbf{" + v + "}"
            vals.append(f"{v} ({r['slope']:.2f})".replace("(0.", "(."))
        out.append(names[fam] + " & " + " & ".join(vals) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def detail_tex(rows):
    names = {"kink": "Kink", "kinkshift": "Kink-shift", "kinkadv": "Kink-adv", "lb": "LB pair",
             "sparse": "Sparse", "roi": "ROI", "dense": "Dense"}
    lab = {"kewlin": "KEW", "ucb": "UCB", "ucbfine": r"UCB$'$", "fkm": "FKM"}
    out = [r"\begin{tabular}{llrrcccrr}", r"\toprule",
           r"Family & Method & $T$ & Regret & 95\% interval & Slope & 95\% interval & Last 3 & $\mu$s \\", r"\midrule"]
    for fam in names:
        for c in ORDER:
            r = next((x for x in rows if x["fam"] == fam and x["m"] == c), None)
            if r is None:
                continue
            out.append(f"{names[fam]} & {lab[c]} & {r['T']:.0e} & {r['reg']:.0f} & [{r['lo']:.0f}, {r['hi']:.0f}] & "
                       f"{r['slope']:.2f} & [{r['slo']:.2f}, {r['shi']:.2f}] & {r['late']:.2f} & {r['us']:.0f} \\\\".replace("e+0", "e"))
        out.append(r"\midrule")
    out[-1] = r"\bottomrule"
    out.append(r"\end{tabular}")
    return "\n".join(out)


if __name__ == "__main__":
    fams = sys.argv[1:] or ["kink", "kinkshift", "kinkadv", "lb", "sparse", "roi", "dense"]
    rows = []
    for fam in fams:
        if not os.path.exists(os.path.join(RESULTS, f"main_{fam}.jsonl")):
            continue
        for m in ORDER:
            r = summarize(fam, m)
            if r:
                rows.append(r)
                print("%-9s %-8s T=%-8d reg %8.1f [%8.1f, %8.1f] slope %.2f [%.2f, %.2f] last3 %.2f  %.0f us/period  units %d seeds %d"
                      % (fam, m, r["T"], r["reg"], r["lo"], r["hi"], r["slope"], r["slo"], r["shi"], r["late"], r["us"], r["units"], r["seeds"]))
    os.makedirs(FIG, exist_ok=True)
    main_rows = [r for r in rows if r["fam"] in ("kink", "kinkshift", "kinkadv", "lb", "sparse", "roi", "dense")]
    open(os.path.join(FIG, "table.tex"), "w").write(table_tex(main_rows))
    open(os.path.join(FIG, "table_detail.tex"), "w").write(detail_tex(rows))
    json.dump(rows, open(os.path.join(RESULTS, "stats.json"), "w"), indent=1)
