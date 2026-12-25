"""Appendix tables: runs with the dual parameters of Theorem 3.1, and the ablation of the
exact smoothing of the known loss part."""
import collections
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "paper", "figures")
NAMES = {"kink": "Kink", "sparse": "Sparse", "roi": "ROI", "dense": "Dense"}
LAB = {"kewth": r"KEW, $\nu$ of \cref{thm:upper}", "kewlin": r"KEW, tuned $\nu$", "ucbth": "UCB, $c_\\delta=c_b=1$"}


def load(path):
    d = collections.defaultdict(list)
    for l in open(path):
        r = json.loads(l)
        d[(r["method"], r["T"])].append(r)
    return d


def fit(Ts, ys):
    return float(np.polyfit(np.log(Ts), np.log(ys), 1)[0])


def theory_table():
    out = [r"\begin{tabular}{llrrrccc}", r"\toprule",
           r"Family & Method & Cap $\bar\lambda$ & $T=10^4$ & $T=10^5$ & Slope & Stop & At cap \\", r"\midrule"]
    for fam in ["kink", "sparse", "roi", "dense"]:
        d = load(os.path.join(RES, f"main_{fam}_theory.jsonl"))
        for m in ["kewth", "kewlin", "ucbth"]:
            Ts = sorted(T for (mm, T) in d if mm == m)
            if not Ts:
                continue
            reg = {T: np.mean([r["regret"] / r["opt"] for r in d[(m, T)]]) for T in Ts}
            big = 100000
            stop = np.mean([r["stopped_at"] / big for r in d[(m, big)]])
            cap = np.mean([r["cap_frac"] for r in d[(m, big)]])
            capv = np.mean([r["dual_cap"] for r in d[(m, big)]])
            caps = f"{capv:.1f}" if capv < 100 else f"{capv:.0f}"
            sl = fit([T for T in Ts if T >= 3000], [reg[T] for T in Ts if T >= 3000]) if len([T for T in Ts if T >= 3000]) >= 2 else float("nan")
            out.append(f"{NAMES[fam]} & {LAB[m]} & {caps} & {reg.get(10000, float('nan')):.0f} & {reg[big]:.0f} & "
                       f"{sl:.2f} & {stop:.2f} & {cap:.2f} \\\\")
        out.append(r"\midrule")
    out[-1] = r"\bottomrule"
    out.append(r"\end{tabular}")
    return "\n".join(out).replace("nan", "--")


def ablation_table():
    """Paired comparison on the same instances and run seeds (same random streams):
    kewlin = estimate (6), kewiw = same normalized loss, whole loss importance weighted,
    kewbase = whole loss shifted by omega and importance weighted (Lattimore's form)."""
    out = [r"\begin{tabular}{llrrr}", r"\toprule",
           r"Family & Estimate & $T=10^4$ & $T=10^5$ & Slope \\", r"\midrule"]
    labels = [("kewlin", r"\eqref{eq:estimate}, known part smoothed"),
              ("kewiw", "same loss, all importance weighted"),
              ("kewbase", "shifted baseline, all weighted")]
    for fam in ["kink", "sparse"]:
        p = os.path.join(RES, f"main_{fam}_ablation2.jsonl")
        if not os.path.exists(p):
            continue
        abl = [json.loads(l) for l in open(p)]
        keys = {(r["inst_seed"], r["run_seed"]) for r in abl}
        main = [json.loads(l) for l in open(os.path.join(RES, f"main_{fam}.jsonl"))]
        allr = abl + [r for r in main if r["method"] == "kewlin" and (r["inst_seed"], r["run_seed"]) in keys]
        # fit every estimate on the horizons that all of them share
        common = None
        for m, _ in labels:
            Tm = {r["T"] for r in allr if r["method"] == m and r["T"] >= 3000}
            if Tm:
                common = Tm if common is None else common & Tm
        Ts = sorted(common)
        for m, lab in labels:
            rs = [r for r in allr if r["method"] == m]
            if not rs:
                continue
            reg = {T: np.mean([r["regret"] / r["opt"] for r in rs if r["T"] == T]) for T in Ts}
            out.append(f"{NAMES[fam]} & {lab} & {reg[10000]:.0f} & {reg[100000]:.0f} & {fit(Ts, [reg[T] for T in Ts]):.2f} \\\\")
        out.append(r"\midrule")
    out[-1] = r"\bottomrule"
    out.append(r"\end{tabular}")
    return "\n".join(out)


if __name__ == "__main__":
    t = theory_table(); print(t)
    open(os.path.join(FIG, "table_theory.tex"), "w").write(t)
    a = ablation_table(); print(a)
    open(os.path.join(FIG, "table_ablation.tex"), "w").write(a)
