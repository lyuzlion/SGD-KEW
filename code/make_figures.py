"""Figures for the paper from results/main_*.jsonl."""
from __future__ import annotations

import collections
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stats  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "paper", "figures")

# validated categorical slots 1-4 (dataviz reference palette, light mode)
STYLE = {
    "kewlin":  dict(label="SGD-KEW (ours)", color="#2a78d6", marker="o", ls="-"),
    "ucb":     dict(label="SGD-UCB", color="#eb6834", marker="s", ls="-"),
    "ucbfine": dict(label=r"SGD-UCB, grid $T^{-1/2}$", color="#1baf7a", marker="^", ls="--"),
    "fkm":     dict(label="SGD-FKM", color="#eda100", marker="D", ls=":"),
}
ORDER = ["kewlin", "ucb", "ucbfine", "fkm"]
TITLES = {"kink": "Kink", "sparse": "Sparse", "roi": "ROI-binding", "dense": "Dense"}
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"


def load(fam, agg="mean", tmin=0):
    path = os.path.join(RESULTS, f"main_{fam}.jsonl")
    rows = [json.loads(l) for l in open(path) if l.strip()]
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    if agg == "max":
        # worst instance: mean over seeds for each instance, then the max over instances
        per = collections.defaultdict(list)
        for r in rows:
            if r["T"] >= tmin:
                per[(r["method"], r["T"], r["inst_seed"])].append(r["regret"] / r["opt"])
        for (m, T, s), v in per.items():
            by[m][T].append(float(np.mean(v)))
        return by
    for r in rows:
        if r["T"] >= tmin:
            by[r["method"]][r["T"]].append(r["regret"] / r["opt"])
    return by


PANELS = [("kinkadv", "Kink-adv", "mean"), ("lb", "LB pair", "max"),
          ("sparse", "Sparse", "mean"), ("roi", "ROI", "mean"), ("dense", "Dense", "mean")]


def setup():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5,
        "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.5,
        "axes.edgecolor": "#c3c2b7", "axes.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": INK, "ytick.labelcolor": INK, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def regret_figure(panels=PANELS):
    setup()
    panels = [p for p in panels if os.path.exists(os.path.join(RESULTS, f"main_{p[0]}.jsonl"))]
    fig, axes = plt.subplots(1, len(panels), figsize=(7.35, 2.12), squeeze=False)
    axes = list(axes[0])
    for ax in axes[len(panels):]:
        ax.set_visible(False)
    for ax, (fam, title, agg) in zip(axes, panels):
        by = load(fam, agg=agg, tmin=3000 if fam in ("sparse", "dense", "roi") else 1000)
        for m in ORDER:
            if m not in by:
                continue
            R, Ts, _ = stats.cube(fam, m, 3000 if fam in ("sparse", "dense", "roi") else 1000)
            Ts = np.array(Ts)
            mode = "max" if agg == "max" else "mean"
            mean = stats.stat(R, mode)
            rng = np.random.default_rng(1)
            U, S, _ = R.shape
            bs = []
            for _ in range(stats.B):
                if mode == "max" or U == 1:
                    idx = rng.integers(0, S, size=(U, S))
                    Rb = np.take_along_axis(R, idx[:, :, None].repeat(R.shape[2], 2), axis=1)
                else:
                    Rb = R[rng.integers(0, U, size=U)]
                bs.append(stats.stat(Rb, mode))
            lo, hi = np.percentile(np.array(bs), [2.5, 97.5], axis=0)
            st = STYLE[m]
            ax.fill_between(Ts, np.maximum(lo, 1e-9), hi, color=st["color"], alpha=0.15, lw=0)
            ax.plot(Ts, mean, color=st["color"], ls=st["ls"], lw=1.4, marker=st["marker"], ms=3.2,
                    mec="white", mew=0.5, label=st["label"])
        # reference slopes anchored at the left end, below all curves
        T0, T1 = min(min(d) for d in by.values()), max(max(d) for d in by.values())
        lows = [min(np.mean(v) for v in d.values()) for d in by.values()]
        y0 = min(lows) * 0.25
        for sl, txt in [(0.5, r"$T^{1/2}$"), (2 / 3, r"$T^{2/3}$")]:
            ax.plot([T0, T1], [y0, y0 * (T1 / T0) ** sl], color=MUTED, lw=0.7, ls=(0, (2, 2)), zorder=0)
            ax.text(T1, y0 * (T1 / T0) ** sl, " " + txt, color=MUTED, fontsize=6.5, va="center", ha="left")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(title, color=INK)
        ax.set_xlabel(r"horizon $T$")
        ax.grid(True, which="major", color=GRID, lw=0.4)
        ax.tick_params(length=2, width=0.5)
        ax.set_xlim(T0 * 0.8, T1 * (4.2 if fam in ("kinkadv","lb") else 3.0))
        ax.set_xticks([10**k for k in range(3,7) if T0<=10**k<=T1])
    axes[0].set_ylabel(r"regret / OPT")
    seen = {}
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(ll, hh)
    order = [STYLE[m]["label"] for m in ORDER if STYLE[m]["label"] in seen]
    h, l = [seen[x] for x in order], order
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.04),
               handlelength=2.2, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.6)
    os.makedirs(FIG, exist_ok=True)
    out = os.path.join(FIG, "regret.pdf")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    print("wrote", out)


def slope(Ts, ys):
    Ts, ys = np.asarray(Ts, float), np.asarray(ys, float)
    ok = ys > 0
    return float(np.polyfit(np.log(Ts[ok]), np.log(ys[ok]), 1)[0])


def table(fams=("kink", "kinkshift", "sparse", "roi", "dense"), tmin=3000):
    """LaTeX rows: regret/OPT at the largest T (mean +- s.e.), slope fitted on T >= tmin,
    and the number of runs that violate a constraint."""
    rows = []
    for fam in fams:
        path = os.path.join(RESULTS, f"main_{fam}.jsonl")
        if not os.path.exists(path):
            continue
        raw = [json.loads(l) for l in open(path) if l.strip()]
        by_m = load(fam, agg="max" if fam == "kinkshift" else "mean")
        for m in ORDER:
            rs = [r for r in raw if r["method"] == m]
            if not rs:
                continue
            by = by_m[m]
            Ts = sorted(t for t in by if t >= tmin)
            if fam == "kinkshift":
                ys = [np.max(by[t]) for t in Ts]      # worst case over kink positions
            else:
                ys = [np.mean(by[t]) for t in Ts]
            Tm = Ts[-1]
            viol = sum(1 for r in rs if r["roi_balance"] < -1e-9 or r["spend"] > r["budget_total"] + 1e-9)
            mean = ys[-1]
            se = np.std(by[Tm]) / np.sqrt(len(by[Tm]))
            rows.append((fam, m, Tm, mean, se, slope(Ts, ys), viol, len(rs)))
    return rows


def table_tex(rows):
    names = {"kink": "Kink", "kinkshift": "Kink-shift", "sparse": "Sparse", "roi": "ROI", "dense": "Dense"}
    cols = ["kewlin", "ucb", "ucbfine", "fkm"]
    head = ["KEW", "UCB", r"UCB$'$", "FKM"]
    cell = {(r[0], r[1]): r for r in rows}
    lines = [r"\setlength{\tabcolsep}{2.5pt}", r"\begin{tabular}{lcccc}", r"\toprule",
             "Family & " + " & ".join(head) + r" \\", r"\midrule"]
    for fam in ["kink", "kinkshift", "sparse", "roi", "dense"]:
        if not any(k[0] == fam for k in cell):
            continue
        vals = []
        best = min(cell[(fam, c)][3] for c in cols if (fam, c) in cell)
        for c in cols:
            if (fam, c) not in cell:
                vals.append("--"); continue
            r = cell[(fam, c)]
            v = f"{r[3]:.0f}"
            if r[3] == best:
                v = r"\textbf{" + v + "}"
            vals.append(f"{v} ({r[5]:.2f})".replace("(0.", "(."))
        lines.append(names[fam] + " & " + " & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


if __name__ == "__main__":
    regret_figure()
