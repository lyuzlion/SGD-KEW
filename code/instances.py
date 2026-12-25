"""Problem instances for multi-channel autobidding (model of Deng et al., 2023).

Each channel j has m auctions. A realization z = (v, d) of values and costs is drawn
from a finite support with probabilities p. Given a per-channel budget b, the channel
solves the fractional knapsack  max v^T x  s.t.  d^T x <= b, x in [0,1]^m,  so the
realized conversion V_j(b; z) is concave and piecewise linear in b.

For every channel we store sorted ratios and cumulative costs/values for O(m) evaluation
of V_j(b; z), and the exact expected conversion V_j(b) = E[V_j(b; z)] as breakpoints and
values (exact piecewise-linear interpolation). The benchmark OPT is the best fixed per-channel
budget profile (CH-OPT of Deng et al.), computed exactly by water-filling over all linear
pieces. It can be smaller than Deng et al.'s GL-OPT, see Appendix A.6 of the paper.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Channel:
    ratios: np.ndarray    # (f, m) value-to-cost ratios, decreasing along axis 1
    cumcost: np.ndarray   # (f, m+1) cumulative costs, cumcost[:, 0] = 0
    cumval: np.ndarray    # (f, m+1) cumulative values
    probs: np.ndarray     # (f,)
    cdf: np.ndarray       # (f,)
    bps: np.ndarray = field(default=None)   # breakpoints of expected V
    vals: np.ndarray = field(default=None)  # expected V at breakpoints

    @property
    def f(self) -> int:
        return self.ratios.shape[0]

    @property
    def m(self) -> int:
        return self.ratios.shape[1]

    def realized(self, b, z) -> np.ndarray:
        """Realized conversion V(b; z). Arrays b and z must have the same shape."""
        b = np.asarray(b, dtype=float)
        z = np.asarray(z)
        cc = self.cumcost[z]
        cv = self.cumval[z]
        k = (cc <= b[..., None]).sum(axis=-1) - 1          # in 0..m
        k = np.clip(k, 0, self.m)
        base_c = np.take_along_axis(cc, k[..., None], -1)[..., 0]
        base_v = np.take_along_axis(cv, k[..., None], -1)[..., 0]
        rpad = np.concatenate([self.ratios[z], np.zeros(z.shape + (1,))], axis=-1)
        r = np.take_along_axis(rpad, k[..., None], -1)[..., 0]
        return base_v + r * (b - base_c)

    def build_expected(self) -> None:
        """Exact expected conversion function by sweeping slope changes."""
        f, m = self.f, self.m
        p = self.probs
        slope0 = float(p @ self.ratios[:, 0])
        rpad = np.concatenate([self.ratios, np.zeros((f, 1))], axis=1)
        drops = p[:, None] * (rpad[:, :-1] - rpad[:, 1:])   # (f, m) slope drop at cumcost[:,1:]
        loc = self.cumcost[:, 1:].ravel()
        drop = drops.ravel()
        order = np.argsort(loc, kind="stable")
        loc, drop = loc[order], drop[order]
        uloc, inv = np.unique(loc, return_inverse=True)
        udrop = np.bincount(inv, weights=drop)
        bps = np.concatenate([[0.0], uloc])
        slopes = slope0 - np.concatenate([[0.0], np.cumsum(udrop)])  # slope on [bps[i], bps[i+1]]
        vals = np.concatenate([[0.0], np.cumsum(slopes[:-1] * np.diff(bps))])
        self.bps, self.vals = bps, vals
        self._slopes = slopes

    def expected(self, b) -> np.ndarray:
        return np.interp(np.asarray(b, dtype=float), self.bps, self.vals)

    def pieces(self, cap: float) -> tuple[np.ndarray, np.ndarray]:
        """(lengths, slopes) of the linear pieces of V on [0, cap]."""
        right = np.minimum(np.concatenate([self.bps[1:], [np.inf]]), cap)
        left = self.bps
        lens = np.maximum(right - left, 0.0)
        keep = lens > 1e-14
        return lens[keep], self._slopes[keep]

    def sample(self, rng: np.random.Generator) -> int:
        return int(np.searchsorted(self.cdf, rng.random(), side="right").clip(0, self.f - 1))


def make_channel(values: np.ndarray, costs: np.ndarray, probs: np.ndarray) -> Channel:
    ratio = values / costs
    order = np.argsort(-ratio, axis=1, kind="stable")
    v = np.take_along_axis(values, order, 1)
    d = np.take_along_axis(costs, order, 1)
    r = np.take_along_axis(ratio, order, 1)
    f = values.shape[0]
    cumcost = np.concatenate([np.zeros((f, 1)), np.cumsum(d, 1)], 1)
    cumval = np.concatenate([np.zeros((f, 1)), np.cumsum(v, 1)], 1)
    probs = probs / probs.sum()
    ch = Channel(r, cumcost, cumval, probs, np.cumsum(probs))
    ch.build_expected()
    return ch


@dataclass
class Instance:
    channels: list
    rho: float      # total budget per period
    R: float        # per-channel budget cap
    gamma: float    # target ROI
    name: str = ""

    @property
    def M(self) -> int:
        return len(self.channels)

    def vmax(self) -> float:
        return max(float(np.max(ch.realized(np.full(ch.f, self.R), np.arange(ch.f))))
                   for ch in self.channels)

    def lipschitz(self) -> float:
        return max(float(ch.ratios[:, 0].max()) for ch in self.channels)

    def check_assumptions(self) -> dict:
        """Capped form of Deng et al. Assumption 4.1 (budget binding on [0, R], which is their
        assumption only when R = rho) and Assumption 4.2 (some ratio > gamma in every realization)."""
        a41 = all(float(ch.cumcost[:, -1].min()) >= self.R for ch in self.channels)
        a42 = all(float(ch.ratios[:, 0].min()) > self.gamma for ch in self.channels)
        return {"budget_binding": a41, "strict_roi": a42}

    def safe_budget(self) -> tuple[float, float]:
        """Safe budget b_s and realized ROI margin beta: for b <= b_s every realization
        buys a fraction of its best auction, so V(b_s; z) >= (gamma + beta) b_s."""
        b = min(float(ch.cumcost[:, 1].min()) for ch in self.channels)
        beta = min(float(ch.ratios[:, 0].min()) for ch in self.channels) - self.gamma
        return b, beta

    def optimum(self) -> dict:
        L, S, J = [], [], []
        for j, ch in enumerate(self.channels):
            l, s = ch.pieces(self.R)
            L.append(l); S.append(s); J.append(np.full(len(l), j))
        L = np.concatenate(L); S = np.concatenate(S); J = np.concatenate(J)
        order = np.argsort(-S, kind="stable")
        L, S, J = L[order], S[order], J[order]
        cumB = np.concatenate([[0.0], np.cumsum(L)])
        cumF = np.concatenate([[0.0], np.cumsum(L * S)])
        slack = cumF - self.gamma * cumB
        Bbar = cumB[-1]
        neg = np.where(slack < -1e-12)[0]
        if len(neg) > 0:
            k = neg[0]
            Bbar = cumB[k - 1] + slack[k - 1] / (self.gamma - S[k - 1])
        Bstar = min(self.rho, Bbar)
        take = np.clip(Bstar - cumB[:-1], 0.0, L)
        alloc = np.bincount(J, weights=take, minlength=self.M)
        value = float(take @ S)
        last = np.where(take > 1e-15)[0]
        price = float(S[last[-1]]) if len(last) else 0.0
        return {"opt": value, "alloc": alloc, "Bstar": float(Bstar), "Bbar": float(Bbar),
                "binding": "budget" if self.rho <= Bbar else "roi", "price": price}

    def expected_total(self, b: np.ndarray) -> float:
        return float(sum(ch.expected(b[j]) for j, ch in enumerate(self.channels)))


def deng_instance(seed: int, M: int = 10, m: int = 100, f: int = 1000,
                  rho: float = 10.0, gamma: float = 1.3) -> Instance:
    """Synthetic instance in the style of Deng et al. (2023), Section 6: channels
    1..M/2 draw values from U[0,1] ("non-lucrative"), channels M/2+1..M from U[0,2]
    ("lucrative"), costs from U[0,1], and a uniformly random distribution over f
    realizations of the m value-cost pairs."""
    rng = np.random.default_rng(seed)
    chans = []
    for j in range(M):
        hi = 1.0 if j < M // 2 else 2.0
        values = rng.uniform(0.0, hi, size=(f, m)) + 1e-6
        costs = rng.uniform(0.0, 1.0, size=(f, m)) + 1e-3
        probs = rng.dirichlet(np.ones(f))
        chans.append(make_channel(values, costs, probs))
    return Instance(chans, rho=rho, R=rho, gamma=gamma, name=f"deng-seed{seed}")


def lognormal_instance(seed: int, M: int = 10, m: int = 100, f: int = 200,
                       rho: float = 30.0, gamma: float = 1.5, R: float = 10.0,
                       sigma: float = 0.6) -> Instance:
    """Instance with value-to-cost ratios r = a_j * exp(N(0, sigma^2)) around a
    channel-specific level a_j in [0.8, 2.2] and costs in U[0.05, 1]. With a large
    total budget the global ROI constraint binds."""
    rng = np.random.default_rng(seed)
    levels = np.linspace(0.8, 2.2, M)
    rng.shuffle(levels)
    chans = []
    for j in range(M):
        costs = rng.uniform(0.05, 1.0, size=(f, m))
        ratios = levels[j] * np.exp(sigma * rng.standard_normal(size=(f, m)))
        probs = rng.dirichlet(np.ones(f))
        chans.append(make_channel(ratios * costs, costs, probs))
    return Instance(chans, rho=rho, R=R, gamma=gamma, name=f"lognormal-seed{seed}")


def roi_instance(seed: int, M: int = 10, m: int = 100, f: int = 200,
                 rho: float = 200.0, gamma: float = 1.5, R: float = 40.0,
                 sigma: float = 0.5, lo: float = 0.6, hi: float = 1.3) -> Instance:
    """Instance where the global ROI constraint binds at an interior allocation.
    Every realization contains one premium auction (small cost, ratio >= 1.5 gamma),
    which gives Assumption 4.2 and a safe budget. The other m-1 auctions have ratios
    level_j * exp(N(0, sigma^2)) with channel levels in [lo, hi] * gamma."""
    rng = np.random.default_rng(seed)
    levels = gamma * np.linspace(lo, hi, M)
    rng.shuffle(levels)
    chans = []
    for j in range(M):
        costs = rng.uniform(0.05, 1.0, size=(f, m))
        ratios = levels[j] * np.exp(sigma * rng.standard_normal(size=(f, m)))
        costs[:, 0] = rng.uniform(0.05, 0.1, size=f)
        ratios[:, 0] = gamma * rng.uniform(1.5, 2.0, size=f)
        probs = rng.dirichlet(np.ones(f))
        chans.append(make_channel(ratios * costs, costs, probs))
    return Instance(chans, rho=rho, R=R, gamma=gamma, name=f"roi-seed{seed}")


def sparse_instance(seed: int, M: int = 10, m: int = 5, f: int = 3, rho: float = 8.0,
                    gamma: float = 1.0, R: float = 2.5) -> Instance:
    """Few auctions and few realizations per channel, so V_j has a handful of large
    kinks. Costs in U[0.5, 1.5] keep the total cost of a realization above R (A1).
    Ratios are drawn from U[0.3, 3] with one premium auction of ratio >= 1.5 gamma."""
    rng = np.random.default_rng(seed)
    chans = []
    for j in range(M):
        costs = rng.uniform(0.5, 1.5, size=(f, m))
        ratios = rng.uniform(0.3, 3.0, size=(f, m))
        ratios[:, 0] = gamma * rng.uniform(1.5, 3.0, size=f)
        probs = rng.dirichlet(np.ones(f))
        chans.append(make_channel(ratios * costs, costs, probs))
    return Instance(chans, rho=rho, R=R, gamma=gamma, name=f"sparse-seed{seed}")


def mscale_instance(seed: int, M: int, eps: float = 0.05) -> Instance:
    """Instance of the many-channel lower bound (gamma = 1/4, R = 2, rho = 9M/4) with
    M test channels and M reference channels, theta drawn at random from the seed."""
    rng = np.random.default_rng(seed)
    theta = rng.choice([-1.0, 1.0], size=M)
    chans = []
    for j in range(M):
        costs = np.array([[1.0, 0.5, 0.5], [1.0, 0.5, 0.5]])
        ratios = np.array([[2.0, 0.75, 0.1], [2.0, 0.25, 0.1]])
        chans.append(make_channel(ratios * costs, costs, np.array([0.5 + theta[j] * eps, 0.5 - theta[j] * eps])))
    for j in range(M):
        costs = np.full((2, 3), 2.0 / 3.0)
        ratios = np.full((2, 3), 0.5)
        chans.append(make_channel(ratios * costs, costs, np.array([0.5, 0.5])))
    return Instance(chans, rho=9.0 * M / 4.0, R=2.0, gamma=0.25, name=f"mscale-M{M}-seed{seed}")


def lb_instance(T: int, theta: int) -> Instance:
    """The two instances of Theorem 4.2 with eps = 1/(4 sqrt T)."""
    eps = 1.0 / (4.0 * np.sqrt(T))
    inst = kink_instance(eps=eps, h=0.125)
    if theta < 0:
        ch = inst.channels[0]
        ch.probs = ch.probs[::-1].copy()
        ch.cdf = np.cumsum(ch.probs)
        ch.build_expected()
    inst.name = f"lb-T{T}-theta{theta}"
    return inst


def kink_adv_instance(T: int, delta_c: float = 1.0, R: float = 2.0) -> Instance:
    """Proposition 2.3 instance with the kink midway between two points of the SGD-UCB
    grid of width delta_c * R * T^(-1/3), chosen closest to 3/4."""
    d = delta_c * R * T ** (-1.0 / 3.0)
    i = int(np.round(0.75 / d - 0.5))
    k = (i + 0.5) * d
    while k < 0.5:
        k += d
    while k > 1.0:
        k -= d
    return kink_instance(eps=0.0, a=k / 2.0, delta=0.25)


def kink_instance(eps: float = 0.0, h: float = 0.125, delta: float | None = None,
                  rho: float = 2.0, a: float = 0.5) -> Instance:
    """Single-channel instance from the lower bound (gamma = 1). Two realizations with
    probabilities 1/2 + eps and 1/2 - eps share all auctions except the second one.
    The ROI constraint binds exactly at a kink of the expected conversion function.
    With a = 0.5 this is the construction of Theorem 2. Other values of a move the
    kink to k = a (1.5 - 0.5) / (1 - 0.5) = 2a (used with eps = 0 in experiments so that
    the kink is not on a uniform grid)."""
    c = 0.5 + 2 * eps * h
    if delta is None:
        delta = 8 * eps * h / 3 if eps > 0 else 0.05
    k = 2 * a          # root of V(b) = b on the second piece when its slope is 1/2
    def realization(s1: float):
        costs = np.array([a, k - a, delta, rho - k - delta])
        slopes = np.array([1.5, s1, 0.25, 0.05])
        return costs * slopes, costs
    va, da = realization(c + h)
    vb, db = realization(c - h)
    ch = make_channel(np.stack([va, vb]), np.stack([da, db]), np.array([0.5 + eps, 0.5 - eps]))
    return Instance([ch], rho=rho, R=rho, gamma=1.0, name=f"kink-a{a:.4f}-eps{eps}")
