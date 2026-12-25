"""Numerical checks of the lower-bound construction (Theorem 2, Lemma B) and of
Proposition 3. Pure checks, no learning."""
import sys
import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from instances import kink_instance  # noqa: E402


def check_theorem2(T):
    eps = 1 / (4 * np.sqrt(T)); h = 1 / 8; delta = 8 * eps * h / 3
    out = {}
    for theta in (-1, 1):
        # P(z = a) = 1/2 + theta * eps, realization a has middle ratio c + h
        inst = kink_instance(eps=eps, h=h, delta=delta)
        ch = inst.channels[0]
        if theta == -1:   # swap probabilities
            ch.probs = ch.probs[::-1].copy(); ch.cdf = np.cumsum(ch.probs); ch.build_expected()
        o = inst.optimum()
        k = 1.0 if theta == -1 else 1.0 + delta
        p = 3 / 8 if theta == -1 else 3 / 20
        lam = p / (1 - p)
        bs = np.linspace(0, 2, 200001)
        V = ch.expected(bs)
        G = o["opt"] - (V + lam * (V - bs))
        ratio = G / np.maximum(np.abs(bs - k), 1e-12)
        slope = 1 / 5 if theta == -1 else 1 / 10
        out[theta] = dict(opt=o["opt"], bstar=o["Bstar"], k=k, minG=G.min(),
                          min_ratio=ratio[np.abs(bs - k) > 1e-6].min(), claimed=slope,
                          assumptions=inst.check_assumptions())
    kl = 2 * eps * np.log((1 + 2 * eps) / (1 - 2 * eps))
    return out, kl, 16 * eps ** 2


def check_prop3(delta):
    i = int(np.ceil(0.5 / delta - 0.5)); k = (i + 0.5) * delta
    inst = kink_instance(eps=0.0, a=k / 2, delta=0.25)
    ch = inst.channels[0]; o = inst.optimum()
    grid = np.arange(0, 2 + 1e-12, delta)
    V = ch.expected(grid)
    lam = 3 / 5
    G = o["opt"] - (V + lam * (V - grid))
    return dict(k=k, opt=o["opt"], bstar=o["Bstar"], min_gap_on_grid=G.min(), claimed=delta / 10)


def check_theorem_many(M=5, T=10 ** 4, seed=0):
    """Theorem 4.3: OPT by water-filling equals the claimed profile, and the gap of each
    test channel at price 1/2 is at least (eps/2)|b - b*|."""
    from instances import make_channel, Instance
    eps = 1 / (4 * np.sqrt(T))
    rng = np.random.default_rng(seed)
    theta = rng.choice([-1, 1], size=M)
    chans = []
    for j in range(M):
        c = np.array([[1.0, 0.5, 0.5]] * 2); r = np.array([[2.0, 0.75, 0.1], [2.0, 0.25, 0.1]])
        chans.append(make_channel(r * c, c, np.array([0.5 + theta[j] * eps, 0.5 - theta[j] * eps])))
    for j in range(M):
        c = np.full((2, 3), 2 / 3); r = np.full((2, 3), 0.5)
        chans.append(make_channel(r * c, c, np.array([0.5, 0.5])))
    inst = Instance(chans, rho=9 * M / 4, R=2.0, gamma=0.25)
    o = inst.optimum()
    bstar = np.where(theta > 0, 1.5, 1.0)
    claimed = sum(chans[j].expected(bstar[j]) for j in range(M)) + 0.5 * (inst.rho - bstar.sum())
    bs = np.linspace(0, 2, 40001)
    ratio = np.inf
    for j in range(M):
        V = chans[j].expected(bs)
        D = (chans[j].expected(bstar[j]) - 0.5 * bstar[j]) - (V - 0.5 * bs)
        mask = np.abs(bs - bstar[j]) > 1e-6
        ratio = min(ratio, (D[mask] / np.abs(bs[mask] - bstar[j])).min())
    return dict(opt=o["opt"], claimed=claimed, min_gap_slope=ratio, eps_half=eps / 2,
                assumptions=inst.check_assumptions(), vbar=inst.vmax())


if __name__ == "__main__":
    print("many channels", check_theorem_many())
    for T in [10 ** 3, 10 ** 5]:
        out, kl, klb = check_theorem2(T)
        print("T", T, "KL per obs", kl, "<= 16 eps^2 =", klb)
        for th, d in out.items():
            print("  theta", th, d)
    for d in [0.1, 0.05, 0.01]:
        print("prop3", check_prop3(d))
