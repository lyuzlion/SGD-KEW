"""Online algorithms for multi-channel budget allocation under bandit feedback.

All algorithms share the dual update and the safe stopping rule of SGD-UCB
(Deng et al., 2023, Algorithm 1). They differ in how each channel picks its budget
given the current dual variables (lambda_t, mu_t):

* SGD-UCB  (Deng et al.): UCB over a uniform grid with width delta ~ T^{-1/3}.
* SGD-KEW  (ours): kernel exponential weights over a grid with width ~ T^{-1/2}
  (Lattimore, 2026, Algorithm 8.2), run on the per-channel Lagrangian loss.
* SGD-FKM  (baseline): one-point gradient ascent (Flaxman et al., 2005), the primal
  step used by the BOCO method of Liang et al. (2023), without the expert layer.
"""
from __future__ import annotations

import numpy as np


class PrimalBase:
    def __init__(self, M: int, R: float, T: int, rng: np.random.Generator):
        self.M, self.R, self.T, self.rng = M, R, T, rng

    def propose(self, lam: float, mu: float, gamma: float) -> np.ndarray:
        raise NotImplementedError

    def update(self, b: np.ndarray, y: np.ndarray, lam: float, mu: float, gamma: float) -> None:
        raise NotImplementedError


class UCBPrimal(PrimalBase):
    """Per-channel UCB of SGD-UCB. Arms a_k = (k-1) delta, k = 1..K."""

    def __init__(self, M, R, T, rng, delta_c: float = 1.0, bonus: float = 1.0, rate: float = 1.0 / 3.0):
        super().__init__(M, R, T, rng)
        delta = delta_c * R * T ** (-rate)
        self.K = int(np.ceil(R / delta)) + 1
        self.arms = np.minimum(np.arange(self.K) * delta, R)
        self.N = np.zeros((M, self.K))
        self.S = np.zeros((M, self.K))
        self.bonus = bonus
        self.t = 0
        self.idx = np.zeros(M, dtype=int)

    def propose(self, lam, mu, gamma):
        self.t += 1
        if self.t <= self.K:
            self.idx[:] = self.t - 1
        else:
            mean = self.S / np.maximum(self.N, 1)
            ucb = mean + self.bonus * np.sqrt(2 * np.log(self.T) / np.maximum(self.N, 1))
            price = (lam * gamma + mu) / (1 + lam)
            self.idx = np.argmax(ucb - price * self.arms[None, :], axis=1)
        return self.arms[self.idx]

    def update(self, b, y, lam, mu, gamma):
        r = np.arange(self.M)
        self.N[r, self.idx] += 1
        self.S[r, self.idx] += y


class KEWPrimal(PrimalBase):
    """Kernel exponential weights for one-dimensional convex bandits
    (Lattimore, 2026, Algorithm 8.2), one copy per channel.

    Grid C = {0, eps, 2 eps, ..., R} with eps = R / ceil(sqrt(T)). The loss of channel j
    at round t is the normalized negative Lagrangian
        l_t(x) = (W - [(1+lam) V_j(x; z) - (lam gamma + mu) x]) / (2W)  in [0, 1],
    which is convex in x because V_j(.; z) is concave. With `scale="price"` the loss is
    divided by (1 + lam) before normalization (a practical variant, see paper)."""

    def __init__(self, M, R, T, rng, W: float, lr_c: float = 1.0, grid_c: float = 1.0,
                 scale: str = "fixed", variant: str = "base", vbar: float = 1.0):
        super().__init__(M, R, T, rng)
        self.variant = variant
        self.vbar = vbar
        self.base = np.zeros(M)
        n = int(np.ceil(grid_c * np.sqrt(T)))
        n += n % 2                             # even, so the centre is a grid point
        self.grid = np.linspace(0.0, R, n + 1)
        self.K = n + 1
        self.center = n / 2.0                  # index of the interval centre (origin of [-1,1])
        self.logw = np.zeros((M, self.K))      # minus eta times cumulative surrogate loss
        self.eta = lr_c / np.sqrt(T)
        self.W = W
        self.scale = scale
        self.ar = np.arange(self.K)

    def set_prior(self, x0: float, alpha: float) -> None:
        """Prior q_1 = (1 - alpha) * delta_{x0} + alpha * uniform. The regret bound of
        Lemma 3.2 holds with log|A| replaced by log(|A| / alpha)."""
        k0 = int(np.argmin(np.abs(self.grid - x0)))
        q = np.full(self.K, alpha / self.K)
        q[k0] += 1.0 - alpha
        self.logw = np.tile(np.log(q), (self.M, 1))

    def _q(self):
        a = self.logw - self.logw.max(axis=1, keepdims=True)
        q = np.exp(a)
        return q / q.sum(axis=1, keepdims=True)

    def propose(self, lam, mu, gamma):
        q = self._q()
        mean = q @ self.ar                                      # (M,) mean index
        # projection onto the grid towards the centre (Pi_C in Lattimore, 2026)
        mu_pi = np.where(mean >= self.center, np.floor(mean), np.ceil(mean)).astype(int)
        # sample Z ~ q, then X uniform on the grid points between Z and mu_pi
        u = self.rng.random(self.M)
        Z = (q.cumsum(axis=1) < u[:, None]).sum(axis=1).clip(0, self.K - 1)
        lo = np.minimum(Z, mu_pi); hi = np.maximum(Z, mu_pi)
        X = lo + np.floor(self.rng.random(self.M) * (hi - lo + 1)).astype(int)
        X = np.minimum(X, hi)
        self.q, self.mu_pi, self.X = q, mu_pi, X
        return self.grid[X]

    def update(self, b, y, lam, mu, gamma):
        ar = self.ar[None, :]
        X = self.X[:, None]; m = self.mu_pi[:, None]
        width = np.abs(ar - m) + 1.0                           # |I(y, mu_pi)|
        inI = ((ar <= X) & (X <= m)) | ((m <= X) & (X <= ar))  # X in I(y, mu_pi)
        Tk = inI / width                                       # T(X | y)
        pX = (self.q * Tk).sum(axis=1, keepdims=True)          # p(X) = sum_y q(y) T(X|y)
        if self.variant == "base":
            lag = (1 + lam) * y - (lam * gamma + mu) * b
            if self.scale == "price":
                lag = lag / (1 + lam)
            loss = np.clip((self.W - lag) / (2 * self.W), 0.0, 1.0)
            s_hat = Tk * loss[:, None] / np.maximum(pX, 1e-300)
        elif self.variant == "iw":
            # Controlled ablation of "lin": the same normalized loss
            # [(1+lam)(Vbar - V(x, z)) + (lam*gamma + mu) x] / (2W), but the whole loss,
            # including its known linear part, is importance weighted at the sampled point.
            c = lam * gamma + mu
            a = 1 + lam
            loss = (a * (self.vbar - y) + c * self.grid[self.X]) / (2 * self.W)
            s_hat = Tk * np.maximum(loss, 0.0)[:, None] / np.maximum(pX, 1e-300)
        elif self.variant == "lin":
            # Exact kernel surrogate for the known linear part, importance-weighted
            # estimate for the unknown part (1+lam)(Vbar - V(x, z)) >= 0. Both parts are
            # nonnegative, so the guarantee of Lemma A applies unchanged.
            c = lam * gamma + mu
            a = 1 + lam
            mid = 0.5 * (self.grid[None, :] + self.grid[self.mu_pi][:, None])
            s_lin = c * mid / (2 * self.W)
            g = a * (self.vbar - y) / (2 * self.W)
            s_hat = s_lin + Tk * np.maximum(g, 0.0)[:, None] / np.maximum(pX, 1e-300)
        else:
            # Practical variant. (i) The linear part (lam*gamma + mu) x of the loss is known,
            # so its kernel surrogate is computed exactly: T* applied to a linear function
            # evaluates it at the midpoint of I(y, mu_pi). (ii) The unknown part is centred
            # by a predictable baseline (running mean of observed conversions), which does
            # not change the expectation of the surrogate up to a constant shared by all y.
            c = lam * gamma + mu
            a = 1 + lam
            if self.scale == "price":
                c, a = c / a, 1.0
            mid = 0.5 * (self.grid[None, :] + self.grid[self.mu_pi][:, None])
            s_lin = c * mid / self.W
            g = -a * (y - self.base) / self.W
            s_hat = s_lin + Tk * g[:, None] / np.maximum(pX, 1e-300)
            self.base += 0.01 * (y - self.base)
        self.logw -= self.eta * s_hat


class FKMPrimal(PrimalBase):
    """One-point gradient ascent on the per-channel Lagrangian (Flaxman et al., 2005)."""

    def __init__(self, M, R, T, rng, W: float, step_c: float = 1.0, pert_c: float = 1.0):
        super().__init__(M, R, T, rng)
        self.d = pert_c * R * T ** (-0.25) / 2
        self.step = step_c * R ** 2 / (2 * W) * T ** (-0.75)
        self.x = np.full(M, R / 2)
        self.W = W

    def propose(self, lam, mu, gamma):
        self.u = self.rng.choice([-1.0, 1.0], size=self.M)
        return np.clip(self.x + self.d * self.u, 0.0, self.R)

    def update(self, b, y, lam, mu, gamma):
        lag = (1 + lam) * y - (lam * gamma + mu) * b
        g = lag * self.u / self.d
        self.x = np.clip(self.x + self.step * g, self.d, self.R - self.d)


class StackedEnv:
    """Vectorized environment over channels with equal support size and auction count."""

    def __init__(self, inst):
        chs = inst.channels
        self.M = len(chs)
        self.cumcost = np.stack([c.cumcost for c in chs])      # (M, f, m+1)
        self.cumval = np.stack([c.cumval for c in chs])
        f = chs[0].f
        self.rpad = np.stack([np.concatenate([c.ratios, np.zeros((f, 1))], 1) for c in chs])
        self.cdf = np.stack([c.cdf for c in chs])              # (M, f)
        self.chs = chs
        self.r = np.arange(self.M)

    def realized(self, b, rng):
        u = rng.random(self.M)
        z = (self.cdf < u[:, None]).sum(axis=1).clip(0, self.cdf.shape[1] - 1)
        cc = self.cumcost[self.r, z]                            # (M, m+1)
        k = (cc <= b[:, None]).sum(axis=1) - 1
        k = np.clip(k, 0, cc.shape[1] - 1)
        base_c = cc[self.r, k]
        base_v = self.cumval[self.r, z, k]
        rr = self.rpad[self.r, z, k]
        return base_v + rr * (b - base_c)

    def expected(self, b):
        return float(sum(np.interp(b[j], c.bps, c.vals) for j, c in enumerate(self.chs)))


def theory_dual(inst) -> tuple[float, float]:
    """Dual cap and step constant of Theorem 3.1: cap = max(V/(beta b_s), M V/(rho - M b_s)),
    eta = cap / sqrt(c2 T) with c2 = M^2 (max(V, gamma R)^2 + R^2). Returns (cap, eta_c)."""
    M, R, rho, gamma = inst.M, inst.R, inst.rho, inst.gamma
    bs, beta = inst.safe_budget()
    vmax = inst.vmax()
    cap = max(vmax / (beta * bs), M * vmax / (rho - M * bs))
    c2 = M ** 2 * (max(vmax, gamma * R) ** 2 + R ** 2)
    return cap, cap / np.sqrt(c2)


def run(inst, primal_name: str, T: int, seed: int, opt: float, dual_cap: float,
        eta_c: float = 1.0, checkpoints: int = 50, dual: str = "practical", **kw) -> dict:
    """Run one algorithm on one instance. Returns pseudo-regret curve and constraint data."""
    if dual == "theory":
        dual_cap, eta_c = theory_dual(inst)
    rng = np.random.default_rng(seed)
    M, R, rho, gamma = inst.M, inst.R, inst.rho, inst.gamma
    bs, beta = inst.safe_budget()
    vmax = inst.vmax()
    W = (1 + dual_cap) * vmax + dual_cap * (gamma + 1) * R
    if primal_name == "ucb":
        primal = UCBPrimal(M, R, T, rng, **kw)
    elif primal_name == "kew":
        if kw.get("vbar_mode") == "channel":
            # per-channel bound max_z V_j(R, z): a tighter known envelope, same guarantee
            vb = np.array([float(np.max(ch.realized(np.full(ch.f, R), np.arange(ch.f))))
                           for ch in inst.channels])
        else:
            vb = vmax
        prior = kw.get("prior")
        kw = {k: v for k, v in kw.items() if k not in ("vbar_mode", "prior")}
        primal = KEWPrimal(M, R, T, rng, W=W, vbar=vb, **kw)
        if prior is not None:
            # prior mass at the fair share rho / M of the total budget
            primal.set_prior(min(rho / M, R), float(prior))
    elif primal_name == "fkm":
        primal = FKMPrimal(M, R, T, rng, W=W, **kw)
    else:
        raise ValueError(primal_name)
    eta = eta_c / np.sqrt(T)
    lam = mu = 0.0
    S1 = 0.0   # realized ROI balance: sum of (conversion - gamma * spend)
    S2 = 0.0   # realized spend
    conv = 0.0
    regret = 0.0
    stopped_at = T
    stopped = False
    cap_hits = 0
    marks = set(np.unique(np.geomspace(1, T, checkpoints).astype(int)).tolist())
    curve_t, curve_r = [], []
    env = StackedEnv(inst)
    for t in range(1, T + 1):
        b = np.full(M, bs) if stopped else primal.propose(lam, mu, gamma)
        if not stopped:
            # Safe stopping (Deng et al., 2023). The check uses the planned spend of this
            # round, which is the worst-case ROI loss of the round, so the guarantee of
            # almost-sure constraint satisfaction is the same as with the bound M*R.
            spend = float(b.sum())
            ok_roi = S1 - gamma * spend + M * beta * bs * (T - t) >= 0
            ok_bud = S2 + spend + M * bs * (T - t) <= rho * T
            if not (ok_roi and ok_bud):
                stopped, stopped_at = True, t - 1
                b = np.full(M, bs)
        y = env.realized(b, rng)
        ev = env.expected(b)
        regret += opt - ev
        conv += y.sum()
        g1 = float((y - gamma * b).sum())
        g2 = float(rho - b.sum())
        S1 += g1
        S2 += b.sum()
        if not stopped:
            primal.update(b, y, lam, mu, gamma)
            lam = min(max(lam - eta * g1, 0.0), dual_cap)
            mu = min(max(mu - eta * g2, 0.0), dual_cap)
            cap_hits += int(lam >= dual_cap or mu >= dual_cap)
        if t in marks:
            curve_t.append(t); curve_r.append(regret)
    return {"T": T, "seed": seed, "regret": regret, "curve_t": curve_t, "curve_r": curve_r,
            "roi_balance": S1, "spend": S2, "budget_total": rho * T, "conversion": conv,
            "realized_roi": conv / max(S2, 1e-12), "stopped_at": stopped_at,
            "final_lam": lam, "final_mu": mu, "dual_cap": dual_cap, "eta": eta,
            "cap_frac": cap_hits / max(stopped_at, 1)}
