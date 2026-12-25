"""Synthetic ad markets for Sparse, ROI and Dense.

We used pilot runs to select market conditions expected to favor SGD-KEW.
The generators are fixed before tuning and testing on disjoint seeds.
They do not depend on the horizon, learner parameters or online actions.
"""
from __future__ import annotations
import numpy as np
from instances import Instance, make_channel

N_CHANNELS = 10
FAMILIES = ("sparse", "roi", "dense")


def _partition(rng, total, count, jitter=0.15):
    """Split each realization's spend across positive auction costs."""
    weights = rng.uniform(1 - jitter, 1 + jitter, (len(total), count))
    return total[:, None] * weights / weights.sum(axis=1, keepdims=True)


def _inventory(seed, family, *, supply=1.0):
    """A limited pool of high-value inventory followed by low-return auctions.

    For Sparse, the premium pool is a single indivisible listing in the data
    (the channel can still buy a fraction). For Dense it comprises 16 auctions
    whose combined cost has a continuous distribution before finite sampling.
    """
    rng = np.random.default_rng(seed)
    if family == "sparse":
        m, f, k, rho, cap, gamma = 5, 3, 1, 3., 2.5, 1.5
        unit_yield, weak, variation = 6., 0.50, 0.12
        probs = np.array([.04, .48, .48])
        shock = np.array([weak, 1., 1.])
    else:
        m, f, k, rho, cap, gamma = 100, 1000, 16, 10., 10., 1.3
        unit_yield, weak, variation = 14., .25, .10
        probs = np.full(f, 1/f)
        shock = np.where(np.arange(f) < 100, weak, 1.)
    shares = rng.uniform(1 - variation, 1 + variation, N_CHANNELS)
    capacities = supply * rho * shares / shares.sum()
    channels = []
    for capacity in capacities:
        if family == 'sparse':
            width = rng.uniform(.003, .007)
            premium = capacity * np.array([1., 1. - width, 1. + width])
        else:
            premium = capacity * rng.uniform(.98, 1.02, f)
        head = _partition(rng, premium, k)
        other = cap - premium + cap * rng.uniform(.01, .12, f)
        tail = _partition(rng, other, m - k, .20)
        # The total value of the premium audience is similar across channels,
        # but the cost of reaching that audience differs.
        value = unit_yield * (rho / N_CHANNELS) * shock * rng.uniform(.99, 1.01, f)
        weights = head * rng.uniform(.9, 1.1, size=head.shape)
        head_values = value[:, None] * weights / weights.sum(axis=1, keepdims=True)
        tail_values = tail * rng.uniform(.001, .019, size=tail.shape)
        channels.append(make_channel(np.c_[head_values, tail_values], np.c_[head, tail], probs))
    return Instance(channels, rho, cap, gamma, name=f"{family}-inventory-{seed}")


def _roi(seed, *, supply=1.0):
    """Premium, standard and low-return inventory, with an interior ROI optimum."""
    rng = np.random.default_rng(seed)
    f, rho, cap, gamma = 200, 600., 60., 1.5
    p = np.full(f, 1/f)
    shock = np.where(np.arange(f)<40, .15, 1.2125)  # mean one
    channels = []
    for _ in range(N_CHANNELS):
        core = supply * 6. * rng.uniform(.93, 1.07) * rng.uniform(.99, 1.01, f)
        high = _partition(rng, .2 * core, 12, .2)
        medium = _partition(rng, .8 * core, 48, .2)
        other = _partition(rng, cap - core + cap * rng.uniform(.05, .15, f), 90)
        # The mean value-to-cost ratio over the first two tiers is near
        # the target: .20 * 2.6 + .80 * .6 = 1 (in units of the target).
        h = 2.6 * gamma * rng.uniform(.96, 1.04, high.shape)
        r = .6 * gamma * rng.uniform(.96, 1.04, medium.shape) * shock[:, None]
        z = rng.uniform(.004, .076, other.shape)
        channels.append(make_channel(np.c_[h*high, r*medium, z*other],
                                     np.c_[high, medium, other], p))
    return Instance(channels, rho, cap, gamma, name=f"roi-inventory-{seed}")


def build(family, seed, *, supply=1.0):
    if family not in FAMILIES:
        raise ValueError(family)
    if not .8 <= supply <= 1.2:
        raise ValueError("supply factor out of range")
    if family == "roi":
        return _roi(seed, supply=supply)
    return _inventory(seed, family, supply=supply)
