"""Exact confidence intervals for a treatment effect, without normality.

Conformal prediction says where the next observation may fall. It does not give a
confidence interval for a parameter. For the effect itself we invert the sign-flip test.
"""

from __future__ import annotations

import numpy as np

from .blocks import Interval


def smallest_blocks(alpha: float) -> int:
    """Fewest blocks for a finite sign-flip interval at level 1 - alpha."""
    return int(np.ceil(np.log2(2 / alpha) - 1e-9))


def effect_interval(
    D, alpha: float = 0.05, exact_up_to: int = 14, draws: int = 9999, rng=None
) -> Interval:
    """Confidence interval for the common centre of symmetric block differences.

    D holds one treatment difference per block. If the two plots of a block have
    exchangeable errors, then D - tau is symmetric about 0 whatever the distribution is,
    and this holds by construction when treatments were randomised within blocks and the
    effect is additive. The interval consists of order statistics of subset means
    (Hartigan 1969): all 2^n - 1 subsets for small n, random subsets otherwise. The
    level is exact in both cases.
    """
    D = np.asarray(D, float)
    D = D[np.isfinite(D)]
    n = len(D)
    if n <= exact_up_to:
        bits = (np.arange(1, 2**n)[:, None] >> np.arange(n)) & 1
    else:
        rng = np.random.default_rng() if rng is None else rng
        bits = rng.integers(0, 2, (draws, n))
        bits = bits[bits.any(1)]
    means = np.sort(bits @ D / bits.sum(1))
    size = len(means) + 1
    k = int(np.floor(alpha / 2 * size + 1e-9))
    if k < 1:
        return Interval(-np.inf, np.inf, 1.0)
    return Interval(float(means[k - 1]), float(means[-k]), 1 - 2 * k / size)


def sign_flip_test(D, tau: float = 0.0) -> float:
    """Exact two-sided p-value for the effect tau (all 2^n sign changes)."""
    d = np.asarray(D, float) - tau
    n = len(d)
    signs = 1 - 2 * ((np.arange(2**n)[:, None] >> np.arange(n)) & 1)
    s = np.abs(signs @ d)
    return float(np.mean(s >= abs(d.sum()) - 1e-12 * (1 + np.abs(d).sum())))
