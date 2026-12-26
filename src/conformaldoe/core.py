"""Conformal quantiles and what they can promise."""

from __future__ import annotations

import math

import numpy as np


def check_alpha(alpha: float) -> None:
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1, for example 0.1 for a 90% interval")


def smallest_sample(alpha: float) -> int:
    """Fewest exchangeable scores for a finite interval at level 1 - alpha."""
    check_alpha(alpha)
    return math.ceil(1 / alpha - 1e-9) - 1


def conformal_quantile(scores, alpha: float, weights=None, test_weight: float = 1.0) -> float:
    """The ceil((n+1)(1-alpha))-th smallest score; inf if there are too few scores.

    With weights, the quantile of the weighted distribution that puts `test_weight` on
    +infinity (Barber, Candes, Ramdas and Tibshirani 2023).
    """
    check_alpha(alpha)
    s = np.asarray(scores, float)
    if np.isnan(s).any():
        raise ValueError("remove missing scores first")
    order = np.argsort(s)
    if weights is None:
        k = math.ceil((len(s) + 1) * (1 - alpha) - 1e-9)
        return float(s[order[k - 1]]) if k <= len(s) else float("inf")
    w = np.asarray(weights, float)
    cum = np.cumsum(w[order]) / (w.sum() + test_weight)
    k = int(np.searchsorted(cum, 1 - alpha - 1e-12))
    return float(s[order[k]]) if k < len(s) else float("inf")
